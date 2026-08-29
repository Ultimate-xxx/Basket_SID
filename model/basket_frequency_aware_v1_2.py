"""Preregistered d2 size-and-training-frequency calibrated validation sweep."""

import argparse
from collections import Counter
import hashlib
import json
import math
import os
import time

import numpy as np
import torch
from tqdm import tqdm
from transformers import LogitsProcessor, LogitsProcessorList

from basket_cost_aware_v1_1 import FIXED_LAMBDAS as FIXED_SIZE_LAMBDAS
from basket_metrics import (
    basket_size_group_report,
    evaluate_rankings,
    paired_bootstrap_difference,
    popularity_group_report,
)
from basket_v1 import (
    CANDIDATE_BUDGETS,
    D2_BUDGET_BEAM,
    TOPK_BEAM,
    TOPK_LIST,
    UNIQUE_BUDGET_BEAM,
    build_model,
    load_prediction_array,
    make_dataset,
    make_loader,
    save_per_sample,
    set_seed,
    static_baselines,
    target_frequencies,
    write_json,
    zero_shot_gate,
)
from semantic_basket import SemanticIDLogitsProcessor, SemanticIDTrie


FIXED_SIZE_LAMBDA = 1.0
FIXED_FREQUENCY_LAMBDAS = (0.1, 0.25, 0.5, 0.75)


def frequency_lambda_key(value):
    return f"lambda_f_{value:.2f}".replace(".", "_")


def basket_training_target_frequencies(train_dataset, sid_to_uids):
    """Count basket frequency using training target interactions and nothing else."""
    if getattr(train_dataset, "mode", None) != "train":
        raise ValueError("Basket frequencies require a dataset in train mode.")
    counts = Counter(int(sample["target_item_id"]) for sample in train_dataset.data)
    known_uids = {int(uid) for members in sid_to_uids.values() for uid in members}
    unknown = sorted(set(counts) - known_uids)
    if unknown:
        raise ValueError(f"Training targets are absent from the d2 mapping: {unknown[:5]}")
    frequencies = {
        tuple(sid): int(sum(counts.get(int(uid), 0) for uid in members))
        for sid, members in sid_to_uids.items()
    }
    if sum(frequencies.values()) != len(train_dataset.data):
        raise AssertionError("Basket frequencies do not cover every training target interaction.")
    return frequencies


def frequency_audit(train_dataset, basket_frequencies):
    ordered = sorted((list(sid), int(freq)) for sid, freq in basket_frequencies.items())
    digest = hashlib.sha256(
        json.dumps(ordered, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "source_split": "train",
        "source_mode": getattr(train_dataset, "mode", None),
        "source_field": "target_item_id",
        "training_target_interaction_count": int(len(train_dataset.data)),
        "basket_frequency_sum": int(sum(basket_frequencies.values())),
        "basket_frequency_sha256": digest,
        "validation_frequency_used": False,
        "test_frequency_used": False,
    }


class BasketSizeFrequencyLogitsProcessor(LogitsProcessor):
    """Apply size and average training-target-frequency penalties once at d2."""

    def __init__(
        self,
        sid_to_uids,
        basket_frequencies,
        size_lambda=FIXED_SIZE_LAMBDA,
        frequency_lambda=0.0,
        decoder_start_token_id=0,
    ):
        if size_lambda < 0 or frequency_lambda < 0:
            raise ValueError("Calibration lambdas must be non-negative.")
        if float(size_lambda) > 1.0:
            raise ValueError("lambda_s > 1.0 is forbidden by preregistration.")
        sid_keys = {tuple(sid) for sid in sid_to_uids}
        if sid_keys != {tuple(sid) for sid in basket_frequencies}:
            raise ValueError("Basket frequency keys must exactly match d2 basket SIDs.")
        depths = {len(sid) for sid in sid_keys}
        if len(depths) != 1:
            raise ValueError("All basket SIDs must have the same depth.")
        self.sid_depth = depths.pop()
        self.size_lambda = float(size_lambda)
        self.frequency_lambda = float(frequency_lambda)
        self.decoder_start_token_id = int(decoder_start_token_id)
        prefixes = sorted({sid[:-1] for sid in sid_keys})
        self.prefix_rows = {prefix: row for row, prefix in enumerate(prefixes)}
        self.penalties = {}
        for sid, members in sid_to_uids.items():
            sid = tuple(sid)
            size = len(members)
            frequency = int(basket_frequencies[sid])
            self.penalties[sid] = (
                -self.size_lambda * math.log(size)
                -self.frequency_lambda * math.log1p(frequency / size)
            )
        self._table_cache = {}

    def _table(self, scores):
        key = (str(scores.device), scores.shape[1], str(scores.dtype))
        if key in self._table_cache:
            return self._table_cache[key]
        table = torch.zeros(
            (len(self.prefix_rows), scores.shape[1]),
            dtype=scores.dtype,
            device=scores.device,
        )
        rows, tokens, values = [], [], []
        for sid, penalty in self.penalties.items():
            rows.append(self.prefix_rows[sid[:-1]])
            tokens.append(sid[-1])
            values.append(penalty)
        table[
            torch.as_tensor(rows, dtype=torch.long, device=scores.device),
            torch.as_tensor(tokens, dtype=torch.long, device=scores.device),
        ] = torch.as_tensor(values, dtype=scores.dtype, device=scores.device)
        self._table_cache[key] = table
        return table

    def __call__(self, input_ids, scores):
        prefixes = input_ids.detach().cpu().tolist()
        if prefixes and prefixes[0] and prefixes[0][0] == self.decoder_start_token_id:
            prefixes = [prefix[1:] for prefix in prefixes]
        if not prefixes or len(prefixes[0]) != self.sid_depth - 1:
            return scores
        try:
            rows = [self.prefix_rows[tuple(prefix)] for prefix in prefixes]
        except KeyError as error:
            raise ValueError(f"Unknown basket prefix {error.args[0]}.") from error
        return scores + self._table(scores).index_select(
            0, torch.as_tensor(rows, dtype=torch.long, device=scores.device)
        )


@torch.no_grad()
def generate_frequency_rankings(
    model, loader, dataset, basket_frequencies, device, beams, frequency_lambda
):
    trie = SemanticIDTrie(
        dataset.code_to_items.keys(),
        sid_depth=dataset.target_sid_depth,
        decoder_start_token_id=0,
        eos_token_id=0,
    )
    processors = LogitsProcessorList([
        SemanticIDLogitsProcessor(trie),
        BasketSizeFrequencyLogitsProcessor(
            dataset.code_to_items,
            basket_frequencies,
            size_lambda=FIXED_SIZE_LAMBDA,
            frequency_lambda=frequency_lambda,
        ),
    ])
    rankings, target_sids, target_uids, elapsed = [], [], [], []
    model.eval()
    for batch in tqdm(
        loader,
        desc=(
            f"frequency-aware lambda_s={FIXED_SIZE_LAMBDA:g} "
            f"lambda_f={frequency_lambda:g} beam={beams}"
        ),
    ):
        inputs = batch["history"].to(device)
        masks = batch["attention_mask"].to(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        output = model.generate(
            input_ids=inputs,
            attention_mask=masks,
            num_beams=beams,
            num_return_sequences=beams,
            sid_depth=dataset.target_sid_depth,
            logits_processor=processors,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed.append(time.perf_counter() - start)
        expected_length = dataset.target_sid_depth + 1
        if output.shape[1] != expected_length:
            raise AssertionError(
                f"Expected decoder length {expected_length}, got {output.shape[1]}."
            )
        output = output[:, 1:].reshape(
            inputs.shape[0], beams, dataset.target_sid_depth
        )
        rankings.extend(output.cpu().numpy())
        target_sids.extend(batch["target"].numpy())
        target_uids.extend(batch["target_item_id"].numpy())
    return (
        np.asarray(rankings, dtype=np.int64),
        np.asarray(target_sids, dtype=np.int64),
        np.asarray(target_uids, dtype=np.int64),
        {
            "total_seconds": float(sum(elapsed)),
            "batch_count": len(elapsed),
            "seconds_per_sample": float(sum(elapsed) / len(target_uids)),
        },
    )


def validate_preregistration(args):
    with open(args.preregistration, "r", encoding="utf-8") as handle:
        prereg = json.load(handle)
    if prereg.get("experiment") != "d2_frequency_aware_v1.2":
        raise ValueError("Wrong preregistration experiment identifier.")
    selection = prereg["lambda_s_selection"]
    if tuple(selection["grid"]) != FIXED_SIZE_LAMBDAS:
        raise ValueError("Frozen lambda_s grid changed.")
    if float(selection["selected_lambda_s"]) != FIXED_SIZE_LAMBDA:
        raise ValueError("Frozen lambda_s* changed.")
    if not selection.get("forbid_lambda_s_above_1"):
        raise ValueError("lambda_s > 1 must remain forbidden.")
    if tuple(prereg["lambda_f_grid"]) != FIXED_FREQUENCY_LAMBDAS:
        raise ValueError("Frozen lambda_f grid changed.")
    return prereg


def evaluate_frequency_model(args, model, device, frequency_lambda):
    train_set = make_dataset(args, "train", "train", 4, 2)
    valid_set = make_dataset(args, "valid", "evaluation", 4, 2)
    basket_frequencies = basket_training_target_frequencies(
        train_set, valid_set.code_to_items
    )
    audit = frequency_audit(train_set, basket_frequencies)
    top, target_sids, target_uids, top_latency = generate_frequency_rankings(
        model,
        make_loader(valid_set, args.infer_size, False, args.num_workers),
        valid_set,
        basket_frequencies,
        device,
        TOPK_BEAM,
        frequency_lambda,
    )
    budget, budget_targets, budget_uids, budget_latency = generate_frequency_rankings(
        model,
        make_loader(valid_set, args.candidate_infer_size, False, args.num_workers),
        valid_set,
        basket_frequencies,
        device,
        D2_BUDGET_BEAM,
        frequency_lambda,
    )
    if not (
        np.array_equal(target_sids, budget_targets)
        and np.array_equal(target_uids, budget_uids)
    ):
        raise AssertionError("Top-K and budget samples are not aligned.")
    unique_rankings, _, unique_uids = load_prediction_array(
        args.unique_budget_predictions
    )
    if not np.array_equal(target_uids, unique_uids):
        raise AssertionError("Frequency-aware and unique targets are not aligned.")
    unique_set = make_dataset(args, "valid", "evaluation", 4, 4)
    report, per_sample = evaluate_rankings(
        top,
        budget,
        target_sids,
        target_uids,
        valid_set.code_to_items,
        TOPK_LIST,
        CANDIDATE_BUDGETS,
        matched_unique_rankings=unique_rankings,
        unique_sid_to_uids=unique_set.code_to_items,
    )
    baselines = static_baselines(train_set, valid_set)
    popularity_per = baselines.pop("popularity_per_sample")
    item_frequencies = target_frequencies(train_set)
    report["decode"] = {
        "score": (
            "log P(b|H) - lambda_s*log(|B_b|) "
            "- lambda_f*log(1 + freq_b/|B_b|)"
        ),
        "lambda_s": FIXED_SIZE_LAMBDA,
        "lambda_f": float(frequency_lambda),
        "penalty_application": "final d2 token inside constrained beam search",
        "topk_beam": TOPK_BEAM,
        "candidate_budget_beam": D2_BUDGET_BEAM,
        "matched_unique_beam": UNIQUE_BUDGET_BEAM,
        "topk_latency": top_latency,
        "budget_latency": budget_latency,
        "test_split_read": False,
    }
    report["frequency_audit"] = audit
    report["static_baselines"] = baselines
    report["basket_size_groups"] = basket_size_group_report(
        per_sample, popularity_per, item_frequencies
    )
    report["popularity_groups"] = popularity_group_report(
        per_sample, item_frequencies
    )
    report["BasketHit@10_vs_Popularity"] = paired_bootstrap_difference(
        per_sample["basket_hit_at_10"], popularity_per["basket_hit_at_10"]
    )
    return report, per_sample, top, budget


def summarize_report(report, frequency_lambda, report_path):
    gate = report["admission_gate"]
    diagnostics = report["basket_size_groups"]["large_basket_diagnostics"]
    return {
        "lambda_s": FIXED_SIZE_LAMBDA,
        "lambda_f": frequency_lambda,
        "passed": gate["passed"],
        "failed_checks": sorted(
            name for name, value in gate.items()
            if name != "passed" and value is False
        ),
        "BasketHit@10": report["fixed_topk"]["10"]["BasketHit"],
        "BasketNDCG@10": report["fixed_topk"]["10"]["BasketNDCG"],
        "Dominance": diagnostics["Dominance"],
        "Robustness": diagnostics["Robustness_remove_size_gt_16"],
        "rho": {
            budget: report["fixed_candidate_budget"][budget]["retention_rho"]
            for budget in ("50", "100", "200")
        },
        "report": report_path,
    }


def run_single_lambda(args, device):
    validate_preregistration(args)
    frequency_lambda = float(args.frequency_lambda)
    if frequency_lambda not in FIXED_FREQUENCY_LAMBDAS:
        raise ValueError(f"lambda_f={frequency_lambda} is outside the frozen grid.")
    model = build_model(args, args.checkpoint_path).to(device)
    key = frequency_lambda_key(frequency_lambda)
    output_dir = os.path.join(args.output_dir, key)
    report, per_sample, top, budget = evaluate_frequency_model(
        args, model, device, frequency_lambda
    )
    report["experiment"] = "d2_frequency_aware_v1.2 Full-history zero-shot"
    report["admission_gate"] = zero_shot_gate(report)
    report["preregistration"] = os.path.abspath(args.preregistration)
    write_json(os.path.join(output_dir, "valid_report.json"), report)
    save_per_sample(os.path.join(output_dir, "valid_per_sample.npz"), per_sample)
    np.savez_compressed(
        os.path.join(output_dir, "valid_rankings.npz"),
        top_rankings=top,
        budget_rankings=budget,
        target_item_ids=per_sample["target_item_id"],
    )
    print(json.dumps({
        "lambda_s": FIXED_SIZE_LAMBDA,
        "lambda_f": frequency_lambda,
        "gate": report["admission_gate"],
        "frequency_audit": report["frequency_audit"],
        "test_split_read": False,
    }, ensure_ascii=False, indent=2))


def run_finalize_sweep(args):
    prereg = validate_preregistration(args)
    summaries, passing = {}, []
    for frequency_lambda in FIXED_FREQUENCY_LAMBDAS:
        key = frequency_lambda_key(frequency_lambda)
        path = os.path.join(args.output_dir, key, "valid_report.json")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing completed lambda_f report: {path}")
        with open(path, "r", encoding="utf-8") as handle:
            report = json.load(handle)
        summaries[key] = summarize_report(
            report, frequency_lambda, os.path.join(key, "valid_report.json")
        )
        if report["admission_gate"]["passed"]:
            passing.append(frequency_lambda)
    selected = min(passing) if passing else None
    decision = {
        "experiment": prereg["experiment"],
        "lambda_s": FIXED_SIZE_LAMBDA,
        "lambda_f_grid": list(FIXED_FREQUENCY_LAMBDAS),
        "selection_rule": prereg["lambda_f_selection_rule"],
        "summaries": summaries,
        "passing_lambda_f": passing,
        "selected_lambda_f": selected,
        "passed": selected is not None,
        "next_action": (
            "preregister frequency-calibrated d2 basket-history fine-tuning"
            if selected is not None else
            "adaptive_d2_d3_prefix_v1: d2 size<=16; existing RQ3 split for size>16"
        ),
        "ordinary_d2_finetune_run": False,
        "frequency_calibrated_finetune_run": False,
        "test_split_read": False,
    }
    write_json(os.path.join(args.output_dir, "frequency_sweep_decision.json"), decision)
    print(json.dumps(decision, ensure_ascii=False, indent=2))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=["single_lambda", "finalize_sweep"], required=True
    )
    parser.add_argument("--dataset_path", required=True)
    parser.add_argument("--code_path", required=True)
    parser.add_argument("--checkpoint_path", required=True)
    parser.add_argument("--unique_budget_predictions", required=True)
    parser.add_argument("--preregistration", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--frequency_lambda", type=float)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max_len", type=int, default=20)
    parser.add_argument("--codebook_size", type=int, default=256)
    parser.add_argument("--infer_size", type=int, default=96)
    parser.add_argument("--candidate_infer_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--num_decoder_layers", type=int, default=4)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--d_ff", type=int, default=1024)
    parser.add_argument("--num_heads", type=int, default=6)
    parser.add_argument("--d_kv", type=int, default=64)
    parser.add_argument("--dropout_rate", type=float, default=0.1)
    parser.add_argument("--vocab_size", type=int, default=1025)
    parser.add_argument("--pad_token_id", type=int, default=0)
    parser.add_argument("--eos_token_id", type=int, default=0)
    parser.add_argument("--feed_forward_proj", default="relu")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    set_seed(arguments.seed)
    os.makedirs(arguments.output_dir, exist_ok=True)
    if arguments.mode == "single_lambda":
        if arguments.frequency_lambda is None:
            raise ValueError("--frequency_lambda is required for single_lambda.")
        run_single_lambda(arguments, torch.device(arguments.device))
    else:
        run_finalize_sweep(arguments)
