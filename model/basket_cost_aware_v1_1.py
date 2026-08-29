"""Preregistered cost-aware d2 validation and conditional fine-tuning."""

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm
from transformers import LogitsProcessor, LogitsProcessorList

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
    finetune_gate,
    load_per_sample,
    load_prediction_array,
    make_dataset,
    make_loader,
    save_per_sample,
    set_seed,
    static_baselines,
    target_frequencies,
    train_epoch,
    write_json,
    zero_shot_gate,
)
from semantic_basket import SemanticIDLogitsProcessor, SemanticIDTrie


FIXED_LAMBDAS = (0.25, 0.5, 0.75, 1.0)


def lambda_key(value):
    return f"lambda_{value:.2f}".replace(".", "_")


class BasketSizeCostLogitsProcessor(LogitsProcessor):
    """Subtract lambda*log(basket size) when a d2 SID is completed."""

    def __init__(self, sid_to_uids, cost_lambda, decoder_start_token_id=0):
        if cost_lambda < 0:
            raise ValueError("cost_lambda must be non-negative.")
        depths = {len(tuple(sid)) for sid in sid_to_uids}
        if len(depths) != 1:
            raise ValueError("All basket SIDs must have the same depth.")
        self.sid_depth = depths.pop()
        self.cost_lambda = float(cost_lambda)
        self.decoder_start_token_id = int(decoder_start_token_id)
        self.prefix_rows = {}
        prefixes = sorted({tuple(sid[:-1]) for sid in sid_to_uids})
        self.prefix_rows = {prefix: row for row, prefix in enumerate(prefixes)}
        self.penalties = {
            tuple(sid): -self.cost_lambda * math.log(len(members))
            for sid, members in sid_to_uids.items()
        }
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
        rows = []
        tokens = []
        values = []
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
        row_tensor = torch.as_tensor(
            rows, dtype=torch.long, device=scores.device
        )
        return scores + self._table(scores).index_select(0, row_tensor)


@torch.no_grad()
def generate_cost_rankings(model, loader, dataset, device, beams, cost_lambda):
    trie = SemanticIDTrie(
        dataset.code_to_items.keys(),
        sid_depth=dataset.target_sid_depth,
        decoder_start_token_id=0,
        eos_token_id=0,
    )
    processors = LogitsProcessorList([
        SemanticIDLogitsProcessor(trie),
        BasketSizeCostLogitsProcessor(dataset.code_to_items, cost_lambda),
    ])
    rankings = []
    target_sids = []
    target_uids = []
    elapsed = []
    model.eval()
    for batch in tqdm(
        loader, desc=f"cost-aware lambda={cost_lambda:g} beam={beams}"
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
    if prereg.get("experiment") != "d2_cost_aware_v1.1":
        raise ValueError("Wrong preregistration experiment identifier.")
    if tuple(float(value) for value in prereg["lambda_grid"]) != FIXED_LAMBDAS:
        raise ValueError("The lambda grid differs from the frozen v1.1 grid.")
    if prereg["lambda_selection_rule"] != (
        "smallest lambda passing every zero-shot admission gate"
    ):
        raise ValueError("The lambda selection rule was modified.")
    return prereg


def evaluate_cost_model(args, model, device, history_depth, cost_lambda):
    # This runner intentionally has no split option: validation is the only
    # readable evaluation split before all gates pass.
    train_set = make_dataset(args, "train", "train", history_depth, 2)
    valid_set = make_dataset(args, "valid", "evaluation", history_depth, 2)
    top_loader = make_loader(valid_set, args.infer_size, False, args.num_workers)
    budget_loader = make_loader(
        valid_set, args.candidate_infer_size, False, args.num_workers
    )
    top, target_sids, target_uids, top_latency = generate_cost_rankings(
        model, top_loader, valid_set, device, TOPK_BEAM, cost_lambda
    )
    budget, budget_targets, budget_uids, budget_latency = generate_cost_rankings(
        model, budget_loader, valid_set, device, D2_BUDGET_BEAM, cost_lambda
    )
    if not (
        np.array_equal(target_sids, budget_targets)
        and np.array_equal(target_uids, budget_uids)
    ):
        raise AssertionError("Cost-aware Top-K and budget samples are not aligned.")
    unique_rankings, _, unique_uids = load_prediction_array(
        args.unique_budget_predictions
    )
    if not np.array_equal(target_uids, unique_uids):
        raise AssertionError("Cost-aware and unique targets are not aligned.")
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
    frequencies = target_frequencies(train_set)
    report["decode"] = {
        "score": "log P(b|H) - lambda * log(|B_b|)",
        "lambda": float(cost_lambda),
        "penalty_application": "final d2 token inside constrained beam search",
        "topk_beam": TOPK_BEAM,
        "candidate_budget_beam": D2_BUDGET_BEAM,
        "matched_unique_beam": UNIQUE_BUDGET_BEAM,
        "topk_latency": top_latency,
        "budget_latency": budget_latency,
        "test_split_read": False,
    }
    report["static_baselines"] = baselines
    report["basket_size_groups"] = basket_size_group_report(
        per_sample, popularity_per, frequencies
    )
    report["popularity_groups"] = popularity_group_report(
        per_sample, frequencies
    )
    report["BasketHit@10_vs_Popularity"] = paired_bootstrap_difference(
        per_sample["basket_hit_at_10"], popularity_per["basket_hit_at_10"]
    )
    return report, per_sample, top, budget


def run_zero_sweep(args, device):
    prereg = validate_preregistration(args)
    model = build_model(args, args.checkpoint_path).to(device)
    summaries = {}
    passing = []
    for cost_lambda in FIXED_LAMBDAS:
        key = lambda_key(cost_lambda)
        output_dir = os.path.join(args.output_dir, key)
        report, per_sample, top, budget = evaluate_cost_model(
            args, model, device, history_depth=4, cost_lambda=cost_lambda
        )
        gate = zero_shot_gate(report)
        report["experiment"] = "d2_cost_aware_v1.1 Full-history zero-shot"
        report["admission_gate"] = gate
        report["preregistration"] = os.path.abspath(args.preregistration)
        write_json(os.path.join(output_dir, "valid_report.json"), report)
        save_per_sample(
            os.path.join(output_dir, "valid_per_sample.npz"), per_sample
        )
        np.savez_compressed(
            os.path.join(output_dir, "valid_rankings.npz"),
            top_rankings=top,
            budget_rankings=budget,
            target_sids=np.asarray(
                [list(map(int, key.split(","))) for key in per_sample["target_sid_key"]],
                dtype=np.int64,
            ),
            target_item_ids=per_sample["target_item_id"],
        )
        diagnostics = report["basket_size_groups"]["large_basket_diagnostics"]
        summaries[key] = {
            "lambda": cost_lambda,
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
            "report": os.path.join(key, "valid_report.json"),
        }
        if gate["passed"]:
            passing.append(cost_lambda)

    selected = min(passing) if passing else None
    decision = {
        "experiment": prereg["experiment"],
        "lambda_grid": list(FIXED_LAMBDAS),
        "selection_rule": prereg["lambda_selection_rule"],
        "summaries": summaries,
        "passing_lambdas": passing,
        "selected_lambda": selected,
        "passed": selected is not None,
        "next_action": (
            "run cost-aware d2 basket-history fine-tuning"
            if selected is not None else
            "start adaptive_d2_d3_prefix_v1; split only d2 baskets size >16"
        ),
        "ordinary_d2_finetune_run": False,
        "test_split_read": False,
    }
    write_json(os.path.join(args.output_dir, "zero_sweep_decision.json"), decision)
    print(json.dumps(decision, ensure_ascii=False, indent=2))
    return decision


def run_single_lambda(args, device):
    """Run one frozen lambda independently for multi-GPU scheduling."""
    validate_preregistration(args)
    cost_lambda = float(args.cost_lambda)
    if cost_lambda not in FIXED_LAMBDAS:
        raise ValueError(f"Lambda {cost_lambda} is outside the frozen grid.")
    model = build_model(args, args.checkpoint_path).to(device)
    key = lambda_key(cost_lambda)
    output_dir = os.path.join(args.output_dir, key)
    report, per_sample, top, budget = evaluate_cost_model(
        args, model, device, history_depth=4, cost_lambda=cost_lambda
    )
    gate = zero_shot_gate(report)
    report["experiment"] = "d2_cost_aware_v1.1 Full-history zero-shot"
    report["admission_gate"] = gate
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
        "lambda": cost_lambda,
        "gate": gate,
        "test_split_read": False,
    }, ensure_ascii=False, indent=2))


def run_finalize_sweep(args):
    """Combine four independently produced lambda reports without decoding."""
    prereg = validate_preregistration(args)
    summaries = {}
    passing = []
    for cost_lambda in FIXED_LAMBDAS:
        key = lambda_key(cost_lambda)
        path = os.path.join(args.output_dir, key, "valid_report.json")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing completed lambda report: {path}")
        with open(path, "r", encoding="utf-8") as handle:
            report = json.load(handle)
        gate = report["admission_gate"]
        diagnostics = report["basket_size_groups"]["large_basket_diagnostics"]
        summaries[key] = {
            "lambda": cost_lambda,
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
            "report": os.path.join(key, "valid_report.json"),
        }
        if gate["passed"]:
            passing.append(cost_lambda)
    selected = min(passing) if passing else None
    decision = {
        "experiment": prereg["experiment"],
        "execution": "independent lambda jobs; metrics unchanged",
        "lambda_grid": list(FIXED_LAMBDAS),
        "selection_rule": prereg["lambda_selection_rule"],
        "summaries": summaries,
        "passing_lambdas": passing,
        "selected_lambda": selected,
        "passed": selected is not None,
        "next_action": (
            "run cost-aware d2 basket-history fine-tuning"
            if selected is not None else
            "start adaptive_d2_d3_prefix_v1; split only d2 baskets size >16"
        ),
        "ordinary_d2_finetune_run": False,
        "test_split_read": False,
    }
    write_json(os.path.join(args.output_dir, "zero_sweep_decision.json"), decision)
    print(json.dumps(decision, ensure_ascii=False, indent=2))


def cost_topk_validation(model, dataset, args, device, cost_lambda):
    rankings, targets, uids, latency = generate_cost_rankings(
        model,
        make_loader(dataset, args.infer_size, False, args.num_workers),
        dataset,
        device,
        TOPK_BEAM,
        cost_lambda,
    )
    report, per_sample = evaluate_rankings(
        rankings,
        rankings,
        targets,
        uids,
        dataset.code_to_items,
        TOPK_LIST,
        (),
    )
    report["latency"] = latency
    return report["fixed_topk"]["10"]["BasketNDCG"], report, per_sample


def save_cost_checkpoint(model, args, epoch, ndcg, cost_lambda, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "epoch": int(epoch),
        "seed": int(args.seed),
        "cost_lambda": float(cost_lambda),
        "validation_ndcg_at_10": float(ndcg),
        "selection_metric": "validation constrained cost-aware NDCG@10",
    }, path)


def load_state(model, path):
    value = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(value["state_dict"], strict=True)


def run_finetune(args, device):
    validate_preregistration(args)
    with open(args.zero_decision, "r", encoding="utf-8") as handle:
        decision = json.load(handle)
    if not decision["passed"]:
        raise ValueError("No cost lambda passed; cost-aware fine-tuning is blocked.")
    cost_lambda = float(decision["selected_lambda"])
    key = lambda_key(cost_lambda)
    zero_per_path = os.path.join(
        os.path.dirname(args.zero_decision), key, "valid_per_sample.npz"
    )
    zero_per = load_per_sample(zero_per_path)
    train_set = make_dataset(args, "train", "train", 2, 2)
    valid_set = make_dataset(args, "valid", "evaluation", 2, 2)
    train_loader = make_loader(
        train_set, args.batch_size, True, args.num_workers
    )
    model = build_model(args, args.checkpoint_path).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=5e-5)
    best = -float("inf")
    stale = 0
    history = []
    checkpoint_path = os.path.join(args.output_dir, "best_model.pth")
    for epoch in range(1, 31):
        loss = train_epoch(model, train_loader, optimizer, device)
        row = {"epoch": epoch, "train_loss": loss}
        if epoch % 5 == 0:
            ndcg, validation, _ = cost_topk_validation(
                model, valid_set, args, device, cost_lambda
            )
            row["validation"] = validation
            if ndcg > best:
                best = ndcg
                stale = 0
                save_cost_checkpoint(
                    model, args, epoch, ndcg, cost_lambda, checkpoint_path
                )
            else:
                stale += 1
        history.append(row)
        write_json(os.path.join(args.output_dir, "training_history.json"), history)
        if stale >= 3:
            break
    if not os.path.exists(checkpoint_path):
        raise RuntimeError("No cost-aware fine-tune checkpoint was selected.")
    load_state(model, checkpoint_path)
    report, per_sample, _, _ = evaluate_cost_model(
        args, model, device, history_depth=2, cost_lambda=cost_lambda
    )
    gate = finetune_gate(report, per_sample, zero_per)
    report["experiment"] = "d2_cost_aware_v1.1 basket-history fine-tune"
    report["selected_lambda"] = cost_lambda
    report["validation_gate"] = gate
    report["best_validation_ndcg_at_10"] = best
    report["ordinary_d2_finetune_run"] = False
    report["test_split_read"] = False
    write_json(os.path.join(args.output_dir, "valid_report.json"), report)
    save_per_sample(os.path.join(args.output_dir, "valid_per_sample.npz"), per_sample)
    print(json.dumps({
        "selected_lambda": cost_lambda,
        "validation_gate": gate,
        "test_split_read": False,
    }, ensure_ascii=False, indent=2))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["zero_sweep", "single_lambda", "finalize_sweep", "finetune"],
        required=True,
    )
    parser.add_argument("--dataset_path", required=True)
    parser.add_argument("--code_path", required=True)
    parser.add_argument("--checkpoint_path", required=True)
    parser.add_argument("--unique_budget_predictions", required=True)
    parser.add_argument("--preregistration", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--zero_decision")
    parser.add_argument("--cost_lambda", type=float)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max_len", type=int, default=20)
    parser.add_argument("--codebook_size", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=256)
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
    target_device = torch.device(arguments.device)
    if arguments.mode == "zero_sweep":
        run_zero_sweep(arguments, target_device)
    elif arguments.mode == "single_lambda":
        if arguments.cost_lambda is None:
            raise ValueError("--cost_lambda is required for single_lambda.")
        run_single_lambda(arguments, target_device)
    elif arguments.mode == "finalize_sweep":
        run_finalize_sweep(arguments)
    else:
        if not arguments.zero_decision:
            raise ValueError("--zero_decision is required for fine-tuning.")
        run_finetune(arguments, target_device)
