"""Train and evaluate the preregistered d2 semantic-basket v1 experiment."""

import argparse
import json
import logging
import os
import random
import time
from collections import Counter

import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm
from transformers import LogitsProcessorList

from basket_metrics import (
    basket_size_group_report,
    build_whole_basket_candidates,
    evaluate_rankings,
    paired_bootstrap_difference,
    popularity_group_report,
    summarize_random_runs,
)
from dataloader import GenRecDataLoader
from dataset import GenRecDataset
from main import TIGER
from semantic_basket import SemanticIDLogitsProcessor, SemanticIDTrie


TOPK_BEAM = 20
D2_BUDGET_BEAM = 200
UNIQUE_BUDGET_BEAM = 260
TOPK_LIST = (5, 10, 20)
CANDIDATE_BUDGETS = (50, 100, 200)
RANDOM_SEEDS = tuple(range(100))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def model_config(args):
    return {
        "num_layers": args.num_layers,
        "num_decoder_layers": args.num_decoder_layers,
        "d_model": args.d_model,
        "d_ff": args.d_ff,
        "num_heads": args.num_heads,
        "d_kv": args.d_kv,
        "dropout_rate": args.dropout_rate,
        "vocab_size": args.vocab_size,
        "pad_token_id": args.pad_token_id,
        "eos_token_id": args.eos_token_id,
        "feed_forward_proj": args.feed_forward_proj,
    }


def torch_load_trusted(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_checkpoint(model, path):
    checkpoint = torch_load_trusted(path)
    state = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    if state and all(key.startswith("module.") for key in state):
        state = {key[len("module."):]: value for key, value in state.items()}
    model.load_state_dict(state, strict=True)


def save_checkpoint(model, args, epoch, validation_ndcg, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "model_config": model_config(args),
        "epoch": int(epoch),
        "seed": int(args.seed),
        "validation_ndcg_at_10": float(validation_ndcg),
        "selection_metric": "constrained NDCG@10",
    }, path)


def write_json(path, value):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def save_per_sample(path, per_sample):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **per_sample)


def load_per_sample(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def make_dataset(args, split, mode, history_depth, target_depth):
    return GenRecDataset(
        dataset_path=os.path.join(args.dataset_path, f"{split}.parquet"),
        code_path=args.code_path,
        mode=mode,
        max_len=args.max_len,
        codebook_size=args.codebook_size,
        history_sid_depth=history_depth,
        target_sid_depth=target_depth,
    )


def make_unique_baseline_dataset(args, split):
    code_path = getattr(args, "unique_code_path", None) or args.code_path
    return GenRecDataset(
        dataset_path=os.path.join(args.dataset_path, f"{split}.parquet"),
        code_path=code_path,
        mode="evaluation",
        max_len=args.max_len,
        codebook_size=args.codebook_size,
        history_sid_depth=4,
        target_sid_depth=4,
    )


def make_loader(dataset, batch_size, shuffle, workers):
    return GenRecDataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
    )


def dataset_targets(dataset):
    target_sids = [tuple(sample["target"]) for sample in dataset.data]
    target_uids = np.asarray(
        [sample["target_item_id"] for sample in dataset.data], dtype=np.int64
    )
    return target_sids, target_uids


@torch.no_grad()
def generate_rankings(model, loader, dataset, device, beams, constrained):
    trie = SemanticIDTrie(
        dataset.code_to_items.keys(),
        sid_depth=dataset.target_sid_depth,
        decoder_start_token_id=0,
        eos_token_id=0,
    )
    logits_processor = (
        LogitsProcessorList([SemanticIDLogitsProcessor(trie)])
        if constrained else None
    )
    rankings = []
    target_sids = []
    target_uids = []
    elapsed = []
    model.eval()
    for batch in tqdm(loader, desc=f"decode beam={beams} constrained={constrained}"):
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
            logits_processor=logits_processor,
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


def save_prediction_array(path, rankings, target_sids, target_uids):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(
        path,
        rankings=rankings,
        target_sids=target_sids,
        target_item_ids=target_uids,
    )


def load_prediction_array(path):
    with np.load(path, allow_pickle=False) as value:
        return value["rankings"], value["target_sids"], value["target_item_ids"]


def evaluate_static_ranking(
    ranking, target_sids, target_uids, sid_to_uids,
    topk_list=TOPK_LIST, budgets=CANDIDATE_BUDGETS,
):
    ranking = [tuple(int(token) for token in sid) for sid in ranking]
    target_sids = [tuple(int(token) for token in sid) for sid in target_sids]
    target_uids = np.asarray(target_uids, dtype=np.int64)
    position = {sid: index for index, sid in enumerate(ranking)}
    per_sample = {
        "target_item_id": target_uids,
        "target_sid_key": np.asarray([",".join(map(str, sid)) for sid in target_sids]),
        "target_basket_size": np.asarray(
            [len(sid_to_uids[sid]) for sid in target_sids], dtype=np.int64
        ),
    }
    fixed_topk = {}
    for k in topk_list:
        ranks = np.asarray([position.get(sid, 10 ** 9) for sid in target_sids])
        hits = (ranks < k).astype(np.float64)
        ndcg = np.where(
            hits > 0,
            1.0 / np.log2(ranks.astype(np.float64) + 2.0),
            0.0,
        )
        union = set()
        for sid in ranking[:k]:
            union.update(sid_to_uids.get(sid, []))
        sizes = np.full(len(target_uids), len(union), dtype=np.int64)
        per_sample[f"basket_hit_at_{k}"] = hits
        per_sample[f"basket_ndcg_at_{k}"] = ndcg
        per_sample[f"top_{k}_candidate_size"] = sizes
        fixed_topk[str(k)] = {
            "BasketHit": float(hits.mean()),
            "BasketNDCG": float(ndcg.mean()),
            "candidate_size_mean": float(len(union)),
            "candidate_size_p50": float(len(union)),
            "candidate_size_p95": float(len(union)),
            "candidate_size_max": int(len(union)),
        }
    fixed_budget = {}
    for budget in budgets:
        built = build_whole_basket_candidates(ranking, sid_to_uids, budget)
        hits = np.asarray(
            [uid in built["candidate_uids"] for uid in target_uids],
            dtype=np.float64,
        )
        name = f"Recall@CandidateBudget{budget}"
        per_sample[name] = hits
        per_sample[f"CandidateBudget{budget}_actual_size"] = np.full(
            len(target_uids), built["actual_size"], dtype=np.int64
        )
        per_sample[f"CandidateBudget{budget}_baskets_used"] = np.full(
            len(target_uids), built["baskets_used"], dtype=np.int64
        )
        fixed_budget[str(budget)] = {
            name: float(hits.mean()),
            "actual_size_mean": float(built["actual_size"]),
            "actual_size_p50": float(built["actual_size"]),
            "actual_size_p95": float(built["actual_size"]),
            "actual_size_max": int(built["actual_size"]),
            "baskets_used_mean": float(built["baskets_used"]),
            "overflow_rate": float(built["overflow"] > 0),
            "overflow_mean": float(built["overflow"]),
            "beam_exhaustion_rate": float(built["beam_exhausted"]),
        }
    return {
        "number_of_samples": len(target_uids),
        "observed_invalid_sid_rate": 0.0,
        "duplicate_sequence_rate": 0.0,
        "fixed_topk": fixed_topk,
        "fixed_candidate_budget": fixed_budget,
    }, per_sample


def target_frequencies(train_dataset):
    counts = Counter(int(sample["target_item_id"]) for sample in train_dataset.data)
    return np.asarray(
        [counts.get(uid, 0) for uid in range(1, len(train_dataset.item_to_code) + 1)],
        dtype=np.int64,
    )


def static_baselines(train_dataset, eval_dataset):
    frequencies = Counter(tuple(sample["target"]) for sample in train_dataset.data)
    active = list(eval_dataset.code_to_items)
    popularity = sorted(active, key=lambda sid: (-frequencies.get(sid, 0), sid))
    targets, uids = dataset_targets(eval_dataset)
    pop_report, pop_per = evaluate_static_ranking(
        popularity, targets, uids, eval_dataset.code_to_items
    )
    random_reports = []
    for seed in RANDOM_SEEDS:
        ranking = list(active)
        random.Random(seed).shuffle(ranking)
        report, _ = evaluate_static_ranking(
            ranking, targets, uids, eval_dataset.code_to_items
        )
        report["seed"] = seed
        random_reports.append(report)
    return {
        "popularity": pop_report,
        "popularity_per_sample": pop_per,
        "random_runs": random_reports,
        "random_summary": summarize_random_runs(random_reports),
    }


def unconstrained_invalid_report(rankings, sid_to_uids):
    flat = rankings.reshape(-1, rankings.shape[-1])
    invalid = sum(tuple(row) not in sid_to_uids for row in flat)
    return {
        "beam": int(rankings.shape[1]),
        "invalid_sid_rate": float(invalid / len(flat)),
    }


def build_model(args, checkpoint_path=None):
    model = TIGER(model_config(args))
    if checkpoint_path:
        load_checkpoint(model, checkpoint_path)
    return model


def train_epoch(model, loader, optimizer, device):
    model.train()
    total = 0.0
    for batch in tqdm(loader, desc="train"):
        optimizer.zero_grad()
        loss, _ = model(
            input_ids=batch["history"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            labels=batch["target"].to(device),
        )
        if not torch.isfinite(loss):
            raise ValueError(f"Non-finite loss: {loss.item()}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += loss.item()
    return total / len(loader)


def topk_evaluation(model, dataset, args, device, constrained=True):
    loader = make_loader(dataset, args.infer_size, False, args.num_workers)
    rankings, target_sids, target_uids, latency = generate_rankings(
        model, loader, dataset, device, TOPK_BEAM, constrained
    )
    report, per_sample = evaluate_rankings(
        rankings, rankings, target_sids, target_uids,
        dataset.code_to_items, TOPK_LIST, (),
    )
    report["latency"] = latency
    return report, per_sample, rankings, target_sids, target_uids


def validate_checkpoint(model, dataset, args, device):
    report, per_sample, _, _, _ = topk_evaluation(
        model, dataset, args, device, constrained=True
    )
    return report["fixed_topk"]["10"]["BasketNDCG"], report, per_sample


def run_train_unique(args, device):
    train_set = make_dataset(args, "train", "train", 4, 4)
    valid_set = make_dataset(args, "valid", "evaluation", 4, 4)
    train_loader = make_loader(train_set, args.batch_size, True, args.num_workers)
    model = build_model(args).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    best = -float("inf")
    stale = 0
    history = []
    checkpoint_path = os.path.join(args.output_dir, "best_model.pth")
    for epoch in range(1, args.unique_epochs + 1):
        loss = train_epoch(model, train_loader, optimizer, device)
        ndcg, report, _ = validate_checkpoint(model, valid_set, args, device)
        row = {"epoch": epoch, "train_loss": loss, "validation": report}
        history.append(row)
        write_json(os.path.join(args.output_dir, "training_history.json"), history)
        if ndcg > best:
            best = ndcg
            stale = 0
            save_checkpoint(model, args, epoch, ndcg, checkpoint_path)
        else:
            stale += 1
        if stale >= 10:
            break
    load_checkpoint(model, checkpoint_path)
    valid_report = run_evaluate_unique(args, device, model=model, split="valid")
    return {
        "best_validation_ndcg_at_10": best,
        "checkpoint": checkpoint_path,
        "validation": valid_report,
    }


def run_evaluate_unique(args, device, model=None, split=None):
    split = split or args.split
    if model is None:
        model = build_model(args, args.checkpoint_path).to(device)
    train_set = make_dataset(args, "train", "train", 4, 4)
    eval_set = make_dataset(args, split, "evaluation", 4, 4)
    top_loader = make_loader(eval_set, args.infer_size, False, args.num_workers)
    budget_loader = make_loader(
        eval_set, args.candidate_infer_size, False, args.num_workers
    )
    top, target_sids, target_uids, top_latency = generate_rankings(
        model, top_loader, eval_set, device, TOPK_BEAM, True
    )
    budget, budget_targets, budget_uids, budget_latency = generate_rankings(
        model, budget_loader, eval_set, device, UNIQUE_BUDGET_BEAM, True
    )
    if not (
        np.array_equal(target_sids, budget_targets)
        and np.array_equal(target_uids, budget_uids)
    ):
        raise AssertionError("Top-K and budget decodes are not sample-aligned.")
    report, per_sample = evaluate_rankings(
        top, budget, target_sids, target_uids, eval_set.code_to_items,
        TOPK_LIST, CANDIDATE_BUDGETS,
    )
    for record in report["fixed_topk"].values():
        record["Recall"] = record["BasketHit"]
        record["NDCG"] = record["BasketNDCG"]
    unconstrained, _, _, _ = generate_rankings(
        model, top_loader, eval_set, device, TOPK_BEAM, False
    )
    report["decode"] = {
        "topk_beam": TOPK_BEAM,
        "candidate_budget_beam": UNIQUE_BUDGET_BEAM,
        "constrained": True,
        "topk_latency": top_latency,
        "budget_latency": budget_latency,
        "unconstrained": unconstrained_invalid_report(
            unconstrained, eval_set.code_to_items
        ),
    }
    baselines = static_baselines(train_set, eval_set)
    pop_per = baselines.pop("popularity_per_sample")
    significance = {
        "Recall@10_vs_UIDPopularity": paired_bootstrap_difference(
            per_sample["basket_hit_at_10"], pop_per["basket_hit_at_10"]
        ),
        "NDCG@10_vs_UIDPopularity": paired_bootstrap_difference(
            per_sample["basket_ndcg_at_10"], pop_per["basket_ndcg_at_10"]
        ),
    }
    gate = {
        "recall_at_10_significant": significance["Recall@10_vs_UIDPopularity"]["significant"],
        "ndcg_at_10_significant": significance["NDCG@10_vs_UIDPopularity"]["significant"],
    }
    gate["passed"] = all(gate.values())
    report["uid_popularity_and_random"] = baselines
    report["baseline_significance"] = significance
    report["baseline_gate"] = gate
    write_json(os.path.join(args.output_dir, f"{split}_report.json"), report)
    save_per_sample(os.path.join(args.output_dir, f"{split}_per_sample.npz"), per_sample)
    save_prediction_array(
        os.path.join(args.output_dir, f"{split}_budget_predictions.npz"),
        budget, target_sids, target_uids,
    )
    return report


def evaluate_basket_model(args, model, device, split, history_depth):
    train_set = make_dataset(args, "train", "train", history_depth, 2)
    eval_set = make_dataset(args, split, "evaluation", history_depth, 2)
    top_loader = make_loader(eval_set, args.infer_size, False, args.num_workers)
    budget_loader = make_loader(
        eval_set, args.candidate_infer_size, False, args.num_workers
    )
    top, target_sids, target_uids, top_latency = generate_rankings(
        model, top_loader, eval_set, device, TOPK_BEAM, True
    )
    budget, budget_targets, budget_uids, budget_latency = generate_rankings(
        model, budget_loader, eval_set, device, D2_BUDGET_BEAM, True
    )
    if not (
        np.array_equal(target_sids, budget_targets)
        and np.array_equal(target_uids, budget_uids)
    ):
        raise AssertionError("d2 Top-K and budget decodes are not aligned.")
    # Persist the exact constrained beam-200 ordering used by downstream
    # preregistered component-level fusion.  This is validation-only unless
    # the caller has explicitly unlocked the test split.
    save_prediction_array(
        os.path.join(args.output_dir, f"{split}_budget_predictions.npz"),
        budget, target_sids, target_uids,
    )
    unique_rankings, _, unique_uids = load_prediction_array(
        args.unique_budget_predictions
    )
    if not np.array_equal(target_uids, unique_uids):
        raise AssertionError("d2 and unique baseline targets are not aligned.")
    unique_set = make_unique_baseline_dataset(args, split)
    report, per_sample = evaluate_rankings(
        top, budget, target_sids, target_uids, eval_set.code_to_items,
        TOPK_LIST, CANDIDATE_BUDGETS,
        matched_unique_rankings=unique_rankings,
        unique_sid_to_uids=unique_set.code_to_items,
    )
    unconstrained, _, _, _ = generate_rankings(
        model, top_loader, eval_set, device, TOPK_BEAM, False
    )
    baselines = static_baselines(train_set, eval_set)
    popularity_per = baselines.pop("popularity_per_sample")
    frequencies = target_frequencies(train_set)
    group_report = basket_size_group_report(
        per_sample, popularity_per, frequencies
    )
    report["decode"] = {
        "topk_beam": TOPK_BEAM,
        "candidate_budget_beam": D2_BUDGET_BEAM,
        "matched_unique_beam": UNIQUE_BUDGET_BEAM,
        "constrained": True,
        "topk_latency": top_latency,
        "budget_latency": budget_latency,
        "unconstrained": unconstrained_invalid_report(
            unconstrained, eval_set.code_to_items
        ),
    }
    report["static_baselines"] = baselines
    report["basket_size_groups"] = group_report
    report["popularity_groups"] = popularity_group_report(
        per_sample, frequencies
    )
    report["BasketHit@10_vs_Popularity"] = paired_bootstrap_difference(
        per_sample["basket_hit_at_10"], popularity_per["basket_hit_at_10"]
    )
    report["BasketNDCG@10_vs_Popularity"] = paired_bootstrap_difference(
        per_sample["basket_ndcg_at_10"], popularity_per["basket_ndcg_at_10"]
    )
    return report, per_sample


def zero_shot_gate(report):
    rho = {
        budget: report["fixed_candidate_budget"][str(budget)]["retention_rho"]
        for budget in CANDIDATE_BUDGETS
    }
    top10 = report["fixed_topk"]["10"]
    diag = report["basket_size_groups"]["large_basket_diagnostics"]
    gate = {
        "hit10_above_popularity": report["BasketHit@10_vs_Popularity"]["significant"],
        "rho100_at_least_070": rho[100] is not None and rho[100] >= 0.70,
        "two_rhos_at_least_070": sum(value is not None and value >= 0.70 for value in rho.values()) >= 2,
        "all_rhos_at_least_060": all(value is not None and value >= 0.60 for value in rho.values()),
        "top10_mean_at_most_200": top10["candidate_size_mean"] <= 200,
        "top10_p95_at_most_500": top10["candidate_size_p95"] <= 500,
        "size_2_to_8_significant": diag["size_2_to_8_vs_popularity"]["significant"],
        "large_hit_share_below_050": diag["HitShare_size_gt_16_among_non_singleton"] < 0.50,
        "dominance_at_most_2": diag["Dominance"] <= 2.0,
        "robustness_at_least_080": diag["Robustness_remove_size_gt_16"] is not None and diag["Robustness_remove_size_gt_16"] >= 0.80,
        "constrained_invalid_zero": report["observed_invalid_sid_rate"] == 0,
        "uid_mapping_integrity": report["uid_mapping_integrity"]["passed"],
    }
    gate["passed"] = all(gate.values())
    return gate


def run_zero_shot(args, device, split=None):
    split = split or args.split
    with open(args.offline_stats, "r", encoding="utf-8") as handle:
        offline = json.load(handle)
    if not offline.get("eligible_for_generator_experiments", False):
        raise ValueError("The revised d2 offline structural gates did not pass.")
    model = build_model(args, args.checkpoint_path).to(device)
    report, per_sample = evaluate_basket_model(args, model, device, split, 4)
    gate = zero_shot_gate(report)
    report["experiment"] = "Full-history prefix zero-shot"
    report["admission_gate"] = gate
    write_json(os.path.join(args.output_dir, f"{split}_report.json"), report)
    save_per_sample(os.path.join(args.output_dir, f"{split}_per_sample.npz"), per_sample)
    return report


def finetune_gate(report, per_sample, zero_per_sample):
    if not np.array_equal(
        per_sample["target_item_id"], zero_per_sample["target_item_id"]
    ):
        raise AssertionError(
            "Fine-tune and zero-shot paired samples are not user-aligned."
        )
    rho = {
        budget: report["fixed_candidate_budget"][str(budget)]["retention_rho"]
        for budget in CANDIDATE_BUDGETS
    }
    top10 = report["fixed_topk"]["10"]
    diag = report["basket_size_groups"]["large_basket_diagnostics"]
    ft_ndcg = paired_bootstrap_difference(
        per_sample["basket_ndcg_at_10"], zero_per_sample["basket_ndcg_at_10"]
    )
    ft_budget100 = paired_bootstrap_difference(
        per_sample["Recall@CandidateBudget100"],
        zero_per_sample["Recall@CandidateBudget100"],
    )
    tiger_differences = {
        str(budget): paired_bootstrap_difference(
            per_sample[f"Recall@CandidateBudget{budget}"],
            per_sample[f"MatchedTIGER@CandidateBudget{budget}"],
        )
        for budget in CANDIDATE_BUDGETS
    }
    gate = {
        "ft_ndcg10_above_zero_significant": ft_ndcg["significant"],
        "ft_budget100_above_zero_significant": ft_budget100["significant"],
        "rho100_at_least_090": rho[100] is not None and rho[100] >= 0.90,
        "two_rhos_at_least_085": sum(value is not None and value >= 0.85 for value in rho.values()) >= 2,
        "all_rhos_at_least_080": all(value is not None and value >= 0.80 for value in rho.values()),
        "top10_mean_at_most_200": top10["candidate_size_mean"] <= 200,
        "top10_p95_at_most_500": top10["candidate_size_p95"] <= 500,
        "top10_max_at_most_1000": top10["candidate_size_max"] <= 1000,
        "size_2_to_8_significant": diag["size_2_to_8_vs_popularity"]["significant"],
        "large_hit_share_below_050": diag["HitShare_size_gt_16_among_non_singleton"] < 0.50,
        "dominance_at_most_2": diag["Dominance"] <= 2.0,
        "robustness_at_least_080": diag["Robustness_remove_size_gt_16"] is not None and diag["Robustness_remove_size_gt_16"] >= 0.80,
        "constrained_invalid_zero": report["observed_invalid_sid_rate"] == 0,
        "uid_mapping_integrity": report["uid_mapping_integrity"]["passed"],
        "formal_recall_gain_at_any_budget": any(
            value["significant"] for value in tiger_differences.values()
        ),
    }
    gate["passed"] = all(gate.values())
    return {
        "checks": gate,
        "FT_NDCG10_minus_zero": ft_ndcg,
        "FT_RecallAtCandidateBudget100_minus_zero": ft_budget100,
        "FT_minus_matched_TIGER": tiger_differences,
    }


def run_finetune(args, device):
    with open(args.zero_shot_report, "r", encoding="utf-8") as handle:
        zero_report = json.load(handle)
    if not zero_report["admission_gate"]["passed"]:
        raise ValueError("Zero-shot admission gate failed; fine-tuning is blocked.")
    zero_per = load_per_sample(args.zero_shot_per_sample)
    train_set = make_dataset(args, "train", "train", 2, 2)
    valid_set = make_dataset(args, "valid", "evaluation", 2, 2)
    train_loader = make_loader(train_set, args.batch_size, True, args.num_workers)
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
            ndcg, validation, _ = validate_checkpoint(
                model, valid_set, args, device
            )
            row["validation"] = validation
            if ndcg > best:
                best = ndcg
                stale = 0
                save_checkpoint(model, args, epoch, ndcg, checkpoint_path)
            else:
                stale += 1
        history.append(row)
        write_json(os.path.join(args.output_dir, "training_history.json"), history)
        if stale >= 3:
            break
    load_checkpoint(model, checkpoint_path)
    report, per_sample = evaluate_basket_model(args, model, device, "valid", 2)
    gate = finetune_gate(report, per_sample, zero_per)
    report["experiment"] = "d2 basket-history fine-tune"
    report["validation_gate"] = gate
    report["best_validation_ndcg_at_10"] = best
    write_json(os.path.join(args.output_dir, "valid_report.json"), report)
    save_per_sample(os.path.join(args.output_dir, "valid_per_sample.npz"), per_sample)
    return report


def run_evaluate_finetune(args, device):
    zero_per = load_per_sample(args.zero_shot_per_sample)
    model = build_model(args, args.checkpoint_path).to(device)
    report, per_sample = evaluate_basket_model(
        args, model, device, args.split, 2
    )
    gate = finetune_gate(report, per_sample, zero_per)
    report["experiment"] = "d2 basket-history fine-tune"
    report[f"{args.split}_gate"] = gate
    write_json(os.path.join(args.output_dir, f"{args.split}_report.json"), report)
    save_per_sample(
        os.path.join(args.output_dir, f"{args.split}_per_sample.npz"),
        per_sample,
    )
    return report


def parse_args():
    parser = argparse.ArgumentParser(description="Semantic Basket v1 runner")
    parser.add_argument(
        "--mode",
        choices=[
            "train_unique", "evaluate_unique", "zero_shot", "finetune",
            "evaluate_finetune",
        ],
        required=True,
    )
    parser.add_argument("--dataset_path", default="../data/Beauty")
    parser.add_argument("--code_path", default="../data/Beauty/Beauty_t5_rqvae.npy")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--checkpoint_path")
    parser.add_argument("--offline_stats")
    parser.add_argument("--unique_budget_predictions")
    parser.add_argument("--zero_shot_report")
    parser.add_argument("--zero_shot_per_sample")
    parser.add_argument("--split", choices=["valid", "test"], default="valid")
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max_len", type=int, default=20)
    parser.add_argument("--codebook_size", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=256)
    # The repository's official generator uses inference batch 96.  Budget
    # decoding is heavier (beam 200/260), so it uses a separate safe batch.
    parser.add_argument("--infer_size", type=int, default=96)
    parser.add_argument("--candidate_infer_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--unique_epochs", type=int, default=200)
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


def require_args(args, names):
    missing = [name for name in names if getattr(args, name) is None]
    if missing:
        raise ValueError("Missing required arguments: " + ", ".join(missing))


if __name__ == "__main__":
    args = parse_args()
    logging.basicConfig(level=logging.INFO)
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if args.mode == "train_unique":
        result = run_train_unique(args, device)
    elif args.mode == "evaluate_unique":
        require_args(args, ["checkpoint_path"])
        result = run_evaluate_unique(args, device)
    elif args.mode == "zero_shot":
        require_args(
            args,
            ["checkpoint_path", "offline_stats", "unique_budget_predictions"],
        )
        result = run_zero_shot(args, device)
    elif args.mode == "finetune":
        require_args(
            args,
            [
                "checkpoint_path", "unique_budget_predictions",
                "zero_shot_report", "zero_shot_per_sample",
            ],
        )
        result = run_finetune(args, device)
    else:
        require_args(
            args,
            [
                "checkpoint_path", "unique_budget_predictions",
                "zero_shot_per_sample",
            ],
        )
        result = run_evaluate_finetune(args, device)
    print(json.dumps(result, ensure_ascii=False, indent=2))
