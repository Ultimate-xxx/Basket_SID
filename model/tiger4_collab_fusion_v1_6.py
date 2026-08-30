"""UID-aligned feature extraction, listwise linear fusion, and v1.6 gates."""

import argparse
import hashlib
import json
import math
import os

import numpy as np
import pandas as pd
import torch
from transformers.modeling_outputs import BaseModelOutput

from basket_metrics import paired_bootstrap_difference
from basket_v1 import build_model, load_prediction_array
from collaborative_softcap_v1_6 import (
    EXPERIMENT,
    sha256_file,
    validate_preregistration,
    write_json,
)
from dataloader import GenRecDataLoader
from dataset import GenRecDataset, item2code


FEATURE_NAMES = (
    "semantic_logp",
    "collaborative_logp",
    "semantic_reciprocal_rank",
    "collaborative_reciprocal_rank",
    "semantic_present",
    "collaborative_present",
    "both_present",
)
TOPKS = (5, 10, 20)
BUDGETS = (50, 100, 200)


def stable_calibration_user(user_id):
    digest = hashlib.sha256(str(int(user_id)).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % 10 == 0


def deduplicated_sids(ranking):
    result, seen = [], set()
    for row in ranking:
        sid = tuple(int(value) for value in row)
        if sid not in seen:
            seen.add(sid)
            result.append(sid)
    return result


def uid_branch_rankings(semantic_ranking, collaborative_ranking, mappings):
    semantic_to_uids, collaborative_to_uids = mappings
    semantic_uids, semantic_rank = [], {}
    for rank, sid in enumerate(deduplicated_sids(semantic_ranking), start=1):
        members = semantic_to_uids.get(sid, [])
        if len(members) != 1:
            raise AssertionError("Four-token TIGER SID must map to exactly one UID.")
        uid = int(members[0])
        if uid not in semantic_rank:
            semantic_rank[uid] = rank
            semantic_uids.append(uid)
    collaborative_uids, collaborative_rank = [], {}
    for rank, sid in enumerate(deduplicated_sids(collaborative_ranking), start=1):
        for uid in sorted(int(value) for value in collaborative_to_uids.get(sid, [])):
            if uid not in collaborative_rank:
                collaborative_rank[uid] = rank
                collaborative_uids.append(uid)
    return semantic_uids, collaborative_uids, semantic_rank, collaborative_rank


def candidate_union(semantic_uids, collaborative_uids, target_uid=None):
    result, seen = [], set()
    for uid in list(semantic_uids) + list(collaborative_uids):
        if uid not in seen:
            seen.add(uid)
            result.append(int(uid))
    injected = target_uid is not None and int(target_uid) not in seen
    if injected:
        result.append(int(target_uid))
    return result, injected


@torch.no_grad()
def teacher_forced_logp(model, history, attention_mask, labels, chunk_size=128):
    """Raw token log-softmax; no constrained-vocabulary renormalization."""
    model.eval()
    labels = torch.as_tensor(labels, dtype=torch.long, device=history.device)
    encoded = model.model.encoder(
        input_ids=history, attention_mask=attention_mask, return_dict=True
    ).last_hidden_state
    values = []
    for start in range(0, len(labels), int(chunk_size)):
        target = labels[start:start + int(chunk_size)]
        count = len(target)
        repeated_hidden = encoded.expand(count, -1, -1).contiguous()
        repeated_mask = attention_mask.expand(count, -1).contiguous()
        output = model.model(
            encoder_outputs=BaseModelOutput(last_hidden_state=repeated_hidden),
            attention_mask=repeated_mask,
            labels=target,
            return_dict=True,
        )
        token_logp = torch.log_softmax(output.logits.float(), dim=-1)
        values.append(token_logp.gather(-1, target.unsqueeze(-1)).squeeze(-1).sum(1).cpu())
    return torch.cat(values).numpy().astype(np.float32)


def flatten_history(sample):
    values = [token for sid in sample["history"] for token in sid]
    history = torch.tensor(values, dtype=torch.long).unsqueeze(0)
    return history, (history != 0).long()


def raw_feature_row(semantic_logp, collaborative_logp, semantic_rank, collaborative_rank):
    sem_present, collab_present = semantic_rank is not None, collaborative_rank is not None
    return [
        float(semantic_logp),
        float(collaborative_logp),
        1.0 / (60.0 + semantic_rank) if sem_present else 0.0,
        1.0 / (60.0 + collaborative_rank) if collab_present else 0.0,
        float(sem_present),
        float(collab_present),
        float(sem_present and collab_present),
    ]


def verify_uid_alignment(semantic_codes, collaborative_codes):
    semantic = np.load(semantic_codes, allow_pickle=False)
    collaborative = np.load(collaborative_codes, allow_pickle=False)
    if semantic.ndim != 2 or semantic.shape[1] != 4:
        raise ValueError("Semantic mapping must contain four raw SID codes.")
    if collaborative.ndim != 2 or collaborative.shape[1] != 2:
        raise ValueError("Collaborative mapping must contain two raw SID codes.")
    if len(semantic) != len(collaborative):
        raise ValueError("Semantic and Collaborative mappings are not UID aligned.")
    if np.any(semantic < 0) or np.any(semantic >= 256):
        raise ValueError("Semantic raw SID code is outside 0..255.")
    if np.any(collaborative < 0) or np.any(collaborative >= 256):
        raise ValueError("Collaborative raw SID code is outside 0..255.")
    if len({tuple(int(value) for value in row) for row in semantic}) != len(semantic):
        raise ValueError("Four-token TIGER SID mapping is not UID unique.")
    return len(semantic)


def prepare_features(args):
    if args.split == "test" and not args.allow_test:
        raise ValueError("Test feature extraction is locked.")
    verify_uid_alignment(args.semantic_code_path, args.collaborative_code_path)
    semantic_map, semantic_to_uids = item2code(args.semantic_code_path, sid_depth=4)
    collaborative_map, collaborative_to_uids = item2code(
        args.collaborative_code_path, sid_depth=2
    )
    sem_rankings, _, sem_targets = load_prediction_array(args.semantic_predictions)
    collab_rankings, _, collab_targets = load_prediction_array(args.collaborative_predictions)
    if not np.array_equal(sem_targets, collab_targets):
        raise ValueError("Branch prediction target UIDs are not aligned.")
    frame = pd.read_parquet(
        os.path.join(args.dataset_path, f"{args.split}.parquet"),
        columns=["user"],
    )
    user_ids = frame["user"].to_numpy(np.int64)
    if len(user_ids) != len(sem_targets):
        raise ValueError("Parquet rows and terminal prediction samples differ.")
    semantic_dataset = GenRecDataset(
        os.path.join(args.dataset_path, f"{args.split}.parquet"),
        args.semantic_code_path, "evaluation", args.max_len,
        history_sid_depth=4, target_sid_depth=4,
    )
    collaborative_dataset = GenRecDataset(
        os.path.join(args.dataset_path, f"{args.split}.parquet"),
        args.collaborative_code_path, "evaluation", args.max_len,
        history_sid_depth=2, target_sid_depth=2,
    )
    semantic_model = build_model(args, args.semantic_checkpoint).to(args.semantic_device)
    collaborative_model = build_model(args, args.collaborative_checkpoint).to(
        args.collaborative_device
    )

    features, candidate_uids, offsets = [], [], [0]
    target_indices, injected, semantic_counts, collaborative_counts = [], [], [], []
    for index, target_uid in enumerate(sem_targets):
        sem_uids, collab_uids, sem_rank, collab_rank = uid_branch_rankings(
            sem_rankings[index], collab_rankings[index],
            (semantic_to_uids, collaborative_to_uids),
        )
        allow_injection = args.split == "train"
        candidates, was_injected = candidate_union(
            sem_uids, collab_uids, int(target_uid) if allow_injection else None
        )
        sem_labels = np.asarray([semantic_map[uid] for uid in candidates], dtype=np.int64)
        collab_labels = np.asarray([collaborative_map[uid] for uid in candidates], dtype=np.int64)
        sem_history, sem_mask = flatten_history(semantic_dataset[index])
        col_history, col_mask = flatten_history(collaborative_dataset[index])
        sem_score = teacher_forced_logp(
            semantic_model, sem_history.to(args.semantic_device),
            sem_mask.to(args.semantic_device), sem_labels, args.score_chunk_size,
        )
        col_score = teacher_forced_logp(
            collaborative_model, col_history.to(args.collaborative_device),
            col_mask.to(args.collaborative_device), collab_labels, args.score_chunk_size,
        )
        for position, uid in enumerate(candidates):
            features.append(raw_feature_row(
                sem_score[position], col_score[position],
                sem_rank.get(uid), collab_rank.get(uid),
            ))
        candidate_uids.extend(candidates)
        offsets.append(len(candidate_uids))
        target_indices.append(candidates.index(int(target_uid)) if int(target_uid) in candidates else -1)
        injected.append(was_injected)
        semantic_counts.append(len(sem_uids))
        collaborative_counts.append(len(collab_uids))

    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, f"{args.split}_fusion_features.npz")
    np.savez_compressed(
        output_path,
        features=np.asarray(features, dtype=np.float32),
        candidate_uids=np.asarray(candidate_uids, dtype=np.int64),
        offsets=np.asarray(offsets, dtype=np.int64),
        target_uids=np.asarray(sem_targets, dtype=np.int64),
        target_indices=np.asarray(target_indices, dtype=np.int64),
        user_ids=user_ids,
        target_injected=np.asarray(injected, dtype=bool),
        semantic_candidate_counts=np.asarray(semantic_counts, dtype=np.int64),
        collaborative_candidate_counts=np.asarray(collaborative_counts, dtype=np.int64),
    )
    report = {
        "experiment": EXPERIMENT,
        "split": args.split,
        "sample_count": len(sem_targets),
        "feature_names": list(FEATURE_NAMES),
        "target_injection_allowed": args.split == "train",
        "target_injection_count": int(np.sum(injected)),
        "missing_target_count_after_preparation": int(np.sum(np.asarray(target_indices) < 0)),
        "candidate_size": {
            "mean": float(np.mean(np.diff(offsets))),
            "p50": float(np.percentile(np.diff(offsets), 50)),
            "p95": float(np.percentile(np.diff(offsets), 95)),
            "max": int(np.max(np.diff(offsets))),
        },
        "test_split_read": args.split == "test",
        "artifact_sha256": sha256_file(output_path),
    }
    write_json(os.path.join(args.output_dir, f"{args.split}_feature_report.json"), report)
    return report


def load_features(path):
    with np.load(path, allow_pickle=False) as value:
        return {key: value[key] for key in value.files}


def query_loss(weights, bias, features, target_index):
    scores = features @ weights + bias
    return torch.logsumexp(scores, dim=0) - scores[int(target_index)]


def train_fusion(args):
    data = load_features(args.feature_path)
    if np.any(data["target_indices"] < 0):
        raise ValueError("Fusion training requires target injection for missing candidates.")
    calibration = np.asarray([
        stable_calibration_user(uid) for uid in data["user_ids"]
    ], dtype=bool)
    train_mask = ~calibration
    if not train_mask.any() or not calibration.any():
        raise ValueError("Stable 90/10 user split produced an empty partition.")
    rows = np.concatenate([
        np.arange(data["offsets"][index], data["offsets"][index + 1])
        for index in np.flatnonzero(train_mask)
    ])
    mean = data["features"][rows, :4].mean(axis=0)
    std = data["features"][rows, :4].std(axis=0)
    std[std < 1e-8] = 1.0
    normalized = data["features"].astype(np.float32).copy()
    normalized[:, :4] = (normalized[:, :4] - mean) / std
    tensor = torch.from_numpy(normalized).to(args.fusion_device)
    weights = torch.zeros(len(FEATURE_NAMES), device=args.fusion_device, requires_grad=True)
    bias = torch.zeros((), device=args.fusion_device, requires_grad=True)
    optimizer = torch.optim.AdamW(
        [weights, bias], lr=1e-2, weight_decay=1e-4
    )
    rng = np.random.RandomState(args.seed)
    train_queries = np.flatnonzero(train_mask)
    calibration_queries = np.flatnonzero(calibration)
    best_loss, best_state, stale, history = float("inf"), None, 0, []
    for epoch in range(1, 101):
        rng.shuffle(train_queries)
        for start in range(0, len(train_queries), 64):
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for query in train_queries[start:start + 64]:
                left, right = data["offsets"][query:query + 2]
                losses.append(query_loss(
                    weights, bias, tensor[left:right], data["target_indices"][query]
                ))
            torch.stack(losses).mean().backward()
            optimizer.step()
        with torch.no_grad():
            calibration_loss = float(torch.stack([
                query_loss(
                    weights, bias,
                    tensor[data["offsets"][query]:data["offsets"][query + 1]],
                    data["target_indices"][query],
                ) for query in calibration_queries
            ]).mean().cpu())
        history.append({"epoch": epoch, "calibration_listwise_loss": calibration_loss})
        if calibration_loss < best_loss - 1e-10:
            best_loss, stale = calibration_loss, 0
            best_state = (weights.detach().cpu().numpy().copy(), float(bias.detach().cpu()))
        else:
            stale += 1
        if stale >= 10:
            break
    model = {
        "experiment": EXPERIMENT,
        "model": "linear UID listwise fusion",
        "feature_names": list(FEATURE_NAMES),
        "weights": best_state[0].tolist(),
        "bias": best_state[1],
        "continuous_mean": mean.tolist(),
        "continuous_std": std.tolist(),
        "seed": args.seed,
        "train_query_count": int(train_mask.sum()),
        "calibration_query_count": int(calibration.sum()),
        "best_calibration_loss": best_loss,
        "epochs_run": len(history),
        "semantic_checkpoint_sha256": sha256_file(args.semantic_checkpoint),
        "collaborative_checkpoint_sha256": sha256_file(args.collaborative_checkpoint),
        "test_split_read": False,
    }
    os.makedirs(args.output_dir, exist_ok=True)
    path = os.path.join(args.output_dir, "linear_fusion.json")
    write_json(path, model)
    write_json(os.path.join(args.output_dir, "fusion_training_history.json"), history)
    model["artifact_sha256"] = sha256_file(path)
    return model


def ranked_metrics(rankings, targets):
    per_sample, report = {}, {}
    for k in TOPKS:
        hit, ndcg = [], []
        for ranking, target in zip(rankings, targets):
            try:
                rank = ranking[:k].index(int(target)) + 1
            except ValueError:
                rank = None
            hit.append(float(rank is not None))
            ndcg.append(0.0 if rank is None else 1.0 / math.log2(rank + 1))
        per_sample[f"Recall@{k}"] = np.asarray(hit, dtype=np.float64)
        per_sample[f"NDCG@{k}"] = np.asarray(ndcg, dtype=np.float64)
        report[f"Recall@{k}"] = float(np.mean(hit))
        report[f"NDCG@{k}"] = float(np.mean(ndcg))
    for budget in BUDGETS:
        hit = np.asarray([
            float(int(target) in ranking[:budget])
            for ranking, target in zip(rankings, targets)
        ])
        per_sample[f"Recall@CandidateBudget{budget}"] = hit
        report[f"Recall@CandidateBudget{budget}"] = float(hit.mean())
    return report, per_sample


def aggregate_by_user(values, user_ids):
    values = np.asarray(values, dtype=np.float64)
    user_ids = np.asarray(user_ids, dtype=np.int64)
    if values.shape != user_ids.shape:
        raise ValueError("Metric values and user IDs must be sample aligned.")
    users = np.unique(user_ids)
    return users, np.asarray([
        values[user_ids == user].mean() for user in users
    ], dtype=np.float64)


def load_linear_model(path):
    with open(path, "r", encoding="utf-8") as handle:
        model = json.load(handle)
    if tuple(model["feature_names"]) != FEATURE_NAMES:
        raise ValueError("Fusion feature schema changed.")
    return model


def evaluate_fusion(args):
    if args.split == "test" and not args.allow_test:
        raise ValueError("Test fusion evaluation is locked.")
    data = load_features(args.feature_path)
    model = load_linear_model(args.fusion_model)
    features = data["features"].astype(np.float64).copy()
    features[:, :4] = (
        features[:, :4] - np.asarray(model["continuous_mean"])
    ) / np.asarray(model["continuous_std"])
    scores = features @ np.asarray(model["weights"]) + float(model["bias"])
    union_rankings, rerank_rankings, tiger_rankings = [], [], []
    collab_rankings, rrf_rankings = [], []
    semantic_exclusive, collaborative_exclusive, both = [], [], []
    sizes = []
    for query, target in enumerate(data["target_uids"]):
        left, right = data["offsets"][query:query + 2]
        uids = data["candidate_uids"][left:right]
        rows = features[left:right]
        raw_rows = data["features"][left:right]
        query_scores = scores[left:right]
        sem_present, col_present = raw_rows[:, 4] > 0.5, raw_rows[:, 5] > 0.5
        sem_rank = np.full(len(uids), 201.0)
        col_rank = np.full(len(uids), 201.0)
        sem_rank[sem_present] = 1.0 / raw_rows[sem_present, 2] - 60.0
        col_rank[col_present] = 1.0 / raw_rows[col_present, 3] - 60.0
        union_order = np.lexsort((uids, -query_scores))
        rerank_order = np.asarray(
            sorted(np.flatnonzero(sem_present), key=lambda idx: (-query_scores[idx], int(uids[idx])))
        )
        tiger_order = np.lexsort((uids, sem_rank))[sem_present[np.lexsort((uids, sem_rank))]]
        collab_order = np.lexsort((uids, col_rank))[col_present[np.lexsort((uids, col_rank))]]
        rrf_score = 1.0 / (60.0 + sem_rank) + 1.0 / (60.0 + col_rank)
        rrf_order = np.lexsort((uids, col_rank, sem_rank, -rrf_score))
        union_rankings.append(uids[union_order].tolist())
        rerank_rankings.append(uids[rerank_order].tolist())
        tiger_rankings.append(uids[tiger_order].tolist())
        collab_rankings.append(uids[collab_order].tolist())
        rrf_rankings.append(uids[rrf_order].tolist())
        target_rows = np.flatnonzero(uids == int(target))
        if len(target_rows):
            position = target_rows[0]
            semantic_exclusive.append(bool(sem_present[position] and not col_present[position]))
            collaborative_exclusive.append(bool(col_present[position] and not sem_present[position]))
            both.append(bool(sem_present[position] and col_present[position]))
        else:
            semantic_exclusive.append(False)
            collaborative_exclusive.append(False)
            both.append(False)
        sizes.append(len(uids))
    targets = data["target_uids"]
    reports, samples = {}, {}
    for name, ranking in (
        ("tiger4", tiger_rankings),
        ("collaborative_only", collab_rankings),
        ("pure_rerank", rerank_rankings),
        ("candidate_union", union_rankings),
        ("rrf_diagnostic", rrf_rankings),
    ):
        reports[name], samples[name] = ranked_metrics(ranking, targets)
    recall_users, union_recall_user = aggregate_by_user(
        samples["candidate_union"]["Recall@10"], data["user_ids"]
    )
    tiger_users, tiger_recall_user = aggregate_by_user(
        samples["tiger4"]["Recall@10"], data["user_ids"]
    )
    ndcg_users, union_ndcg_user = aggregate_by_user(
        samples["candidate_union"]["NDCG@10"], data["user_ids"]
    )
    _, tiger_ndcg_user = aggregate_by_user(
        samples["tiger4"]["NDCG@10"], data["user_ids"]
    )
    if not (np.array_equal(recall_users, tiger_users) and np.array_equal(recall_users, ndcg_users)):
        raise AssertionError("Paired user metric arrays are not aligned.")
    recall_boot = paired_bootstrap_difference(union_recall_user, tiger_recall_user)
    ndcg_boot = paired_bootstrap_difference(union_ndcg_user, tiger_ndcg_user)
    mapping_integrity = verify_uid_alignment(
        args.semantic_code_path, args.collaborative_code_path
    ) == len(np.load(args.semantic_code_path, allow_pickle=False))
    with open(args.semantic_decode_report, "r", encoding="utf-8") as handle:
        semantic_decode = json.load(handle)
    with open(args.collaborative_decode_report, "r", encoding="utf-8") as handle:
        collaborative_decode = json.load(handle)
    constrained_invalid_zero = (
        semantic_decode.get("constrained") is True
        and collaborative_decode.get("constrained") is True
        and semantic_decode.get("invalid_sid_count") == 0
        and collaborative_decode.get("invalid_sid_count") == 0
    )
    gate = {
        "candidate_union_recall10_above_tiger_significant": recall_boot["significant"],
        "candidate_union_ndcg10_above_tiger_significant": ndcg_boot["significant"],
        "uid_mapping_coverage_100_percent": mapping_integrity,
        "constrained_invalid_rate_each_branch_zero": constrained_invalid_zero,
        "duplicate_uid_in_rankings": any(
            len(row) != len(set(row)) for row in union_rankings
        ),
        "test_split_unread": args.split != "test",
    }
    gate["passed"] = (
        gate["candidate_union_recall10_above_tiger_significant"]
        and gate["candidate_union_ndcg10_above_tiger_significant"]
        and gate["uid_mapping_coverage_100_percent"]
        and gate["constrained_invalid_rate_each_branch_zero"]
        and not gate["duplicate_uid_in_rankings"]
        and (args.split == "test" or gate["test_split_unread"])
    )
    result = {
        "experiment": EXPERIMENT,
        "split": args.split,
        "metrics": reports,
        "candidate_pool": {
            "mean": float(np.mean(sizes)),
            "p50": float(np.percentile(sizes, 50)),
            "p95": float(np.percentile(sizes, 95)),
            "max": int(np.max(sizes)),
            "target_coverage": float(np.mean(data["target_indices"] >= 0)),
            "semantic_exclusive_target_count": int(np.sum(semantic_exclusive)),
            "collaborative_exclusive_target_count": int(np.sum(collaborative_exclusive)),
            "both_target_count": int(np.sum(both)),
        },
        "candidate_union_minus_tiger4": {
            "Recall@10": recall_boot,
            "NDCG@10": ndcg_boot,
        },
        "validation_gate": gate if args.split == "valid" else None,
        "test_split_read": args.split == "test",
    }
    os.makedirs(args.output_dir, exist_ok=True)
    write_json(os.path.join(args.output_dir, f"{args.split}_fusion_report.json"), result)
    arrays = {"target_uid": targets, "user_id": data["user_ids"]}
    for component, values in samples.items():
        for metric, array in values.items():
            arrays[f"{component}_{metric}"] = array
    np.savez_compressed(
        os.path.join(args.output_dir, f"{args.split}_fusion_per_sample.npz"), **arrays
    )
    return result


def parse_args():
    parser = argparse.ArgumentParser(description="UID-level linear fusion v1.6")
    parser.add_argument("--mode", choices=["prepare", "train", "evaluate"], required=True)
    parser.add_argument("--preregistration", required=True)
    parser.add_argument("--dataset_path")
    parser.add_argument("--semantic_code_path")
    parser.add_argument("--collaborative_code_path")
    parser.add_argument("--semantic_checkpoint")
    parser.add_argument("--collaborative_checkpoint")
    parser.add_argument("--semantic_predictions")
    parser.add_argument("--collaborative_predictions")
    parser.add_argument("--feature_path")
    parser.add_argument("--fusion_model")
    parser.add_argument("--semantic_decode_report")
    parser.add_argument("--collaborative_decode_report")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--split", choices=["train", "valid", "test"], default="valid")
    parser.add_argument("--allow_test", action="store_true")
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--semantic_device", default="cuda:0")
    parser.add_argument("--collaborative_device", default="cuda:1")
    parser.add_argument("--fusion_device", default="cpu")
    parser.add_argument("--score_chunk_size", type=int, default=128)
    parser.add_argument("--max_len", type=int, default=20)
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


def require(args, names):
    missing = [name for name in names if getattr(args, name) is None]
    if missing:
        raise ValueError("Missing required arguments: " + ", ".join(missing))


def main(args):
    validate_preregistration(args.preregistration)
    if args.mode == "prepare":
        require(args, [
            "dataset_path", "semantic_code_path", "collaborative_code_path",
            "semantic_checkpoint", "collaborative_checkpoint",
            "semantic_predictions", "collaborative_predictions",
        ])
        return prepare_features(args)
    if args.mode == "train":
        require(args, ["feature_path", "semantic_checkpoint", "collaborative_checkpoint"])
        return train_fusion(args)
    require(args, [
        "feature_path", "fusion_model", "semantic_code_path", "collaborative_code_path",
        "semantic_decode_report", "collaborative_decode_report",
    ])
    return evaluate_fusion(args)


if __name__ == "__main__":
    print(json.dumps(main(parse_args()), ensure_ascii=False, indent=2))
