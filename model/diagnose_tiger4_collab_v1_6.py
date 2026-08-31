"""Detailed validation-only diagnostics for v1.6 UID fusion behavior."""

import argparse
import json
import os

import numpy as np
import pandas as pd

from audit_tiger4_collab_v1_6 import source_uid_sets
from basket_v1 import load_prediction_array
from collaborative_softcap_v1_6 import write_json
from dataset import item2code
from tiger4_collab_fusion_v1_6 import FEATURE_NAMES, load_features, load_linear_model


def parse_args():
    parser = argparse.ArgumentParser(description="Detailed v1.6 fusion diagnostics")
    parser.add_argument("--feature_path", required=True)
    parser.add_argument("--fusion_model", required=True)
    parser.add_argument("--semantic_predictions", required=True)
    parser.add_argument("--collaborative_predictions", required=True)
    parser.add_argument("--semantic_code_path", required=True)
    parser.add_argument("--collaborative_code_path", required=True)
    parser.add_argument("--train_path", required=True)
    parser.add_argument("--train_frequency_path", required=True)
    parser.add_argument("--output_path", required=True)
    return parser.parse_args()


def distribution(values):
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return {"count": 0}
    return {
        "count": int(len(values)),
        "min": float(np.min(values)),
        "p01": float(np.percentile(values, 1)),
        "p05": float(np.percentile(values, 5)),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
    }


def bucket_rank(rank):
    if rank <= 10:
        return "rank_1_10"
    if rank <= 50:
        return "rank_11_50"
    if rank <= 100:
        return "rank_51_100"
    if rank <= 200:
        return "rank_101_200"
    return "rank_gt_200"


def average_ranks(values):
    values = np.asarray(values)
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    boundaries = np.r_[0, np.flatnonzero(sorted_values[1:] != sorted_values[:-1]) + 1, len(values)]
    ranks = np.empty(len(values), dtype=np.float64)
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        ranks[order[left:right]] = (left + 1 + right) / 2.0
    return ranks


def spearman(left, right):
    left_rank, right_rank = average_ranks(left), average_ranks(right)
    if np.std(left_rank) == 0 or np.std(right_rank) == 0:
        return None
    return float(np.corrcoef(left_rank, right_rank)[0, 1])


def binary_auc(scores, labels):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=bool)
    positive, negative = int(labels.sum()), int((~labels).sum())
    if positive == 0 or negative == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    sorted_scores, sorted_labels = scores[order], labels[order]
    starts = np.r_[0, np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]) + 1]
    ends = np.r_[starts[1:], len(scores)]
    positive_ties = np.add.reduceat(sorted_labels.astype(np.int64), starts)
    average_rank = (starts + 1 + ends) / 2.0
    positive_rank_sum = float(np.sum(average_rank * positive_ties))
    mann_whitney = positive_rank_sum - positive * (positive + 1) / 2.0
    return float(mann_whitney / (positive * negative))


def group_summary(mask, positive, scores):
    count, positives = int(mask.sum()), int(np.sum(mask & positive))
    return {
        "candidate_rows": count,
        "positive_rows": positives,
        "positive_rate": float(positives / count),
        "final_score": distribution(scores[mask]),
        "positive_final_score": distribution(scores[mask & positive]),
        "negative_final_score": distribution(scores[mask & ~positive]),
    }


def frequency_bin(value):
    if value == 0:
        return "0"
    if value <= 4:
        return "1_4"
    if value <= 9:
        return "5_9"
    if value <= 19:
        return "10_19"
    if value <= 49:
        return "20_49"
    return "50_plus"


def main(args):
    data = load_features(args.feature_path)
    model = load_linear_model(args.fusion_model)
    raw = data["features"].astype(np.float64, copy=False)
    mean = np.asarray(model["continuous_mean"], dtype=np.float64)
    std = np.asarray(model["continuous_std"], dtype=np.float64)
    normalized_continuous = (raw[:, :4] - mean) / std
    weights = np.asarray(model["weights"], dtype=np.float64)
    scores = normalized_continuous @ weights[:4]
    scores += raw[:, 4:] @ weights[4:]
    scores += float(model["bias"])

    positive = np.zeros(len(raw), dtype=bool)
    for query, target_index in enumerate(data["target_indices"]):
        if target_index >= 0:
            positive[int(data["offsets"][query] + target_index)] = True
    sem_present, col_present = raw[:, 4] > 0.5, raw[:, 5] > 0.5
    groups = {
        "semantic_only": sem_present & ~col_present,
        "collaborative_only": col_present & ~sem_present,
        "overlap": sem_present & col_present,
    }

    semantic_predictions, _, semantic_targets = load_prediction_array(args.semantic_predictions)
    collaborative_predictions, _, collaborative_targets = load_prediction_array(
        args.collaborative_predictions
    )
    if not np.array_equal(semantic_targets, collaborative_targets):
        raise AssertionError("Prediction targets are not aligned.")
    _, semantic_to_uids = item2code(args.semantic_code_path, sid_depth=4)
    _, collaborative_to_uids = item2code(args.collaborative_code_path, sid_depth=2)
    source_semantic = source_uid_sets(semantic_predictions, semantic_to_uids, True)
    source_collaborative = source_uid_sets(
        collaborative_predictions, collaborative_to_uids, False
    )

    interaction_frequency = np.load(args.train_frequency_path, allow_pickle=False)
    train_frame = pd.read_parquet(args.train_path, columns=["target"])
    endpoint_frequency = np.bincount(
        train_frame["target"].to_numpy(np.int64), minlength=len(interaction_frequency) + 1
    )[1:]
    if len(endpoint_frequency) != len(interaction_frequency):
        raise AssertionError("Train frequency arrays are not UID aligned.")

    exclusive = []
    query_auc, query_auc_exclusive, query_auc_overlap, query_auc_semantic = [], [], [], []
    for query, target in enumerate(data["target_uids"]):
        left, right = data["offsets"][query:query + 2]
        uids = data["candidate_uids"][left:right]
        query_raw = raw[left:right]
        query_scores = scores[left:right]
        query_col_present = query_raw[:, 5] > 0.5
        query_sem_present = query_raw[:, 4] > 0.5
        target_positions = np.flatnonzero(uids == int(target))
        if len(target_positions):
            target_position = int(target_positions[0])
            collab_target_score = query_raw[target_position, 1]
            negatives = np.arange(len(uids)) != target_position
            auc = float(np.mean(query_raw[negatives, 1] < collab_target_score)
                        + 0.5 * np.mean(query_raw[negatives, 1] == collab_target_score))
            query_auc.append(auc)
            if query_col_present[target_position] and not query_sem_present[target_position]:
                query_auc_exclusive.append(auc)
            elif query_sem_present[target_position] and query_col_present[target_position]:
                query_auc_overlap.append(auc)
            elif query_sem_present[target_position]:
                query_auc_semantic.append(auc)

        expected_semantic = set(source_semantic[query])
        expected_collaborative = source_collaborative[query]
        if int(target) not in expected_collaborative or int(target) in expected_semantic:
            continue
        if not len(target_positions):
            raise AssertionError("Collaborative-exclusive target was lost from Union.")
        target_position = int(target_positions[0])
        collaborative_uid_rank = expected_collaborative.index(int(target)) + 1
        collaborative_sid_rank = int(round(1.0 / query_raw[target_position, 3] - 60.0))
        final_order = np.lexsort((uids, -query_scores))
        final_rank = int(np.flatnonzero(final_order == target_position)[0]) + 1
        uid = int(target)
        exclusive.append({
            "uid": uid,
            "collaborative_sid_rank": collaborative_sid_rank,
            "collaborative_uid_rank": collaborative_uid_rank,
            "final_rank": final_rank,
            "rank_delta": final_rank - collaborative_uid_rank,
            "train_interaction_frequency": int(interaction_frequency[uid - 1]),
            "train_endpoint_frequency": int(endpoint_frequency[uid - 1]),
        })

    if len(exclusive) != 1625:
        raise AssertionError(f"Expected 1625 collaborative-exclusive targets, got {len(exclusive)}.")
    collab_uid_rank = np.asarray([row["collaborative_uid_rank"] for row in exclusive])
    collab_sid_rank = np.asarray([row["collaborative_sid_rank"] for row in exclusive])
    final_rank = np.asarray([row["final_rank"] for row in exclusive])
    delta = final_rank - collab_uid_rank
    frequency = np.asarray([row["train_interaction_frequency"] for row in exclusive])
    endpoint = np.asarray([row["train_endpoint_frequency"] for row in exclusive])
    rank_buckets = {name: 0 for name in (
        "rank_1_10", "rank_11_50", "rank_51_100", "rank_101_200", "rank_gt_200"
    )}
    for rank in collab_uid_rank:
        rank_buckets[bucket_rank(rank)] += 1
    frequency_groups = {}
    for name in ("0", "1_4", "5_9", "10_19", "20_49", "50_plus"):
        mask = np.asarray([frequency_bin(value) == name for value in frequency])
        if not mask.any():
            frequency_groups[name] = {"count": 0}
            continue
        frequency_groups[name] = {
            "count": int(mask.sum()),
            "mean_collaborative_uid_rank": float(collab_uid_rank[mask].mean()),
            "mean_final_rank": float(final_rank[mask].mean()),
            "mean_rank_delta": float(delta[mask].mean()),
            "collaborative_rank_le_100_rate": float(np.mean(collab_uid_rank[mask] <= 100)),
            "final_rank_le_200_rate": float(np.mean(final_rank[mask] <= 200)),
        }

    raw_ranges, normalized_ranges = {}, {}
    for index, name in enumerate(FEATURE_NAMES):
        raw_ranges[name] = distribution(raw[:, index])
        normalized_ranges[name] = distribution(
            normalized_continuous[:, index] if index < 4 else raw[:, index]
        )

    result = {
        "sample_count": int(len(data["target_uids"])),
        "collaborative_exclusive_target_count": len(exclusive),
        "collaborative_exclusive_raw_rank": {
            "expanded_uid_rank_buckets": {
                name: {"count": value, "fraction": float(value / len(exclusive))}
                for name, value in rank_buckets.items()
            },
            "expanded_uid_rank_distribution": distribution(collab_uid_rank),
            "sid_rank_distribution": distribution(collab_sid_rank),
        },
        "final_minus_collaborative_uid_rank": {
            "distribution": distribution(delta),
            "promoted_count": int(np.sum(delta < 0)),
            "unchanged_count": int(np.sum(delta == 0)),
            "demoted_count": int(np.sum(delta > 0)),
            "demoted_rate": float(np.mean(delta > 0)),
            "demoted_by_more_than_100_count": int(np.sum(delta > 100)),
        },
        "frequency_diagnostic": {
            "train_interaction_frequency_distribution": distribution(frequency),
            "train_endpoint_frequency_distribution": distribution(endpoint),
            "spearman_interaction_frequency_vs_collaborative_uid_rank": spearman(
                frequency, collab_uid_rank
            ),
            "spearman_interaction_frequency_vs_final_rank": spearman(frequency, final_rank),
            "fixed_frequency_groups": frequency_groups,
        },
        "linear_model": {
            "feature_names": list(FEATURE_NAMES),
            "coefficients": {
                name: float(value) for name, value in zip(FEATURE_NAMES, weights)
            },
            "bias": float(model["bias"]),
            "training_standardization_mean": {
                name: float(value) for name, value in zip(FEATURE_NAMES[:4], mean)
            },
            "training_standardization_std": {
                name: float(value) for name, value in zip(FEATURE_NAMES[:4], std)
            },
            "validation_raw_feature_ranges": raw_ranges,
            "validation_post_standardization_ranges": normalized_ranges,
            "semantic_missing_encoding": {
                "semantic_reciprocal_rank": 0.0,
                "semantic_present": 0.0,
                "both_present": 0.0,
                "semantic_logp": "teacher-forced finite log probability; not zeroed",
            },
        },
        "candidate_groups": {
            name: group_summary(mask, positive, scores) for name, mask in groups.items()
        },
        "collaborative_logp_auc": {
            "global_candidate_auc": binary_auc(raw[:, 1], positive),
            "collaborative_only_candidate_auc": binary_auc(
                raw[groups["collaborative_only"], 1], positive[groups["collaborative_only"]]
            ),
            "overlap_candidate_auc": binary_auc(
                raw[groups["overlap"], 1], positive[groups["overlap"]]
            ),
            "semantic_only_candidate_auc": binary_auc(
                raw[groups["semantic_only"], 1], positive[groups["semantic_only"]]
            ),
            "mean_querywise_auc_target_present": float(np.mean(query_auc)),
            "mean_querywise_auc_collaborative_exclusive_target": float(
                np.mean(query_auc_exclusive)
            ),
            "mean_querywise_auc_overlap_target": float(np.mean(query_auc_overlap)),
            "mean_querywise_auc_semantic_exclusive_target": float(
                np.mean(query_auc_semantic)
            ),
            "query_counts": {
                "target_present": len(query_auc),
                "collaborative_exclusive": len(query_auc_exclusive),
                "overlap": len(query_auc_overlap),
                "semantic_exclusive": len(query_auc_semantic),
            },
        },
        "test_split_read": False,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output_path)), exist_ok=True)
    write_json(args.output_path, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main(parse_args())
