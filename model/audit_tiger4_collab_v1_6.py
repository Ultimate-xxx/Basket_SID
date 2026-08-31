"""Audit UID candidate retention and top-10 behavior for v1.6 validation fusion."""

import argparse
import json
import os

import numpy as np

from basket_v1 import load_prediction_array
from collaborative_softcap_v1_6 import write_json
from dataset import item2code
from tiger4_collab_fusion_v1_6 import (
    FEATURE_NAMES,
    deduplicated_sids,
    load_features,
    load_linear_model,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Audit TIGER4 collaborative fusion v1.6")
    parser.add_argument("--feature_path", required=True)
    parser.add_argument("--fusion_model", required=True)
    parser.add_argument("--semantic_predictions", required=True)
    parser.add_argument("--collaborative_predictions", required=True)
    parser.add_argument("--semantic_code_path", required=True)
    parser.add_argument("--collaborative_code_path", required=True)
    parser.add_argument("--output_path", required=True)
    return parser.parse_args()


def exact_and_jaccard(left, right):
    left10, right10 = list(left[:10]), list(right[:10])
    left_set, right_set = set(left10), set(right10)
    union = left_set | right_set
    return (
        left10 == right10,
        left_set == right_set,
        1.0 if not union else len(left_set & right_set) / len(union),
    )


def summarize_pair(left_rows, right_rows):
    values = [exact_and_jaccard(left, right) for left, right in zip(left_rows, right_rows)]
    return {
        "top10_order_exact_match_rate": float(np.mean([value[0] for value in values])),
        "top10_set_exact_match_rate": float(np.mean([value[1] for value in values])),
        "top10_jaccard_mean": float(np.mean([value[2] for value in values])),
        "top10_jaccard_p50": float(np.percentile([value[2] for value in values], 50)),
        "top10_jaccard_p95": float(np.percentile([value[2] for value in values], 95)),
    }


def composition(counts, total_slots):
    return {
        name: {"count": int(value), "fraction": float(value / total_slots)}
        for name, value in counts.items()
    }


def rank_bucket(rank):
    if rank is None:
        return "not_in_final_candidate"
    if rank <= 10:
        return "rank_1_10"
    if rank <= 50:
        return "rank_11_50"
    if rank <= 100:
        return "rank_51_100"
    if rank <= 200:
        return "rank_101_200"
    return "rank_gt_200"


def source_uid_sets(predictions, sid_to_uids, unique_sid):
    rows = []
    for ranking in predictions:
        uids = []
        seen = set()
        for sid in deduplicated_sids(ranking):
            members = sid_to_uids.get(sid, [])
            if unique_sid and len(members) != 1:
                raise AssertionError("Semantic SID did not map to exactly one UID.")
            for uid in sorted(int(value) for value in members):
                if uid not in seen:
                    seen.add(uid)
                    uids.append(uid)
        rows.append(uids)
    return rows


def main(args):
    data = load_features(args.feature_path)
    model = load_linear_model(args.fusion_model)
    if tuple(model["feature_names"]) != FEATURE_NAMES:
        raise AssertionError("Unexpected fusion feature schema.")
    semantic_predictions, _, semantic_targets = load_prediction_array(
        args.semantic_predictions
    )
    collaborative_predictions, _, collaborative_targets = load_prediction_array(
        args.collaborative_predictions
    )
    if not np.array_equal(semantic_targets, collaborative_targets):
        raise AssertionError("Source prediction targets are not aligned.")
    if not np.array_equal(semantic_targets, data["target_uids"]):
        raise AssertionError("Feature and source prediction targets are not aligned.")

    _, semantic_to_uids = item2code(args.semantic_code_path, sid_depth=4)
    _, collaborative_to_uids = item2code(args.collaborative_code_path, sid_depth=2)
    source_semantic = source_uid_sets(semantic_predictions, semantic_to_uids, True)
    source_collaborative = source_uid_sets(
        collaborative_predictions, collaborative_to_uids, False
    )

    normalized = data["features"].astype(np.float64).copy()
    normalized[:, :4] = (
        normalized[:, :4] - np.asarray(model["continuous_mean"], dtype=np.float64)
    ) / np.asarray(model["continuous_std"], dtype=np.float64)
    scores = normalized @ np.asarray(model["weights"], dtype=np.float64)
    scores += float(model["bias"])

    union_rows, rerank_rows, tiger_rows, rrf_rows = [], [], [], []
    union_composition = {"semantic_only": 0, "collaborative_only": 0, "overlap": 0}
    rrf_composition = {"semantic_only": 0, "collaborative_only": 0, "overlap": 0}
    added_counts, added_top10_counts = [], []
    rrf_added_top10_counts = []
    collab_exclusive_target_ranks = []
    missing_semantic_rows = missing_collaborative_rows = 0
    missing_rank_violations = source_semantic_mismatches = source_collab_mismatches = 0
    collaborative_only_rows = collaborative_only_zero_logp = 0
    collaborative_only_nonfinite_logp = collaborative_only_nonfinite_score = 0

    for query, target in enumerate(data["target_uids"]):
        left, right = data["offsets"][query:query + 2]
        uids = data["candidate_uids"][left:right]
        raw = data["features"][left:right]
        query_scores = scores[left:right]
        sem_present = raw[:, 4] > 0.5
        col_present = raw[:, 5] > 0.5
        overlap = sem_present & col_present
        sem_only = sem_present & ~col_present
        col_only = col_present & ~sem_present

        sem_rank = np.full(len(uids), 201.0)
        col_rank = np.full(len(uids), 201.0)
        sem_rank[sem_present] = 1.0 / raw[sem_present, 2] - 60.0
        col_rank[col_present] = 1.0 / raw[col_present, 3] - 60.0
        missing_rank_violations += int(np.sum(sem_rank[~sem_present] != 201.0))
        missing_rank_violations += int(np.sum(col_rank[~col_present] != 201.0))
        missing_semantic_rows += int(np.sum(~sem_present))
        missing_collaborative_rows += int(np.sum(~col_present))

        union_order = np.lexsort((uids, -query_scores))
        rerank_order = np.asarray(sorted(
            np.flatnonzero(sem_present),
            key=lambda index: (-query_scores[index], int(uids[index])),
        ))
        semantic_sort = np.lexsort((uids, sem_rank))
        tiger_order = semantic_sort[sem_present[semantic_sort]]
        rrf_score = 1.0 / (60.0 + sem_rank) + 1.0 / (60.0 + col_rank)
        rrf_order = np.lexsort((uids, col_rank, sem_rank, -rrf_score))

        union_rows.append(uids[union_order].tolist())
        rerank_rows.append(uids[rerank_order].tolist())
        tiger_rows.append(uids[tiger_order].tolist())
        rrf_rows.append(uids[rrf_order].tolist())

        expected_semantic = set(source_semantic[query])
        expected_collaborative = set(source_collaborative[query])
        observed_semantic = set(int(uid) for uid in uids[sem_present])
        observed_collaborative = set(int(uid) for uid in uids[col_present])
        source_semantic_mismatches += len(expected_semantic ^ observed_semantic)
        source_collab_mismatches += len(expected_collaborative ^ observed_collaborative)

        added_counts.append(int(np.sum(col_only)))
        union_top = union_order[:10]
        rrf_top = rrf_order[:10]
        added_top10_counts.append(int(np.sum(col_only[union_top])))
        rrf_added_top10_counts.append(int(np.sum(col_only[rrf_top])))
        for name, mask in (
            ("semantic_only", sem_only),
            ("collaborative_only", col_only),
            ("overlap", overlap),
        ):
            union_composition[name] += int(np.sum(mask[union_top]))
            rrf_composition[name] += int(np.sum(mask[rrf_top]))

        collaborative_only_rows += int(np.sum(col_only))
        collaborative_only_zero_logp += int(np.sum(raw[col_only, 1] == 0.0))
        collaborative_only_nonfinite_logp += int(np.sum(~np.isfinite(raw[col_only, 1])))
        collaborative_only_nonfinite_score += int(np.sum(~np.isfinite(query_scores[col_only])))

        expected_target_is_collab_exclusive = (
            int(target) in expected_collaborative and int(target) not in expected_semantic
        )
        if expected_target_is_collab_exclusive:
            target_positions = np.flatnonzero(uids == int(target))
            final_rank = None
            if len(target_positions):
                final_position = int(np.flatnonzero(union_order == target_positions[0])[0]) + 1
                final_rank = final_position
            collab_exclusive_target_ranks.append(final_rank)

    total_slots = len(union_rows) * 10
    buckets = {
        name: 0 for name in (
            "rank_1_10", "rank_11_50", "rank_51_100", "rank_101_200",
            "rank_gt_200", "not_in_final_candidate",
        )
    }
    for rank in collab_exclusive_target_ranks:
        buckets[rank_bucket(rank)] += 1
    rank_total = len(collab_exclusive_target_ranks)

    result = {
        "sample_count": int(len(data["target_uids"])),
        "unique_user_count": int(len(np.unique(data["user_ids"]))),
        "primary_comparison": {
            "left": "pure_rerank",
            "right": "candidate_union",
            **summarize_pair(rerank_rows, union_rows),
        },
        "secondary_comparison": {
            "left": "tiger4_original_order",
            "right": "candidate_union",
            **summarize_pair(tiger_rows, union_rows),
        },
        "union_added_collaborative_uids": {
            "total_query_uid_occurrences": int(np.sum(added_counts)),
            "mean_per_query": float(np.mean(added_counts)),
            "p50_per_query": float(np.percentile(added_counts, 50)),
            "p95_per_query": float(np.percentile(added_counts, 95)),
            "max_per_query": int(np.max(added_counts)),
        },
        "added_collaborative_uids_entering_top10": {
            "candidate_union_total_occurrences": int(np.sum(added_top10_counts)),
            "candidate_union_mean_per_query": float(np.mean(added_top10_counts)),
            "candidate_union_queries_with_any": int(np.sum(np.asarray(added_top10_counts) > 0)),
            "candidate_union_query_rate_with_any": float(np.mean(np.asarray(added_top10_counts) > 0)),
            "rrf_total_occurrences": int(np.sum(rrf_added_top10_counts)),
            "rrf_queries_with_any": int(np.sum(np.asarray(rrf_added_top10_counts) > 0)),
            "rrf_query_rate_with_any": float(np.mean(np.asarray(rrf_added_top10_counts) > 0)),
        },
        "candidate_union_top10_composition": composition(union_composition, total_slots),
        "rrf_top10_composition": composition(rrf_composition, total_slots),
        "collaborative_exclusive_target_final_rank": {
            "count": rank_total,
            "buckets": {
                name: {"count": int(value), "fraction": float(value / rank_total)}
                for name, value in buckets.items()
            },
        },
        "missing_rank_201_audit": {
            "semantic_missing_candidate_rows": missing_semantic_rows,
            "collaborative_missing_candidate_rows": missing_collaborative_rows,
            "violations": missing_rank_violations,
            "missing_branch_rrf_contribution": 1.0 / 261.0,
            "passed": missing_rank_violations == 0,
        },
        "candidate_retention_audit": {
            "semantic_source_vs_feature_symmetric_difference_occurrences": source_semantic_mismatches,
            "collaborative_source_vs_feature_symmetric_difference_occurrences": source_collab_mismatches,
            "collaborative_only_candidate_rows": collaborative_only_rows,
            "collaborative_only_zero_logp_rows": collaborative_only_zero_logp,
            "collaborative_only_nonfinite_logp_rows": collaborative_only_nonfinite_logp,
            "collaborative_only_nonfinite_final_score_rows": collaborative_only_nonfinite_score,
            "passed": (
                source_semantic_mismatches == 0
                and source_collab_mismatches == 0
                and collaborative_only_nonfinite_logp == 0
                and collaborative_only_nonfinite_score == 0
            ),
        },
        "test_split_read": False,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output_path)), exist_ok=True)
    write_json(args.output_path, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main(parse_args())
