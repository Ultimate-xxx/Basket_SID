"""Pure metric utilities for semantic-basket generation experiments."""

import math

import numpy as np


BASKET_SIZE_GROUPS = {
    "singleton_1": (1, 1),
    "small_2_to_4": (2, 4),
    "medium_5_to_8": (5, 8),
    "larger_9_to_16": (9, 16),
    "large_17_to_60": (17, 60),
}


def deduplicate_ranking(ranking):
    seen = set()
    result = []
    for sid in ranking:
        sid = tuple(int(token) for token in sid)
        if sid not in seen:
            seen.add(sid)
            result.append(sid)
    return result


def build_whole_basket_candidates(ranking, sid_to_uids, budget):
    """Add whole baskets until the UID union first reaches or exceeds budget."""
    candidates = set()
    baskets_used = 0
    for sid in deduplicate_ranking(ranking):
        members = sid_to_uids.get(sid)
        if not members:
            continue
        candidates.update(int(uid) for uid in members)
        baskets_used += 1
        if len(candidates) >= budget:
            break
    return {
        "candidate_uids": candidates,
        "actual_size": len(candidates),
        "baskets_used": baskets_used,
        "overflow": max(0, len(candidates) - budget),
        "beam_exhausted": len(candidates) < budget,
    }


def paired_bootstrap_difference(values_a, values_b, seed=2025, samples=2000):
    values_a = np.asarray(values_a, dtype=np.float64)
    values_b = np.asarray(values_b, dtype=np.float64)
    if values_a.shape != values_b.shape or values_a.ndim != 1:
        raise ValueError("Paired bootstrap inputs must be equal-length vectors.")
    if len(values_a) == 0:
        return {"difference": None, "ci95": [None, None], "significant": False}
    differences = values_a - values_b
    rng = np.random.RandomState(seed)
    means = np.empty(samples, dtype=np.float64)
    # Chunking avoids allocating samples x users indices at once.
    for start in range(0, samples, 100):
        count = min(100, samples - start)
        indices = rng.randint(0, len(differences), size=(count, len(differences)))
        means[start:start + count] = differences[indices].mean(axis=1)
    ci = [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]
    return {
        "difference": float(differences.mean()),
        "ci95": ci,
        "significant": bool(ci[0] > 0),
    }


def _ndcg_from_rank(rank):
    return 0.0 if rank is None else 1.0 / math.log2(rank + 1)


def evaluate_rankings(
    topk_rankings,
    budget_rankings,
    target_sids,
    target_item_ids,
    sid_to_uids,
    topk_list=(5, 10, 20),
    candidate_budgets=(50, 100, 200),
    matched_unique_rankings=None,
    unique_sid_to_uids=None,
):
    sample_count = len(target_item_ids)
    if not (
        len(topk_rankings)
        == len(budget_rankings)
        == len(target_sids)
        == sample_count
    ):
        raise ValueError("All ranking and target collections must have equal length.")
    if matched_unique_rankings is not None and len(matched_unique_rankings) != sample_count:
        raise ValueError("Matched unique rankings must align one-to-one with d2 samples.")
    mapped_uids = [int(uid) for members in sid_to_uids.values() for uid in members]
    unique_mapped_uids = set(mapped_uids)
    mapping_integrity = {
        "mapped_uid_entries": len(mapped_uids),
        "unique_mapped_uids": len(unique_mapped_uids),
        "duplicate_uid_entries": len(mapped_uids) - len(unique_mapped_uids),
        "coverage_is_contiguous_1_to_n": bool(
            unique_mapped_uids == set(range(1, len(unique_mapped_uids) + 1))
        ),
    }
    mapping_integrity["passed"] = bool(
        mapping_integrity["duplicate_uid_entries"] == 0
        and mapping_integrity["coverage_is_contiguous_1_to_n"]
    )

    per_sample = {
        "target_item_id": np.asarray(target_item_ids, dtype=np.int64),
        "target_sid_key": np.asarray(
            [",".join(str(int(token)) for token in sid) for sid in target_sids]
        ),
        "target_basket_size": np.asarray(
            [len(sid_to_uids[tuple(sid)]) for sid in target_sids], dtype=np.int64
        ),
    }
    invalid = 0
    duplicate = 0
    observed = 0
    fixed_topk = {}

    for k in sorted(set(topk_list)):
        hits = np.zeros(sample_count, dtype=np.float64)
        ndcgs = np.zeros(sample_count, dtype=np.float64)
        candidate_sizes = np.zeros(sample_count, dtype=np.int64)
        for index, (ranking, target_sid) in enumerate(zip(topk_rankings, target_sids)):
            raw = [tuple(int(token) for token in sid) for sid in ranking]
            unique = deduplicate_ranking(raw)
            if k == max(topk_list):
                invalid += sum(sid not in sid_to_uids for sid in raw)
                duplicate += len(raw) - len(unique)
                observed += len(raw)
            top = unique[:k]
            target_sid = tuple(int(token) for token in target_sid)
            rank = next((pos + 1 for pos, sid in enumerate(top) if sid == target_sid), None)
            hits[index] = rank is not None
            ndcgs[index] = _ndcg_from_rank(rank)
            expanded = set()
            for sid in top:
                expanded.update(sid_to_uids.get(sid, []))
            if (int(target_item_ids[index]) in expanded) != bool(hits[index]):
                raise AssertionError("BasketHit differs from expanded UID hit.")
            candidate_sizes[index] = len(expanded)
        per_sample[f"basket_hit_at_{k}"] = hits
        per_sample[f"basket_ndcg_at_{k}"] = ndcgs
        per_sample[f"top_{k}_candidate_size"] = candidate_sizes
        fixed_topk[str(k)] = {
            "BasketHit": float(hits.mean()),
            "BasketNDCG": float(ndcgs.mean()),
            "candidate_size_mean": float(candidate_sizes.mean()),
            "candidate_size_p50": float(np.percentile(candidate_sizes, 50)),
            "candidate_size_p95": float(np.percentile(candidate_sizes, 95)),
            "candidate_size_max": int(candidate_sizes.max()),
        }

    fixed_budget = {}
    for budget in sorted(set(candidate_budgets)):
        hits = np.zeros(sample_count, dtype=np.float64)
        actual_sizes = np.zeros(sample_count, dtype=np.int64)
        baskets_used = np.zeros(sample_count, dtype=np.int64)
        overflows = np.zeros(sample_count, dtype=np.int64)
        exhaustion = np.zeros(sample_count, dtype=np.float64)
        matched_hits = (
            np.zeros(sample_count, dtype=np.float64)
            if matched_unique_rankings is not None
            else None
        )
        for index, ranking in enumerate(budget_rankings):
            built = build_whole_basket_candidates(ranking, sid_to_uids, budget)
            hits[index] = int(target_item_ids[index]) in built["candidate_uids"]
            actual_sizes[index] = built["actual_size"]
            baskets_used[index] = built["baskets_used"]
            overflows[index] = built["overflow"]
            exhaustion[index] = built["beam_exhausted"]

            if matched_unique_rankings is not None:
                unique_uids = []
                seen_uids = set()
                for sid in deduplicate_ranking(matched_unique_rankings[index]):
                    members = unique_sid_to_uids.get(sid)
                    if not members:
                        continue
                    if len(members) != 1:
                        raise AssertionError("Full SID baseline is not UID-unique.")
                    uid = int(members[0])
                    if uid not in seen_uids:
                        seen_uids.add(uid)
                        unique_uids.append(uid)
                    if len(unique_uids) >= actual_sizes[index]:
                        break
                if len(unique_uids) < actual_sizes[index]:
                    raise AssertionError(
                        "Unique baseline beam is shorter than the matched "
                        f"candidate size: {len(unique_uids)} < "
                        f"{actual_sizes[index]}."
                    )
                matched_hits[index] = int(target_item_ids[index]) in unique_uids

        name = f"Recall@CandidateBudget{budget}"
        per_sample[name] = hits
        per_sample[f"CandidateBudget{budget}_actual_size"] = actual_sizes
        per_sample[f"CandidateBudget{budget}_baskets_used"] = baskets_used
        if matched_hits is not None:
            per_sample[f"MatchedTIGER@CandidateBudget{budget}"] = matched_hits
        record = {
            name: float(hits.mean()),
            "actual_size_mean": float(actual_sizes.mean()),
            "actual_size_p50": float(np.percentile(actual_sizes, 50)),
            "actual_size_p95": float(np.percentile(actual_sizes, 95)),
            "actual_size_max": int(actual_sizes.max()),
            "baskets_used_mean": float(baskets_used.mean()),
            "overflow_rate": float(np.mean(overflows > 0)),
            "overflow_mean": float(overflows.mean()),
            "beam_exhaustion_rate": float(exhaustion.mean()),
        }
        if matched_hits is not None:
            denominator = float(matched_hits.mean())
            record["MatchedTIGERRecall"] = denominator
            record["retention_rho"] = (
                float(hits.mean() / denominator) if denominator > 0 else None
            )
            reductions = np.where(
                actual_sizes > 0,
                1.0 - baskets_used.astype(np.float64) / actual_sizes,
                0.0,
            )
            per_sample[f"CandidateBudget{budget}_sid_sequence_reduction"] = reductions
            record["sid_sequence_reduction_vs_unique_mean"] = float(
                reductions.mean()
            )
        fixed_budget[str(budget)] = record

    report = {
        "number_of_samples": sample_count,
        "observed_invalid_sid_rate": float(invalid / observed) if observed else 0.0,
        "duplicate_sequence_rate": float(duplicate / observed) if observed else 0.0,
        "fixed_topk": fixed_topk,
        "fixed_candidate_budget": fixed_budget,
        "uid_mapping_integrity": mapping_integrity,
    }
    return report, per_sample


def basket_size_group_report(per_sample, popularity_per_sample, train_frequencies):
    sizes = per_sample["target_basket_size"]
    target_uids = per_sample["target_item_id"]
    target_sid_keys = per_sample["target_sid_key"]
    model_hits = per_sample["basket_hit_at_10"]
    model_ndcg = per_sample["basket_ndcg_at_10"]
    popularity_hits = popularity_per_sample["basket_hit_at_10"]
    total_hits = model_hits.sum()
    report = {}
    for name, (lower, upper) in BASKET_SIZE_GROUPS.items():
        mask = (sizes >= lower) & (sizes <= upper)
        count = int(mask.sum())
        report[name] = {
            "sample_count": count,
            "sample_share": float(count / len(sizes)),
            "basket_count": int(len(set(target_sid_keys[mask].tolist()))) if count else 0,
            "average_train_frequency": (
                float(np.mean(train_frequencies[target_uids[mask] - 1])) if count else None
            ),
            "BasketHit@10": float(model_hits[mask].mean()) if count else None,
            "BasketNDCG@10": float(model_ndcg[mask].mean()) if count else None,
            "PopularityBasketHit@10": (
                float(popularity_hits[mask].mean()) if count else None
            ),
            "lift": (
                paired_bootstrap_difference(model_hits[mask], popularity_hits[mask])
                if count
                else None
            ),
            "hit_count": int(model_hits[mask].sum()),
            "hit_contribution_share": (
                float(model_hits[mask].sum() / total_hits) if total_hits else None
            ),
        }

    non_single = sizes >= 2
    large = sizes > 16
    middle = (sizes >= 2) & (sizes <= 16)
    pooled_2_to_8 = (sizes >= 2) & (sizes <= 8)
    non_single_hits = model_hits[non_single].sum()
    sample_share_large = float(large.sum() / non_single.sum()) if non_single.any() else 0.0
    hit_share_large = float(model_hits[large].sum() / non_single_hits) if non_single_hits else 0.0
    hit_non_single = float(model_hits[non_single].mean()) if non_single.any() else 0.0
    hit_middle = float(model_hits[middle].mean()) if middle.any() else 0.0
    report["large_basket_diagnostics"] = {
        "SampleShare_size_gt_16_among_non_singleton": sample_share_large,
        "HitShare_size_gt_16_among_non_singleton": hit_share_large,
        "Dominance": (
            float(hit_share_large / sample_share_large) if sample_share_large else 0.0
        ),
        "Robustness_remove_size_gt_16": (
            float(hit_middle / hit_non_single) if hit_non_single > 0 else None
        ),
        "size_2_to_8_vs_popularity": (
            paired_bootstrap_difference(
                model_hits[pooled_2_to_8], popularity_hits[pooled_2_to_8]
            )
            if pooled_2_to_8.any()
            else None
        ),
    }
    return report


def popularity_group_report(per_sample, train_frequencies):
    """Report model outcomes for train-unseen, head-20%, and remaining tail UIDs."""
    item_count = len(train_frequencies)
    order = np.lexsort((np.arange(1, item_count + 1), -train_frequencies))
    head_uids = set((order[: int(math.ceil(0.20 * item_count))] + 1).tolist())
    target_uids = per_sample["target_item_id"]
    frequencies = train_frequencies[target_uids - 1]
    masks = {
        "train_unseen": frequencies == 0,
        "head_top_20_percent_items": np.asarray(
            [int(uid) in head_uids for uid in target_uids], dtype=bool
        ),
    }
    masks["tail_remaining_seen_items"] = (
        (frequencies > 0) & ~masks["head_top_20_percent_items"]
    )
    result = {}
    for name, mask in masks.items():
        result[name] = {
            "sample_count": int(mask.sum()),
            "sample_share": float(mask.mean()),
            "average_train_frequency": (
                float(frequencies[mask].mean()) if mask.any() else None
            ),
            "BasketHit@10": (
                float(per_sample["basket_hit_at_10"][mask].mean())
                if mask.any()
                else None
            ),
            "BasketNDCG@10": (
                float(per_sample["basket_ndcg_at_10"][mask].mean())
                if mask.any()
                else None
            ),
            "Recall@CandidateBudget100": (
                float(per_sample["Recall@CandidateBudget100"][mask].mean())
                if mask.any()
                else None
            ),
        }
    return result


def summarize_random_runs(run_reports):
    """Summarize scalar random-baseline metrics over fixed random seeds."""
    paths = [
        ("BasketHit@5", lambda r: r["fixed_topk"]["5"]["BasketHit"]),
        ("BasketHit@10", lambda r: r["fixed_topk"]["10"]["BasketHit"]),
        ("BasketHit@20", lambda r: r["fixed_topk"]["20"]["BasketHit"]),
        ("Recall@CandidateBudget50", lambda r: r["fixed_candidate_budget"]["50"]["Recall@CandidateBudget50"]),
        ("Recall@CandidateBudget100", lambda r: r["fixed_candidate_budget"]["100"]["Recall@CandidateBudget100"]),
        ("Recall@CandidateBudget200", lambda r: r["fixed_candidate_budget"]["200"]["Recall@CandidateBudget200"]),
    ]
    summary = {}
    for name, getter in paths:
        values = np.asarray([getter(report) for report in run_reports], dtype=np.float64)
        summary[name] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)),
            "empirical_95ci": [
                float(np.percentile(values, 2.5)),
                float(np.percentile(values, 97.5)),
            ],
        }
    return summary
