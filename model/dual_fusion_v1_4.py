"""Frozen component-level RRF fusion for Semantic and Collaborative baskets."""

import argparse
from collections import defaultdict
import json
import os

import numpy as np

from basket_metrics import build_whole_basket_candidates, paired_bootstrap_difference
from basket_v1 import load_prediction_array, save_per_sample, write_json
from collaborative_basket_v1_4 import EXPERIMENT, sha256_file, validate_preregistration
from dataset import item2code


BUDGETS = (50, 100, 200)


def deduplicated_sids(ranking):
    output, seen = [], set()
    for row in ranking:
        sid = tuple(int(value) for value in row)
        if sid not in seen:
            output.append(sid)
            seen.add(sid)
    return output


def validate_component_predictions(rankings, sid_to_uids, expected_beam=200):
    if rankings.ndim != 3 or rankings.shape[1] != expected_beam or rankings.shape[2] != 2:
        raise ValueError(f"Expected [N,{expected_beam},2] component predictions.")
    invalid = sum(
        tuple(int(value) for value in sid) not in sid_to_uids
        for sample in rankings for sid in sample
    )
    if invalid:
        raise ValueError(f"Constrained component predictions contain {invalid} invalid SIDs.")


def joint_mapping(semantic_item_to_code, collaborative_item_to_code):
    groups = defaultdict(list)
    semantic_children = defaultdict(list)
    collaborative_children = defaultdict(list)
    if semantic_item_to_code.keys() != collaborative_item_to_code.keys():
        raise ValueError("Semantic and Collaborative UID coverage differs.")
    for uid in sorted(semantic_item_to_code):
        semantic = tuple(int(v) for v in semantic_item_to_code[uid])
        collaborative = tuple(int(v) for v in collaborative_item_to_code[uid])
        groups[(semantic, collaborative)].append(int(uid))
    for (semantic, collaborative), members in groups.items():
        semantic_children[semantic].append((collaborative, members))
        collaborative_children[collaborative].append((semantic, members))
    for semantic in semantic_children:
        semantic_children[semantic].sort(key=lambda value: (value[0], min(value[1])))
    for collaborative in collaborative_children:
        collaborative_children[collaborative].sort(
            key=lambda value: (value[0], min(value[1]))
        )
    return dict(groups), dict(semantic_children), dict(collaborative_children)


def rrf_joint_ranking(
    semantic_ranking, collaborative_ranking, semantic_children,
    collaborative_children, k=60, missing_rank=201,
):
    semantic = deduplicated_sids(semantic_ranking)
    collaborative = deduplicated_sids(collaborative_ranking)
    semantic_rank = {sid: rank for rank, sid in enumerate(semantic, start=1)}
    collaborative_rank = {sid: rank for rank, sid in enumerate(collaborative, start=1)}
    candidates = {}
    for semantic_sid, rank_semantic in semantic_rank.items():
        for collaborative_sid, members in semantic_children.get(semantic_sid, []):
            candidates[(semantic_sid, collaborative_sid)] = members
    for collaborative_sid in collaborative_rank:
        for semantic_sid, members in collaborative_children.get(collaborative_sid, []):
            candidates[(semantic_sid, collaborative_sid)] = members
    ranked = []
    for (semantic_sid, collaborative_sid), members in candidates.items():
        rank_semantic = semantic_rank.get(semantic_sid, missing_rank)
        rank_collaborative = collaborative_rank.get(collaborative_sid, missing_rank)
        score = 1.0 / (k + rank_semantic) + 1.0 / (k + rank_collaborative)
        ranked.append({
            "joint_sid": (semantic_sid, collaborative_sid),
            "uids": members,
            "score": score,
            "semantic_rank": rank_semantic,
            "collaborative_rank": rank_collaborative,
            "minimum_uid": min(members),
        })
    ranked.sort(key=lambda row: (
        -row["score"], row["semantic_rank"], row["collaborative_rank"],
        row["minimum_uid"],
    ))
    return ranked


def build_joint_candidates(ranking, budget):
    candidates, used = set(), 0
    for row in ranking:
        candidates.update(row["uids"])
        used += 1
        if len(candidates) >= budget:
            break
    return {
        "candidate_uids": candidates,
        "actual_size": len(candidates),
        "baskets_used": used,
        "overflow": max(0, len(candidates) - budget),
        "beam_exhausted": len(candidates) < budget,
    }


def build_round_robin_union(semantic_ranking, collaborative_ranking, mappings, budget):
    semantic = deduplicated_sids(semantic_ranking)
    collaborative = deduplicated_sids(collaborative_ranking)
    semantic_uids, collaborative_uids, union = set(), set(), set()
    additions = []
    for rank in range(max(len(semantic), len(collaborative))):
        for branch, ranking, mapping, selected in (
            ("semantic", semantic, mappings[0], semantic_uids),
            ("collaborative", collaborative, mappings[1], collaborative_uids),
        ):
            if rank >= len(ranking):
                continue
            sid = ranking[rank]
            members = mapping.get(sid, [])
            selected.update(members)
            union.update(members)
            additions.append((branch, sid))
            if len(union) >= budget:
                return {
                    "candidate_uids": union,
                    "semantic_uids": semantic_uids,
                    "collaborative_uids": collaborative_uids,
                    "actual_size": len(union),
                    "additions": additions,
                    "overflow": len(union) - budget,
                    "beam_exhausted": False,
                }
    return {
        "candidate_uids": union,
        "semantic_uids": semantic_uids,
        "collaborative_uids": collaborative_uids,
        "actual_size": len(union),
        "additions": additions,
        "overflow": max(0, len(union) - budget),
        "beam_exhausted": len(union) < budget,
    }


def matched_unique_hit(ranking, sid_to_uids, uid, count):
    candidates = set()
    unique = deduplicated_sids(ranking)
    if len(unique) < count:
        raise AssertionError(
            f"Four-token beam cannot supply the matched m_i={count} unique UIDs."
        )
    for sid in unique[:count]:
        candidates.update(sid_to_uids.get(sid, []))
    if len(candidates) != count:
        raise AssertionError("Four-token TIGER did not yield exactly m_i unique UIDs.")
    return float(uid in candidates)


def evaluate_dual(
    semantic_rankings, collaborative_rankings, unique_rankings, target_uids,
    semantic_to_uids, collaborative_to_uids, unique_to_uids,
    semantic_children, collaborative_children, rrf_k=60, missing_rank=201,
):
    sample_count = len(target_uids)
    per_sample = {"target_item_id": np.asarray(target_uids, dtype=np.int64)}
    reports = {}
    for budget in BUDGETS:
        names = (
            "dual", "dual_semantic_matched", "dual_collaborative_matched",
            "dual_unique_matched", "union", "union_semantic_matched",
            "union_collaborative_matched", "semantic_exclusive",
            "collaborative_exclusive", "dual_actual_size", "union_actual_size",
            "dual_joint_baskets", "union_additions",
        )
        values = {name: [] for name in names}
        for index, uid in enumerate(target_uids):
            uid = int(uid)
            semantic = semantic_rankings[index]
            collaborative = collaborative_rankings[index]
            joint_ranked = rrf_joint_ranking(
                semantic, collaborative, semantic_children,
                collaborative_children, k=rrf_k, missing_rank=missing_rank,
            )
            dual = build_joint_candidates(joint_ranked, budget)
            if dual["actual_size"] < budget:
                raise AssertionError(
                    f"Dual CandidateBudget{budget} was not filled for sample {index}."
                )
            dual_size = dual["actual_size"]
            semantic_matched = build_whole_basket_candidates(
                deduplicated_sids(semantic), semantic_to_uids, dual_size
            )
            collaborative_matched = build_whole_basket_candidates(
                deduplicated_sids(collaborative), collaborative_to_uids, dual_size
            )
            values["dual"].append(float(uid in dual["candidate_uids"]))
            values["dual_semantic_matched"].append(float(uid in semantic_matched["candidate_uids"]))
            values["dual_collaborative_matched"].append(float(uid in collaborative_matched["candidate_uids"]))
            values["dual_unique_matched"].append(matched_unique_hit(
                unique_rankings[index], unique_to_uids, uid, dual_size
            ))
            values["dual_actual_size"].append(dual_size)
            values["dual_joint_baskets"].append(dual["baskets_used"])

            union = build_round_robin_union(
                semantic, collaborative,
                (semantic_to_uids, collaborative_to_uids), budget,
            )
            if union["actual_size"] < budget:
                raise AssertionError(
                    f"Union CandidateBudget{budget} was not filled for sample {index}."
                )
            union_size = union["actual_size"]
            union_semantic = build_whole_basket_candidates(
                deduplicated_sids(semantic), semantic_to_uids, union_size
            )
            union_collaborative = build_whole_basket_candidates(
                deduplicated_sids(collaborative), collaborative_to_uids, union_size
            )
            union_hit = uid in union["candidate_uids"]
            semantic_hit = uid in union["semantic_uids"]
            collaborative_hit = uid in union["collaborative_uids"]
            values["union"].append(float(union_hit))
            values["union_semantic_matched"].append(float(uid in union_semantic["candidate_uids"]))
            values["union_collaborative_matched"].append(float(uid in union_collaborative["candidate_uids"]))
            values["semantic_exclusive"].append(float(semantic_hit and not collaborative_hit))
            values["collaborative_exclusive"].append(float(collaborative_hit and not semantic_hit))
            values["union_actual_size"].append(union_size)
            values["union_additions"].append(len(union["additions"]))

        arrays = {name: np.asarray(value) for name, value in values.items()}
        prefix = f"CandidateBudget{budget}"
        for name, array in arrays.items():
            per_sample[f"{prefix}_{name}"] = array
        comparison_pairs = {
            "Dual_minus_Semantic": ("dual", "dual_semantic_matched"),
            "Dual_minus_Collaborative": ("dual", "dual_collaborative_matched"),
            "Dual_minus_TIGER": ("dual", "dual_unique_matched"),
            "Union_minus_Semantic": ("union", "union_semantic_matched"),
            "Union_minus_Collaborative": ("union", "union_collaborative_matched"),
        }
        reports[str(budget)] = {
            "Recall@CandidateBudget": float(arrays["dual"].mean()),
            "SemanticMatchedRecall": float(arrays["dual_semantic_matched"].mean()),
            "CollaborativeMatchedRecall": float(arrays["dual_collaborative_matched"].mean()),
            "MatchedTIGERRecall": float(arrays["dual_unique_matched"].mean()),
            "UnionRecall@CandidateBudget": float(arrays["union"].mean()),
            "UnionSemanticMatchedRecall": float(arrays["union_semantic_matched"].mean()),
            "UnionCollaborativeMatchedRecall": float(arrays["union_collaborative_matched"].mean()),
            "SemanticExclusiveHitCount": int(arrays["semantic_exclusive"].sum()),
            "CollaborativeExclusiveHitCount": int(arrays["collaborative_exclusive"].sum()),
            "DualActualSize": {
                "mean": float(arrays["dual_actual_size"].mean()),
                "p50": float(np.percentile(arrays["dual_actual_size"], 50)),
                "p95": float(np.percentile(arrays["dual_actual_size"], 95)),
                "max": int(arrays["dual_actual_size"].max()),
            },
            "UnionActualSize": {
                "mean": float(arrays["union_actual_size"].mean()),
                "p50": float(np.percentile(arrays["union_actual_size"], 50)),
                "p95": float(np.percentile(arrays["union_actual_size"], 95)),
                "max": int(arrays["union_actual_size"].max()),
            },
            "paired_bootstrap": {
                name: paired_bootstrap_difference(arrays[left], arrays[right])
                for name, (left, right) in comparison_pairs.items()
            },
        }
    return reports, per_sample


def dual_gate(report):
    def triple_significant(budget):
        boot = report[str(budget)]["paired_bootstrap"]
        return all(boot[name]["significant"] for name in (
            "Dual_minus_Semantic", "Dual_minus_Collaborative", "Dual_minus_TIGER"
        ))
    primary = report["100"]
    boot = primary["paired_bootstrap"]
    checks = {
        "dual_above_semantic_at_100": boot["Dual_minus_Semantic"]["significant"],
        "dual_above_collaborative_at_100": boot["Dual_minus_Collaborative"]["significant"],
        "dual_above_tiger_at_100": boot["Dual_minus_TIGER"]["significant"],
        "union_above_semantic_at_100": boot["Union_minus_Semantic"]["significant"],
        "union_above_collaborative_at_100": boot["Union_minus_Collaborative"]["significant"],
        "semantic_has_exclusive_hits": primary["SemanticExclusiveHitCount"] > 0,
        "collaborative_has_exclusive_hits": primary["CollaborativeExclusiveHitCount"] > 0,
        "secondary_budget_support": triple_significant(50) or triple_significant(200),
    }
    return {"checks": checks, "passed": all(checks.values())}


def parse_args():
    parser = argparse.ArgumentParser(description="Dual component fusion v1.4")
    parser.add_argument("--preregistration", required=True)
    parser.add_argument("--semantic_code_path", required=True)
    parser.add_argument("--collaborative_code_path", required=True)
    parser.add_argument("--unique_code_path", required=True)
    parser.add_argument("--semantic_predictions", required=True)
    parser.add_argument("--collaborative_predictions", required=True)
    parser.add_argument("--unique_predictions", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--split", choices=["valid", "test"], default="valid")
    parser.add_argument("--allow_test", action="store_true")
    return parser.parse_args()


def main(args):
    prereg = validate_preregistration(args.preregistration)
    if args.split == "test" and not args.allow_test:
        raise ValueError("Test split remains locked until seed-2025 dual validation Go.")
    frozen = prereg["frozen_inputs"]
    if sha256_file(args.semantic_code_path) != frozen["semantic_sid_mapping_sha256"]:
        raise ValueError("Frozen Semantic mapping changed.")
    if sha256_file(args.unique_code_path) != frozen["unique_rq_codes_sha256"]:
        raise ValueError("Frozen unique SID mapping changed.")
    semantic_item, semantic_to_uids = item2code(args.semantic_code_path, sid_depth=2)
    collaborative_item, collaborative_to_uids = item2code(
        args.collaborative_code_path, sid_depth=2
    )
    _, unique_to_uids = item2code(args.unique_code_path, sid_depth=4)
    joint_groups, semantic_children, collaborative_children = joint_mapping(
        semantic_item, collaborative_item
    )
    semantic_rankings, _, semantic_targets = load_prediction_array(args.semantic_predictions)
    collaborative_rankings, _, collaborative_targets = load_prediction_array(
        args.collaborative_predictions
    )
    unique_rankings, _, unique_targets = load_prediction_array(args.unique_predictions)
    if not (
        np.array_equal(semantic_targets, collaborative_targets)
        and np.array_equal(semantic_targets, unique_targets)
    ):
        raise ValueError("Dual component validation targets are not aligned.")
    validate_component_predictions(semantic_rankings, semantic_to_uids)
    validate_component_predictions(collaborative_rankings, collaborative_to_uids)
    report, per_sample = evaluate_dual(
        semantic_rankings, collaborative_rankings, unique_rankings,
        semantic_targets, semantic_to_uids, collaborative_to_uids,
        unique_to_uids, semantic_children, collaborative_children,
        rrf_k=int(prereg["dual_fusion"]["rrf_k"]),
        missing_rank=int(prereg["dual_fusion"]["missing_branch_rank"]),
    )
    result = {
        "experiment": EXPERIMENT,
        "split": args.split,
        "test_split_read": args.split == "test",
        "fusion": prereg["dual_fusion"],
        "joint_basket_count": len(joint_groups),
        "joint_maximum_basket_size": max(map(len, joint_groups.values())),
        "candidate_budgets": report,
        "validation_gate": dual_gate(report) if args.split == "valid" else None,
        "artifact_sha256": {
            "semantic_predictions": sha256_file(args.semantic_predictions),
            "collaborative_predictions": sha256_file(args.collaborative_predictions),
            "unique_predictions": sha256_file(args.unique_predictions),
            "collaborative_mapping": sha256_file(args.collaborative_code_path),
        },
    }
    os.makedirs(args.output_dir, exist_ok=True)
    write_json(os.path.join(args.output_dir, f"{args.split}_dual_report.json"), result)
    save_per_sample(os.path.join(args.output_dir, f"{args.split}_dual_per_sample.npz"), per_sample)
    return result


if __name__ == "__main__":
    print(json.dumps(main(parse_args()), ensure_ascii=False, indent=2))
