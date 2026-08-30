"""Aggregate validation or locked test results across generator seeds."""

import argparse
import json
import os

import numpy as np

from basket_metrics import paired_bootstrap_difference
from collaborative_softcap_v1_6 import EXPERIMENT, write_json
from tiger4_collab_fusion_v1_6 import aggregate_by_user


SEEDS = (2025, 2026, 2027)


def stats(values):
    values = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def main(args):
    if args.split == "test" and not args.allow_test:
        raise ValueError("Test summary is locked.")
    runs, recall_differences, ndcg_differences = {}, [], []
    reference_users = None
    union_recall, union_ndcg = [], []
    tiger_recall, tiger_ndcg = [], []
    for seed in SEEDS:
        directory = os.path.join(args.run_root, f"seed_{seed}", "fusion")
        with open(
            os.path.join(directory, f"{args.split}_fusion_report.json"),
            "r", encoding="utf-8",
        ) as handle:
            report = json.load(handle)
        with np.load(
            os.path.join(directory, f"{args.split}_fusion_per_sample.npz"),
            allow_pickle=False,
        ) as per_sample:
            recall_sample_difference = (
                per_sample["candidate_union_Recall@10"]
                - per_sample["tiger4_Recall@10"]
            )
            ndcg_sample_difference = (
                per_sample["candidate_union_NDCG@10"]
                - per_sample["tiger4_NDCG@10"]
            )
            users, recall_difference = aggregate_by_user(
                recall_sample_difference, per_sample["user_id"]
            )
            ndcg_users, ndcg_difference = aggregate_by_user(
                ndcg_sample_difference, per_sample["user_id"]
            )
        if not np.array_equal(users, ndcg_users):
            raise AssertionError("Recall and NDCG user arrays differ.")
        if reference_users is None:
            reference_users = users
        elif not np.array_equal(reference_users, users):
            raise AssertionError("Training seeds do not contain the same evaluation users.")
        recall_differences.append(recall_difference)
        ndcg_differences.append(ndcg_difference)
        union_recall.append(report["metrics"]["candidate_union"]["Recall@10"])
        union_ndcg.append(report["metrics"]["candidate_union"]["NDCG@10"])
        tiger_recall.append(report["metrics"]["tiger4"]["Recall@10"])
        tiger_ndcg.append(report["metrics"]["tiger4"]["NDCG@10"])
        runs[str(seed)] = {
            "candidate_union": report["metrics"]["candidate_union"],
            "tiger4": report["metrics"]["tiger4"],
            "recall10_difference": float(recall_difference.mean()),
            "ndcg10_difference": float(ndcg_difference.mean()),
        }
    recall_pooled = np.stack(recall_differences).mean(axis=0)
    ndcg_pooled = np.stack(ndcg_differences).mean(axis=0)
    aggregate = {
        "experiment": EXPERIMENT,
        "split": args.split,
        "runs": runs,
        "summary": {
            "candidate_union_Recall@10": stats(union_recall),
            "candidate_union_NDCG@10": stats(union_ndcg),
            "tiger4_Recall@10": stats(tiger_recall),
            "tiger4_NDCG@10": stats(tiger_ndcg),
        },
        "pooled_paired_bootstrap": {
            "Recall@10": paired_bootstrap_difference(
                recall_pooled, np.zeros_like(recall_pooled)
            ),
            "NDCG@10": paired_bootstrap_difference(
                ndcg_pooled, np.zeros_like(ndcg_pooled)
            ),
        },
        "test_split_read": args.split == "test",
    }
    if args.split == "valid":
        gate = {
            "all_seed_recall10_directions_positive": all(
                value.mean() > 0 for value in recall_differences
            ),
            "all_seed_ndcg10_directions_positive": all(
                value.mean() > 0 for value in ndcg_differences
            ),
            "aggregate_recall10_significant": aggregate[
                "pooled_paired_bootstrap"
            ]["Recall@10"]["significant"],
            "aggregate_ndcg10_significant": aggregate[
                "pooled_paired_bootstrap"
            ]["NDCG@10"]["significant"],
            "test_split_unread": True,
        }
        gate["passed"] = all(gate.values())
        aggregate["multiseed_validation_gate"] = gate
    os.makedirs(args.output_dir, exist_ok=True)
    write_json(
        os.path.join(args.output_dir, f"{args.split}_multiseed_summary.json"),
        aggregate,
    )
    return aggregate


def parse_args():
    parser = argparse.ArgumentParser(description="v1.6 multi-seed summary")
    parser.add_argument("--run_root", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--split", choices=["valid", "test"], required=True)
    parser.add_argument("--allow_test", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(main(parse_args()), ensure_ascii=False, indent=2))
