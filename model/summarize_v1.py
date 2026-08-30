"""Aggregate the locked 2025/2026/2027 semantic-basket test reports."""

import argparse
import json
import os

import numpy as np


SEEDS = (2025, 2026, 2027)
BUDGETS = (50, 100, 200)


def read_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def stats(values):
    values = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    runs = {}
    for seed in SEEDS:
        unique = read_json(
            os.path.join(args.run_root, "unique", f"seed_{seed}", "test_report.json")
        )
        zero = read_json(
            os.path.join(args.run_root, "d2_zero", f"seed_{seed}", "test_report.json")
        )
        fine = read_json(
            os.path.join(args.run_root, "d2_finetune", f"seed_{seed}", "test_report.json")
        )
        runs[str(seed)] = {"unique": unique, "zero_shot": zero, "finetune": fine}

    aggregate = {}
    for budget in BUDGETS:
        key = f"Recall@CandidateBudget{budget}"
        aggregate[key] = {
            "zero_shot": stats([
                runs[str(seed)]["zero_shot"]["fixed_candidate_budget"][str(budget)][key]
                for seed in SEEDS
            ]),
            "finetune": stats([
                runs[str(seed)]["finetune"]["fixed_candidate_budget"][str(budget)][key]
                for seed in SEEDS
            ]),
            "retention_rho": stats([
                runs[str(seed)]["finetune"]["fixed_candidate_budget"][str(budget)]["retention_rho"]
                for seed in SEEDS
            ]),
        }
    aggregate["BasketHit@10"] = stats([
        runs[str(seed)]["finetune"]["fixed_topk"]["10"]["BasketHit"]
        for seed in SEEDS
    ])
    aggregate["BasketNDCG@10"] = stats([
        runs[str(seed)]["finetune"]["fixed_topk"]["10"]["BasketNDCG"]
        for seed in SEEDS
    ])
    all_pass = all(
        runs[str(seed)]["finetune"]["test_gate"]["checks"]["passed"]
        for seed in SEEDS
    )
    report = {
        "training_seeds": list(SEEDS),
        "all_seed_test_gates_passed": all_pass,
        "formal_decision": "GO" if all_pass else "NO_GO",
        "aggregate": aggregate,
        "per_seed_report_paths": {
            str(seed): {
                "unique": os.path.join("unique", f"seed_{seed}", "test_report.json"),
                "zero_shot": os.path.join("d2_zero", f"seed_{seed}", "test_report.json"),
                "finetune": os.path.join("d2_finetune", f"seed_{seed}", "test_report.json"),
            }
            for seed in SEEDS
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
