"""Write an auditable per-seed Semantic Basket v1 gate decision."""

import argparse
import json
import os


def read_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def failed_boolean_checks(gate):
    return sorted(
        key for key, value in gate.items()
        if key != "passed" and value is False
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_root", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    unique_path = os.path.join(
        args.run_root, "unique", f"seed_{args.seed}", "valid_report.json"
    )
    zero_path = os.path.join(
        args.run_root, "d2_zero", f"seed_{args.seed}", "valid_report.json"
    )
    fine_path = os.path.join(
        args.run_root, "d2_finetune", f"seed_{args.seed}", "valid_report.json"
    )

    report = {
        "seed": args.seed,
        "decision_protocol": "preregistered Semantic Basket v1 gates",
        "reports": {
            "unique_validation": unique_path,
            "zero_shot_validation": zero_path,
            "finetune_validation": fine_path,
        },
    }
    if not os.path.exists(unique_path):
        report.update({"decision": "IN_PROGRESS", "stage": "unique_training"})
    else:
        unique = read_json(unique_path)
        unique_gate = unique["baseline_gate"]
        report["unique_baseline_gate"] = unique_gate
        if not unique_gate["passed"]:
            report.update({
                "decision": "NO_GO",
                "stage": "unique_baseline",
                "failed_checks": failed_boolean_checks(unique_gate),
                "next_action": "stop_before_d2",
            })
        elif not os.path.exists(zero_path):
            report.update({"decision": "IN_PROGRESS", "stage": "zero_shot"})
        else:
            zero = read_json(zero_path)
            zero_gate = zero["admission_gate"]
            diagnostics = zero["basket_size_groups"]["large_basket_diagnostics"]
            report["zero_shot_gate"] = zero_gate
            report["large_basket_diagnostics"] = diagnostics
            report["zero_shot_key_metrics"] = {
                "BasketHit@10": zero["fixed_topk"]["10"]["BasketHit"],
                "BasketNDCG@10": zero["fixed_topk"]["10"]["BasketNDCG"],
                "Top10CandidateSize": {
                    key: zero["fixed_topk"]["10"][key]
                    for key in (
                        "candidate_size_mean", "candidate_size_p95",
                        "candidate_size_max",
                    )
                },
                "CandidateBudgets": {
                    budget: zero["fixed_candidate_budget"][budget]
                    for budget in ("50", "100", "200")
                },
            }
            if not zero_gate["passed"]:
                failed = failed_boolean_checks(zero_gate)
                large_dependence = any(
                    key in failed for key in (
                        "dominance_at_most_2", "robustness_at_least_080"
                    )
                )
                report.update({
                    "decision": "NO_GO",
                    "stage": "zero_shot_admission",
                    "failed_checks": failed,
                    "next_action": (
                        "stop_v1_large_basket_dependence; do_not_run_finetune_"
                        "or_multiseed; do_not_enter_collaborative_branch"
                        if large_dependence else
                        "stop_v1; do_not_run_finetune_or_multiseed"
                    ),
                    "tokenizer_fallback_triggered": False,
                    "reason_tokenizer_fallback_not_triggered": (
                        "The preregistered K=64,L=2 branch is for insufficient "
                        "non-singleton coverage; this run instead failed the "
                        "large-basket dependence gates."
                    ),
                })
            elif not os.path.exists(fine_path):
                report.update({
                    "decision": "CONTINUE",
                    "stage": "ready_for_finetune",
                    "next_action": "run_d2_basket_history_finetune",
                })
            else:
                fine = read_json(fine_path)
                fine_gate = fine["validation_gate"]["checks"]
                report["finetune_validation_gate"] = fine_gate
                report.update({
                    "decision": "CONTINUE" if fine_gate["passed"] else "NO_GO",
                    "stage": "finetune_validation",
                    "failed_checks": failed_boolean_checks(fine_gate),
                    "next_action": (
                        "run_locked_test_then_multiseed_if_test_passes"
                        if fine_gate["passed"] else
                        "stop_v1_before_locked_test"
                    ),
                })

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
