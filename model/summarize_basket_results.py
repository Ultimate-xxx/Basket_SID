"""Combine offline, basket, and unique-SID reports into one fair comparison."""

import argparse
import json
import os


def read_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def compact_generator_report(report):
    constrained = report["constrained"]
    return {
        "experiment": report["experiment"],
        "history_sid_depth": report["history_sid_depth"],
        "target_sid_depth": report["target_sid_depth"],
        "unconstrained_invalid_sid_rate": report["unconstrained"][
            "unconstrained_or_observed_invalid_sid_rate"
        ],
        "constrained_invalid_sid_rate": constrained[
            "unconstrained_or_observed_invalid_sid_rate"
        ],
        "fixed_basket_count": constrained["fixed_basket_count"],
        "fixed_candidate_budget": constrained["fixed_candidate_budget"],
    }


def main():
    parser = argparse.ArgumentParser(description="Summarize basket experiments.")
    parser.add_argument("--offline_stats", required=True)
    parser.add_argument("--unique_baseline", required=True)
    parser.add_argument("--zero_shot", required=True)
    parser.add_argument("--finetune")
    parser.add_argument("--output_file", required=True)
    args = parser.parse_args()

    offline = read_json(args.offline_stats)
    unique = read_json(args.unique_baseline)
    zero_shot = read_json(args.zero_shot)
    report = {
        "scope": "first-version single-route d2 semantic SID baskets",
        "offline_gate_passed": offline.get(
            "eligible_for_generator_experiments", False
        ),
        "basket_statistics": {
            key: offline[key]
            for key in [
                "number_of_items",
                "number_of_active_baskets",
                "mean_basket_size",
                "median_basket_size",
                "item_level_singleton_rate",
                "giant_basket_item_ratio",
                "effective_basket_count",
                "basket_size_gini",
            ]
        },
        "unique_sid_baseline": compact_generator_report(unique),
        "privileged_history_zero_shot": compact_generator_report(zero_shot),
    }
    if args.finetune:
        report["true_d2_basket_history_finetune"] = compact_generator_report(
            read_json(args.finetune)
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)
    with open(args.output_file, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
