"""Validation-only constrained beam-200 decode for a frozen two-token component."""

import argparse
import json
import os

import torch

from basket_v1 import (
    D2_BUDGET_BEAM,
    build_model,
    generate_rankings,
    make_dataset,
    make_loader,
    save_prediction_array,
    write_json,
)
from collaborative_basket_v1_4 import sha256_file


def parse_args():
    parser = argparse.ArgumentParser(description="Dual v1.4 component decode")
    parser.add_argument("--dataset_path", required=True)
    parser.add_argument("--code_path", required=True)
    parser.add_argument("--checkpoint_path", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--expected_code_sha256", required=True)
    parser.add_argument("--expected_checkpoint_sha256", required=True)
    parser.add_argument("--split", choices=["valid", "test"], default="valid")
    parser.add_argument("--allow_test", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--infer_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--max_len", type=int, default=20)
    parser.add_argument("--codebook_size", type=int, default=256)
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


def main(args):
    if args.split == "test" and not args.allow_test:
        raise ValueError("Test split is locked until seed-2025 dual validation Go.")
    if sha256_file(args.code_path) != args.expected_code_sha256:
        raise ValueError("Component SID mapping hash changed.")
    if sha256_file(args.checkpoint_path) != args.expected_checkpoint_sha256:
        raise ValueError("Component checkpoint hash changed.")
    device = torch.device(args.device)
    dataset = make_dataset(args, args.split, "evaluation", 2, 2)
    loader = make_loader(dataset, args.infer_size, False, args.num_workers)
    model = build_model(args, args.checkpoint_path).to(device)
    rankings, targets, target_uids, latency = generate_rankings(
        model, loader, dataset, device, D2_BUDGET_BEAM, True
    )
    output_path = os.path.join(args.output_dir, f"{args.split}_budget_predictions.npz")
    save_prediction_array(output_path, rankings, targets, target_uids)
    report = {
        "split": args.split,
        "beam": D2_BUDGET_BEAM,
        "sid_depth": 2,
        "constrained": True,
        "invalid_sid_count": 0,
        "sample_count": len(target_uids),
        "test_split_read": args.split == "test",
        "latency": latency,
        "artifact_sha256": sha256_file(output_path),
    }
    write_json(os.path.join(args.output_dir, f"{args.split}_decode_report.json"), report)
    return report


if __name__ == "__main__":
    print(json.dumps(main(parse_args()), ensure_ascii=False, indent=2))
