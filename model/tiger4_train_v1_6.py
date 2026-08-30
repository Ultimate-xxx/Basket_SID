"""Explicit train/valid/test entrypoint for the four-token TIGER baseline."""

import argparse
import json
import os

import torch

from basket_v1 import (
    build_model,
    run_evaluate_unique,
    run_train_unique,
    set_seed,
)
from collaborative_softcap_v1_6 import EXPERIMENT, sha256_file, write_json


def parse_args():
    parser = argparse.ArgumentParser(description="Four-token TIGER v1.6 baseline")
    parser.add_argument("--mode", choices=["train", "evaluate"], required=True)
    parser.add_argument("--dataset_path", required=True)
    parser.add_argument("--code_path", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--checkpoint_path")
    parser.add_argument("--split", choices=["valid", "test"], default="valid")
    parser.add_argument("--allow_test", action="store_true")
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max_len", type=int, default=20)
    parser.add_argument("--codebook_size", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--infer_size", type=int, default=96)
    parser.add_argument("--candidate_infer_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--unique_epochs", type=int, default=200)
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
        raise ValueError("Test split is locked; pass --allow_test only after validation gates.")
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if args.mode == "train":
        result = run_train_unique(args, device)
        checkpoint = result["checkpoint"]
        manifest = {
            "experiment": EXPERIMENT,
            "component": "Semantic-only four-token TIGER",
            "seed": args.seed,
            "selection_metric": "validation constrained NDCG@10",
            "checkpoint": checkpoint,
            "checkpoint_sha256": sha256_file(checkpoint),
            "unique_sid_sha256": sha256_file(args.code_path),
            "train_split_sha256": sha256_file(os.path.join(args.dataset_path, "train.parquet")),
            "valid_split_sha256": sha256_file(os.path.join(args.dataset_path, "valid.parquet")),
            "test_split_read": False,
        }
        write_json(os.path.join(args.output_dir, "manifest.json"), manifest)
        result["manifest"] = manifest
        return result
    if not args.checkpoint_path:
        raise ValueError("--checkpoint_path is required for evaluation.")
    model = build_model(args, args.checkpoint_path).to(device)
    report = run_evaluate_unique(args, device, model=model, split=args.split)
    report["experiment"] = EXPERIMENT
    report["component"] = "Semantic-only four-token TIGER"
    report["test_split_read"] = args.split == "test"
    write_json(os.path.join(args.output_dir, f"{args.split}_report.json"), report)
    return report


if __name__ == "__main__":
    print(json.dumps(main(parse_args()), ensure_ascii=False, indent=2))
