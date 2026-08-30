"""DDP fine-tuning and validation for the frozen Collaborative SID mapping."""

import argparse
import json
import os

import torch
import torch.distributed as dist
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler

from basket_v1 import (
    build_model,
    evaluate_basket_model,
    make_dataset,
    model_config,
    save_per_sample,
    set_seed,
    validate_checkpoint,
    write_json,
)
from collaborative_basket_v1_4 import (
    EXPERIMENT,
    sha256_file,
    validate_preregistration,
)
from dataloader import GenRecDataLoader
from local_kmeans_train_v1_3 import (
    broadcast_scalar,
    collate_batch,
    distributed_context,
    distributed_train_epoch,
    one_batch_ddp_step,
    smoke_decode,
    unwrapped,
)


def verify_training_inputs(args, prereg):
    if args.split == "test" and not args.allow_test:
        raise ValueError("Test split is locked; seed-2025 dual validation must Go first.")
    report_path = os.path.join(args.mapping_dir, "mapping_report.json")
    with open(report_path, "r", encoding="utf-8") as handle:
        report = json.load(handle)
    if not report["offline_gate"]["passed"]:
        raise ValueError("Collaborative offline mapping gate failed.")
    if report["maximum_basket_size"] > 16:
        raise ValueError("A Collaborative basket exceeds size 16.")
    if report["uid_coverage"] != 1.0 or report["duplicate_uid_entries"] != 0:
        raise ValueError("Collaborative UID mapping integrity failed.")
    expected = report["artifact_sha256"]["uid_to_collaborative_sid"]
    if sha256_file(args.code_path) != expected:
        raise ValueError("Collaborative SID artifact differs from its report.")
    frozen = prereg["frozen_inputs"]
    if args.seed == 2025:
        if args.mode in ("smoke", "train") and (
            not args.initial_checkpoint
            or sha256_file(args.initial_checkpoint)
            != frozen["unique_checkpoint_seed_2025_sha256"]
        ):
            raise ValueError("Seed-2025 unique checkpoint hash changed.")
        if args.split == "valid" and sha256_file(args.unique_budget_predictions) != frozen[
            "unique_validation_predictions_seed_2025_sha256"
        ]:
            raise ValueError("Seed-2025 unique validation predictions changed.")
    return report


def save_checkpoint(model, args, epoch, ndcg, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "state_dict": unwrapped(model).state_dict(),
        "model_config": model_config(args),
        "epoch": int(epoch),
        "seed": int(args.seed),
        "validation_ndcg_at_10": float(ndcg),
        "selection_metric": "validation constrained BasketNDCG@10",
        "experiment": EXPERIMENT,
        "component": "Collaborative generator",
        "history_depth": 2,
        "target_depth": 2,
        "test_split_read": False,
    }, path)


def collaborative_gate(report):
    top10 = report["fixed_topk"]["10"]
    checks = {
        "hit10_above_popularity_significant": report[
            "BasketHit@10_vs_Popularity"
        ]["significant"],
        "ndcg10_above_popularity_significant": report[
            "BasketNDCG@10_vs_Popularity"
        ]["significant"],
        "top10_candidate_mean_at_most_200": top10["candidate_size_mean"] <= 200,
        "top10_candidate_p95_at_most_500": top10["candidate_size_p95"] <= 500,
        "top10_candidate_max_at_most_1000": top10["candidate_size_max"] <= 1000,
        "constrained_invalid_zero": report["observed_invalid_sid_rate"] == 0,
        "uid_mapping_integrity": report["uid_mapping_integrity"]["passed"],
    }
    return {
        "component_checks": checks,
        "component_ready_for_dual_fusion": all(checks.values()),
        "formal_go_is_decided_only_by_dual_validation": True,
    }


def evaluate(args, model, device, split):
    report, per_sample = evaluate_basket_model(args, model, device, split, 2)
    report["experiment"] = EXPERIMENT
    report["component"] = "Collaborative generator"
    report["score_calibration"] = None
    report["sid_depth"] = 2
    report["validation_gate"] = collaborative_gate(report)
    report["test_split_read"] = split == "test"
    write_json(os.path.join(args.output_dir, f"{split}_report.json"), report)
    save_per_sample(os.path.join(args.output_dir, f"{split}_per_sample.npz"), per_sample)
    return report


def train(args, prereg, world_size, rank, device):
    frozen = prereg["collaborative_generator"]
    if world_size != int(frozen["world_size"]):
        raise ValueError("Collaborative training must use two DDP processes.")
    if args.batch_size * world_size != int(frozen["global_batch_size"]):
        raise ValueError("Per-GPU batch size does not produce global batch 256.")
    train_set = make_dataset(args, "train", "train", 2, 2)
    valid_set = make_dataset(args, "valid", "evaluation", 2, 2)
    sampler = DistributedSampler(
        train_set, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed
    )
    loader = torch.utils.data.DataLoader(
        train_set, batch_size=args.batch_size, sampler=sampler,
        num_workers=args.num_workers, collate_fn=collate_batch,
        pin_memory=True,
    )
    model = build_model(args, args.initial_checkpoint).to(device)
    model = DistributedDataParallel(model, device_ids=[device.index])
    optimizer = optim.AdamW(model.parameters(), lr=float(frozen["learning_rate"]))
    checkpoint_path = os.path.join(args.output_dir, "best_model.pth")
    best, stale, history = -float("inf"), 0, []
    for epoch in range(1, int(frozen["maximum_epochs"]) + 1):
        loss = distributed_train_epoch(model, loader, optimizer, device, sampler, epoch)
        ndcg, validation = None, None
        if epoch % int(frozen["evaluate_every_epochs"]) == 0:
            if rank == 0:
                ndcg, validation, _ = validate_checkpoint(
                    unwrapped(model), valid_set, args, device
                )
            ndcg = broadcast_scalar(ndcg, device, rank)
            if ndcg > best:
                best, stale = ndcg, 0
                if rank == 0:
                    save_checkpoint(model, args, epoch, ndcg, checkpoint_path)
            else:
                stale += 1
        if rank == 0:
            row = {"epoch": epoch, "train_loss": loss}
            if validation is not None:
                row["validation"] = validation
            history.append(row)
            write_json(os.path.join(args.output_dir, "training_history.json"), history)
        if stale >= int(frozen["early_stop_evaluations"]):
            break
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    if rank != 0:
        return None
    if not os.path.exists(checkpoint_path):
        raise RuntimeError("No Collaborative checkpoint was selected.")
    final_model = build_model(args, checkpoint_path).to(device)
    report = evaluate(args, final_model, device, "valid")
    report["best_validation_ndcg_at_10"] = best
    write_json(os.path.join(args.output_dir, "valid_report.json"), report)
    return report


def smoke(args, prereg, world_size, rank, device):
    if world_size != 2:
        raise ValueError("The Collaborative CUDA smoke requires two DDP processes.")
    train_set = make_dataset(args, "train", "train", 2, 2)
    sampler = DistributedSampler(
        train_set, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed
    )
    loader = torch.utils.data.DataLoader(
        train_set, batch_size=args.batch_size, sampler=sampler,
        num_workers=args.num_workers, collate_fn=collate_batch,
        pin_memory=True,
    )
    model = build_model(args, args.initial_checkpoint).to(device)
    model = DistributedDataParallel(model, device_ids=[device.index])
    optimizer = optim.AdamW(model.parameters(), lr=5e-5)
    loss = one_batch_ddp_step(model, loader, optimizer, device)
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    if rank != 0:
        return None
    valid = make_dataset(args, "valid", "evaluation", 2, 2)
    base = unwrapped(model).eval()
    return {
        "ddp_world_size": world_size,
        "one_batch_loss": loss,
        "collaborative_beam20": smoke_decode(base, valid, device, 20),
        "collaborative_beam200": smoke_decode(base, valid, device, 200),
        "artifacts_written": False,
        "test_split_read": False,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Collaborative generator v1.4")
    parser.add_argument("--mode", choices=["smoke", "train", "evaluate"], required=True)
    parser.add_argument("--preregistration", required=True)
    parser.add_argument("--mapping_dir", required=True)
    parser.add_argument("--dataset_path", required=True)
    parser.add_argument("--code_path", required=True)
    parser.add_argument("--unique_code_path", required=True)
    parser.add_argument("--initial_checkpoint")
    parser.add_argument("--checkpoint_path")
    parser.add_argument("--unique_budget_predictions", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--split", choices=["valid", "test"], default="valid")
    parser.add_argument("--allow_test", action="store_true")
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--max_len", type=int, default=20)
    parser.add_argument("--codebook_size", type=int, default=256)
    parser.add_argument("--infer_size", type=int, default=96)
    parser.add_argument("--candidate_infer_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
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
    set_seed(args.seed)
    prereg = validate_preregistration(args.preregistration)
    os.makedirs(args.output_dir, exist_ok=True)
    verify_training_inputs(args, prereg)
    if args.mode in ("smoke", "train"):
        if not args.initial_checkpoint:
            raise ValueError("--initial_checkpoint is required for training.")
        world_size, rank, _, device = distributed_context()
        if args.mode == "smoke":
            return smoke(args, prereg, world_size, rank, device)
        return train(args, prereg, world_size, rank, device)
    if not args.checkpoint_path:
        raise ValueError("--checkpoint_path is required for evaluation.")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = build_model(args, args.checkpoint_path).to(device)
    return evaluate(args, model, device, args.split)


if __name__ == "__main__":
    result = main(parse_args())
    if result is not None:
        print(json.dumps(result, ensure_ascii=False, indent=2))
