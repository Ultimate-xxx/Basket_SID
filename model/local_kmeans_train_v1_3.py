"""Direct DDP fine-tuning and evaluation for fixed-depth LocalRQ2 baskets."""

import argparse
import json
import os

import numpy as np
import torch
import torch.distributed as dist
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler
from transformers import LogitsProcessorList

from basket_metrics import paired_bootstrap_difference
from basket_v1 import (
    CANDIDATE_BUDGETS,
    build_model,
    evaluate_basket_model,
    make_dataset,
    model_config,
    save_per_sample,
    set_seed,
    validate_checkpoint,
    write_json,
)
from dataloader import GenRecDataLoader
from dataset import GenRecDataset
from local_kmeans_v1_3 import sha256_file, validate_preregistration
from semantic_basket import SemanticIDLogitsProcessor, SemanticIDTrie


def distributed_context():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return world_size, rank, local_rank, device


def verify_training_inputs(args, prereg):
    if args.split == "test" and not args.allow_test:
        raise ValueError("Test split is locked; pass --allow_test only after validation Go.")
    mapping_report = os.path.join(args.mapping_dir, "mapping_report.json")
    with open(mapping_report, "r", encoding="utf-8") as handle:
        mapping = json.load(handle)
    if not mapping["offline_gate"]["passed"]:
        raise ValueError("Local K-Means offline gate failed; training is blocked.")
    if mapping["maximum_basket_size"] > 16:
        raise ValueError("Local mapping contains a basket larger than 16.")
    if mapping["uid_coverage"] != 1.0 or mapping["duplicate_uid_entries"] != 0:
        raise ValueError("Local mapping UID integrity failed.")
    if sha256_file(args.code_path) != mapping["artifact_sha256"]["uid_to_local_sid"]:
        raise ValueError("Local SID code artifact differs from the offline report.")
    if args.seed == 2025:
        frozen = prereg["frozen_inputs"]
        if args.mode in ("smoke", "train") and (
            not args.initial_checkpoint
            or sha256_file(args.initial_checkpoint)
            != frozen["unique_checkpoint_seed_2025_sha256"]
        ):
            raise ValueError("Seed-2025 unique checkpoint hash changed.")
        if sha256_file(args.unique_budget_predictions) != frozen[
            "unique_validation_predictions_seed_2025_sha256"
        ] and args.split == "valid":
            raise ValueError("Seed-2025 validation baseline predictions changed.")
    return mapping


def unwrapped(model):
    return model.module if isinstance(model, DistributedDataParallel) else model


def save_local_checkpoint(model, args, epoch, ndcg, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "state_dict": unwrapped(model).state_dict(),
        "model_config": model_config(args),
        "epoch": int(epoch),
        "seed": int(args.seed),
        "validation_ndcg_at_10": float(ndcg),
        "selection_metric": "validation constrained BasketNDCG@10",
        "experiment": "d2_local_kmeans_v1.3",
        "history_depth": 2,
        "target_depth": 2,
        "test_split_read": False,
    }, path)


def distributed_train_epoch(model, loader, optimizer, device, sampler, epoch):
    model.train()
    sampler.set_epoch(epoch)
    loss_sum = torch.zeros(1, dtype=torch.float64, device=device)
    batch_count = torch.zeros(1, dtype=torch.float64, device=device)
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        loss, _ = model(
            input_ids=batch["history"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            labels=batch["target"].to(device),
        )
        if not torch.isfinite(loss):
            raise ValueError(f"Non-finite loss at epoch {epoch}.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        loss_sum += loss.detach().double()
        batch_count += 1
    if dist.is_initialized():
        dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(batch_count, op=dist.ReduceOp.SUM)
    return float((loss_sum / batch_count).item())


def one_batch_ddp_step(model, loader, optimizer, device):
    model.train()
    batch = next(iter(loader))
    optimizer.zero_grad(set_to_none=True)
    loss, _ = model(
        input_ids=batch["history"].to(device),
        attention_mask=batch["attention_mask"].to(device),
        labels=batch["target"].to(device),
    )
    loss.backward()
    optimizer.step()
    value = loss.detach().double()
    if dist.is_initialized():
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
        value /= dist.get_world_size()
    return float(value.item())


def broadcast_scalar(value, device, rank):
    tensor = torch.tensor(
        [0.0 if value is None else value], dtype=torch.float64, device=device
    )
    if dist.is_initialized():
        dist.broadcast(tensor, src=0)
    return float(tensor.item())


def collate_batch(batch):
    return GenRecDataLoader.collate_fn(None, batch)


@torch.no_grad()
def smoke_decode(model, dataset, device, beams):
    batch = collate_batch([dataset[0]])
    trie = SemanticIDTrie(
        dataset.code_to_items.keys(), sid_depth=dataset.target_sid_depth,
        decoder_start_token_id=0, eos_token_id=0,
    )
    processors = LogitsProcessorList([SemanticIDLogitsProcessor(trie)])
    output = model.generate(
        input_ids=batch["history"].to(device),
        attention_mask=batch["attention_mask"].to(device),
        num_beams=beams,
        num_return_sequences=beams,
        sid_depth=dataset.target_sid_depth,
        logits_processor=processors,
    )
    expected = dataset.target_sid_depth + 1
    if output.shape != (beams, expected):
        raise AssertionError(f"Smoke decode shape mismatch: {output.shape}.")
    decoded = output[:, 1:].cpu().numpy()
    if any(tuple(int(token) for token in row) not in dataset.code_to_items for row in decoded):
        raise AssertionError("Constrained smoke decode emitted an invalid SID.")
    return {"beam": beams, "decoder_length": expected, "invalid": 0}


def local_validation_gate(report, per_sample):
    rho = {
        budget: report["fixed_candidate_budget"][str(budget)]["retention_rho"]
        for budget in CANDIDATE_BUDGETS
    }
    top10 = report["fixed_topk"]["10"]
    diagnostics = report["basket_size_groups"]["large_basket_diagnostics"]
    tiger_differences = {
        str(budget): paired_bootstrap_difference(
            per_sample[f"Recall@CandidateBudget{budget}"],
            per_sample[f"MatchedTIGER@CandidateBudget{budget}"],
        )
        for budget in CANDIDATE_BUDGETS
    }
    reduction100 = report["fixed_candidate_budget"]["100"][
        "sid_sequence_reduction_vs_unique_mean"
    ]
    significant_gain = any(value["significant"] for value in tiger_differences.values())
    efficiency_retention = any(
        rho[budget] is not None and rho[budget] >= 0.95
        for budget in CANDIDATE_BUDGETS
    ) and reduction100 >= 0.25
    base = {
        "rho100_at_least_090": rho[100] is not None and rho[100] >= 0.90,
        "two_rhos_at_least_085": sum(
            value is not None and value >= 0.85 for value in rho.values()
        ) >= 2,
        "all_rhos_at_least_080": all(
            value is not None and value >= 0.80 for value in rho.values()
        ),
        "top10_mean_at_most_200": top10["candidate_size_mean"] <= 200,
        "top10_p95_at_most_500": top10["candidate_size_p95"] <= 500,
        "top10_max_at_most_1000": top10["candidate_size_max"] <= 1000,
        "hit10_above_popularity_significant": report[
            "BasketHit@10_vs_Popularity"
        ]["significant"],
        "ndcg10_above_popularity_significant": report[
            "BasketNDCG@10_vs_Popularity"
        ]["significant"],
        "size_2_to_8_above_popularity_significant": diagnostics[
            "size_2_to_8_vs_popularity"
        ] is not None and diagnostics["size_2_to_8_vs_popularity"]["significant"],
        "constrained_invalid_zero": report["observed_invalid_sid_rate"] == 0,
        "uid_mapping_integrity": report["uid_mapping_integrity"]["passed"],
    }
    final = {
        "significant_recall_gain_at_any_budget": significant_gain,
        "efficiency_retention_branch": efficiency_retention,
        "depth_reduced_from_four_to_two": True,
        "candidate_budget100_sid_reduction_at_least_025": reduction100 >= 0.25,
    }
    return {
        "base_checks": base,
        "base_passed": all(base.values()),
        "final_go_checks": final,
        "FT_minus_matched_TIGER": tiger_differences,
        "rho": {str(key): value for key, value in rho.items()},
        "dominance_descriptive_only": diagnostics["Dominance"],
        "robustness_descriptive_only": diagnostics[
            "Robustness_remove_size_gt_16"
        ],
        "passed": all(base.values()) and (significant_gain or efficiency_retention),
    }


def evaluate(args, model, device, split):
    report, per_sample = evaluate_basket_model(args, model, device, split, 2)
    report["experiment"] = "d2_local_kmeans_v1.3 direct fine-tune"
    report["score_calibration"] = None
    report["sid_depth"] = 2
    report["validation_gate"] = local_validation_gate(report, per_sample)
    report["test_split_read"] = split == "test"
    write_json(os.path.join(args.output_dir, f"{split}_report.json"), report)
    save_per_sample(os.path.join(args.output_dir, f"{split}_per_sample.npz"), per_sample)
    return report


def train(args, prereg, world_size, rank, device):
    if world_size != int(prereg["training"]["world_size"]):
        raise ValueError("Training must use the preregistered two-process DDP world size.")
    if args.batch_size * world_size != int(prereg["training"]["global_batch_size"]):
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
    optimizer = optim.AdamW(model.parameters(), lr=5e-5)
    checkpoint_path = os.path.join(args.output_dir, "best_model.pth")
    best, stale, history = -float("inf"), 0, []
    for epoch in range(1, 31):
        loss = distributed_train_epoch(model, loader, optimizer, device, sampler, epoch)
        ndcg = None
        validation = None
        if epoch % 5 == 0:
            if rank == 0:
                ndcg, validation, _ = validate_checkpoint(
                    unwrapped(model), valid_set, args, device
                )
            ndcg = broadcast_scalar(ndcg, device, rank)
            if ndcg > best:
                best, stale = ndcg, 0
                if rank == 0:
                    save_local_checkpoint(model, args, epoch, ndcg, checkpoint_path)
            else:
                stale += 1
        if rank == 0:
            row = {"epoch": epoch, "train_loss": loss}
            if validation is not None:
                row["validation"] = validation
            history.append(row)
            write_json(os.path.join(args.output_dir, "training_history.json"), history)
        if stale >= 3:
            break
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    if rank != 0:
        return None
    if not os.path.exists(checkpoint_path):
        raise RuntimeError("No LocalRQ2 checkpoint was selected.")
    final_model = build_model(args, checkpoint_path).to(device)
    report = evaluate(args, final_model, device, "valid")
    report["best_validation_ndcg_at_10"] = best
    write_json(os.path.join(args.output_dir, "valid_report.json"), report)
    return report


def smoke(args, prereg, world_size, rank, device):
    if world_size != 2:
        raise ValueError("The CUDA smoke test requires two DDP processes.")
    train_set = make_dataset(args, "train", "train", 2, 2)
    sampler = DistributedSampler(
        train_set, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed
    )
    loader = torch.utils.data.DataLoader(
        train_set, batch_size=args.batch_size, sampler=sampler,
        num_workers=args.num_workers, collate_fn=collate_batch, pin_memory=True,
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
    local_valid = make_dataset(args, "valid", "evaluation", 2, 2)
    unique_valid = GenRecDataset(
        dataset_path=os.path.join(args.dataset_path, "valid.parquet"),
        code_path=prereg["frozen_inputs"]["rq_codes"],
        mode="evaluation", max_len=args.max_len,
        codebook_size=args.codebook_size,
        history_sid_depth=4, target_sid_depth=4,
    )
    base_model = unwrapped(model)
    base_model.eval()
    return {
        "ddp_world_size": world_size,
        "one_batch_loss": loss,
        "local_beam20": smoke_decode(base_model, local_valid, device, 20),
        "local_beam200": smoke_decode(base_model, local_valid, device, 200),
        "unique_beam260": smoke_decode(base_model, unique_valid, device, 260),
        "artifacts_written": False,
        "test_split_read": False,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="LocalRQ2 direct fine-tuning")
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
