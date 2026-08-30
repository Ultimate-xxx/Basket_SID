"""Two-GPU DDP training for the fixed two-token Collaborative generator."""

import argparse
import json
import os

import numpy as np
import torch
import torch.distributed as dist
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from basket_metrics import evaluate_rankings, paired_bootstrap_difference
from basket_v1 import (
    D2_BUDGET_BEAM,
    TOPK_BEAM,
    TOPK_LIST,
    CANDIDATE_BUDGETS,
    build_model,
    generate_rankings,
    load_checkpoint,
    make_dataset,
    make_loader,
    model_config,
    save_per_sample,
    save_prediction_array,
    set_seed,
    static_baselines,
    unconstrained_invalid_report,
    write_json,
)
from collaborative_softcap_v1_6 import (
    EXPERIMENT,
    sha256_file,
    validate_preregistration,
)


def collate_batch(batch, pad_token=0):
    histories = torch.stack([
        torch.tensor([token for sid in row["history"] for token in sid], dtype=torch.long)
        for row in batch
    ])
    return {
        "history": histories,
        "target": torch.stack([
            torch.tensor(row["target"], dtype=torch.long) for row in batch
        ]),
        "target_item_id": torch.tensor([
            row["target_item_id"] for row in batch
        ], dtype=torch.long),
        "attention_mask": (histories != pad_token).long(),
    }


def distributed_context():
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        raise ValueError("Collaborative training must be launched with torchrun.")
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    return world_size, rank, torch.device(f"cuda:{local_rank}")


def unwrapped(model):
    return model.module if isinstance(model, DistributedDataParallel) else model


def verify_mapping(args):
    report_path = os.path.join(args.mapping_dir, "mapping_report.json")
    with open(report_path, "r", encoding="utf-8") as handle:
        report = json.load(handle)
    if not report["offline_gate"]["passed"]:
        raise ValueError("Collaborative mapping hard gates failed.")
    if report["maximum_basket_size"] > 16 or report["minimum_basket_size"] < 1:
        raise ValueError("Collaborative basket sizes violate soft-cap rules.")
    if report["uid_coverage"] != 1.0 or report["duplicate_uid_entries"]:
        raise ValueError("Collaborative UID mapping integrity failed.")
    expected = report["artifact_sha256"]["uid_to_collaborative_sid"]
    if sha256_file(args.code_path) != expected:
        raise ValueError("Collaborative SID differs from mapping report.")
    return report


def verify_initial_checkpoint(path, seed):
    if not path:
        raise ValueError("--initial_checkpoint is required.")
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, dict) or int(checkpoint.get("seed", -1)) != int(seed):
        raise ValueError("Collaborative generator must use the same-seed TIGER checkpoint.")
    config = checkpoint.get("model_config", {})
    if int(config.get("vocab_size", 0)) != 1025:
        raise ValueError("Initial TIGER checkpoint has the wrong vocabulary.")
    return sha256_file(path)


def save_checkpoint(model, args, epoch, ndcg, path, initial_sha):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "state_dict": unwrapped(model).state_dict(),
        "model_config": model_config(args),
        "epoch": int(epoch),
        "seed": int(args.seed),
        "validation_ndcg_at_10": float(ndcg),
        "selection_metric": "validation constrained BasketNDCG@10",
        "experiment": EXPERIMENT,
        "component": "Collaborative-only",
        "history_depth": 2,
        "target_depth": 2,
        "initial_tiger_checkpoint_sha256": initial_sha,
        "test_split_read": False,
    }, path)


def component_evaluation(args, model, device, split):
    if split == "test" and not args.allow_test:
        raise ValueError("Test split is locked; pass --allow_test only after all validation gates.")
    train_set = make_dataset(args, "train", "train", 2, 2)
    dataset = make_dataset(args, split, "evaluation", 2, 2)
    top_loader = make_loader(dataset, args.infer_size, False, args.num_workers)
    budget_loader = make_loader(
        dataset, args.candidate_infer_size, False, args.num_workers
    )
    top, targets, uids, top_latency = generate_rankings(
        model, top_loader, dataset, device, TOPK_BEAM, True
    )
    budget, budget_targets, budget_uids, budget_latency = generate_rankings(
        model, budget_loader, dataset, device, D2_BUDGET_BEAM, True
    )
    if not (np.array_equal(targets, budget_targets) and np.array_equal(uids, budget_uids)):
        raise AssertionError("Collaborative beam20 and beam200 samples are not aligned.")
    report, per_sample = evaluate_rankings(
        top, budget, targets, uids, dataset.code_to_items,
        TOPK_LIST, CANDIDATE_BUDGETS,
    )
    unconstrained, _, _, _ = generate_rankings(
        model, top_loader, dataset, device, TOPK_BEAM, False
    )
    baselines = static_baselines(train_set, dataset)
    popularity = baselines.pop("popularity_per_sample")
    report.update({
        "experiment": EXPERIMENT,
        "component": "Collaborative-only",
        "sid_depth": 2,
        "test_split_read": split == "test",
        "decode": {
            "topk_beam": TOPK_BEAM,
            "candidate_budget_beam": D2_BUDGET_BEAM,
            "constrained": True,
            "topk_latency": top_latency,
            "budget_latency": budget_latency,
            "unconstrained": unconstrained_invalid_report(
                unconstrained, dataset.code_to_items
            ),
        },
        "popularity_baseline": baselines,
        "BasketHit@10_vs_Popularity": paired_bootstrap_difference(
            per_sample["basket_hit_at_10"], popularity["basket_hit_at_10"]
        ),
        "BasketNDCG@10_vs_Popularity": paired_bootstrap_difference(
            per_sample["basket_ndcg_at_10"], popularity["basket_ndcg_at_10"]
        ),
    })
    os.makedirs(args.output_dir, exist_ok=True)
    write_json(os.path.join(args.output_dir, f"{split}_report.json"), report)
    save_per_sample(os.path.join(args.output_dir, f"{split}_per_sample.npz"), per_sample)
    save_prediction_array(
        os.path.join(args.output_dir, f"{split}_top20_predictions.npz"),
        top, targets, uids,
    )
    save_prediction_array(
        os.path.join(args.output_dir, f"{split}_beam200_predictions.npz"),
        budget, targets, uids,
    )
    return report


@torch.no_grad()
def validation_ndcg(model, dataset, args, device):
    loader = make_loader(dataset, args.infer_size, False, args.num_workers)
    rankings, targets, uids, _ = generate_rankings(
        model, loader, dataset, device, TOPK_BEAM, True
    )
    report, _ = evaluate_rankings(
        rankings, rankings, targets, uids, dataset.code_to_items, (10,), ()
    )
    return float(report["fixed_topk"]["10"]["BasketNDCG"]), report


def distributed_train_epoch(model, loader, optimizer, device, sampler, epoch):
    model.train()
    sampler.set_epoch(epoch)
    total = torch.zeros(2, dtype=torch.float64, device=device)
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        loss, _ = model(
            input_ids=batch["history"].to(device, non_blocking=True),
            attention_mask=batch["attention_mask"].to(device, non_blocking=True),
            labels=batch["target"].to(device, non_blocking=True),
        )
        if not torch.isfinite(loss):
            raise ValueError("Non-finite Collaborative generator loss.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += torch.tensor([float(loss.detach()), 1.0], device=device)
    dist.all_reduce(total, op=dist.ReduceOp.SUM)
    return float((total[0] / total[1]).cpu())


def broadcast_scalar(value, device, rank):
    tensor = torch.tensor(
        float(value) if rank == 0 else 0.0, dtype=torch.float64, device=device
    )
    dist.broadcast(tensor, src=0)
    return float(tensor.cpu())


def train(args, prereg, world_size, rank, device):
    settings = prereg["collaborative_generator"]
    if world_size != int(settings["world_size"]):
        raise ValueError("Collaborative generator requires exactly two DDP ranks.")
    if args.batch_size * world_size != int(settings["global_batch_size"]):
        raise ValueError("Per-rank batch size must produce global batch 256.")
    initial_sha = verify_initial_checkpoint(args.initial_checkpoint, args.seed)
    train_set = make_dataset(args, "train", "train", 2, 2)
    valid_set = make_dataset(args, "valid", "evaluation", 2, 2)
    sampler = DistributedSampler(
        train_set, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed
    )
    loader = DataLoader(
        train_set, batch_size=args.batch_size, sampler=sampler,
        num_workers=args.num_workers, collate_fn=collate_batch, pin_memory=True,
    )
    model = build_model(args, args.initial_checkpoint).to(device)
    model = DistributedDataParallel(model, device_ids=[device.index])
    optimizer = optim.AdamW(model.parameters(), lr=float(settings["learning_rate"]))
    checkpoint_path = os.path.join(args.output_dir, "best_model.pth")
    best, stale, history = -float("inf"), 0, []
    for epoch in range(1, int(settings["maximum_epochs"]) + 1):
        loss = distributed_train_epoch(model, loader, optimizer, device, sampler, epoch)
        validation, detail = None, None
        if epoch % int(settings["evaluate_every_epochs"]) == 0:
            if rank == 0:
                validation, detail = validation_ndcg(
                    unwrapped(model), valid_set, args, device
                )
            validation = broadcast_scalar(validation, device, rank)
            if validation > best:
                best, stale = validation, 0
                if rank == 0:
                    save_checkpoint(
                        model, args, epoch, validation, checkpoint_path, initial_sha
                    )
            else:
                stale += 1
        if rank == 0:
            row = {"epoch": epoch, "train_loss": loss}
            if detail is not None:
                row["validation"] = detail
            history.append(row)
            write_json(os.path.join(args.output_dir, "training_history.json"), history)
        if stale >= int(settings["early_stop_evaluations"]):
            break
    dist.barrier()
    dist.destroy_process_group()
    if rank != 0:
        return None
    if not os.path.exists(checkpoint_path):
        raise RuntimeError("No Collaborative checkpoint was selected.")
    final_model = build_model(args, checkpoint_path).to(device)
    report = component_evaluation(args, final_model, device, "valid")
    report["best_validation_ndcg_at_10"] = best
    write_json(os.path.join(args.output_dir, "valid_report.json"), report)
    return report


def smoke(args, world_size, rank, device):
    if world_size != 2:
        raise ValueError("CUDA smoke requires two DDP ranks.")
    verify_initial_checkpoint(args.initial_checkpoint, args.seed)
    train_set = make_dataset(args, "train", "train", 2, 2)
    sampler = DistributedSampler(train_set, world_size, rank, shuffle=True, seed=args.seed)
    loader = DataLoader(
        train_set, batch_size=args.batch_size, sampler=sampler,
        num_workers=args.num_workers, collate_fn=collate_batch,
    )
    model = DistributedDataParallel(
        build_model(args, args.initial_checkpoint).to(device), device_ids=[device.index]
    )
    optimizer = optim.AdamW(model.parameters(), lr=5e-5)
    batch = next(iter(loader))
    optimizer.zero_grad(set_to_none=True)
    loss, _ = model(
        input_ids=batch["history"].to(device),
        attention_mask=batch["attention_mask"].to(device),
        labels=batch["target"].to(device),
    )
    loss.backward()
    optimizer.step()
    value = broadcast_scalar(float(loss.detach()), device, rank)
    dist.barrier()
    dist.destroy_process_group()
    return None if rank else {
        "ddp_world_size": world_size,
        "one_batch_loss": value,
        "artifacts_written": False,
        "test_split_read": False,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Collaborative generator v1.6")
    parser.add_argument("--mode", choices=["smoke", "train", "evaluate"], required=True)
    parser.add_argument("--preregistration", required=True)
    parser.add_argument("--mapping_dir", required=True)
    parser.add_argument("--dataset_path", required=True)
    parser.add_argument("--code_path", required=True)
    parser.add_argument("--initial_checkpoint")
    parser.add_argument("--checkpoint_path")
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
    verify_mapping(args)
    os.makedirs(args.output_dir, exist_ok=True)
    if args.mode in ("smoke", "train"):
        world_size, rank, device = distributed_context()
        return smoke(args, world_size, rank, device) if args.mode == "smoke" else train(
            args, prereg, world_size, rank, device
        )
    if not args.checkpoint_path:
        raise ValueError("--checkpoint_path is required for evaluation.")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = build_model(args, args.checkpoint_path).to(device)
    return component_evaluation(args, model, device, args.split)


if __name__ == "__main__":
    result = main(parse_args())
    if result is not None:
        print(json.dumps(result, ensure_ascii=False, indent=2))
