"""Run privileged-history zero-shot and true basket-history TIGER experiments."""

import argparse
import json
import logging
import os
import random
from collections import Counter

import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm

from dataloader import GenRecDataLoader
from dataset import GenRecDataset
from main import TIGER
from semantic_basket import SemanticIDTrie


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def model_config(args):
    return {
        "num_layers": args.num_layers,
        "num_decoder_layers": args.num_decoder_layers,
        "d_model": args.d_model,
        "d_ff": args.d_ff,
        "num_heads": args.num_heads,
        "d_kv": args.d_kv,
        "dropout_rate": args.dropout_rate,
        "vocab_size": args.vocab_size,
        "pad_token_id": args.pad_token_id,
        "eos_token_id": args.eos_token_id,
        "feed_forward_proj": args.feed_forward_proj,
    }


def load_checkpoint(model, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint
    if not isinstance(state_dict, dict):
        raise ValueError(f"Unsupported checkpoint format: {checkpoint_path}")
    if state_dict and all(key.startswith("module.") for key in state_dict):
        state_dict = {key[len("module."):]: value for key, value in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)


def save_checkpoint(model, args, epoch, metric, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "model_config": model_config(args),
        "history_sid_depth": args.history_sid_depth,
        "target_sid_depth": args.target_sid_depth,
        "epoch": epoch,
        "validation_basket_ndcg_at_10": metric,
    }, path)


def _deduplicated_sids(ranking):
    seen = set()
    result = []
    for sid in ranking:
        sid = tuple(int(token) for token in sid)
        if sid not in seen:
            seen.add(sid)
            result.append(sid)
    return result


class RankingMetrics:
    def __init__(self, topk_list, candidate_budgets, sid_to_uids):
        self.topk_list = sorted(set(topk_list))
        self.candidate_budgets = sorted(set(candidate_budgets))
        self.sid_to_uids = sid_to_uids
        self.samples = 0
        self.invalid_predictions = 0
        self.total_predictions = 0
        self.duplicate_predictions = 0
        self.basket_hits = {k: 0 for k in self.topk_list}
        self.basket_ndcg = {k: 0.0 for k in self.topk_list}
        self.candidate_sizes = {k: [] for k in self.topk_list}
        self.budget_hits = {budget: 0 for budget in self.candidate_budgets}
        self.budget_sizes = {budget: [] for budget in self.candidate_budgets}
        self.budget_overflows = {budget: 0 for budget in self.candidate_budgets}
        self.budget_exhausted = {budget: 0 for budget in self.candidate_budgets}

    def update(self, ranking, target_sid, target_item_id):
        ranking = [tuple(int(token) for token in sid) for sid in ranking]
        unique_ranking = _deduplicated_sids(ranking)
        self.duplicate_predictions += len(ranking) - len(unique_ranking)
        self.total_predictions += len(ranking)
        self.invalid_predictions += sum(
            sid not in self.sid_to_uids for sid in ranking
        )
        self.samples += 1

        for k in self.topk_list:
            topk = unique_ranking[:k]
            rank = next(
                (position + 1 for position, sid in enumerate(topk) if sid == target_sid),
                None,
            )
            if rank is not None:
                self.basket_hits[k] += 1
                self.basket_ndcg[k] += 1.0 / np.log2(rank + 1)

            expanded = set()
            for sid in topk:
                expanded.update(self.sid_to_uids.get(sid, []))
            uid_hit = target_item_id in expanded
            basket_hit = rank is not None
            if uid_hit != basket_hit:
                raise AssertionError(
                    "BasketHit and expanded UID hit differ; check UID/SID mappings."
                )
            self.candidate_sizes[k].append(len(expanded))

        for budget in self.candidate_budgets:
            expanded = set()
            overflow = False
            for sid in unique_ranking:
                members = self.sid_to_uids.get(sid)
                if not members:
                    continue
                candidate = expanded.union(members)
                if len(candidate) > budget:
                    if not expanded:
                        expanded = candidate
                        overflow = True
                    break
                expanded = candidate
                if len(expanded) == budget:
                    break
            if len(expanded) < budget:
                self.budget_exhausted[budget] += 1
            if overflow:
                self.budget_overflows[budget] += 1
            if target_item_id in expanded:
                self.budget_hits[budget] += 1
            self.budget_sizes[budget].append(len(expanded))

    def result(self):
        if self.samples == 0:
            raise ValueError("No evaluation samples were processed.")
        report = {
            "number_of_samples": self.samples,
            "unconstrained_or_observed_invalid_sid_rate": (
                self.invalid_predictions / max(1, self.total_predictions)
            ),
            "duplicate_sequence_rate": (
                self.duplicate_predictions / max(1, self.total_predictions)
            ),
            "fixed_basket_count": {},
            "fixed_candidate_budget": {},
        }
        for k in self.topk_list:
            sizes = np.asarray(self.candidate_sizes[k], dtype=np.float64)
            report["fixed_basket_count"][str(k)] = {
                "basket_hit": self.basket_hits[k] / self.samples,
                "basket_ndcg": self.basket_ndcg[k] / self.samples,
                "expanded_candidate_size_mean": float(sizes.mean()),
                "expanded_candidate_size_p50": float(np.percentile(sizes, 50)),
                "expanded_candidate_size_p95": float(np.percentile(sizes, 95)),
            }
        for budget in self.candidate_budgets:
            sizes = np.asarray(self.budget_sizes[budget], dtype=np.float64)
            report["fixed_candidate_budget"][str(budget)] = {
                "recall": self.budget_hits[budget] / self.samples,
                "actual_candidate_size_mean": float(sizes.mean()),
                "actual_candidate_size_p95": float(np.percentile(sizes, 95)),
                "overflow_rate": self.budget_overflows[budget] / self.samples,
                "beam_exhaustion_rate": self.budget_exhausted[budget] / self.samples,
            }
        return report


def evaluate_rankings(rankings, target_sids, target_item_ids, topk_list,
                      candidate_budgets, sid_to_uids):
    metrics = RankingMetrics(topk_list, candidate_budgets, sid_to_uids)
    for ranking, target_sid, target_item_id in zip(
        rankings, target_sids, target_item_ids
    ):
        metrics.update(ranking, tuple(target_sid), int(target_item_id))
    return metrics.result()


@torch.no_grad()
def evaluate_model(model, data_loader, dataset, device, topk_list,
                   candidate_budgets, num_beams, constrained):
    model.eval()
    sid_to_uids = dataset.code_to_items
    trie = SemanticIDTrie(
        sid_to_uids.keys(),
        sid_depth=dataset.target_sid_depth,
        decoder_start_token_id=0,
        eos_token_id=0,
    )
    callback = trie.prefix_allowed_tokens_fn if constrained else None
    metrics = RankingMetrics(topk_list, candidate_budgets, sid_to_uids)

    for batch in tqdm(data_loader, desc="Evaluating baskets"):
        input_ids = batch["history"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["target"]
        target_item_ids = batch["target_item_id"]
        predictions = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            num_beams=num_beams,
            num_return_sequences=num_beams,
            sid_depth=dataset.target_sid_depth,
            prefix_allowed_tokens_fn=callback,
        )
        expected_length = dataset.target_sid_depth + 1
        if predictions.shape[1] != expected_length:
            raise AssertionError(
                f"Expected generated length {expected_length}, got {predictions.shape[1]}."
            )
        predictions = predictions[:, 1:].view(
            input_ids.shape[0], num_beams, dataset.target_sid_depth
        ).cpu().numpy()

        for ranking, target_sid, target_item_id in zip(
            predictions, labels.numpy(), target_item_ids.numpy()
        ):
            metrics.update(ranking, tuple(target_sid), int(target_item_id))

    report = metrics.result()
    report["constrained_decode"] = bool(constrained)
    report["num_beams"] = int(num_beams)
    if constrained and report["unconstrained_or_observed_invalid_sid_rate"] != 0:
        raise AssertionError("Trie-constrained decoding produced an invalid SID.")
    return report


def static_baselines(train_dataset, eval_dataset, topk_list,
                     candidate_budgets, random_seeds):
    frequencies = Counter(tuple(sample["target"]) for sample in train_dataset.data)
    active_sids = list(eval_dataset.code_to_items)
    popularity = sorted(
        active_sids,
        key=lambda sid: (-frequencies.get(sid, 0), sid),
    )
    target_sids = [tuple(sample["target"]) for sample in eval_dataset.data]
    target_items = [sample["target_item_id"] for sample in eval_dataset.data]
    popularity_report = evaluate_rankings(
        [popularity] * len(target_sids),
        target_sids,
        target_items,
        topk_list,
        candidate_budgets,
        eval_dataset.code_to_items,
    )

    random_reports = []
    for seed in random_seeds:
        ranking = list(active_sids)
        random.Random(seed).shuffle(ranking)
        random_reports.append(evaluate_rankings(
            [ranking] * len(target_sids),
            target_sids,
            target_items,
            topk_list,
            candidate_budgets,
            eval_dataset.code_to_items,
        ))
    return {"popularity_basket": popularity_report, "random_basket": random_reports}


def train_one_epoch(model, data_loader, optimizer, device):
    model.train()
    total_loss = 0.0
    for batch in tqdm(data_loader, desc="Fine-tuning basket generator"):
        optimizer.zero_grad()
        loss, _ = model(
            input_ids=batch["history"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            labels=batch["target"].to(device),
        )
        if not torch.isfinite(loss):
            raise ValueError(f"Non-finite training loss: {loss.item()}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(data_loader)


def make_dataset(args, split, mode, history_depth, target_depth):
    return GenRecDataset(
        dataset_path=os.path.join(args.dataset_path, f"{split}.parquet"),
        code_path=args.code_path,
        mode=mode,
        max_len=args.max_len,
        codebook_size=args.codebook_size,
        history_sid_depth=history_depth,
        target_sid_depth=target_depth,
    )


def make_loader(dataset, batch_size, shuffle, num_workers):
    return GenRecDataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )


def write_json(path, value):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def require_offline_gate(args):
    if not args.offline_stats:
        raise ValueError(
            "--offline_stats is required before running a basket generator experiment."
        )
    with open(args.offline_stats, "r", encoding="utf-8") as handle:
        report = json.load(handle)
    if report.get("sid_depth") != args.target_sid_depth:
        raise ValueError(
            "Offline report SID depth does not match --target_sid_depth."
        )
    if not report.get("eligible_for_generator_experiments", False):
        raise ValueError(
            "Offline semantic-basket gates did not pass; do not run the generator "
            "experiment. Inspect gate_results in the offline report."
        )
    return report


def require_zero_shot_gate(args):
    if not args.zero_shot_report:
        raise ValueError("--zero_shot_report is required before fine-tuning.")
    with open(args.zero_shot_report, "r", encoding="utf-8") as handle:
        report = json.load(handle)

    constrained = report["constrained"]
    hit_at_10 = constrained["fixed_basket_count"]["10"]["basket_hit"]
    recall_at_budget = constrained["fixed_candidate_budget"][
        str(args.admission_candidate_budget)
    ]["recall"]
    random_hits = [
        value["fixed_basket_count"]["10"]["basket_hit"]
        for value in report["static_baselines"]["random_basket"]
    ]
    random_mean = float(np.mean(random_hits))
    invalid_rate = report["unconstrained"][
        "unconstrained_or_observed_invalid_sid_rate"
    ]
    gate = {
        "basket_hit_at_10_above_random": {
            "value": hit_at_10,
            "random_mean": random_mean,
            "passed": hit_at_10 > random_mean,
        },
        "candidate_budget_recall": {
            "budget": args.admission_candidate_budget,
            "value": recall_at_budget,
            "minimum": args.minimum_admission_recall,
            "passed": recall_at_budget >= args.minimum_admission_recall,
        },
        "unconstrained_invalid_rate": {
            "value": invalid_rate,
            "maximum": args.maximum_admission_invalid_rate,
            "passed": invalid_rate <= args.maximum_admission_invalid_rate,
        },
        "trie_integrity": {
            "value": constrained["unconstrained_or_observed_invalid_sid_rate"],
            "passed": constrained["unconstrained_or_observed_invalid_sid_rate"] == 0,
        },
    }
    gate["eligible_for_finetune"] = all(
        value["passed"] for value in gate.values() if isinstance(value, dict)
    )
    write_json(os.path.join(args.output_dir, "finetune_admission.json"), gate)
    if not gate["eligible_for_finetune"]:
        raise ValueError(
            "Zero-shot admission gates did not pass; fine-tuning was not started. "
            "See finetune_admission.json."
        )
    return gate


def run_zero_shot(args, model, device):
    require_offline_gate(args)
    train_dataset = make_dataset(
        args, "train", "train", args.history_sid_depth, args.target_sid_depth
    )
    test_dataset = make_dataset(
        args, "test", "evaluation", args.history_sid_depth, args.target_sid_depth
    )
    test_loader = make_loader(
        test_dataset, args.infer_size, False, args.num_workers
    )
    candidate_loader = make_loader(
        test_dataset, args.candidate_infer_size, False, args.num_workers
    )
    report = {
        "experiment": "full-history prefix zero-shot",
        "history_sid_depth": args.history_sid_depth,
        "target_sid_depth": args.target_sid_depth,
        "unconstrained": evaluate_model(
            model, test_loader, test_dataset, device, args.topk_list, [],
            args.beam_size, constrained=False,
        ),
        "constrained": evaluate_model(
            model, candidate_loader, test_dataset, device, args.topk_list,
            args.candidate_budgets, args.candidate_beam_size,
            constrained=True,
        ),
        "static_baselines": static_baselines(
            train_dataset, test_dataset, args.topk_list,
            args.candidate_budgets, args.random_seeds,
        ),
    }
    write_json(os.path.join(args.output_dir, "zero_shot_test.json"), report)
    return report


def run_finetune(args, model, device):
    require_offline_gate(args)
    require_zero_shot_gate(args)
    train_dataset = make_dataset(
        args, "train", "train", args.target_sid_depth, args.target_sid_depth
    )
    valid_dataset = make_dataset(
        args, "valid", "evaluation", args.target_sid_depth, args.target_sid_depth
    )
    test_dataset = make_dataset(
        args, "test", "evaluation", args.target_sid_depth, args.target_sid_depth
    )
    train_loader = make_loader(
        train_dataset, args.batch_size, True, args.num_workers
    )
    valid_loader = make_loader(
        valid_dataset, args.infer_size, False, args.num_workers
    )
    test_loader = make_loader(
        test_dataset, args.infer_size, False, args.num_workers
    )
    candidate_loader = make_loader(
        test_dataset, args.candidate_infer_size, False, args.num_workers
    )
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    best_metric = -float("inf")
    no_improvement = 0
    history = []
    best_path = os.path.join(args.output_dir, "best_basket_model.pth")

    for epoch in range(1, args.num_epochs + 1):
        loss = train_one_epoch(model, train_loader, optimizer, device)
        record = {"epoch": epoch, "train_loss": loss}
        if epoch % args.eval_every == 0:
            validation = evaluate_model(
                model, valid_loader, valid_dataset, device, args.topk_list, [],
                args.beam_size, constrained=True,
            )
            metric = validation["fixed_basket_count"]["10"]["basket_ndcg"]
            record["validation"] = validation
            if metric > best_metric:
                best_metric = metric
                no_improvement = 0
                save_checkpoint(model, args, epoch, metric, best_path)
            else:
                no_improvement += 1
        history.append(record)
        write_json(os.path.join(args.output_dir, "training_history.json"), history)
        if no_improvement >= args.early_stop:
            break

    if not os.path.exists(best_path):
        raise RuntimeError("No basket checkpoint was saved; check eval_every/epochs.")
    load_checkpoint(model, best_path)
    unconstrained = evaluate_model(
        model, test_loader, test_dataset, device, args.topk_list, [],
        args.beam_size, constrained=False,
    )
    constrained = evaluate_model(
        model, candidate_loader, test_dataset, device, args.topk_list,
        args.candidate_budgets, args.candidate_beam_size, constrained=True,
    )
    report = {
        "experiment": "basket-history fine-tune",
        "history_sid_depth": args.target_sid_depth,
        "target_sid_depth": args.target_sid_depth,
        "best_validation_basket_ndcg_at_10": best_metric,
        "unconstrained": unconstrained,
        "constrained": constrained,
        "static_baselines": static_baselines(
            train_dataset, test_dataset, args.topk_list,
            args.candidate_budgets, args.random_seeds,
        ),
    }
    write_json(os.path.join(args.output_dir, "finetune_test.json"), report)
    return report


def run_unique_sid_baseline(args, model, device):
    """Evaluate the original unique SID model at matched UID budgets."""
    full_depth = args.history_sid_depth
    train_dataset = make_dataset(
        args, "train", "train", full_depth, full_depth
    )
    test_dataset = make_dataset(
        args, "test", "evaluation", full_depth, full_depth
    )
    basket_sizes = [len(uids) for uids in test_dataset.code_to_items.values()]
    if not basket_sizes or max(basket_sizes) != 1:
        raise ValueError(
            "The unique SID baseline requires a one-to-one full SID mapping. "
            "Check that history_sid_depth includes the collision token."
        )
    test_loader = make_loader(
        test_dataset, args.infer_size, False, args.num_workers
    )
    candidate_loader = make_loader(
        test_dataset, args.candidate_infer_size, False, args.num_workers
    )
    report = {
        "experiment": "unique SID baseline at matched UID budgets",
        "history_sid_depth": full_depth,
        "target_sid_depth": full_depth,
        "unconstrained": evaluate_model(
            model, test_loader, test_dataset, device, args.topk_list, [],
            args.beam_size, constrained=False,
        ),
        "constrained": evaluate_model(
            model, candidate_loader, test_dataset, device, args.topk_list,
            args.candidate_budgets, args.candidate_beam_size,
            constrained=True,
        ),
        "static_baselines": static_baselines(
            train_dataset, test_dataset, args.topk_list,
            args.candidate_budgets, args.random_seeds,
        ),
    }
    write_json(os.path.join(args.output_dir, "unique_sid_baseline_test.json"), report)
    return report


def parse_args():
    parser = argparse.ArgumentParser(description="Semantic SID basket experiment")
    parser.add_argument(
        "--mode",
        choices=["unique_baseline", "zero_shot", "finetune"],
        required=True,
    )
    parser.add_argument("--dataset_path", default="../data/Beauty")
    parser.add_argument("--code_path", default="../data/Beauty/Beauty_t5_rqvae.npy")
    parser.add_argument("--checkpoint_path", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--offline_stats",
        help="d2 stats.json; required for zero-shot and fine-tuning.",
    )
    parser.add_argument(
        "--zero_shot_report",
        help="zero_shot_test.json; required for fine-tuning.",
    )
    parser.add_argument("--history_sid_depth", type=int, default=4)
    parser.add_argument("--target_sid_depth", type=int, default=2)
    parser.add_argument("--codebook_size", type=int, default=256)
    parser.add_argument("--max_len", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--infer_size", type=int, default=32)
    parser.add_argument(
        "--candidate_infer_size",
        type=int,
        default=1,
        help="Small batch used for the large candidate-budget beam search.",
    )
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--num_epochs", type=int, default=30)
    parser.add_argument("--eval_every", type=int, default=5)
    parser.add_argument("--early_stop", type=int, default=3)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--beam_size", type=int, default=20)
    parser.add_argument("--candidate_beam_size", type=int, default=500)
    parser.add_argument("--topk_list", type=int, nargs="+", default=[5, 10, 20])
    parser.add_argument("--candidate_budgets", type=int, nargs="+", default=[100, 200, 500])
    parser.add_argument("--admission_candidate_budget", type=int, default=200)
    parser.add_argument("--minimum_admission_recall", type=float, default=0.05)
    parser.add_argument("--maximum_admission_invalid_rate", type=float, default=0.5)
    parser.add_argument("--random_seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--device", default="cuda:0")

    # These defaults match model/main.py and the existing generator checkpoint.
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


if __name__ == "__main__":
    args = parse_args()
    if args.target_sid_depth != 2:
        logging.warning(
            "The first-version experiment is specified for d2; got d%d.",
            args.target_sid_depth,
        )
    if args.mode == "zero_shot" and args.history_sid_depth <= args.target_sid_depth:
        raise ValueError(
            "Full-history prefix zero-shot requires history depth greater than target depth."
        )
    if args.mode == "finetune":
        args.history_sid_depth = args.target_sid_depth
    if args.candidate_beam_size < max(args.topk_list):
        raise ValueError("candidate_beam_size must cover the largest top-k value.")
    if (
        args.mode == "finetune"
        and args.admission_candidate_budget not in args.candidate_budgets
    ):
        raise ValueError(
            "admission_candidate_budget must be included in candidate_budgets."
        )

    os.makedirs(args.output_dir, exist_ok=True)
    logging.basicConfig(level=logging.INFO)
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = TIGER(model_config(args))
    load_checkpoint(model, args.checkpoint_path)
    model.to(device)

    if args.mode == "unique_baseline":
        output = run_unique_sid_baseline(args, model, device)
    elif args.mode == "zero_shot":
        output = run_zero_shot(args, model, device)
    else:
        output = run_finetune(args, model, device)
    print(json.dumps(output, ensure_ascii=False, indent=2))
