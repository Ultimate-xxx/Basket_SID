"""Adaptive d2/d3 zero-shot decoding with unmodified model scores."""

import argparse
from collections import Counter, defaultdict
import json
import os
import random
import time

import numpy as np
import torch
from tqdm import tqdm
from transformers import LogitsProcessor, LogitsProcessorList
from transformers.modeling_outputs import BaseModelOutput

from basket_metrics import (
    basket_size_group_report,
    evaluate_rankings,
    paired_bootstrap_difference,
    popularity_group_report,
    summarize_random_runs,
)
from basket_v1 import (
    CANDIDATE_BUDGETS,
    D2_BUDGET_BEAM,
    RANDOM_SEEDS,
    TOPK_BEAM,
    TOPK_LIST,
    UNIQUE_BUDGET_BEAM,
    build_model,
    evaluate_static_ranking,
    load_prediction_array,
    make_dataset,
    make_loader,
    save_per_sample,
    set_seed,
    target_frequencies,
    write_json,
    zero_shot_gate,
)
from semantic_basket import offset_sid


ADAPTIVE_THRESHOLD = 16
MIN_SID_DEPTH = 2
MAX_SID_DEPTH = 3


def build_adaptive_sid_mappings(raw_codes, threshold=ADAPTIVE_THRESHOLD):
    raw_codes = np.asarray(raw_codes)
    if raw_codes.ndim != 2 or raw_codes.shape[1] < 3:
        raise ValueError("Adaptive d2/d3 mapping requires at least three RQ columns.")
    d2_groups = defaultdict(list)
    for row in range(len(raw_codes)):
        d2_groups[offset_sid(raw_codes[row, :2])].append(row + 1)

    uid_to_sid = {}
    sid_to_uids = defaultdict(list)
    large_parents = set()
    for d2_sid, members in d2_groups.items():
        if len(members) <= threshold:
            for uid in members:
                uid_to_sid[uid] = d2_sid
                sid_to_uids[d2_sid].append(uid)
            continue
        large_parents.add(d2_sid)
        for uid in members:
            d3_sid = offset_sid(raw_codes[uid - 1, :3])
            uid_to_sid[uid] = d3_sid
            sid_to_uids[d3_sid].append(uid)

    expected = set(range(1, len(raw_codes) + 1))
    if set(uid_to_sid) != expected:
        raise AssertionError("Adaptive UID mapping is incomplete.")
    mapped = [uid for members in sid_to_uids.values() for uid in members]
    if len(mapped) != len(set(mapped)) or set(mapped) != expected:
        raise AssertionError("Adaptive baskets must partition UIDs exactly once.")
    terminal_d2 = {sid for sid in sid_to_uids if len(sid) == 2}
    d3_parents = {sid[:2] for sid in sid_to_uids if len(sid) == 3}
    if terminal_d2 & d3_parents:
        raise AssertionError("A d2 prefix cannot be both terminal and split to d3.")
    metadata = {
        "threshold": int(threshold),
        "uid_count": len(raw_codes),
        "d2_parent_count": len(d2_groups),
        "small_terminal_d2_count": len(terminal_d2),
        "large_split_d2_parent_count": len(large_parents),
        "adaptive_d3_child_count": sum(len(sid) == 3 for sid in sid_to_uids),
        "adaptive_basket_count": len(sid_to_uids),
        "adaptive_basket_max_size": max(map(len, sid_to_uids.values())),
        "uids_in_large_d2_parents": sum(len(d2_groups[sid]) for sid in large_parents),
        "uid_coverage": 1.0,
        "duplicate_uid_entries": 0,
    }
    return uid_to_sid, dict(sid_to_uids), metadata


class AdaptiveSIDTrie:
    """Trie whose legal terminal SIDs have either two or three code tokens."""

    def __init__(self, sids, decoder_start_token_id=0, eos_token_id=0):
        self.decoder_start_token_id = int(decoder_start_token_id)
        self.eos_token_id = int(eos_token_id)
        self.allowed_by_prefix = defaultdict(set)
        self.terminals = set()
        for sid in sids:
            sid = tuple(int(token) for token in sid)
            if len(sid) not in (MIN_SID_DEPTH, MAX_SID_DEPTH):
                raise ValueError(f"Adaptive SID must have depth 2 or 3, got {sid}.")
            for depth, token in enumerate(sid):
                self.allowed_by_prefix[sid[:depth]].add(token)
            self.terminals.add(sid)
            self.allowed_by_prefix[sid].add(self.eos_token_id)
        terminal_d2 = {sid for sid in self.terminals if len(sid) == 2}
        continuing_d2 = {prefix for prefix in self.allowed_by_prefix if len(prefix) == 2}
        if any(
            sid in continuing_d2
            and any(token != self.eos_token_id for token in self.allowed_by_prefix[sid])
            for sid in terminal_d2
        ):
            raise ValueError("A terminal d2 SID cannot also have an RQ3 continuation.")

    def strip_start(self, tokens):
        tokens = [int(token) for token in tokens]
        if tokens and tokens[0] == self.decoder_start_token_id:
            tokens = tokens[1:]
        return tuple(tokens)

    def allowed_tokens(self, tokens):
        return sorted(self.allowed_by_prefix.get(self.strip_start(tokens), ()))


class AdaptiveSIDLogitsProcessor(LogitsProcessor):
    """Mask illegal adaptive continuations without changing legal scores."""

    def __init__(self, trie):
        self.trie = trie
        self._prefix_rows = {}
        self._table_cache = {}
        for depth in range(MAX_SID_DEPTH + 1):
            prefixes = sorted(
                prefix for prefix in trie.allowed_by_prefix if len(prefix) == depth
            )
            self._prefix_rows[depth] = {
                prefix: row for row, prefix in enumerate(prefixes)
            }

    def _tables(self, scores):
        key = (str(scores.device), scores.shape[1])
        if key in self._table_cache:
            return self._table_cache[key]
        tables = {}
        for depth, prefix_rows in self._prefix_rows.items():
            table = torch.zeros(
                (len(prefix_rows), scores.shape[1]),
                dtype=torch.bool,
                device=scores.device,
            )
            rows, tokens = [], []
            for prefix, row in prefix_rows.items():
                allowed = self.trie.allowed_by_prefix[prefix]
                rows.extend([row] * len(allowed))
                tokens.extend(allowed)
            if rows:
                table[
                    torch.as_tensor(rows, dtype=torch.long, device=scores.device),
                    torch.as_tensor(tokens, dtype=torch.long, device=scores.device),
                ] = True
            tables[depth] = table
        self._table_cache[key] = tables
        return tables

    def __call__(self, input_ids, scores):
        prefixes = [self.trie.strip_start(row) for row in input_ids.detach().cpu().tolist()]
        depth = len(prefixes[0]) if prefixes else 0
        rows_for_depth = self._prefix_rows.get(depth, {})
        try:
            rows = [rows_for_depth[prefix] for prefix in prefixes]
        except KeyError as error:
            raise ValueError(f"No adaptive SID continuation for {error.args[0]}.") from error
        legal = self._tables(scores)[depth].index_select(
            0, torch.as_tensor(rows, dtype=torch.long, device=scores.device)
        )
        return scores.masked_fill(~legal, -float("inf"))


def parse_adaptive_output(tokens, eos_token_id=0):
    tokens = tuple(int(token) for token in tokens)
    if len(tokens) != MAX_SID_DEPTH:
        raise ValueError(f"Expected three generated positions, got {tokens}.")
    if tokens[2] == eos_token_id:
        return tokens[:2]
    return tokens


@torch.no_grad()
def generate_adaptive_rankings(model, loader, uid_to_sid, sid_to_uids, device, beams):
    """Exactly rank adaptive paths using unmodified token log-probability.

    Terminal d2 paths stop after RQ2 without an EOS term, matching the earlier
    fixed-depth prefix diagnostic. Split paths additionally receive the model's
    RQ3 log-probability. Only active paths are enumerated, but the token
    probabilities are not renormalized over the active-token subset.
    """
    d2_parents = sorted({sid[:2] for sid in sid_to_uids})
    parent_index = {sid: index for index, sid in enumerate(d2_parents)}
    parents_by_rq1 = defaultdict(list)
    for parent in d2_parents:
        parents_by_rq1[parent[0]].append(parent)
    rq1_tokens = sorted(parents_by_rq1)
    adaptive_sids = sorted(sid_to_uids)
    candidate_index = {sid: index for index, sid in enumerate(adaptive_sids)}
    small_sids = [sid for sid in adaptive_sids if len(sid) == 2]
    d3_by_parent = defaultdict(list)
    for sid in adaptive_sids:
        if len(sid) == 3:
            d3_by_parent[sid[:2]].append(sid)
    large_parents = sorted(d3_by_parent)

    def next_log_probs(encoder_hidden, masks, sample_rows, decoder_ids):
        chunks = []
        for chunk_start in range(0, len(sample_rows), 1024):
            chunk_stop = min(chunk_start + 1024, len(sample_rows))
            indices = torch.as_tensor(
                sample_rows[chunk_start:chunk_stop],
                dtype=torch.long,
                device=device,
            )
            output = model.model(
                encoder_outputs=BaseModelOutput(
                    last_hidden_state=encoder_hidden.index_select(0, indices)
                ),
                attention_mask=masks.index_select(0, indices),
                decoder_input_ids=torch.as_tensor(
                    decoder_ids[chunk_start:chunk_stop],
                    dtype=torch.long,
                    device=device,
                ),
                use_cache=False,
                return_dict=True,
            )
            chunks.append(
                torch.log_softmax(output.logits[:, -1, :], dim=-1).cpu().numpy()
            )
        return np.concatenate(chunks, axis=0)

    rankings, target_sids, target_uids, elapsed = [], [], [], []
    model.eval()
    for batch in tqdm(loader, desc=f"adaptive exact raw-score top={beams}"):
        inputs = batch["history"].to(device)
        masks = batch["attention_mask"].to(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        encoder = model.model.encoder(
            input_ids=inputs,
            attention_mask=masks,
            return_dict=True,
        )
        batch_size = inputs.shape[0]
        base_rows = list(range(batch_size))
        rq1_log_probs = next_log_probs(
            encoder.last_hidden_state,
            masks,
            base_rows,
            [[0] for _ in base_rows],
        )

        prefix_scores = np.full(
            (batch_size, len(d2_parents)), -np.inf, dtype=np.float64
        )
        rq1_chunk_size = max(1, 1024 // batch_size)
        for chunk_start in range(0, len(rq1_tokens), rq1_chunk_size):
            rq1_chunk = rq1_tokens[chunk_start:chunk_start + rq1_chunk_size]
            sample_rows, decoder_ids = [], []
            for rq1 in rq1_chunk:
                sample_rows.extend(base_rows)
                decoder_ids.extend([[0, rq1] for _ in base_rows])
            rq2_log_probs = next_log_probs(
                encoder.last_hidden_state, masks, sample_rows, decoder_ids
            ).reshape(len(rq1_chunk), batch_size, -1)
            for local, rq1 in enumerate(rq1_chunk):
                parents = parents_by_rq1[rq1]
                indices = np.asarray(
                    [parent_index[parent] for parent in parents], dtype=np.int64
                )
                rq2_tokens = np.asarray(
                    [parent[1] for parent in parents], dtype=np.int64
                )
                prefix_scores[:, indices] = (
                    rq1_log_probs[:, rq1, None]
                    + rq2_log_probs[local][:, rq2_tokens]
                )

        final_scores = np.full(
            (batch_size, len(adaptive_sids)), -np.inf, dtype=np.float64
        )
        for sid in small_sids:
            final_scores[:, candidate_index[sid]] = prefix_scores[
                :, parent_index[sid]
            ]

        sample_rows, decoder_ids = [], []
        for parent in large_parents:
            sample_rows.extend(base_rows)
            decoder_ids.extend([[0, parent[0], parent[1]] for _ in base_rows])
        rq3_log_probs = next_log_probs(
            encoder.last_hidden_state, masks, sample_rows, decoder_ids
        ).reshape(len(large_parents), batch_size, -1)
        for local, parent in enumerate(large_parents):
            children = d3_by_parent[parent]
            indices = np.asarray(
                [candidate_index[sid] for sid in children], dtype=np.int64
            )
            rq3_tokens = np.asarray([sid[2] for sid in children], dtype=np.int64)
            final_scores[:, indices] = (
                prefix_scores[:, parent_index[parent], None]
                + rq3_log_probs[local][:, rq3_tokens]
            )

        tie_order = np.arange(len(adaptive_sids))
        for row in range(batch_size):
            order = np.lexsort((tie_order, -final_scores[row]))[:beams]
            parsed = [adaptive_sids[index] for index in order]
            if any(sid not in sid_to_uids for sid in parsed):
                raise AssertionError("Adaptive exact scorer emitted an invalid SID.")
            rankings.append(parsed)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed.append(time.perf_counter() - start)
        uids = [int(uid) for uid in batch["target_item_id"].numpy()]
        target_uids.extend(uids)
        target_sids.extend(uid_to_sid[uid] for uid in uids)
    return rankings, target_sids, np.asarray(target_uids, dtype=np.int64), {
        "total_seconds": float(sum(elapsed)),
        "batch_count": len(elapsed),
        "seconds_per_sample": float(sum(elapsed) / len(target_uids)),
    }


def pack_rankings(rankings):
    sample_count = len(rankings)
    beam = len(rankings[0]) if rankings else 0
    tokens = np.zeros((sample_count, beam, MAX_SID_DEPTH), dtype=np.int64)
    lengths = np.zeros((sample_count, beam), dtype=np.int8)
    for i, ranking in enumerate(rankings):
        for j, sid in enumerate(ranking):
            lengths[i, j] = len(sid)
            tokens[i, j, :len(sid)] = sid
    return tokens, lengths


def unpack_rankings(tokens, lengths):
    return [
        [tuple(int(x) for x in tokens[i, j, :lengths[i, j]]) for j in range(tokens.shape[1])]
        for i in range(tokens.shape[0])
    ]


def load_mappings(args):
    raw_codes = np.load(args.code_path, allow_pickle=False)
    return build_adaptive_sid_mappings(raw_codes, ADAPTIVE_THRESHOLD)


def validate_preregistration(args):
    with open(args.preregistration, "r", encoding="utf-8") as handle:
        prereg = json.load(handle)
    if prereg.get("experiment") != "adaptive_d2_d3_prefix_v1":
        raise ValueError("Wrong preregistration experiment identifier.")
    rule = prereg["adaptive_sid_rule"]
    if int(rule["threshold"]) != ADAPTIVE_THRESHOLD:
        raise ValueError("Adaptive split threshold changed.")
    if "unmodified" not in prereg["score"]:
        raise ValueError("Raw model scoring must remain unmodified.")
    return prereg


def run_score_shard(args, device):
    validate_preregistration(args)
    uid_to_sid, sid_to_uids, metadata = load_mappings(args)
    dataset = make_dataset(args, "valid", "evaluation", 4, 2)
    all_indices = np.arange(len(dataset), dtype=np.int64)
    shard_indices = all_indices[args.shard_id::args.num_shards]
    dataset.data = [dataset.data[int(index)] for index in shard_indices]
    model = build_model(args, args.checkpoint_path).to(device)
    rankings, targets, uids, latency = generate_adaptive_rankings(
        model,
        make_loader(
            dataset, args.candidate_infer_size, False, args.num_workers
        ),
        uid_to_sid,
        sid_to_uids,
        device,
        D2_BUDGET_BEAM,
    )
    tokens, lengths = pack_rankings(rankings)
    np.savez_compressed(
        os.path.join(args.output_dir, f"valid_shard_{args.shard_id}.npz"),
        ranking_tokens=tokens,
        ranking_lengths=lengths,
        target_item_ids=uids,
        sample_indices=shard_indices,
    )
    write_json(os.path.join(args.output_dir, f"valid_shard_{args.shard_id}.json"), {
        "shard_id": args.shard_id,
        "num_shards": args.num_shards,
        "sample_count": len(shard_indices),
        "final_ranking_size": D2_BUDGET_BEAM,
        "score": "exact cumulative unmodified token log-probability",
        "score_calibration": None,
        "mapping": metadata,
        "latency": latency,
        "test_split_read": False,
    })


def adaptive_static_baselines(train_set, valid_set, uid_to_sid, sid_to_uids):
    train_counts = Counter(
        uid_to_sid[int(sample["target_item_id"])] for sample in train_set.data
    )
    active = list(sid_to_uids)
    popularity = sorted(active, key=lambda sid: (-train_counts.get(sid, 0), sid))
    target_uids = np.asarray(
        [sample["target_item_id"] for sample in valid_set.data], dtype=np.int64
    )
    targets = [uid_to_sid[int(uid)] for uid in target_uids]
    popularity_report, popularity_per = evaluate_static_ranking(
        popularity, targets, target_uids, sid_to_uids
    )
    random_reports = []
    for seed in RANDOM_SEEDS:
        ranking = list(active)
        random.Random(seed).shuffle(ranking)
        report, _ = evaluate_static_ranking(
            ranking, targets, target_uids, sid_to_uids
        )
        report["seed"] = seed
        random_reports.append(report)
    return {
        "popularity": popularity_report,
        "popularity_per_sample": popularity_per,
        "random_runs": random_reports,
        "random_summary": summarize_random_runs(random_reports),
    }


def read_decode(path):
    with np.load(path, allow_pickle=False) as archive:
        return (
            unpack_rankings(archive["ranking_tokens"], archive["ranking_lengths"]),
            archive["target_item_ids"],
            archive["sample_indices"],
        )


def run_finalize(args):
    prereg = validate_preregistration(args)
    uid_to_sid, sid_to_uids, metadata = load_mappings(args)
    rows = []
    for shard_id in range(args.num_shards):
        rankings, uids, indices = read_decode(
            os.path.join(args.output_dir, f"valid_shard_{shard_id}.npz")
        )
        rows.extend(zip(indices.tolist(), rankings, uids.tolist()))
    rows.sort(key=lambda row: row[0])
    if [row[0] for row in rows] != list(range(len(rows))):
        raise AssertionError("Adaptive shard indices are incomplete or duplicated.")
    budget = [row[1] for row in rows]
    top = [ranking[:TOPK_BEAM] for ranking in budget]
    top_uids = np.asarray([row[2] for row in rows], dtype=np.int64)
    unique_rankings, _, unique_uids = load_prediction_array(
        args.unique_budget_predictions
    )
    if not np.array_equal(top_uids, unique_uids):
        raise AssertionError("Adaptive and unique baseline targets are not aligned.")
    target_sids = [uid_to_sid[int(uid)] for uid in top_uids]
    unique_set = make_dataset(args, "valid", "evaluation", 4, 4)
    report, per_sample = evaluate_rankings(
        top,
        budget,
        target_sids,
        top_uids,
        sid_to_uids,
        TOPK_LIST,
        CANDIDATE_BUDGETS,
        matched_unique_rankings=unique_rankings,
        unique_sid_to_uids=unique_set.code_to_items,
    )
    train_set = make_dataset(args, "train", "train", 4, 2)
    valid_set = make_dataset(args, "valid", "evaluation", 4, 2)
    baselines = adaptive_static_baselines(
        train_set, valid_set, uid_to_sid, sid_to_uids
    )
    popularity_per = baselines.pop("popularity_per_sample")
    item_frequencies = target_frequencies(train_set)
    report["basket_size_groups"] = basket_size_group_report(
        per_sample, popularity_per, item_frequencies
    )
    report["popularity_groups"] = popularity_group_report(
        per_sample, item_frequencies
    )
    report["BasketHit@10_vs_Popularity"] = paired_bootstrap_difference(
        per_sample["basket_hit_at_10"], popularity_per["basket_hit_at_10"]
    )
    report["static_baselines"] = baselines
    report["mapping"] = metadata
    report["decode"] = {
        "score": "unmodified model log P(SID|H)",
        "cross_depth_score": (
            "d2=logP(RQ1,RQ2); d3=logP(RQ1,RQ2,RQ3); no EOS term"
        ),
        "path_search": "exact enumeration before final Top-200 selection",
        "score_calibration": None,
        "lambda_s": None,
        "lambda_f": None,
        "history_depth": 4,
        "minimum_sid_depth": MIN_SID_DEPTH,
        "maximum_sid_depth": MAX_SID_DEPTH,
        "topk_beam": TOPK_BEAM,
        "candidate_budget_beam": D2_BUDGET_BEAM,
        "matched_unique_beam": UNIQUE_BUDGET_BEAM,
        "test_split_read": False,
    }
    report["experiment"] = prereg["experiment"] + " Full-history zero-shot"
    report["admission_gate"] = zero_shot_gate(report)
    report["preregistration"] = os.path.abspath(args.preregistration)
    write_json(os.path.join(args.output_dir, "valid_report.json"), report)
    save_per_sample(os.path.join(args.output_dir, "valid_per_sample.npz"), per_sample)
    top_tokens, top_lengths = pack_rankings(top)
    budget_tokens, budget_lengths = pack_rankings(budget)
    np.savez_compressed(
        os.path.join(args.output_dir, "valid_rankings.npz"),
        top_tokens=top_tokens,
        top_lengths=top_lengths,
        budget_tokens=budget_tokens,
        budget_lengths=budget_lengths,
        target_item_ids=top_uids,
    )
    print(json.dumps({
        "mapping": metadata,
        "admission_gate": report["admission_gate"],
        "test_split_read": False,
    }, ensure_ascii=False, indent=2))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["score_shard", "finalize"], required=True)
    parser.add_argument("--dataset_path", required=True)
    parser.add_argument("--code_path", required=True)
    parser.add_argument("--checkpoint_path", required=True)
    parser.add_argument("--unique_budget_predictions", required=True)
    parser.add_argument("--preregistration", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max_len", type=int, default=20)
    parser.add_argument("--codebook_size", type=int, default=256)
    parser.add_argument("--infer_size", type=int, default=96)
    parser.add_argument("--candidate_infer_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=2)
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
    arguments = parse_args()
    set_seed(arguments.seed)
    os.makedirs(arguments.output_dir, exist_ok=True)
    if arguments.mode == "score_shard":
        if arguments.shard_id < 0 or arguments.shard_id >= arguments.num_shards:
            raise ValueError("shard_id must be in [0, num_shards).")
        run_score_shard(arguments, torch.device(arguments.device))
    else:
        run_finalize(arguments)
