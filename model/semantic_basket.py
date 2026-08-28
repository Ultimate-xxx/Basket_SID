"""Utilities for building and evaluating fixed-depth semantic SID baskets."""

import argparse
import json
import math
import os
from collections import defaultdict

import numpy as np
import pandas as pd


def load_sid_codes(code_path, sid_depth, codebook_size=256):
    codes = np.load(code_path, allow_pickle=True)
    if codes.ndim != 2:
        raise ValueError(f"Expected [num_items, depth] codes, got {codes.shape}.")
    if sid_depth <= 0 or sid_depth > codes.shape[1]:
        raise ValueError(
            f"sid_depth must be in [1, {codes.shape[1]}], got {sid_depth}."
        )
    codes = np.asarray(codes[:, :sid_depth], dtype=np.int64)
    if np.any(codes < 0) or np.any(codes >= codebook_size):
        raise ValueError(
            f"SID values must be in [0, {codebook_size}); "
            f"observed min={codes.min()}, max={codes.max()}."
        )
    return codes


def offset_sid(code, codebook_size=256):
    return tuple(
        int(token) + layer * codebook_size + 1
        for layer, token in enumerate(code)
    )


def build_sid_mappings(codes, codebook_size=256):
    uid_to_sid = {}
    sid_to_uids = defaultdict(list)
    for row, code in enumerate(codes):
        uid = row + 1
        sid = offset_sid(code, codebook_size=codebook_size)
        uid_to_sid[uid] = sid
        sid_to_uids[sid].append(uid)
    return uid_to_sid, dict(sid_to_uids)


class SemanticIDTrie:
    """Trie over offset SIDs for position-correct constrained generation."""

    _END = "__end__"

    def __init__(self, sids, sid_depth, decoder_start_token_id=0, eos_token_id=0):
        self.sid_depth = sid_depth
        self.decoder_start_token_id = decoder_start_token_id
        self.eos_token_id = eos_token_id
        self.root = {}
        for sid in sids:
            sid = tuple(int(token) for token in sid)
            if len(sid) != sid_depth:
                raise ValueError(f"Expected SID depth {sid_depth}, got {sid}.")
            node = self.root
            for token in sid:
                node = node.setdefault(token, {})
            node[self._END] = True

    def allowed_tokens(self, generated_tokens):
        generated_tokens = [int(token) for token in generated_tokens]
        if (
            generated_tokens
            and generated_tokens[0] == self.decoder_start_token_id
        ):
            generated_tokens = generated_tokens[1:]

        if len(generated_tokens) >= self.sid_depth:
            return [self.eos_token_id]

        node = self.root
        for token in generated_tokens:
            if token not in node:
                return []
            node = node[token]
        return sorted(token for token in node if token != self._END)

    def prefix_allowed_tokens_fn(self, batch_id, input_ids):
        del batch_id
        allowed = self.allowed_tokens(input_ids.tolist())
        if not allowed:
            raise ValueError(f"No valid SID continuation for prefix {input_ids.tolist()}.")
        return allowed


def _gini(values):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0 or np.all(values == 0):
        return 0.0
    values = np.sort(values)
    n = values.size
    return float(
        (2.0 * np.sum((np.arange(n) + 1) * values) / (n * values.sum()))
        - (n + 1.0) / n
    )


def _entropy(probabilities):
    probabilities = np.asarray(probabilities, dtype=np.float64)
    probabilities = probabilities[probabilities > 0]
    if probabilities.size == 0:
        return 0.0
    return float(-np.sum(probabilities * np.log(probabilities)))


def _similarity_metrics(embeddings, groups):
    basket_means = []
    basket_sizes = []
    item_scores = []
    pair_numerator = 0.0
    pair_denominator = 0

    for group in groups:
        group = np.asarray(group, dtype=np.int64)
        n = group.size
        if n < 2:
            continue
        vectors = embeddings[group]
        vector_sum = vectors.sum(axis=0)
        numerator = float(np.dot(vector_sum, vector_sum) - n)
        denominator = n * (n - 1)
        basket_mean = numerator / denominator
        basket_means.append(basket_mean)
        basket_sizes.append(n)
        pair_numerator += numerator
        pair_denominator += denominator

        per_item = np.sum(vectors * (vector_sum - vectors), axis=1) / (n - 1)
        item_scores.extend(per_item.tolist())

    return {
        "pair_weighted_cosine": (
            float(pair_numerator / pair_denominator)
            if pair_denominator
            else None
        ),
        "item_weighted_cosine": (
            float(np.mean(item_scores)) if item_scores else None
        ),
        "macro_basket_cosine": (
            float(np.mean(basket_means)) if basket_means else None
        ),
        "similarity_item_coverage": (
            float(np.sum(basket_sizes) / embeddings.shape[0])
            if embeddings.shape[0]
            else 0.0
        ),
    }


def _category_metrics(labels, groups):
    if labels is None:
        return {
            "macro_category_purity": None,
            "item_weighted_category_purity": None,
            "macro_category_entropy": None,
            "category_item_coverage": 0.0,
        }

    purities = []
    entropies = []
    weights = []
    known_items = 0
    for group in groups:
        values = [labels[index] for index in group if labels[index] is not None]
        if not values:
            continue
        known_items += len(values)
        _, counts = np.unique(values, return_counts=True)
        probs = counts.astype(np.float64) / counts.sum()
        purities.append(float(probs.max()))
        entropies.append(_entropy(probs))
        weights.append(len(values))

    return {
        "macro_category_purity": float(np.mean(purities)) if purities else None,
        "item_weighted_category_purity": (
            float(np.average(purities, weights=weights)) if purities else None
        ),
        "macro_category_entropy": (
            float(np.mean(entropies)) if entropies else None
        ),
        "category_item_coverage": (
            float(known_items / len(labels)) if len(labels) else 0.0
        ),
    }


def _topk_neighbors(embeddings, k=10, chunk_size=512):
    num_items = embeddings.shape[0]
    if num_items <= 1:
        return np.empty((num_items, 0), dtype=np.int64)
    k = min(k, num_items - 1)
    neighbors = np.empty((num_items, k), dtype=np.int64)
    for start in range(0, num_items, chunk_size):
        end = min(start + chunk_size, num_items)
        similarities = np.matmul(embeddings[start:end], embeddings.T)
        row_indices = np.arange(end - start)
        similarities[row_indices, np.arange(start, end)] = -np.inf
        selected = np.argpartition(-similarities, kth=k - 1, axis=1)[:, :k]
        neighbors[start:end] = selected
    return neighbors


def _neighbor_retention(neighbors, item_to_group):
    if neighbors.shape[1] == 0:
        return None
    retained = item_to_group[neighbors] == item_to_group[:, None]
    return float(retained.mean())


def _groups_from_codes(codes):
    grouped = defaultdict(list)
    for index, code in enumerate(codes):
        grouped[tuple(int(token) for token in code)].append(index)
    return list(grouped.values())


def _item_to_group(groups, num_items):
    result = np.empty(num_items, dtype=np.int64)
    for group_id, group in enumerate(groups):
        result[np.asarray(group, dtype=np.int64)] = group_id
    return result


def _random_groups(group_sizes, num_items, seed):
    rng = np.random.RandomState(seed)
    permutation = rng.permutation(num_items)
    groups = []
    offset = 0
    for size in group_sizes:
        groups.append(permutation[offset:offset + size])
        offset += size
    return groups


def _bootstrap_mean_ci(values, seed=2025, num_bootstrap=2000):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return [None, None]
    rng = np.random.RandomState(seed)
    samples = rng.choice(values, size=(num_bootstrap, values.size), replace=True)
    means = samples.mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def _load_embeddings(item_embedding_path, expected_items):
    frame = pd.read_parquet(item_embedding_path)
    if "ItemID" not in frame or "embedding" not in frame:
        raise ValueError("item_emb.parquet must contain ItemID and embedding columns.")
    item_ids = frame["ItemID"].to_numpy(dtype=np.int64)
    expected_ids = np.arange(1, expected_items + 1, dtype=np.int64)
    if not np.array_equal(item_ids, expected_ids):
        raise ValueError(
            "item_emb.parquet must be sorted by ItemID and cover exactly 1..N."
        )
    embeddings = np.stack(frame["embedding"].to_numpy(), axis=0).astype(np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Zero-norm item embeddings cannot be cosine-normalized.")
    return embeddings / norms


def _load_primary_categories(metadata_path, item_mapping_path, num_items):
    if not metadata_path or not item_mapping_path:
        return None
    item_mapping = np.load(item_mapping_path, allow_pickle=True).item()
    labels = np.empty(num_items, dtype=object)
    labels[:] = None
    with open(metadata_path, "r", encoding="utf-8") as handle:
        for line in handle:
            metadata = json.loads(line)
            asin = metadata.get("asin")
            item_id = item_mapping.get(asin)
            if item_id is None:
                continue
            categories = metadata.get("categories") or []
            if categories and categories[0]:
                labels[int(item_id) - 1] = str(categories[0][-1])
    return labels


def build_semantic_basket_report(
    code_path,
    item_embedding_path,
    output_dir,
    sid_depth=2,
    codebook_size=256,
    metadata_path=None,
    item_mapping_path=None,
    random_seeds=tuple(range(10)),
    neighbor_k=10,
    neighbor_chunk_size=512,
    minimum_mean_basket_size=1.5,
    maximum_mean_basket_size=50.0,
    maximum_item_singleton_rate=0.5,
    maximum_giant_item_ratio=0.05,
):
    codes = load_sid_codes(code_path, sid_depth, codebook_size=codebook_size)
    num_items = codes.shape[0]
    groups = _groups_from_codes(codes)
    group_sizes = np.asarray([len(group) for group in groups], dtype=np.int64)
    embeddings = _load_embeddings(item_embedding_path, num_items)
    categories = _load_primary_categories(
        metadata_path, item_mapping_path, num_items
    )
    neighbors = _topk_neighbors(
        embeddings, k=neighbor_k, chunk_size=neighbor_chunk_size
    )
    item_to_group = _item_to_group(groups, num_items)

    semantic_metrics = _similarity_metrics(embeddings, groups)
    semantic_metrics.update(_category_metrics(categories, groups))
    semantic_metrics["topk_neighbor_retention"] = _neighbor_retention(
        neighbors, item_to_group
    )

    random_runs = []
    for seed in random_seeds:
        random_groups = _random_groups(group_sizes, num_items, seed)
        random_item_to_group = _item_to_group(random_groups, num_items)
        run = {"seed": int(seed)}
        run.update(_similarity_metrics(embeddings, random_groups))
        run.update(_category_metrics(categories, random_groups))
        run["topk_neighbor_retention"] = _neighbor_retention(
            neighbors, random_item_to_group
        )
        random_runs.append(run)

    metric_names = [
        "pair_weighted_cosine",
        "item_weighted_cosine",
        "macro_basket_cosine",
        "macro_category_purity",
        "item_weighted_category_purity",
        "topk_neighbor_retention",
    ]
    comparisons = {}
    for name in metric_names:
        actual = semantic_metrics.get(name)
        random_values = [run[name] for run in random_runs if run.get(name) is not None]
        if actual is None or not random_values:
            comparisons[name] = None
            continue
        margins = [actual - value for value in random_values]
        comparisons[name] = {
            "actual": float(actual),
            "random_mean": float(np.mean(random_values)),
            "random_std": float(np.std(random_values, ddof=1)) if len(random_values) > 1 else 0.0,
            "margin": float(np.mean(margins)),
            "margin_bootstrap_95ci": _bootstrap_mean_ci(margins),
        }

    layer_stats = []
    for layer in range(sid_depth):
        _, counts = np.unique(codes[:, layer], return_counts=True)
        probabilities = counts.astype(np.float64) / num_items
        layer_stats.append({
            "layer": layer,
            "active_tokens": int(counts.size),
            "token_utilization": float(counts.size / codebook_size),
            "normalized_frequency_entropy": float(
                _entropy(probabilities) / math.log(codebook_size)
            ),
        })

    probabilities = group_sizes.astype(np.float64) / num_items
    giant_threshold = max(128, int(math.ceil(0.01 * num_items)))
    giant_items = int(group_sizes[group_sizes > giant_threshold].sum())
    required_semantic_metrics = [
        "macro_basket_cosine",
        "macro_category_purity",
        "topk_neighbor_retention",
    ]
    semantic_gates = {}
    for name in required_semantic_metrics:
        comparison = comparisons.get(name)
        lower_bound = (
            comparison["margin_bootstrap_95ci"][0]
            if comparison is not None
            else None
        )
        semantic_gates[name] = {
            "margin_bootstrap_95ci_lower": lower_bound,
            "passed": lower_bound is not None and lower_bound > 0,
        }

    gate_results = {
        "mean_basket_size_in_target_range": {
            "value": float(np.mean(group_sizes)),
            "target": [minimum_mean_basket_size, maximum_mean_basket_size],
            "passed": (
                minimum_mean_basket_size
                <= float(np.mean(group_sizes))
                <= maximum_mean_basket_size
            ),
        },
        "preferred_mean_basket_size_range": {
            "value": float(np.mean(group_sizes)),
            "target": [5.0, 50.0],
            "passed": 5.0 <= float(np.mean(group_sizes)) <= 50.0,
            "blocking": False,
        },
        "median_basket_size_above_one": {
            "value": float(np.median(group_sizes)),
            "target": "> 1",
            "passed": float(np.median(group_sizes)) > 1,
        },
        "item_level_singleton_rate": {
            "value": float(group_sizes[group_sizes == 1].sum() / num_items),
            "target": f"< {maximum_item_singleton_rate}",
            "passed": (
                float(group_sizes[group_sizes == 1].sum() / num_items)
                < maximum_item_singleton_rate
            ),
        },
        "giant_basket_item_ratio": {
            "value": float(giant_items / num_items),
            "target": f"< {maximum_giant_item_ratio}",
            "passed": float(giant_items / num_items) < maximum_giant_item_ratio,
        },
        "semantic_quality_above_random": semantic_gates,
    }
    flat_gate_values = [
        gate_results["mean_basket_size_in_target_range"]["passed"],
        gate_results["median_basket_size_above_one"]["passed"],
        gate_results["item_level_singleton_rate"]["passed"],
        gate_results["giant_basket_item_ratio"]["passed"],
    ] + [value["passed"] for value in semantic_gates.values()]
    report = {
        "sid_depth": int(sid_depth),
        "codebook_size": int(codebook_size),
        "number_of_items": int(num_items),
        "number_of_active_baskets": int(group_sizes.size),
        "theoretical_path_utilization": float(
            group_sizes.size / float(codebook_size ** sid_depth)
        ),
        "effective_basket_count": float(math.exp(_entropy(probabilities))),
        "basket_size_gini": _gini(group_sizes),
        "mean_basket_size": float(np.mean(group_sizes)),
        "median_basket_size": float(np.median(group_sizes)),
        "p95_basket_size": float(np.percentile(group_sizes, 95)),
        "max_basket_size": int(np.max(group_sizes)),
        "active_basket_singleton_rate": float(np.mean(group_sizes == 1)),
        "item_level_singleton_rate": float(
            group_sizes[group_sizes == 1].sum() / num_items
        ),
        "giant_basket_threshold": int(giant_threshold),
        "giant_basket_item_ratio": float(giant_items / num_items),
        "layer_statistics": layer_stats,
        "semantic_quality": semantic_metrics,
        "random_baselines": random_runs,
        "semantic_vs_random": comparisons,
        "gate_results": gate_results,
        "eligible_for_generator_experiments": bool(all(flat_gate_values)),
    }

    os.makedirs(output_dir, exist_ok=True)
    np.save(os.path.join(output_dir, "uid2sid.npy"), codes)
    _, sid_to_uids = build_sid_mappings(codes, codebook_size=codebook_size)
    serializable_mapping = {
        ",".join(str(token) for token in sid): uids
        for sid, uids in sorted(sid_to_uids.items())
    }
    with open(os.path.join(output_dir, "sid2uids.json"), "w", encoding="utf-8") as handle:
        json.dump(serializable_mapping, handle, ensure_ascii=False, indent=2)
    with open(os.path.join(output_dir, "stats.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    return report


def parse_args():
    parser = argparse.ArgumentParser(description="Build and assess semantic SID baskets.")
    parser.add_argument("--code_path", required=True)
    parser.add_argument("--item_embedding_path", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--sid_depth", type=int, default=2)
    parser.add_argument("--codebook_size", type=int, default=256)
    parser.add_argument("--metadata_path")
    parser.add_argument("--item_mapping_path")
    parser.add_argument("--neighbor_k", type=int, default=10)
    parser.add_argument("--neighbor_chunk_size", type=int, default=512)
    parser.add_argument("--random_seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--minimum_mean_basket_size", type=float, default=1.5)
    parser.add_argument("--maximum_mean_basket_size", type=float, default=50.0)
    parser.add_argument("--maximum_item_singleton_rate", type=float, default=0.5)
    parser.add_argument("--maximum_giant_item_ratio", type=float, default=0.05)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = build_semantic_basket_report(
        code_path=args.code_path,
        item_embedding_path=args.item_embedding_path,
        output_dir=args.output_dir,
        sid_depth=args.sid_depth,
        codebook_size=args.codebook_size,
        metadata_path=args.metadata_path,
        item_mapping_path=args.item_mapping_path,
        random_seeds=tuple(args.random_seeds),
        neighbor_k=args.neighbor_k,
        neighbor_chunk_size=args.neighbor_chunk_size,
        minimum_mean_basket_size=args.minimum_mean_basket_size,
        maximum_mean_basket_size=args.maximum_mean_basket_size,
        maximum_item_singleton_rate=args.maximum_item_singleton_rate,
        maximum_giant_item_ratio=args.maximum_giant_item_ratio,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
