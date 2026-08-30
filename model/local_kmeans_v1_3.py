"""Prepare fixed-depth LocalRQ2 baskets from the residual entering RQ3."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
import sys

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from rqvae.datasets import EmbDataset
from rqvae.models.rqvae import RQVAE


MAX_BASKET_SIZE = 16
MIN_NEW_CHILD_SIZE = 2
CODEBOOK_SIZE = 256
RESTARTS = 20
MAX_ITERATIONS = 100
RANDOM_SEEDS = tuple(range(100))


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def load_trusted(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def validate_preregistration(path):
    with open(path, "r", encoding="utf-8") as handle:
        value = json.load(handle)
    if value.get("experiment") != "d2_local_kmeans_v1.3":
        raise ValueError("Wrong preregistration experiment identifier.")
    mapping = value["mapping"]
    expected = {
        "split_original_d2_size_above": MAX_BASKET_SIZE,
        "maximum_child_size": MAX_BASKET_SIZE,
        "minimum_new_child_size": MIN_NEW_CHILD_SIZE,
        "random_state": 2025,
        "restarts": RESTARTS,
        "maximum_iterations": MAX_ITERATIONS,
        "local_rq2_capacity_per_rq1": CODEBOOK_SIZE,
        "vocabulary_size": 1025,
    }
    for key, expected_value in expected.items():
        if mapping.get(key) != expected_value:
            raise ValueError(f"Frozen mapping setting changed: {key}.")
    if value["training"].get("zero_shot") is not False:
        raise ValueError("LocalRQ2 zero-shot is forbidden.")
    return value


def verify_frozen_inputs(prereg):
    inputs = prereg["frozen_inputs"]
    pairs = (
        ("rqvae_checkpoint", "rqvae_checkpoint_sha256"),
        ("item_embeddings", "item_embeddings_sha256"),
        ("rq_codes", "rq_codes_sha256"),
    )
    observed = {}
    for path_key, hash_key in pairs:
        path = inputs[path_key]
        value = sha256_file(path)
        if value != inputs[hash_key]:
            raise ValueError(f"Frozen input hash mismatch: {path}.")
        observed[path_key] = value
    return observed


def build_rqvae(checkpoint_path, embedding_dim):
    checkpoint = load_trusted(checkpoint_path)
    args = checkpoint["args"]
    model = RQVAE(
        in_dim=embedding_dim,
        num_emb_list=args.num_emb_list,
        e_dim=args.e_dim,
        layers=args.layers,
        dropout_prob=args.dropout_prob,
        bn=args.bn,
        loss_type=args.loss_type,
        quant_loss_weight=args.quant_loss_weight,
        beta=getattr(args, "beta", 0.25),
        kmeans_init=args.kmeans_init,
        kmeans_iters=args.kmeans_iters,
        sk_epsilons=args.sk_epsilons,
        sk_iters=args.sk_iters,
    )
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model


def second_residual(encoded, raw_codes, first_codebook, second_codebook):
    """Use frozen RQ1/RQ2 assignments; never recompute nearest codes."""
    return (
        encoded
        - first_codebook[raw_codes[:, 0]]
        - second_codebook[raw_codes[:, 1]]
    )


@torch.no_grad()
def export_second_residuals(
    checkpoint_path, embedding_path, code_path, output_path, device,
    batch_size=512, num_workers=4,
):
    dataset = EmbDataset(embedding_path)
    raw_codes = np.load(code_path, allow_pickle=False)
    if raw_codes.ndim != 2 or raw_codes.shape[1] < 2:
        raise ValueError("Frozen RQ code file must contain at least two layers.")
    if len(dataset) != len(raw_codes):
        raise ValueError("Embedding rows and RQ code rows are not UID-aligned.")
    model = build_rqvae(checkpoint_path, dataset.dim).to(device).eval()
    if len(model.rq.vq_layers) < 3:
        raise ValueError("The frozen RQ-VAE has no RQ3 input residual.")
    first_two = np.asarray(raw_codes[:, :2], dtype=np.int64)
    limits = [layer.n_e for layer in model.rq.vq_layers[:2]]
    if np.any(first_two < 0) or any(
        np.any(first_two[:, depth] >= limits[depth]) for depth in range(2)
    ):
        raise ValueError("Frozen RQ1/RQ2 codes exceed checkpoint codebooks.")

    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    residuals = []
    start = 0
    for embeddings in loader:
        embeddings = embeddings.to(device)
        stop = start + embeddings.shape[0]
        codes = torch.as_tensor(first_two[start:stop], device=device)
        encoded = model.encoder(embeddings)
        residual = second_residual(
            encoded, codes,
            model.rq.vq_layers[0].embedding.weight,
            model.rq.vq_layers[1].embedding.weight,
        )
        residual = torch.nn.functional.normalize(residual, dim=-1)
        residuals.append(residual.cpu().numpy().astype(np.float32))
        start = stop
    values = np.concatenate(residuals, axis=0)
    if values.shape[0] != len(raw_codes) or not np.isfinite(values).all():
        raise AssertionError("Exported residual matrix is incomplete or non-finite.")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.save(output_path, values)
    return {
        "item_count": int(values.shape[0]),
        "residual_dimension": int(values.shape[1]),
        "residual_norm_min": float(np.linalg.norm(values, axis=1).min()),
        "residual_norm_max": float(np.linalg.norm(values, axis=1).max()),
        "definition": "encoder(item)-RQ1_codebook[frozen_code]-RQ2_codebook[frozen_code]",
        "requantized": False,
        "sha256": sha256_file(output_path),
    }


def _normalize_centers(values):
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("A Local K-Means center has zero norm.")
    return values / norms


def constrained_assignment(vectors, centers, minimum=2, maximum=16):
    """Maximize cosine similarity with deterministic lower/upper capacities."""
    count, clusters = len(vectors), len(centers)
    if not (clusters * minimum <= count <= clusters * maximum):
        raise ValueError("Requested cluster capacities are infeasible.")
    similarities = vectors @ centers.T
    mandatory_slots = np.repeat(np.arange(clusters), minimum)
    rows, chosen_items = linear_sum_assignment(
        -similarities[:, mandatory_slots].T
    )
    del rows
    labels = np.full(count, -1, dtype=np.int64)
    labels[chosen_items] = mandatory_slots
    remaining_items = np.flatnonzero(labels < 0)
    optional_slots = np.repeat(np.arange(clusters), maximum - minimum)
    if len(remaining_items):
        item_rows, slot_columns = linear_sum_assignment(
            -similarities[remaining_items][:, optional_slots]
        )
        labels[remaining_items[item_rows]] = optional_slots[slot_columns]
    if np.any(labels < 0):
        raise AssertionError("Capacity assignment left an item unassigned.")
    sizes = np.bincount(labels, minlength=clusters)
    if sizes.min() < minimum or sizes.max() > maximum:
        raise AssertionError("Capacity assignment violated a cluster bound.")
    return labels


def _canonicalize(labels, uids):
    cluster_order = sorted(
        range(int(labels.max()) + 1),
        key=lambda cluster: int(np.min(uids[labels == cluster])),
    )
    remap = {old: new for new, old in enumerate(cluster_order)}
    return np.asarray([remap[int(label)] for label in labels], dtype=np.int64)


def capacity_spherical_kmeans(
    vectors, uids, clusters, seed=2025, restarts=20, max_iterations=100,
):
    vectors = np.asarray(vectors, dtype=np.float64)
    vectors = _normalize_centers(vectors)
    uids = np.asarray(uids, dtype=np.int64)
    best = None
    for restart in range(restarts):
        initial = KMeans(
            n_clusters=clusters,
            init="k-means++",
            n_init=1,
            max_iter=max_iterations,
            random_state=seed + restart,
        ).fit(vectors).cluster_centers_
        centers = _normalize_centers(initial)
        previous = None
        for _ in range(max_iterations):
            labels = constrained_assignment(vectors, centers)
            labels = _canonicalize(labels, uids)
            centers = _normalize_centers(np.stack([
                vectors[labels == cluster].mean(axis=0)
                for cluster in range(clusters)
            ]))
            if previous is not None and np.array_equal(labels, previous):
                break
            previous = labels.copy()
        score = float(np.sum(vectors * centers[labels], dtype=np.float64))
        tie = tuple(int(value) for value in labels)
        candidate = (score, tie, labels.copy(), centers.copy())
        if best is None or score > best[0] + 1e-12 or (
            abs(score - best[0]) <= 1e-12 and tie < best[1]
        ):
            best = candidate
    return best[2], best[3], best[0]


def _pair_cosine_sum(vectors):
    count = len(vectors)
    if count < 2:
        return 0.0, 0
    summed = vectors.sum(axis=0)
    pair_sum = (float(summed @ summed) - count) / 2.0
    return pair_sum, count * (count - 1) // 2


def pair_weighted_cosine(groups, residuals):
    total, pairs = 0.0, 0
    for members in groups:
        value, count = _pair_cosine_sum(residuals[np.asarray(members) - 1])
        total += value
        pairs += count
    return float(total / pairs) if pairs else None


def build_local_mapping(raw_codes, residuals, seed=2025):
    raw_codes = np.asarray(raw_codes, dtype=np.int64)
    if raw_codes.ndim != 2 or raw_codes.shape[1] < 2:
        raise ValueError("RQ codes must contain RQ1 and RQ2.")
    if len(raw_codes) != len(residuals):
        raise ValueError("Codes and residuals are not UID-aligned.")
    if np.any(raw_codes[:, :2] < 0) or np.any(raw_codes[:, :2] >= CODEBOOK_SIZE):
        raise ValueError("RQ1/RQ2 raw codes must be in 0..255.")

    original = defaultdict(list)
    used_by_rq1 = defaultdict(set)
    for index, (rq1, rq2) in enumerate(raw_codes[:, :2]):
        uid = index + 1
        original[(int(rq1), int(rq2))].append(uid)
        used_by_rq1[int(rq1)].add(int(rq2))
    required_by_rq1 = {rq1: len(values) for rq1, values in used_by_rq1.items()}
    for (rq1, _), members in original.items():
        if len(members) > MAX_BASKET_SIZE:
            required_by_rq1[rq1] += math.ceil(len(members) / MAX_BASKET_SIZE) - 1
    overflow = {rq1: count for rq1, count in required_by_rq1.items() if count > 256}
    if overflow:
        raise ValueError(f"LocalRQ2 capacity exceeds 256: {overflow}.")

    local_codes = np.asarray(raw_codes[:, :2], dtype=np.int64).copy()
    available = {
        rq1: [value for value in range(256) if value not in used]
        for rq1, used in used_by_rq1.items()
    }
    records = []
    centroids = []
    split_groups = []
    original_large_members = []
    for (rq1, old_rq2), members in sorted(original.items()):
        if len(members) <= MAX_BASKET_SIZE:
            continue
        member_array = np.asarray(members, dtype=np.int64)
        cluster_count = math.ceil(len(members) / MAX_BASKET_SIZE)
        labels, centers, objective = capacity_spherical_kmeans(
            residuals[member_array - 1], member_array, cluster_count, seed=seed,
            restarts=RESTARTS, max_iterations=MAX_ITERATIONS,
        )
        clusters = [member_array[labels == value].tolist() for value in range(cluster_count)]
        keep = min(
            range(cluster_count), key=lambda value: (-len(clusters[value]), min(clusters[value]))
        )
        ordered_new = sorted(
            (value for value in range(cluster_count) if value != keep),
            key=lambda value: min(clusters[value]),
        )
        assigned = {keep: old_rq2}
        for cluster in ordered_new:
            if not available[rq1]:
                raise AssertionError("Prechecked LocalRQ2 capacity unexpectedly exhausted.")
            assigned[cluster] = available[rq1].pop(0)
        for cluster in range(cluster_count):
            new_rq2 = int(assigned[cluster])
            cluster_members = sorted(int(uid) for uid in clusters[cluster])
            local_codes[np.asarray(cluster_members) - 1, 1] = new_rq2
            centroid_index = len(centroids)
            centroids.append(centers[cluster].astype(np.float32))
            split_groups.append(cluster_members)
            records.append({
                "rq1": rq1,
                "old_rq2": old_rq2,
                "local_cluster": cluster,
                "new_rq2": new_rq2,
                "retains_original_rq2": cluster == keep,
                "member_count": len(cluster_members),
                "minimum_uid": min(cluster_members),
                "members": cluster_members,
                "centroid_index": centroid_index,
                "objective_total": objective,
            })
        original_large_members.append(sorted(members))

    final_groups = defaultdict(list)
    for uid, pair in enumerate(local_codes, start=1):
        final_groups[tuple(int(value) for value in pair)].append(uid)
    mapped = [uid for members in final_groups.values() for uid in members]
    expected = list(range(1, len(raw_codes) + 1))
    if sorted(mapped) != expected or len(mapped) != len(set(mapped)):
        raise AssertionError("LocalRQ2 mapping does not partition UIDs exactly once.")
    if max(map(len, final_groups.values())) > MAX_BASKET_SIZE:
        raise AssertionError("A LocalRQ2 basket exceeds size 16.")
    for pair, members in original.items():
        if len(members) <= MAX_BASKET_SIZE and final_groups[pair] != members:
            raise AssertionError("An ordinary d2 basket changed unexpectedly.")
    if any(not (2 <= len(group) <= 16) for group in split_groups):
        raise AssertionError("A new split child violates size 2..16.")

    actual_cosine = pair_weighted_cosine(split_groups, residuals)
    random_values = []
    group_sizes_by_parent = []
    for parent_members in original_large_members:
        children = [
            record["members"] for record in records
            if set(record["members"]).issubset(set(parent_members))
        ]
        group_sizes_by_parent.append([len(child) for child in children])
    for random_seed in RANDOM_SEEDS:
        rng = np.random.RandomState(random_seed)
        random_groups = []
        for members, sizes in zip(original_large_members, group_sizes_by_parent):
            shuffled = np.asarray(members, dtype=np.int64).copy()
            rng.shuffle(shuffled)
            start = 0
            for size in sizes:
                random_groups.append(shuffled[start:start + size].tolist())
                start += size
        random_values.append(pair_weighted_cosine(random_groups, residuals))
    random_values = np.asarray(random_values, dtype=np.float64)
    margins = actual_cosine - random_values
    semantic_gate = bool(np.percentile(margins, 2.5) > 0)

    metadata = {
        "uid_count": len(raw_codes),
        "original_d2_basket_count": len(original),
        "original_large_basket_count": len(original_large_members),
        "local_basket_count": len(final_groups),
        "new_split_child_count": len(split_groups),
        "maximum_basket_size": max(map(len, final_groups.values())),
        "uid_coverage": 1.0,
        "duplicate_uid_entries": 0,
        "ordinary_baskets_unchanged": True,
        "all_sids_fixed_depth_two": True,
        "rq1_capacity_required_max": max(required_by_rq1.values()),
        "semantic_random_baseline": {
            "actual_pair_weighted_cosine": actual_cosine,
            "random_mean": float(random_values.mean()),
            "random_std": float(random_values.std(ddof=1)),
            "random_empirical_95ci": [
                float(np.percentile(random_values, 2.5)),
                float(np.percentile(random_values, 97.5)),
            ],
            "margin_empirical_95ci": [
                float(np.percentile(margins, 2.5)),
                float(np.percentile(margins, 97.5)),
            ],
            "significantly_above_size_matched_random": semantic_gate,
            "random_seeds": list(RANDOM_SEEDS),
        },
    }
    metadata["offline_gate"] = {
        "uid_coverage_100_percent": metadata["uid_coverage"] == 1.0,
        "no_duplicate_uid": metadata["duplicate_uid_entries"] == 0,
        "ordinary_baskets_unchanged": True,
        "maximum_size_at_most_16": metadata["maximum_basket_size"] <= 16,
        "new_children_size_2_to_16": True,
        "fixed_depth_two": True,
        "rq1_capacity_at_most_256": metadata["rq1_capacity_required_max"] <= 256,
        "semantic_cosine_significant": semantic_gate,
    }
    metadata["offline_gate"]["passed"] = all(metadata["offline_gate"].values())
    allowed = defaultdict(list)
    for rq1, rq2 in final_groups:
        allowed[rq1].append(rq2)
    allowed = {str(rq1): sorted(values) for rq1, values in allowed.items()}
    return local_codes, dict(final_groups), records, np.asarray(centroids), allowed, metadata


def save_mapping_artifacts(output_dir, values):
    local_codes, groups, records, centroids, allowed, metadata = values
    os.makedirs(output_dir, exist_ok=True)
    paths = {
        "uid_to_local_sid": os.path.join(output_dir, "uid_to_local_sid.npy"),
        "local_sid_to_uids": os.path.join(output_dir, "local_sid_to_uids.json"),
        "old_sid_cluster_to_local_rq2": os.path.join(
            output_dir, "old_sid_cluster_to_local_rq2.json"
        ),
        "cluster_centroids": os.path.join(output_dir, "cluster_centroids.npy"),
        "allowed_local_rq2_by_rq1": os.path.join(
            output_dir, "allowed_local_rq2_by_rq1.json"
        ),
        "mapping_report": os.path.join(output_dir, "mapping_report.json"),
    }
    np.save(paths["uid_to_local_sid"], local_codes)
    write_json(paths["local_sid_to_uids"], {
        f"{rq1},{rq2}": members for (rq1, rq2), members in sorted(groups.items())
    })
    write_json(paths["old_sid_cluster_to_local_rq2"], records)
    np.save(paths["cluster_centroids"], centroids)
    write_json(paths["allowed_local_rq2_by_rq1"], allowed)
    metadata["artifact_sha256"] = {
        key: sha256_file(path) for key, path in paths.items()
        if key != "mapping_report"
    }
    write_json(paths["mapping_report"], metadata)
    return paths, metadata


def parse_args():
    parser = argparse.ArgumentParser(description="LocalRQ2 mapping preparation")
    parser.add_argument("--mode", choices=["export_residual", "build_mapping"], required=True)
    parser.add_argument("--preregistration", required=True)
    parser.add_argument("--residual_path", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--num_workers", type=int, default=4)
    return parser.parse_args()


def main(args):
    prereg = validate_preregistration(args.preregistration)
    hashes = verify_frozen_inputs(prereg)
    frozen = prereg["frozen_inputs"]
    if args.mode == "export_residual":
        result = export_second_residuals(
            frozen["rqvae_checkpoint"], frozen["item_embeddings"],
            frozen["rq_codes"], args.residual_path, torch.device(args.device),
            args.batch_size, args.num_workers,
        )
        result["verified_frozen_inputs"] = hashes
        write_json(os.path.join(args.output_dir, "residual_report.json"), result)
        return result
    residuals = np.load(args.residual_path, allow_pickle=False)
    raw_codes = np.load(frozen["rq_codes"], allow_pickle=False)
    paths, metadata = save_mapping_artifacts(
        args.output_dir, build_local_mapping(raw_codes, residuals)
    )
    return {"paths": paths, "metadata": metadata, "verified_frozen_inputs": hashes}


if __name__ == "__main__":
    print(json.dumps(main(parse_args()), ensure_ascii=False, indent=2))
