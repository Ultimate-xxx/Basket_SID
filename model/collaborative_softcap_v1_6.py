"""Train-only LightGCN and deterministic soft-cap Collaborative SID mapping."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os

import numpy as np
import pandas as pd
import torch


EXPERIMENT = "tiger4_collab_softcap_v1.6"
ITEM_COUNT = 12101
MAX_ACTIVE_RQ1 = 255
COLD_RQ1 = 255
MAX_BASKET_SIZE = 16
LOCAL_CODE_CAPACITY = 256
RANDOM_SEEDS = tuple(range(100))


def write_json(path, value):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_preregistration(path):
    with open(path, "r", encoding="utf-8") as handle:
        value = json.load(handle)
    if value.get("experiment") != EXPERIMENT:
        raise ValueError("Wrong v1.6 preregistration identifier.")
    mapping = value["collaborative_mapping"]
    frozen = {
        "maximum_active_first_level_slots": MAX_ACTIVE_RQ1,
        "cold_first_level_slot": COLD_RQ1,
        "second_level_maximum_size": MAX_BASKET_SIZE,
        "second_level_minimum_size": None,
        "capacity_alpha": 0.1,
        "singleton_beta": 0.25,
        "second_level_restarts": 20,
        "second_level_max_iterations": 100,
    }
    for key, expected in frozen.items():
        if mapping.get(key) != expected:
            raise ValueError(f"Frozen mapping setting changed: {key}.")
    if not mapping.get("allow_unused_first_level_slots"):
        raise ValueError("Unused first-level slots must remain allowed.")
    if mapping.get("cold_item_rule") != "one singleton per train-cold UID":
        raise ValueError("Cold item policy changed.")
    return value


def verify_frozen_inputs(prereg):
    frozen = prereg["frozen_inputs"]
    observed = {}
    for path_key, hash_key in (
        ("train_interactions", "train_interactions_sha256"),
        ("unique_rq_codes", "unique_rq_codes_sha256"),
    ):
        path = frozen[path_key]
        digest = sha256_file(path)
        if digest != frozen[hash_key]:
            raise ValueError(f"Frozen input hash mismatch: {path}.")
        observed[path_key] = digest
    return observed


def load_train_graph(path, item_count=ITEM_COUNT):
    """Build a binary graph from train history and train target only."""
    frame = pd.read_parquet(path, columns=["user", "history", "target"])
    users = np.unique(frame["user"].to_numpy(np.int64))
    user_to_index = {int(uid): index for index, uid in enumerate(users)}
    edge_users, edge_items, raw_items = [], [], []
    for row in frame.itertuples(index=False):
        items = [int(value) for value in row.history] + [int(row.target)]
        if any(value < 1 or value > item_count for value in items):
            raise ValueError("Train graph contains an out-of-range item ID.")
        user_index = user_to_index[int(row.user)]
        edge_users.extend([user_index] * len(items))
        edge_items.extend(value - 1 for value in items)
        raw_items.extend(value - 1 for value in items)
    frequency = np.bincount(raw_items, minlength=item_count).astype(np.int64)
    edges = np.unique(
        np.stack([edge_users, edge_items], axis=1).astype(np.int64), axis=0
    )
    return {
        "user_ids": users,
        "edge_users": edges[:, 0],
        "edge_items": edges[:, 1],
        "raw_frequency": frequency,
        "covered": frequency > 0,
        "raw_interaction_count": len(raw_items),
        "deduplicated_edge_count": len(edges),
    }


def normalized_bipartite_adjacency(edge_users, edge_items, user_count, item_count, device):
    user = torch.as_tensor(edge_users, dtype=torch.long, device=device)
    item = torch.as_tensor(edge_items, dtype=torch.long, device=device) + user_count
    rows = torch.cat([user, item])
    columns = torch.cat([item, user])
    degree = torch.bincount(rows, minlength=user_count + item_count).float()
    weights = degree[rows].rsqrt() * degree[columns].rsqrt()
    return torch.sparse_coo_tensor(
        torch.stack([rows, columns]), weights,
        (user_count + item_count, user_count + item_count), device=device,
    ).coalesce()


class LightGCN(torch.nn.Module):
    def __init__(self, user_count, item_count, dimension, layers):
        super().__init__()
        self.user_count = int(user_count)
        self.layers = int(layers)
        self.user_embedding = torch.nn.Embedding(user_count, dimension)
        self.item_embedding = torch.nn.Embedding(item_count, dimension)
        torch.nn.init.xavier_uniform_(self.user_embedding.weight)
        torch.nn.init.xavier_uniform_(self.item_embedding.weight)

    def propagate(self, adjacency):
        value = torch.cat([self.user_embedding.weight, self.item_embedding.weight])
        values = [value]
        for _ in range(self.layers):
            value = torch.sparse.mm(adjacency, value)
            values.append(value)
        value = torch.stack(values).mean(dim=0)
        return value[:self.user_count], value[self.user_count:]


def sample_negatives(edge_users, item_count, observed_keys, seed):
    rng = np.random.RandomState(seed)
    negatives = rng.randint(0, item_count, size=len(edge_users), dtype=np.int64)
    keys = edge_users.astype(np.int64) * item_count + negatives
    invalid = np.isin(keys, observed_keys, assume_unique=False)
    while invalid.any():
        negatives[invalid] = rng.randint(0, item_count, size=int(invalid.sum()))
        keys[invalid] = edge_users[invalid].astype(np.int64) * item_count + negatives[invalid]
        invalid = np.isin(keys, observed_keys, assume_unique=False)
    return negatives


def train_lightgcn(graph, settings, device):
    seed = int(settings["random_seed"])
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    user_count = len(graph["user_ids"])
    item_count = len(graph["raw_frequency"])
    edge_users_np = graph["edge_users"].astype(np.int64)
    edge_items_np = graph["edge_items"].astype(np.int64)
    observed = np.unique(edge_users_np * item_count + edge_items_np)
    adjacency = normalized_bipartite_adjacency(
        edge_users_np, edge_items_np, user_count, item_count, device
    )
    model = LightGCN(
        user_count, item_count, settings["embedding_dimension"],
        settings["propagation_layers"],
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(settings["learning_rate"]))
    edge_users = torch.as_tensor(edge_users_np, dtype=torch.long, device=device)
    edge_items = torch.as_tensor(edge_items_np, dtype=torch.long, device=device)
    history = []
    for epoch in range(1, int(settings["epochs"]) + 1):
        negatives_np = sample_negatives(edge_users_np, item_count, observed, seed + epoch)
        negatives = torch.as_tensor(negatives_np, dtype=torch.long, device=device)
        optimizer.zero_grad(set_to_none=True)
        users, items = model.propagate(adjacency)
        positive = (users[edge_users] * items[edge_items]).sum(dim=1)
        negative = (users[edge_users] * items[negatives]).sum(dim=1)
        bpr = -torch.nn.functional.logsigmoid(positive - negative).mean()
        base = (
            model.user_embedding(edge_users).square().sum(dim=1)
            + model.item_embedding(edge_items).square().sum(dim=1)
            + model.item_embedding(negatives).square().sum(dim=1)
        ).mean() / 2.0
        loss = bpr + float(settings["l2_regularization"]) * base
        if not torch.isfinite(loss):
            raise ValueError(f"Non-finite LightGCN loss at epoch {epoch}.")
        loss.backward()
        optimizer.step()
        history.append({
            "epoch": epoch, "loss": float(loss.detach().cpu()),
            "bpr": float(bpr.detach().cpu()),
            "regularization": float(base.detach().cpu()),
        })
    model.eval()
    with torch.no_grad():
        _, embeddings = model.propagate(adjacency)
        embeddings = torch.nn.functional.normalize(embeddings, dim=1)
    return model.state_dict(), embeddings.cpu().numpy().astype(np.float32), history


def normalize_rows(vectors):
    vectors = np.asarray(vectors, dtype=np.float64)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms <= 1e-12) or not np.isfinite(vectors).all():
        raise ValueError("Cluster vectors must be finite and non-zero.")
    return vectors / norms


def spherical_kmeanspp(vectors, clusters, rng):
    first = int(rng.randint(len(vectors)))
    chosen = [first]
    closest = 1.0 - vectors @ vectors[first]
    for _ in range(1, clusters):
        weights = np.maximum(closest, 0.0) ** 2
        weights[np.asarray(chosen)] = 0.0
        if weights.sum() <= 1e-15:
            remaining = np.setdiff1d(np.arange(len(vectors)), np.asarray(chosen))
            selected = int(remaining[0])
        else:
            selected = int(rng.choice(len(vectors), p=weights / weights.sum()))
        chosen.append(selected)
        closest = np.minimum(closest, 1.0 - vectors @ vectors[selected])
    return np.asarray(chosen, dtype=np.int64)


def canonicalize_labels(labels, uids):
    labels = np.asarray(labels, dtype=np.int64)
    active = sorted(
        np.unique(labels).tolist(),
        key=lambda label: int(np.min(uids[labels == label])),
    )
    remap = {old: new for new, old in enumerate(active)}
    return np.asarray([remap[int(value)] for value in labels], dtype=np.int64)


def spherical_kmeans_allow_empty(
    vectors, uids, maximum_clusters=MAX_ACTIVE_RQ1, restarts=20,
    max_iterations=100, seed=2025,
):
    """Deactivate empty centroids instead of splitting donor clusters to refill them."""
    vectors = normalize_rows(vectors)
    uids = np.asarray(uids, dtype=np.int64)
    requested = min(int(maximum_clusters), len(vectors))
    best = None
    for restart in range(int(restarts)):
        rng = np.random.RandomState(int(seed) + restart)
        centers = vectors[spherical_kmeanspp(vectors, requested, rng)].copy()
        active = np.ones(requested, dtype=bool)
        previous = None
        for _ in range(int(max_iterations)):
            active_ids = np.flatnonzero(active)
            labels = active_ids[np.argmax(vectors @ centers[active_ids].T, axis=1)]
            counts = np.bincount(labels, minlength=requested)
            active_before = active.copy()
            active[active & (counts == 0)] = False
            for label in np.flatnonzero(active):
                center = vectors[labels == label].sum(axis=0)
                norm = np.linalg.norm(center)
                if norm > 1e-12:
                    centers[label] = center / norm
            if (
                previous is not None
                and np.array_equal(labels, previous)
                and np.array_equal(active, active_before)
            ):
                break
            previous = labels.copy()
        labels = canonicalize_labels(labels, uids)
        centroids = np.stack([
            normalize_rows(vectors[labels == label].sum(axis=0, keepdims=True))[0]
            for label in range(int(labels.max()) + 1)
        ])
        distortion = float(np.sum(1.0 - np.sum(vectors * centroids[labels], axis=1)))
        key = (distortion, tuple(labels.tolist()))
        if best is None or key < best[0]:
            best = (key, labels.copy(), centroids.copy())
    return best[1], best[2], best[0][0], requested


def objective_parts(vectors, labels, alpha=0.1, beta=0.25):
    vectors = normalize_rows(vectors)
    labels = np.asarray(labels, dtype=np.int64)
    clusters = int(labels.max()) + 1
    sizes = np.bincount(labels, minlength=clusters)
    if np.any(sizes <= 0):
        raise ValueError("Local objective received an empty cluster.")
    sums = np.zeros((clusters, vectors.shape[1]), dtype=np.float64)
    np.add.at(sums, labels, vectors)
    norms = np.linalg.norm(sums, axis=1)
    centroids = np.zeros_like(sums)
    nonzero = norms > 1e-12
    centroids[nonzero] = sums[nonzero] / norms[nonzero, None]
    for label in np.flatnonzero(~nonzero):
        centroids[label] = vectors[np.flatnonzero(labels == label)[0]]
    # For normalized points and centroid mu=S/||S||:
    # sum_i(1-x_i dot mu_c) = n - sum_c ||S_c||.
    distortion = float(len(vectors) - norms.sum())
    target = len(vectors) / clusters
    capacity = float(np.sum((sizes - target) ** 2) / MAX_BASKET_SIZE)
    singleton = int(np.sum(sizes == 1))
    return {
        "total": distortion + float(alpha) * capacity + float(beta) * singleton,
        "cosine_distortion": distortion,
        "capacity_loss": capacity,
        "singleton_loss": singleton,
        "centroids": centroids,
        "sizes": sizes,
    }


def initial_capacitated_assignment(vectors, centers, seed_indices, maximum=16):
    labels = np.full(len(vectors), -1, dtype=np.int64)
    sizes = np.zeros(len(centers), dtype=np.int64)
    for label, index in enumerate(seed_indices):
        labels[index], sizes[label] = label, 1
    remaining = np.flatnonzero(labels < 0)
    similarity = vectors[remaining] @ centers.T
    order = remaining[np.lexsort((remaining, -np.max(similarity, axis=1)))]
    for index in order:
        available = np.flatnonzero(sizes < maximum)
        if not len(available):
            raise AssertionError("Hard capacity assignment ran out of slots.")
        label = int(available[np.argmax(vectors[index] @ centers[available].T)])
        labels[index], sizes[label] = label, sizes[label] + 1
    return labels


def refine_softcap(vectors, uids, labels, alpha, beta, maximum, max_iterations):
    vectors = normalize_rows(vectors)
    labels = labels.copy()
    clusters = int(labels.max()) + 1
    sizes = np.bincount(labels, minlength=clusters).astype(np.int64)
    sums = np.zeros((clusters, vectors.shape[1]), dtype=np.float64)
    np.add.at(sums, labels, vectors)
    target_size = len(vectors) / clusters

    def total_value(current_sums, current_sizes):
        distortion = len(vectors) - np.linalg.norm(current_sums, axis=1).sum()
        capacity = np.sum((current_sizes - target_size) ** 2) / MAX_BASKET_SIZE
        singleton = np.sum(current_sizes == 1)
        return float(distortion + alpha * capacity + beta * singleton)

    current_total = total_value(sums, sizes)
    uid_order = np.argsort(uids, kind="stable")
    for _ in range(int(max_iterations)):
        changed = False
        for index in uid_order:
            source = int(labels[index])
            if sizes[source] <= 1:
                continue
            best_total, best_label = current_total, source
            for target in range(clusters):
                if target == source or sizes[target] >= maximum:
                    continue
                trial_sums = sums.copy()
                trial_sizes = sizes.copy()
                trial_sums[source] -= vectors[index]
                trial_sums[target] += vectors[index]
                trial_sizes[source] -= 1
                trial_sizes[target] += 1
                candidate = total_value(trial_sums, trial_sizes)
                if (candidate, target) < (best_total, best_label):
                    best_total, best_label = candidate, target
            if best_label != source and best_total < current_total - 1e-12:
                sums[source] -= vectors[index]
                sums[best_label] += vectors[index]
                sizes[source] -= 1
                sizes[best_label] += 1
                labels[index] = best_label
                current_total, changed = best_total, True
        for left_position, left in enumerate(uid_order):
            for right in uid_order[left_position + 1:]:
                left_label, right_label = int(labels[left]), int(labels[right])
                if left_label == right_label:
                    continue
                old_norm = np.linalg.norm(sums[left_label]) + np.linalg.norm(sums[right_label])
                left_sum = sums[left_label] - vectors[left] + vectors[right]
                right_sum = sums[right_label] - vectors[right] + vectors[left]
                new_norm = np.linalg.norm(left_sum) + np.linalg.norm(right_sum)
                candidate = current_total - (new_norm - old_norm)
                if candidate < current_total - 1e-12:
                    sums[left_label], sums[right_label] = left_sum, right_sum
                    labels[left], labels[right] = right_label, left_label
                    current_total, changed = candidate, True
        if not changed:
            break
    return canonicalize_labels(labels, uids)


def softcap_spherical_local_kmeans(
    vectors, uids, clusters, seed=2025, restarts=20, max_iterations=100,
    alpha=0.1, beta=0.25, maximum=MAX_BASKET_SIZE,
):
    vectors = normalize_rows(vectors)
    uids = np.asarray(uids, dtype=np.int64)
    clusters = int(clusters)
    if clusters <= 0 or clusters > len(vectors):
        raise ValueError("Invalid local cluster count.")
    if len(vectors) > clusters * maximum:
        raise ValueError("Requested local clusters cannot satisfy maximum size 16.")
    best = None
    for restart in range(int(restarts)):
        rng = np.random.RandomState(int(seed) + restart)
        seeds = spherical_kmeanspp(vectors, clusters, rng)
        labels = initial_capacitated_assignment(vectors, vectors[seeds], seeds, maximum)
        labels = refine_softcap(vectors, uids, labels, alpha, beta, maximum, max_iterations)
        parts = objective_parts(vectors, labels, alpha, beta)
        if int(parts["sizes"].max()) > maximum:
            raise AssertionError("Soft-cap local K-Means violated hard capacity.")
        key = (parts["total"], tuple(labels.tolist()))
        if best is None or key < best[0]:
            best = (key, labels.copy(), parts)
    return best[1], best[2]


def pair_weighted_cosine(groups, embeddings):
    vectors = normalize_rows(embeddings)
    numerator, denominator = 0.0, 0
    for group in groups:
        if len(group) < 2:
            continue
        selected = vectors[np.asarray(group, dtype=np.int64) - 1]
        denominator += len(group) * (len(group) - 1) // 2
        numerator += (float(np.square(selected.sum(axis=0)).sum()) - len(group)) / 2.0
    return float(numerator / denominator) if denominator else None


def build_collaborative_mapping(
    embeddings, covered, semantic_codes, train_frequency=None, seed=2025,
    maximum_coarse_clusters=MAX_ACTIVE_RQ1, first_n_init=20,
    alpha=0.1, beta=0.25,
):
    embeddings = normalize_rows(embeddings)
    covered = np.asarray(covered, dtype=bool)
    semantic_codes = np.asarray(semantic_codes, dtype=np.int64)
    if len(embeddings) != len(covered) or len(covered) != len(semantic_codes):
        raise ValueError("Collaborative and TIGER mappings are not UID aligned.")
    train_frequency = (
        covered.astype(np.int64) if train_frequency is None
        else np.asarray(train_frequency, dtype=np.int64)
    )
    active_indices, cold_indices = np.flatnonzero(covered), np.flatnonzero(~covered)
    active_vectors, active_uids = embeddings[active_indices], active_indices + 1
    coarse, _, coarse_distortion, requested = spherical_kmeans_allow_empty(
        active_vectors, active_uids, maximum_coarse_clusters, first_n_init, 100, seed
    )
    coarse_count = int(coarse.max()) + 1
    if coarse_count > MAX_ACTIVE_RQ1:
        raise AssertionError("CollaborativeRQ1 exceeded raw slots 0..254.")

    codes = np.full((len(covered), 2), -1, dtype=np.int64)
    records, centroids, active_groups = [], [], []
    for raw_rq1 in range(coarse_count):
        positions = np.flatnonzero(coarse == raw_rq1)
        uids, vectors = active_uids[positions], active_vectors[positions]
        clusters = math.ceil(len(uids) / MAX_BASKET_SIZE)
        if clusters > LOCAL_CODE_CAPACITY:
            raise ValueError("CollaborativeLocalRQ2 capacity exceeds 256.")
        if clusters == 1:
            labels = np.zeros(len(uids), dtype=np.int64)
            parts = objective_parts(vectors, labels, alpha, beta)
        else:
            labels, parts = softcap_spherical_local_kmeans(
                vectors, uids, clusters, seed, 20, 100, alpha, beta
            )
        labels = canonicalize_labels(labels, uids)
        parts = objective_parts(vectors, labels, alpha, beta)
        for raw_rq2 in range(clusters):
            members = sorted(int(uid) for uid in uids[labels == raw_rq2])
            if not members or len(members) > MAX_BASKET_SIZE:
                raise AssertionError("Invalid local Collaborative basket size.")
            codes[np.asarray(members) - 1] = [raw_rq1, raw_rq2]
            active_groups.append(members)
            centroid_index = len(centroids)
            centroids.append(parts["centroids"][raw_rq2].astype(np.float32))
            records.append({
                "rq1": raw_rq1, "rq2": raw_rq2,
                "member_count": len(members), "minimum_uid": min(members),
                "members": members, "centroid_index": centroid_index,
                "train_cold": False,
                "parent_objective": {
                    "total": parts["total"],
                    "cosine_distortion": parts["cosine_distortion"],
                    "capacity_loss": parts["capacity_loss"],
                    "singleton_loss": parts["singleton_loss"],
                },
            })

    cold_uids = sorted(int(uid) for uid in cold_indices + 1)
    if len(cold_uids) > LOCAL_CODE_CAPACITY:
        raise ValueError("Train-cold singleton count exceeds 256 LocalRQ2 slots.")
    for raw_rq2, uid in enumerate(cold_uids):
        codes[uid - 1] = [COLD_RQ1, raw_rq2]
        records.append({
            "rq1": COLD_RQ1, "rq2": raw_rq2, "member_count": 1,
            "minimum_uid": uid, "members": [uid], "centroid_index": None,
            "train_cold": True, "parent_objective": None,
        })
    if np.any(codes < 0):
        raise AssertionError("Collaborative mapping left a UID unmapped.")

    groups = defaultdict(list)
    for uid, code in enumerate(codes, start=1):
        groups[tuple(int(value) for value in code)].append(uid)
    mapped = [uid for members in groups.values() for uid in members]
    duplicates = len(mapped) - len(set(mapped))
    if sorted(mapped) != list(range(1, len(codes) + 1)) or duplicates:
        raise AssertionError("Collaborative mapping is not a UID partition.")
    sizes = np.asarray([len(group) for group in groups.values()], dtype=np.int64)
    if int(sizes.max()) > MAX_BASKET_SIZE:
        raise AssertionError("Collaborative basket maximum size exceeded 16.")

    actual_cosine = pair_weighted_cosine(active_groups, embeddings)
    random_values, group_sizes = [], [len(group) for group in active_groups]
    for random_seed in RANDOM_SEEDS:
        shuffled = active_uids.copy()
        np.random.RandomState(random_seed).shuffle(shuffled)
        random_groups, start = [], 0
        for size in group_sizes:
            random_groups.append(shuffled[start:start + size].tolist())
            start += size
        random_values.append(pair_weighted_cosine(random_groups, embeddings))
    random_array = np.asarray(random_values, dtype=np.float64)
    singleton_uids = np.asarray(
        [members[0] for members in groups.values() if len(members) == 1], dtype=np.int64
    )
    total_frequency = int(train_frequency.sum())
    singleton_frequency = (
        int(train_frequency[singleton_uids - 1].sum()) if len(singleton_uids) else 0
    )
    report = {
        "experiment": EXPERIMENT,
        "uid_count": len(codes),
        "semantic_uid_count": len(semantic_codes),
        "semantic_unique_sid_count": len({tuple(int(v) for v in row) for row in semantic_codes}),
        "train_covered_item_count": int(covered.sum()),
        "train_cold_item_count": int((~covered).sum()),
        "requested_first_level_slots": requested,
        "active_coarse_cluster_count": coarse_count,
        "unused_warm_first_level_slots": MAX_ACTIVE_RQ1 - coarse_count,
        "coarse_cosine_distortion": coarse_distortion,
        "collaborative_basket_count": len(groups),
        "maximum_basket_size": int(sizes.max()),
        "minimum_basket_size": int(sizes.min()),
        "singleton_basket_count": int(np.sum(sizes == 1)),
        "singleton_item_rate": float(np.sum(sizes == 1) / len(codes)),
        "interaction_weighted_singleton_rate": (
            float(singleton_frequency / total_frequency) if total_frequency else None
        ),
        "uid_coverage": 1.0,
        "duplicate_uid_entries": duplicates,
        "all_sids_fixed_depth_two": codes.ndim == 2 and codes.shape[1] == 2,
        "maximum_local_rq2": int(codes[:, 1].max()),
        "unused_first_level_slots_enter_trie": False,
        "collaborative_random_baseline": {
            "actual_pair_weighted_cosine": actual_cosine,
            "random_mean": float(random_array.mean()),
            "random_std": float(random_array.std(ddof=1)),
            "random_empirical_95ci": [
                float(np.percentile(random_array, 2.5)),
                float(np.percentile(random_array, 97.5)),
            ],
            "random_seeds": list(RANDOM_SEEDS),
        },
    }
    report["offline_gate"] = {
        "uid_coverage_100_percent": report["uid_coverage"] == 1.0,
        "no_duplicate_uid": duplicates == 0,
        "fixed_depth_two": report["all_sids_fixed_depth_two"],
        "maximum_size_at_most_16": report["maximum_basket_size"] <= 16,
        "local_rq2_capacity_at_most_256": report["maximum_local_rq2"] < 256,
        "cold_singletons_fit_reserved_rq1": len(cold_uids) <= 256,
        "unused_codes_excluded_from_trie": True,
    }
    report["offline_gate"]["passed"] = all(report["offline_gate"].values())
    return codes, dict(groups), records, np.asarray(centroids, dtype=np.float32), report


def save_embedding_artifacts(output_dir, graph, state_dict, embeddings, history):
    os.makedirs(output_dir, exist_ok=True)
    embedding_path = os.path.join(output_dir, "lightgcn_item_embeddings.npy")
    state_path = os.path.join(output_dir, "lightgcn_state.pth")
    frequency_path = os.path.join(output_dir, "train_item_frequency.npy")
    np.save(embedding_path, embeddings)
    np.save(frequency_path, graph["raw_frequency"])
    torch.save(state_dict, state_path)
    write_json(os.path.join(output_dir, "lightgcn_history.json"), history)
    report = {
        "user_count": len(graph["user_ids"]),
        "item_count": len(graph["raw_frequency"]),
        "raw_train_interaction_count": graph["raw_interaction_count"],
        "deduplicated_train_edge_count": graph["deduplicated_edge_count"],
        "train_covered_item_count": int(graph["covered"].sum()),
        "train_cold_item_count": int((~graph["covered"]).sum()),
        "validation_or_test_read": False,
        "artifact_sha256": {
            "item_embeddings": sha256_file(embedding_path),
            "model_state": sha256_file(state_path),
            "train_item_frequency": sha256_file(frequency_path),
        },
    }
    write_json(os.path.join(output_dir, "lightgcn_report.json"), report)
    return report


def save_mapping_artifacts(output_dir, codes, groups, records, centroids, report):
    os.makedirs(output_dir, exist_ok=True)
    paths = {
        "uid_to_collaborative_sid": os.path.join(output_dir, "uid_to_collaborative_sid.npy"),
        "collaborative_sid_to_uids": os.path.join(output_dir, "collaborative_sid_to_uids.json"),
        "collaborative_clusters": os.path.join(output_dir, "collaborative_clusters.json"),
        "collaborative_centroids": os.path.join(output_dir, "collaborative_centroids.npy"),
        "valid_sid_trie": os.path.join(output_dir, "valid_collaborative_sids.json"),
    }
    np.save(paths["uid_to_collaborative_sid"], codes)
    np.save(paths["collaborative_centroids"], centroids)
    write_json(paths["collaborative_sid_to_uids"], {
        f"{rq1},{rq2}": members for (rq1, rq2), members in sorted(groups.items())
    })
    write_json(paths["collaborative_clusters"], records)
    write_json(paths["valid_sid_trie"], [
        [int(rq1) + 1, int(rq2) + 257] for rq1, rq2 in sorted(groups)
    ])
    report["artifact_sha256"] = {name: sha256_file(path) for name, path in paths.items()}
    write_json(os.path.join(output_dir, "mapping_report.json"), report)
    return report


def parse_args():
    parser = argparse.ArgumentParser(description="Collaborative soft-cap SID v1.6")
    parser.add_argument("--mode", choices=["train_lightgcn", "build_mapping"], required=True)
    parser.add_argument("--preregistration", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--embedding_path")
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def main(args):
    prereg = validate_preregistration(args.preregistration)
    verify_frozen_inputs(prereg)
    graph = load_train_graph(prereg["frozen_inputs"]["train_interactions"])
    expected = prereg["collaborative_graph"]
    observed = {
        "expected_user_count": len(graph["user_ids"]),
        "expected_item_count": len(graph["raw_frequency"]),
        "expected_train_covered_items": int(graph["covered"].sum()),
        "expected_train_cold_items": int((~graph["covered"]).sum()),
    }
    for key, value in observed.items():
        if expected.get(key) != value:
            raise ValueError(f"Observed train graph differs at {key}: {value}.")
    if args.mode == "train_lightgcn":
        state, embeddings, history = train_lightgcn(
            graph, prereg["lightgcn"], torch.device(args.device)
        )
        return save_embedding_artifacts(args.output_dir, graph, state, embeddings, history)
    if not args.embedding_path:
        raise ValueError("--embedding_path is required to build the mapping.")
    embeddings = np.load(args.embedding_path, allow_pickle=False)
    semantic = np.load(prereg["frozen_inputs"]["unique_rq_codes"], allow_pickle=False)
    mapping = prereg["collaborative_mapping"]
    codes, groups, records, centroids, report = build_collaborative_mapping(
        embeddings, graph["covered"], semantic, graph["raw_frequency"],
        seed=prereg["lightgcn"]["random_seed"],
        maximum_coarse_clusters=mapping["maximum_active_first_level_slots"],
        first_n_init=mapping["first_level_n_init"],
        alpha=mapping["capacity_alpha"], beta=mapping["singleton_beta"],
    )
    report["source_artifact_sha256"] = {
        "preregistration": sha256_file(args.preregistration),
        "lightgcn_item_embeddings": sha256_file(args.embedding_path),
        "train_interactions": sha256_file(prereg["frozen_inputs"]["train_interactions"]),
        "unique_rq_codes": sha256_file(prereg["frozen_inputs"]["unique_rq_codes"]),
    }
    return save_mapping_artifacts(args.output_dir, codes, groups, records, centroids, report)


if __name__ == "__main__":
    print(json.dumps(main(parse_args()), ensure_ascii=False, indent=2))
