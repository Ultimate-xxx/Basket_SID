"""Train-only LightGCN embeddings and fixed two-token Collaborative baskets."""

import argparse
from collections import defaultdict
import json
import math
import os

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score

from local_kmeans_v1_3 import (
    RANDOM_SEEDS,
    capacity_spherical_kmeans,
    pair_weighted_cosine,
    sha256_file,
    write_json,
)


EXPERIMENT = "dual_component_v1.4"
ITEM_COUNT = 12101
ACTIVE_COARSE_CLUSTERS = 255
MAX_BASKET_SIZE = 16
COLD_RQ1 = 255


def validate_preregistration(path):
    with open(path, "r", encoding="utf-8") as handle:
        value = json.load(handle)
    if value.get("experiment") != EXPERIMENT:
        raise ValueError("Wrong dual-component preregistration identifier.")
    graph = value["collaborative_graph"]
    mapping = value["collaborative_mapping"]
    expected = {
        "expected_user_count": 22363,
        "expected_item_count": ITEM_COUNT,
        "expected_train_covered_items": 12068,
        "expected_train_cold_items": 33,
    }
    for key, expected_value in expected.items():
        if graph.get(key) != expected_value:
            raise ValueError(f"Frozen graph setting changed: {key}.")
    if mapping.get("active_first_level_clusters") != ACTIVE_COARSE_CLUSTERS:
        raise ValueError("Collaborative first-level cluster count changed.")
    if mapping.get("second_level_maximum_size") != MAX_BASKET_SIZE:
        raise ValueError("Collaborative maximum basket size changed.")
    if mapping.get("cold_first_level_slot") != COLD_RQ1:
        raise ValueError("Collaborative cold slot changed.")
    return value


def verify_frozen_inputs(prereg):
    frozen = prereg["frozen_inputs"]
    pairs = (
        ("train_interactions", "train_interactions_sha256"),
        ("unique_rq_codes", "unique_rq_codes_sha256"),
        ("semantic_sid_mapping", "semantic_sid_mapping_sha256"),
        ("semantic_mapping_report", "semantic_mapping_report_sha256"),
        ("semantic_checkpoint_seed_2025", "semantic_checkpoint_seed_2025_sha256"),
        ("semantic_validation_per_sample_seed_2025", "semantic_validation_per_sample_seed_2025_sha256"),
        ("unique_checkpoint_seed_2025", "unique_checkpoint_seed_2025_sha256"),
        ("unique_validation_predictions_seed_2025", "unique_validation_predictions_seed_2025_sha256"),
        ("semantic_archive", "semantic_archive_sha256"),
    )
    observed = {}
    for path_key, hash_key in pairs:
        path = frozen[path_key]
        digest = sha256_file(path)
        if digest != frozen[hash_key]:
            raise ValueError(f"Frozen dual input hash mismatch: {path}.")
        observed[path_key] = digest
    return observed


def load_train_graph(path, item_count=ITEM_COUNT):
    """Build binary user-item edges from train history and train target only."""
    frame = pd.read_parquet(path, columns=["user", "history", "target"])
    user_values = frame["user"].to_numpy(np.int64)
    unique_users = np.unique(user_values)
    user_to_index = {int(uid): index for index, uid in enumerate(unique_users)}
    edge_users, edge_items, raw_items = [], [], []
    for row in frame.itertuples(index=False):
        user_index = user_to_index[int(row.user)]
        items = [int(value) for value in row.history] + [int(row.target)]
        if any(value < 1 or value > item_count for value in items):
            raise ValueError("Train graph contains an out-of-range item ID.")
        edge_users.extend([user_index] * len(items))
        edge_items.extend(value - 1 for value in items)
        raw_items.extend(value - 1 for value in items)
    raw_frequency = np.bincount(raw_items, minlength=item_count).astype(np.int64)
    edges = np.unique(
        np.stack([edge_users, edge_items], axis=1).astype(np.int64), axis=0
    )
    covered = raw_frequency > 0
    return {
        "user_ids": unique_users,
        "edge_users": edges[:, 0],
        "edge_items": edges[:, 1],
        "raw_frequency": raw_frequency,
        "covered": covered,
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
    adjacency = torch.sparse_coo_tensor(
        torch.stack([rows, columns]), weights,
        (user_count + item_count, user_count + item_count), device=device,
    )
    return adjacency.coalesce()


class LightGCN(torch.nn.Module):
    def __init__(self, user_count, item_count, dimension, layers):
        super().__init__()
        self.user_count = int(user_count)
        self.item_count = int(item_count)
        self.layers = int(layers)
        self.user_embedding = torch.nn.Embedding(user_count, dimension)
        self.item_embedding = torch.nn.Embedding(item_count, dimension)
        torch.nn.init.xavier_uniform_(self.user_embedding.weight)
        torch.nn.init.xavier_uniform_(self.item_embedding.weight)

    def propagate(self, adjacency):
        value = torch.cat([self.user_embedding.weight, self.item_embedding.weight])
        layers = [value]
        for _ in range(self.layers):
            value = torch.sparse.mm(adjacency, value)
            layers.append(value)
        value = torch.stack(layers).mean(dim=0)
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
    observed_keys = np.unique(edge_users_np * item_count + edge_items_np)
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
        negatives_np = sample_negatives(
            edge_users_np, item_count, observed_keys, seed + epoch
        )
        negatives = torch.as_tensor(negatives_np, dtype=torch.long, device=device)
        optimizer.zero_grad(set_to_none=True)
        users, items = model.propagate(adjacency)
        positive_score = (users[edge_users] * items[edge_items]).sum(dim=1)
        negative_score = (users[edge_users] * items[negatives]).sum(dim=1)
        bpr = -torch.nn.functional.logsigmoid(positive_score - negative_score).mean()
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
            "epoch": epoch,
            "loss": float(loss.detach().cpu()),
            "bpr": float(bpr.detach().cpu()),
            "regularization": float(base.detach().cpu()),
        })
    model.eval()
    with torch.no_grad():
        _, item_embeddings = model.propagate(adjacency)
        item_embeddings = torch.nn.functional.normalize(item_embeddings, dim=1)
    return model.state_dict(), item_embeddings.cpu().numpy().astype(np.float32), history


def _canonicalize_groups(labels, uids):
    active = sorted(
        np.unique(labels).tolist(),
        key=lambda label: int(np.min(uids[labels == label])),
    )
    remap = {old: new for new, old in enumerate(active)}
    return np.asarray([remap[int(value)] for value in labels], dtype=np.int64)


def repair_coarse_clusters(labels, vectors, uids, expected_clusters, seed=2025):
    """Make K-Means empties/singletons explicit and restore exactly K groups."""
    labels = np.asarray(labels, dtype=np.int64)
    groups = [
        np.flatnonzero(labels == label).tolist()
        for label in range(expected_clusters)
        if np.any(labels == label)
    ]
    undersized = sorted(
        (group for group in groups if len(group) < 2),
        key=lambda group: int(np.min(uids[group])),
    )
    groups = [group for group in groups if len(group) >= 2]
    if undersized and not groups:
        raise ValueError("No size>=2 coarse cluster can receive undersized items.")
    for group in undersized:
        for index in group:
            centers = []
            for target, members in enumerate(groups):
                center = vectors[members].mean(axis=0)
                center /= np.linalg.norm(center)
                centers.append((float(vectors[index] @ center), -min(uids[members]), target))
            groups[max(centers)[2]].append(index)

    split_index = 0
    while len(groups) < expected_clusters:
        eligible = [index for index, group in enumerate(groups) if len(group) >= 4]
        if not eligible:
            raise ValueError(
                "Cannot repair empty/undersized coarse clusters while preserving size>=2."
            )
        donor = min(
            eligible,
            key=lambda index: (-len(groups[index]), int(np.min(uids[groups[index]]))),
        )
        members = np.asarray(groups.pop(donor), dtype=np.int64)
        child_labels, _, _ = capacity_spherical_kmeans(
            vectors[members], uids[members], clusters=2,
            seed=seed + split_index, restarts=20, max_iterations=100,
        )
        children = [members[child_labels == child].tolist() for child in range(2)]
        if any(len(child) < 2 for child in children):
            raise AssertionError("Coarse repair created a size<2 child.")
        groups.extend(children)
        split_index += 1
    if len(groups) != expected_clusters or any(len(group) < 2 for group in groups):
        raise AssertionError("Coarse repair did not produce exactly K size>=2 groups.")
    groups.sort(key=lambda group: int(np.min(uids[group])))
    repaired = np.full(len(labels), -1, dtype=np.int64)
    for label, group in enumerate(groups):
        repaired[group] = label
    if np.any(repaired < 0):
        raise AssertionError("Coarse repair lost an active item.")
    return repaired


def balanced_cold_groups(cold_uids, maximum=MAX_BASKET_SIZE):
    cold_uids = np.asarray(sorted(int(uid) for uid in cold_uids), dtype=np.int64)
    if not len(cold_uids):
        return []
    count = math.ceil(len(cold_uids) / maximum)
    return [part.tolist() for part in np.array_split(cold_uids, count)]


def conditional_uid_entropy(groups, item_count):
    return float(sum((len(group) / item_count) * math.log(len(group)) for group in groups))


def joint_partition_report(semantic_codes, collaborative_codes):
    semantic = defaultdict(list)
    collaborative = defaultdict(list)
    joint = defaultdict(list)
    for uid, (sem, collab) in enumerate(zip(semantic_codes, collaborative_codes), start=1):
        sem_key = tuple(int(value) for value in sem[:2])
        collab_key = tuple(int(value) for value in collab[:2])
        semantic[sem_key].append(uid)
        collaborative[collab_key].append(uid)
        joint[(sem_key, collab_key)].append(uid)
    item_count = len(collaborative_codes)
    sem_labels = [tuple(int(v) for v in row[:2]) for row in semantic_codes]
    collab_labels = [tuple(int(v) for v in row[:2]) for row in collaborative_codes]
    sem_index = {value: index for index, value in enumerate(sorted(set(sem_labels)))}
    collab_index = {value: index for index, value in enumerate(sorted(set(collab_labels)))}
    joint_sizes = np.asarray([len(group) for group in joint.values()], dtype=np.int64)
    return {
        "semantic_basket_count": len(semantic),
        "collaborative_basket_count": len(collaborative),
        "joint_basket_count": len(joint),
        "H_UID_given_semantic_nats": conditional_uid_entropy(semantic.values(), item_count),
        "H_UID_given_collaborative_nats": conditional_uid_entropy(collaborative.values(), item_count),
        "H_UID_given_joint_nats": conditional_uid_entropy(joint.values(), item_count),
        "joint_singleton_basket_rate": float(np.mean(joint_sizes == 1)),
        "joint_singleton_item_coverage": float(joint_sizes[joint_sizes == 1].sum() / item_count),
        "joint_maximum_size": int(joint_sizes.max()),
        "normalized_mutual_information": float(normalized_mutual_info_score(
            [sem_index[value] for value in sem_labels],
            [collab_index[value] for value in collab_labels],
        )),
    }


def build_collaborative_mapping(
    embeddings, covered, semantic_codes, seed=2025,
    coarse_clusters=ACTIVE_COARSE_CLUSTERS, first_n_init=20,
):
    embeddings = np.asarray(embeddings, dtype=np.float64)
    covered = np.asarray(covered, dtype=bool)
    semantic_codes = np.asarray(semantic_codes, dtype=np.int64)
    if embeddings.shape[0] != len(covered) or len(covered) != len(semantic_codes):
        raise ValueError("Collaborative inputs are not UID-aligned.")
    active_indices = np.flatnonzero(covered)
    cold_indices = np.flatnonzero(~covered)
    active_vectors = embeddings[active_indices]
    norms = np.linalg.norm(active_vectors, axis=1, keepdims=True)
    if np.any(norms <= 1e-12) or not np.isfinite(active_vectors).all():
        raise ValueError("Covered item embeddings must be finite and non-zero.")
    active_vectors = active_vectors / norms
    active_uids = active_indices + 1
    first = KMeans(
        n_clusters=coarse_clusters, init="k-means++", n_init=first_n_init,
        max_iter=100, random_state=seed,
    ).fit(active_vectors)
    coarse = repair_coarse_clusters(
        first.labels_, active_vectors, active_uids, coarse_clusters, seed=seed
    )
    coarse_count = int(coarse.max()) + 1
    coarse_sizes = np.bincount(coarse, minlength=coarse_clusters)
    if coarse_count != coarse_clusters or len(coarse_sizes) != coarse_clusters:
        raise AssertionError("Active CollaborativeRQ1 does not contain exactly 255 slots.")
    if int(coarse_sizes.min()) < 2:
        raise AssertionError("An active CollaborativeRQ1 has fewer than two items.")

    codes = np.full((len(covered), 2), -1, dtype=np.int64)
    active_groups, records = [], []
    for raw_rq1 in range(coarse_count):
        local_positions = np.flatnonzero(coarse == raw_rq1)
        uids = active_uids[local_positions]
        vectors = active_vectors[local_positions]
        children = math.ceil(len(uids) / MAX_BASKET_SIZE)
        if children == 1:
            labels = np.zeros(len(uids), dtype=np.int64)
            objective = float(np.linalg.norm(vectors.sum(axis=0)))
        else:
            labels, _, objective = capacity_spherical_kmeans(
                vectors, uids, children, seed=seed, restarts=20,
                max_iterations=100,
            )
        labels = _canonicalize_groups(labels, uids)
        if int(labels.max()) >= 256:
            raise ValueError("CollaborativeLocalRQ2 capacity exceeds 256.")
        for raw_rq2 in range(int(labels.max()) + 1):
            members = sorted(int(uid) for uid in uids[labels == raw_rq2])
            codes[np.asarray(members) - 1] = [raw_rq1, raw_rq2]
            active_groups.append(members)
            records.append({
                "rq1": raw_rq1, "rq2": raw_rq2,
                "member_count": len(members), "minimum_uid": min(members),
                "members": members, "objective_total": objective,
                "train_cold": False,
            })

    cold_groups = balanced_cold_groups(cold_indices + 1)
    for raw_rq2, members in enumerate(cold_groups):
        codes[np.asarray(members) - 1] = [COLD_RQ1, raw_rq2]
        records.append({
            "rq1": COLD_RQ1, "rq2": raw_rq2,
            "member_count": len(members), "minimum_uid": min(members),
            "members": members, "objective_total": None,
            "train_cold": True,
        })
    if np.any(codes < 0):
        raise AssertionError("Collaborative mapping left an item unmapped.")

    final = defaultdict(list)
    for uid, code in enumerate(codes, start=1):
        final[tuple(int(value) for value in code)].append(uid)
    mapped = [uid for members in final.values() for uid in members]
    if sorted(mapped) != list(range(1, len(codes) + 1)) or len(mapped) != len(set(mapped)):
        raise AssertionError("Collaborative mapping is not a UID partition.")
    if max(map(len, final.values())) > MAX_BASKET_SIZE:
        raise AssertionError("A collaborative basket exceeds size 16.")
    if any(len(group) < 2 for group in active_groups):
        raise AssertionError("An active collaborative basket has size below 2.")

    actual_cosine = pair_weighted_cosine(active_groups, embeddings)
    sizes = [len(group) for group in active_groups]
    random_values = []
    for random_seed in RANDOM_SEEDS:
        shuffled = active_uids.copy()
        np.random.RandomState(random_seed).shuffle(shuffled)
        groups, start = [], 0
        for size in sizes:
            groups.append(shuffled[start:start + size].tolist())
            start += size
        random_values.append(pair_weighted_cosine(groups, embeddings))
    random_values = np.asarray(random_values, dtype=np.float64)
    margins = actual_cosine - random_values
    joint = joint_partition_report(semantic_codes, codes)
    report = {
        "uid_count": len(codes),
        "train_covered_item_count": int(covered.sum()),
        "train_cold_item_count": int((~covered).sum()),
        "active_coarse_cluster_count": coarse_count,
        "minimum_active_coarse_cluster_size": int(coarse_sizes.min()),
        "collaborative_basket_count": len(final),
        "active_basket_count": len(active_groups),
        "cold_basket_count": len(cold_groups),
        "maximum_basket_size": max(map(len, final.values())),
        "minimum_active_basket_size": min(map(len, active_groups)),
        "uid_coverage": 1.0,
        "duplicate_uid_entries": 0,
        "all_sids_fixed_depth_two": True,
        "maximum_local_rq2": int(codes[:, 1].max()),
        "collaborative_random_baseline": {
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
            "significantly_above_size_matched_random": bool(np.percentile(margins, 2.5) > 0),
            "random_seeds": list(RANDOM_SEEDS),
        },
        "joint_partition": joint,
    }
    report["offline_gate"] = {
        "uid_coverage_100_percent": report["uid_coverage"] == 1.0,
        "no_duplicate_uid": report["duplicate_uid_entries"] == 0,
        "fixed_depth_two": True,
        "maximum_size_at_most_16": report["maximum_basket_size"] <= 16,
        "active_minimum_size_at_least_2": report["minimum_active_basket_size"] >= 2,
        "local_rq2_capacity_at_most_256": report["maximum_local_rq2"] < 256,
        "train_cold_count_exactly_33": report["train_cold_item_count"] == 33,
        "collaborative_cosine_significant": report["collaborative_random_baseline"]["significantly_above_size_matched_random"],
    }
    report["offline_gate"]["passed"] = all(report["offline_gate"].values())
    return codes, dict(final), records, report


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


def save_mapping_artifacts(output_dir, codes, groups, records, report):
    os.makedirs(output_dir, exist_ok=True)
    code_path = os.path.join(output_dir, "uid_to_collaborative_sid.npy")
    groups_path = os.path.join(output_dir, "collaborative_sid_to_uids.json")
    records_path = os.path.join(output_dir, "collaborative_clusters.json")
    np.save(code_path, codes)
    write_json(groups_path, {
        f"{rq1},{rq2}": members for (rq1, rq2), members in sorted(groups.items())
    })
    write_json(records_path, records)
    report["artifact_sha256"] = {
        "uid_to_collaborative_sid": sha256_file(code_path),
        "collaborative_sid_to_uids": sha256_file(groups_path),
        "collaborative_clusters": sha256_file(records_path),
    }
    write_json(os.path.join(output_dir, "mapping_report.json"), report)


def parse_args():
    parser = argparse.ArgumentParser(description="Collaborative Basket v1.4")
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
    frozen_graph = prereg["collaborative_graph"]
    observed = {
        "expected_user_count": len(graph["user_ids"]),
        "expected_item_count": len(graph["raw_frequency"]),
        "expected_train_covered_items": int(graph["covered"].sum()),
        "expected_train_cold_items": int((~graph["covered"]).sum()),
    }
    if any(observed[key] != frozen_graph[key] for key in observed):
        raise ValueError(f"Observed train graph differs from preregistration: {observed}.")
    if args.mode == "train_lightgcn":
        device = torch.device(args.device)
        state, embeddings, history = train_lightgcn(graph, prereg["lightgcn"], device)
        return save_embedding_artifacts(args.output_dir, graph, state, embeddings, history)
    if not args.embedding_path:
        raise ValueError("--embedding_path is required to build the mapping.")
    embeddings = np.load(args.embedding_path, allow_pickle=False)
    semantic = np.load(prereg["frozen_inputs"]["semantic_sid_mapping"], allow_pickle=False)
    codes, groups, records, report = build_collaborative_mapping(
        embeddings, graph["covered"], semantic,
        seed=prereg["lightgcn"]["random_seed"],
        coarse_clusters=prereg["collaborative_mapping"]["active_first_level_clusters"],
        first_n_init=prereg["collaborative_mapping"]["first_level_n_init"],
    )
    report["source_artifact_sha256"] = {
        "lightgcn_item_embeddings": sha256_file(args.embedding_path),
        "train_interactions": sha256_file(prereg["frozen_inputs"]["train_interactions"]),
        "semantic_sid_mapping": sha256_file(prereg["frozen_inputs"]["semantic_sid_mapping"]),
    }
    save_mapping_artifacts(args.output_dir, codes, groups, records, report)
    return report


if __name__ == "__main__":
    print(json.dumps(main(parse_args()), ensure_ascii=False, indent=2))
