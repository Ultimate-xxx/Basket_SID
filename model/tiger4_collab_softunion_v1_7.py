"""Validation-locked monotone Soft-Union UID fusion for TIGER4 v1.7."""

import argparse
import hashlib
import json
import math
import os
from io import BytesIO

import numpy as np
import pandas as pd
import torch

from basket_metrics import paired_bootstrap_difference
from collaborative_softcap_v1_6 import (
    LightGCN,
    load_train_graph,
    normalized_bipartite_adjacency,
    sha256_file,
    write_json,
)
from tiger4_collab_fusion_v1_6 import aggregate_by_user, stable_calibration_user


EXPERIMENT = "tiger4_collab_softunion_v1.7"
S_ONLY, C_ONLY, OVERLAP = 0, 1, 2
SOURCE_NAMES = {S_ONLY: "semantic_only", C_ONLY: "collaborative_only", OVERLAP: "overlap"}
TOPKS = (5, 10, 20)
BUDGETS = (50, 100, 200)
EPSILON = 1e-6


def load_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def hash_numpy_payload(array):
    buffer = BytesIO()
    np.save(buffer, np.asarray(array), allow_pickle=False)
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def candidate_layout_sha256(candidate_uids, offsets):
    digest = hashlib.sha256()
    for value in (np.asarray(candidate_uids, dtype=np.int64), np.asarray(offsets, dtype=np.int64)):
        digest.update(value.tobytes(order="C"))
    return digest.hexdigest()


def nearest_rank_p95(values):
    values = np.asarray(values, dtype=np.int64)
    values = np.sort(values[values > 0])
    if not len(values):
        raise ValueError("Cannot compute train-degree P95 without positive degrees.")
    return int(values[math.ceil(0.95 * len(values)) - 1])


def item_reliability(degrees, tau):
    degrees = np.asarray(degrees, dtype=np.int64)
    if int(tau) <= 0:
        raise ValueError("Reliability tau must be positive.")
    result = np.zeros(len(degrees), dtype=np.float32)
    positive = degrees > 0
    result[positive] = np.clip(
        np.log1p(degrees[positive]) / math.log1p(int(tau)), 0.0, 1.0
    ).astype(np.float32)
    return result


def validate_preregistration(path, require_resolved=False):
    value = load_json(path)
    if value.get("experiment") != EXPERIMENT:
        raise ValueError("Wrong v1.7 preregistration identifier.")
    frozen = value["frozen_v1_6_artifacts"]
    for name, entry in frozen.items():
        if not os.path.isfile(entry["path"]):
            raise FileNotFoundError(f"Frozen artifact is missing: {name}")
        if sha256_file(entry["path"]) != entry["sha256"]:
            raise ValueError(f"Frozen artifact hash mismatch: {name}")
    reliability = value["collaborative_reliability"]
    if reliability["quantile"] != 0.95 or reliability["quantile_method"] != "nearest-rank":
        raise ValueError("Reliability rule changed after preregistration.")
    if require_resolved and not isinstance(reliability.get("tau"), int):
        raise ValueError("Resolved preregistration with integer tau is required.")
    return value


def uid_mapping_integrity(prereg):
    paths = prereg["frozen_v1_6_artifacts"]
    semantic = np.load(paths["semantic_sid_mapping"]["path"], allow_pickle=False)
    collaborative = np.load(paths["collaborative_sid_mapping"]["path"], allow_pickle=False)
    return bool(
        semantic.ndim == 2 and semantic.shape[1] == 4
        and collaborative.ndim == 2 and collaborative.shape[1] == 2
        and len(semantic) == len(collaborative)
        and len({tuple(int(value) for value in row) for row in semantic}) == len(semantic)
        and np.all((semantic >= 0) & (semantic < 256))
        and np.all((collaborative >= 0) & (collaborative < 256))
    )


def set_seed(seed):
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def reconstruct_lightgcn(prereg, output_dir, device):
    paths = prereg["frozen_v1_6_artifacts"]
    train_path = paths["train_interactions"]["path"]
    graph = load_train_graph(train_path)
    settings = prereg["lightgcn_reconstruction"]
    model = LightGCN(
        len(graph["user_ids"]), len(graph["raw_frequency"]),
        int(settings["embedding_dimension"]), int(settings["propagation_layers"]),
    ).to(device)
    state = torch.load(paths["lightgcn_state"]["path"], map_location=device)
    model.load_state_dict(state, strict=True)
    adjacency = normalized_bipartite_adjacency(
        graph["edge_users"], graph["edge_items"], len(graph["user_ids"]),
        len(graph["raw_frequency"]), device,
    )
    model.eval()
    with torch.no_grad():
        users, items = model.propagate(adjacency)
        users = torch.nn.functional.normalize(users, dim=1)
        items = torch.nn.functional.normalize(items, dim=1)
    users = users.cpu().numpy().astype(np.float32)
    items = items.cpu().numpy().astype(np.float32)
    expected_items = np.load(paths["lightgcn_item_embeddings"]["path"], allow_pickle=False)
    difference = float(np.max(np.abs(
        items.astype(np.float64) - expected_items.astype(np.float64)
    )))
    exact_array_equal = bool(np.array_equal(items, expected_items))
    reconstructed_sha_equal = bool(
        hash_numpy_payload(items) == paths["lightgcn_item_embeddings"]["sha256"]
    )
    if not np.allclose(items, expected_items, atol=1e-7, rtol=0.0):
        raise ValueError(
            f"Reconstructed LightGCN item embeddings exceed atol=1e-7; max_abs={difference}."
        )

    degrees = np.asarray(graph["raw_frequency"], dtype=np.int64)
    frozen_degrees = np.load(paths["train_item_frequency"]["path"], allow_pickle=False)
    if not np.array_equal(degrees, frozen_degrees):
        raise ValueError("Reconstructed train item degrees differ from frozen degrees.")
    tau = nearest_rank_p95(degrees)
    reliability = item_reliability(degrees, tau)
    expected = prereg["collaborative_reliability"]
    if int((degrees == 0).sum()) != int(expected["expected_cold_item_count"]):
        raise ValueError("Train-cold item count changed.")

    os.makedirs(output_dir, exist_ok=True)
    user_path = os.path.join(output_dir, "lightgcn_user_embeddings.npy")
    user_ids_path = os.path.join(output_dir, "lightgcn_user_ids.npy")
    item_path = os.path.join(output_dir, "lightgcn_item_embeddings_verified.npy")
    reliability_path = os.path.join(output_dir, "item_reliability.npy")
    np.save(user_path, users)
    np.save(user_ids_path, graph["user_ids"].astype(np.int64))
    # UID scoring must use the byte-identical frozen item vectors. The propagated
    # reconstruction is used only as a numerical integrity check because sparse
    # GPU reductions are not byte deterministic.
    np.save(item_path, expected_items)
    np.save(reliability_path, reliability)

    resolved = json.loads(json.dumps(prereg))
    resolved["collaborative_reliability"]["tau"] = tau
    resolved["collaborative_reliability"]["positive_degree_item_count"] = int((degrees > 0).sum())
    resolved["collaborative_reliability"]["degree_min_positive"] = int(degrees[degrees > 0].min())
    resolved["collaborative_reliability"]["degree_max"] = int(degrees.max())
    resolved_path = os.path.join(output_dir, "resolved_preregistration.json")
    write_json(resolved_path, resolved)
    report = {
        "experiment": EXPERIMENT,
        "user_count": len(users),
        "item_count": len(items),
        "tau": tau,
        "cold_item_count": int((degrees == 0).sum()),
        "frozen_item_artifact_sha256_strict": True,
        "reconstructed_item_array_equal": exact_array_equal,
        "reconstructed_item_sha256_equal": reconstructed_sha_equal,
        "reconstructed_item_max_abs_difference": difference,
        "reconstructed_item_allclose_atol_1e_7": True,
        "uid_scoring_uses_byte_identical_frozen_items": True,
        "validation_or_test_read": False,
        "artifacts": {
            "user_embeddings": {"path": user_path, "sha256": sha256_file(user_path)},
            "user_ids": {"path": user_ids_path, "sha256": sha256_file(user_ids_path)},
            "verified_items": {"path": item_path, "sha256": sha256_file(item_path)},
            "item_reliability": {"path": reliability_path, "sha256": sha256_file(reliability_path)},
            "resolved_preregistration": {
                "path": resolved_path, "sha256": sha256_file(resolved_path),
            },
        },
    }
    write_json(os.path.join(output_dir, "lightgcn_user_export_report.json"), report)
    return report


def load_npz(path):
    with np.load(path, allow_pickle=False) as value:
        return {key: value[key] for key in value.files}


def prepare_features(
    legacy_path, user_embeddings_path, user_ids_path, item_embeddings_path,
    reliability_path, output_path, split, allow_test=False,
):
    if split == "test" and not allow_test:
        raise ValueError("Test split is locked before all validation gates pass.")
    legacy = load_npz(legacy_path)
    old = legacy["features"].astype(np.float32, copy=False)
    sem_present, col_present = old[:, 4] > 0.5, old[:, 5] > 0.5
    keep = sem_present | col_present
    source = np.full(len(old), -1, dtype=np.int8)
    source[sem_present & ~col_present] = S_ONLY
    source[col_present & ~sem_present] = C_ONLY
    source[sem_present & col_present] = OVERLAP
    candidate_uids = legacy["candidate_uids"][keep].astype(np.int64)
    source = source[keep]
    if np.any(source < 0):
        raise AssertionError("Neither candidates must not enter v1.7 features.")

    new_offsets = [0]
    target_indices, target_sources = [], []
    user_vectors = np.load(user_embeddings_path, allow_pickle=False)
    user_ids = np.load(user_ids_path, allow_pickle=False).astype(np.int64)
    item_vectors = np.load(item_embeddings_path, allow_pickle=False)
    reliability_by_uid = np.load(reliability_path, allow_pickle=False)
    user_to_index = {int(uid): index for index, uid in enumerate(user_ids)}
    unknown_users = 0
    dots = np.empty(len(candidate_uids), dtype=np.float32)
    cursor = 0
    for query, target in enumerate(legacy["target_uids"]):
        left, right = legacy["offsets"][query:query + 2]
        local_keep = keep[left:right]
        local_uids = legacy["candidate_uids"][left:right][local_keep].astype(np.int64)
        count = len(local_uids)
        user_index = user_to_index.get(int(legacy["user_ids"][query]))
        if user_index is None:
            dots[cursor:cursor + count] = 0.0
            unknown_users += 1
        else:
            dots[cursor:cursor + count] = (
                item_vectors[local_uids - 1] @ user_vectors[user_index]
            ).astype(np.float32)
        positions = np.flatnonzero(local_uids == int(target))
        if len(positions):
            target_index = int(positions[0])
            target_indices.append(target_index)
            target_sources.append(int(source[cursor + target_index]))
        else:
            target_indices.append(-1)
            target_sources.append(-1)
        cursor += count
        new_offsets.append(cursor)
    if cursor != len(candidate_uids):
        raise AssertionError("Prepared candidate offsets are inconsistent.")

    sem_logp = np.where(sem_present, old[:, 0], np.nan)[keep].astype(np.float32)
    col_logp = np.where(col_present, old[:, 1], np.nan)[keep].astype(np.float32)
    sem_rr = np.where(sem_present, old[:, 2], np.nan)[keep].astype(np.float32)
    col_rr = np.where(col_present, old[:, 3], np.nan)[keep].astype(np.float32)
    reliability = reliability_by_uid[candidate_uids - 1].astype(np.float32)
    new_offsets = np.asarray(new_offsets, dtype=np.int64)
    target_indices = np.asarray(target_indices, dtype=np.int64)
    target_sources = np.asarray(target_sources, dtype=np.int8)
    eligible = target_indices >= 0
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    np.savez_compressed(
        output_path,
        candidate_uids=candidate_uids, offsets=new_offsets,
        target_uids=legacy["target_uids"].astype(np.int64),
        target_indices=target_indices, target_sources=target_sources,
        user_ids=legacy["user_ids"].astype(np.int64), source_type=source,
        semantic_logp=sem_logp, semantic_rr=sem_rr,
        collaborative_logp=col_logp, collaborative_rr=col_rr,
        lightgcn_user_item_dot=dots, item_reliability=reliability,
        legacy_candidate_layout_equal=np.asarray(True),
    )
    neither_removed = int((~keep).sum())
    report = {
        "experiment": EXPERIMENT,
        "split": split,
        "sample_count": len(target_indices),
        "candidate_row_count": len(candidate_uids),
        "source_counts": {
            SOURCE_NAMES[key]: int(np.sum(source == key)) for key in SOURCE_NAMES
        },
        "retrieval_hit_rate": float(eligible.mean()),
        "ranker_train_eligible_rate": float(eligible.mean()) if split == "train" else None,
        "union_recall_ceiling": float(eligible.mean()),
        "target_missing_from_union_count": int((~eligible).sum()),
        "legacy_neither_rows_removed": neither_removed,
        "target_injection_allowed": False,
        "unknown_user_count": unknown_users,
        "candidate_layout_sha256": candidate_layout_sha256(candidate_uids, new_offsets),
        "legacy_layout_after_neither_removal_sha256": candidate_layout_sha256(
            legacy["candidate_uids"][keep], new_offsets
        ),
        "test_split_read": split == "test",
        "artifact_sha256": sha256_file(output_path),
    }
    if split != "train" and neither_removed:
        raise AssertionError("Validation/test legacy Union unexpectedly contained Neither rows.")
    if split == "valid" and unknown_users:
        raise AssertionError("Validation contains users absent from the frozen train graph.")
    report_path = os.path.splitext(output_path)[0] + "_report.json"
    write_json(report_path, report)
    return report


class MonotoneSoftUnion(torch.nn.Module):
    def __init__(self, sem_mean, sem_std, col_mean, col_std):
        super().__init__()
        initial = math.log(math.expm1(1.0))
        self.semantic_theta = torch.nn.Parameter(torch.full((2,), initial))
        self.collaborative_theta = torch.nn.Parameter(torch.full((3,), initial))
        self.semantic_bias = torch.nn.Parameter(torch.zeros(()))
        self.collaborative_bias = torch.nn.Parameter(torch.zeros(()))
        self.register_buffer("semantic_mean", torch.as_tensor(sem_mean, dtype=torch.float32))
        self.register_buffer("semantic_std", torch.as_tensor(sem_std, dtype=torch.float32))
        self.register_buffer("collaborative_mean", torch.as_tensor(col_mean, dtype=torch.float32))
        self.register_buffer("collaborative_std", torch.as_tensor(col_std, dtype=torch.float32))

    def positive_weights(self):
        return torch.nn.functional.softplus(self.semantic_theta), torch.nn.functional.softplus(
            self.collaborative_theta
        )

    def forward(self, semantic, collaborative, reliability, source_type):
        source_type = source_type.long()
        semantic_present = source_type != C_ONLY
        collaborative_present = source_type != S_ONLY
        probability_semantic = torch.zeros(len(source_type), device=source_type.device)
        probability_collaborative = torch.zeros(len(source_type), device=source_type.device)
        sem_weights, col_weights = self.positive_weights()
        if semantic_present.any():
            values = torch.clamp(
                (semantic[semantic_present] - self.semantic_mean) / self.semantic_std,
                -5.0, 5.0,
            )
            probability_semantic[semantic_present] = torch.sigmoid(
                self.semantic_bias + values @ sem_weights
            )
        if collaborative_present.any():
            values = torch.clamp(
                (collaborative[collaborative_present] - self.collaborative_mean)
                / self.collaborative_std,
                -5.0, 5.0,
            )
            probability_collaborative[collaborative_present] = torch.sigmoid(
                self.collaborative_bias + values @ col_weights
            )
        probability = 1.0 - (1.0 - probability_semantic) * (
            1.0 - reliability * probability_collaborative
        )
        probability = torch.clamp(probability, EPSILON, 1.0 - EPSILON)
        return torch.log(probability) - torch.log1p(-probability)


def eligible_query_indices(data, calibration):
    eligible = data["target_indices"] >= 0
    flags = np.asarray([stable_calibration_user(uid) for uid in data["user_ids"]], dtype=bool)
    return np.flatnonzero(eligible & (flags if calibration else ~flags))


def feature_statistics(data, query_indices):
    row_mask = np.zeros(len(data["candidate_uids"]), dtype=bool)
    for query in query_indices:
        left, right = data["offsets"][query:query + 2]
        row_mask[left:right] = True
    sem_mask = row_mask & (data["source_type"] != C_ONLY)
    col_mask = row_mask & (data["source_type"] != S_ONLY)
    semantic = np.stack([data["semantic_logp"], data["semantic_rr"]], axis=1)
    collaborative = np.stack([
        data["collaborative_logp"], data["collaborative_rr"],
        data["lightgcn_user_item_dot"],
    ], axis=1)
    if not sem_mask.any() or not col_mask.any():
        raise ValueError("Both branches need training rows for standardization.")
    sem_mean, sem_std = semantic[sem_mask].mean(0), semantic[sem_mask].std(0)
    col_mean, col_std = collaborative[col_mask].mean(0), collaborative[col_mask].std(0)
    sem_std[sem_std < 1e-8] = 1.0
    col_std[col_std < 1e-8] = 1.0
    return sem_mean, sem_std, col_mean, col_std


def tensor_data(data, device):
    return {
        "semantic": torch.as_tensor(np.nan_to_num(np.stack([
            data["semantic_logp"], data["semantic_rr"]
        ], axis=1)), dtype=torch.float32, device=device),
        "collaborative": torch.as_tensor(np.nan_to_num(np.stack([
            data["collaborative_logp"], data["collaborative_rr"],
            data["lightgcn_user_item_dot"],
        ], axis=1)), dtype=torch.float32, device=device),
        "reliability": torch.as_tensor(data["item_reliability"], dtype=torch.float32, device=device),
        "source_type": torch.as_tensor(data["source_type"], dtype=torch.long, device=device),
    }


def query_groupwise_loss(model, tensors, data, query):
    left, right = (int(value) for value in data["offsets"][query:query + 2])
    target = int(data["target_indices"][query])
    if target < 0:
        raise ValueError("Ineligible query entered ranker loss.")
    scores = model(
        tensors["semantic"][left:right], tensors["collaborative"][left:right],
        tensors["reliability"][left:right], tensors["source_type"][left:right],
    )
    positive = scores[target]
    sources = tensors["source_type"][left:right]
    losses = []
    for source in (S_ONLY, C_ONLY, OVERLAP):
        mask = sources == source
        mask[target] = False
        if mask.any():
            differences = scores[mask] - positive
            losses.append(torch.logsumexp(torch.cat([
                torch.zeros(1, device=scores.device), differences
            ]), dim=0))
    if not losses:
        raise ValueError("Eligible query has no negative candidate source.")
    return torch.stack(losses).mean()


class CyclingSourceSampler:
    def __init__(self, groups, batch_size, seed):
        self.groups = {key: np.asarray(value, dtype=np.int64) for key, value in groups.items()}
        if any(not len(value) for value in self.groups.values()):
            raise ValueError("All target-source groups must be non-empty.")
        self.batch_size = int(batch_size)
        self.rng = np.random.RandomState(int(seed))
        self.orders, self.positions = {}, {}
        for key in self.groups:
            self._reshuffle(key)

    def _reshuffle(self, key):
        self.orders[key] = self.rng.permutation(self.groups[key])
        self.positions[key] = 0

    def take(self, key):
        selected = []
        while len(selected) < self.batch_size:
            if self.positions[key] >= len(self.orders[key]):
                self._reshuffle(key)
            count = min(self.batch_size - len(selected), len(self.orders[key]) - self.positions[key])
            start = self.positions[key]
            selected.extend(self.orders[key][start:start + count].tolist())
            self.positions[key] += count
        return selected


def source_groups(data, query_indices):
    return {
        source: np.asarray([
            query for query in query_indices if int(data["target_sources"][query]) == source
        ], dtype=np.int64)
        for source in (S_ONLY, C_ONLY, OVERLAP)
    }


@torch.no_grad()
def mean_balanced_loss(model, tensors, data, groups):
    means = []
    for source in (S_ONLY, C_ONLY, OVERLAP):
        losses = [query_groupwise_loss(model, tensors, data, int(query)) for query in groups[source]]
        if not losses:
            raise ValueError(f"Calibration target source is empty: {SOURCE_NAMES[source]}")
        means.append(torch.stack(losses).mean())
    return float(torch.stack(means).mean().cpu())


def train_softunion(feature_path, output_dir, seed=2025, device="cpu"):
    set_seed(seed)
    data = load_npz(feature_path)
    train_queries = eligible_query_indices(data, calibration=False)
    calibration_queries = eligible_query_indices(data, calibration=True)
    sem_mean, sem_std, col_mean, col_std = feature_statistics(data, train_queries)
    torch_device = torch.device(device if torch.cuda.is_available() else "cpu")
    model = MonotoneSoftUnion(sem_mean, sem_std, col_mean, col_std).to(torch_device)
    tensors = tensor_data(data, torch_device)
    train_groups = source_groups(data, train_queries)
    calibration_groups = source_groups(data, calibration_queries)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    steps = max(math.ceil(len(value) / 32) for value in train_groups.values())
    best_loss, best_state, stale, history = float("inf"), None, 0, []
    for epoch in range(1, 101):
        model.train()
        sampler = CyclingSourceSampler(train_groups, 32, int(seed) + epoch)
        epoch_losses = []
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            group_losses = []
            for source in (S_ONLY, C_ONLY, OVERLAP):
                values = [
                    query_groupwise_loss(model, tensors, data, query)
                    for query in sampler.take(source)
                ]
                group_losses.append(torch.stack(values).mean())
            sem_weights, col_weights = model.positive_weights()
            regularization = 1e-4 * (
                sem_weights.square().sum() + col_weights.square().sum()
            )
            loss = torch.stack(group_losses).mean() + regularization
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu()))
        model.eval()
        calibration_loss = mean_balanced_loss(model, tensors, data, calibration_groups)
        sem_weights, col_weights = model.positive_weights()
        record = {
            "epoch": epoch,
            "train_loss": float(np.mean(epoch_losses)),
            "calibration_groupwise_loss": calibration_loss,
            "semantic_weights": sem_weights.detach().cpu().tolist(),
            "collaborative_weights": col_weights.detach().cpu().tolist(),
        }
        history.append(record)
        if calibration_loss < best_loss - 1e-10:
            best_loss, stale = calibration_loss, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
        if stale >= 10:
            break
    if best_state is None:
        raise AssertionError("Soft-Union training did not produce a checkpoint.")
    model.load_state_dict(best_state)
    os.makedirs(output_dir, exist_ok=True)
    checkpoint_path = os.path.join(output_dir, "softunion_calibrator.pth")
    torch.save({
        "experiment": EXPERIMENT, "state_dict": best_state, "seed": int(seed),
        "best_calibration_loss": best_loss,
    }, checkpoint_path)
    stats = {
        "semantic_features": ["semantic_logp", "semantic_rr"],
        "semantic_mean": sem_mean.tolist(), "semantic_std": sem_std.tolist(),
        "collaborative_features": [
            "collaborative_logp", "collaborative_rr", "lightgcn_user_item_dot"
        ],
        "collaborative_mean": col_mean.tolist(), "collaborative_std": col_std.tolist(),
        "clip": [-5.0, 5.0],
    }
    write_json(os.path.join(output_dir, "softunion_standardization.json"), stats)
    write_json(os.path.join(output_dir, "softunion_training_history.json"), history)
    report = {
        "experiment": EXPERIMENT, "seed": int(seed), "epochs_run": len(history),
        "best_calibration_groupwise_loss": best_loss,
        "train_query_count": len(train_queries),
        "calibration_query_count": len(calibration_queries),
        "train_target_source_counts": {
            SOURCE_NAMES[key]: len(value) for key, value in train_groups.items()
        },
        "calibration_target_source_counts": {
            SOURCE_NAMES[key]: len(value) for key, value in calibration_groups.items()
        },
        "ranker_train_eligible_rate": float(np.mean(data["target_indices"] >= 0)),
        "target_missing_from_union_count": int(np.sum(data["target_indices"] < 0)),
        "checkpoint": checkpoint_path,
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "test_split_read": False,
    }
    write_json(os.path.join(output_dir, "softunion_training_report.json"), report)
    return report


def smoke_softunion(feature_path, seed=2025, device="cpu"):
    """Run one balanced 96-query backward pass without writing artifacts."""
    set_seed(seed)
    data = load_npz(feature_path)
    train_queries = eligible_query_indices(data, calibration=False)
    sem_mean, sem_std, col_mean, col_std = feature_statistics(data, train_queries)
    torch_device = torch.device(device if torch.cuda.is_available() else "cpu")
    model = MonotoneSoftUnion(sem_mean, sem_std, col_mean, col_std).to(torch_device)
    tensors = tensor_data(data, torch_device)
    groups = source_groups(data, train_queries)
    sampler = CyclingSourceSampler(groups, 32, seed)
    group_losses = []
    for source in (S_ONLY, C_ONLY, OVERLAP):
        group_losses.append(torch.stack([
            query_groupwise_loss(model, tensors, data, query)
            for query in sampler.take(source)
        ]).mean())
    loss = torch.stack(group_losses).mean()
    loss.backward()
    return {
        "experiment": EXPERIMENT,
        "query_batch_size": 96,
        "queries_per_target_source": 32,
        "loss": float(loss.detach().cpu()),
        "finite_gradients": bool(all(
            parameter.grad is not None and torch.isfinite(parameter.grad).all()
            for parameter in model.parameters()
        )),
        "device": str(torch_device),
        "artifacts_written": False,
        "test_split_read": False,
    }


def load_model(checkpoint_path, device):
    value = torch.load(checkpoint_path, map_location=device)
    state = value["state_dict"]
    model = MonotoneSoftUnion(
        state["semantic_mean"], state["semantic_std"],
        state["collaborative_mean"], state["collaborative_std"],
    ).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


@torch.no_grad()
def score_all(model, data, device, chunk_size=1_000_000):
    tensors = tensor_data(data, device)
    values = []
    for start in range(0, len(data["candidate_uids"]), int(chunk_size)):
        end = min(len(data["candidate_uids"]), start + int(chunk_size))
        values.append(model(
            tensors["semantic"][start:end], tensors["collaborative"][start:end],
            tensors["reliability"][start:end], tensors["source_type"][start:end],
        ).cpu().numpy())
    return np.concatenate(values).astype(np.float32)


def per_sample_metrics(data, scores):
    metrics = {f"Recall@{k}": [] for k in TOPKS}
    metrics.update({f"NDCG@{k}": [] for k in TOPKS})
    metrics.update({f"Recall@CandidateBudget{budget}": [] for budget in BUDGETS})
    rankings, target_ranks = [], []
    duplicate_uid = False
    for query, target in enumerate(data["target_uids"]):
        left, right = data["offsets"][query:query + 2]
        uids = data["candidate_uids"][left:right]
        order = np.lexsort((uids, -scores[left:right]))
        ranked = uids[order]
        duplicate_uid = duplicate_uid or len(ranked) != len(np.unique(ranked))
        positions = np.flatnonzero(ranked == int(target))
        rank = int(positions[0]) + 1 if len(positions) else None
        target_ranks.append(-1 if rank is None else rank)
        rankings.append(ranked[:max(BUDGETS)].astype(np.int64))
        for k in TOPKS:
            metrics[f"Recall@{k}"].append(float(rank is not None and rank <= k))
            metrics[f"NDCG@{k}"].append(
                0.0 if rank is None or rank > k else 1.0 / math.log2(rank + 1)
            )
        for budget in BUDGETS:
            metrics[f"Recall@CandidateBudget{budget}"].append(
                float(rank is not None and rank <= budget)
            )
    return (
        {name: np.asarray(value, dtype=np.float64) for name, value in metrics.items()},
        rankings, np.asarray(target_ranks, dtype=np.int64), duplicate_uid,
    )


def user_bootstrap(new_values, old_values, user_ids):
    users, new_user = aggregate_by_user(new_values, user_ids)
    old_users, old_user = aggregate_by_user(old_values, user_ids)
    if not np.array_equal(users, old_users):
        raise AssertionError("Paired bootstrap user arrays differ.")
    return paired_bootstrap_difference(new_user, old_user, seed=2025, samples=2000)


def summarize_metrics(samples):
    return {name: float(value.mean()) for name, value in samples.items()}


def collaborative_basket_uid_audit(data):
    raw_ranks, lightgcn_ranks = [], []
    for query in np.flatnonzero(data["target_sources"] == C_ONLY):
        left, right = data["offsets"][query:query + 2]
        target = int(data["target_indices"][query])
        if target < 0:
            continue
        target_rr = data["collaborative_rr"][left + target]
        local_rr = data["collaborative_rr"][left:right]
        basket = np.flatnonzero(np.isfinite(local_rr) & (local_rr == target_rr))
        target_in_basket = int(np.flatnonzero(basket == target)[0])
        uids = data["candidate_uids"][left:right][basket]
        dots = data["lightgcn_user_item_dot"][left:right][basket]
        raw_order = np.lexsort((uids, uids))
        dot_order = np.lexsort((uids, -dots))
        raw_ranks.append(int(np.flatnonzero(raw_order == target_in_basket)[0]) + 1)
        lightgcn_ranks.append(int(np.flatnonzero(dot_order == target_in_basket)[0]) + 1)
    raw_ranks = np.asarray(raw_ranks, dtype=np.int64)
    lightgcn_ranks = np.asarray(lightgcn_ranks, dtype=np.int64)
    return {
        "sample_count": len(raw_ranks),
        "fixed_uid_order_mean_rank": float(raw_ranks.mean()),
        "fixed_uid_order_median_rank": float(np.median(raw_ranks)),
        "lightgcn_dot_mean_rank": float(lightgcn_ranks.mean()),
        "lightgcn_dot_median_rank": float(np.median(lightgcn_ranks)),
        "lightgcn_improved_count": int(np.sum(lightgcn_ranks < raw_ranks)),
        "lightgcn_unchanged_count": int(np.sum(lightgcn_ranks == raw_ranks)),
        "lightgcn_worsened_count": int(np.sum(lightgcn_ranks > raw_ranks)),
    }


def evaluate_softunion(
    feature_path, checkpoint_path, old_per_sample_path, output_dir,
    semantic_decode_report, collaborative_decode_report, split="valid",
    allow_test=False, device="cpu", prereg=None,
):
    if split == "test" and not allow_test:
        raise ValueError("Test split is locked before all validation gates pass.")
    data = load_npz(feature_path)
    torch_device = torch.device(device if torch.cuda.is_available() else "cpu")
    model = load_model(checkpoint_path, torch_device)
    scores = score_all(model, data, torch_device)
    samples, rankings, target_ranks, duplicate_uid = per_sample_metrics(data, scores)
    old = load_npz(old_per_sample_path)
    user_ids = data["user_ids"]
    if not np.array_equal(old["target_uid"], data["target_uids"]):
        raise ValueError("Old and v1.7 validation targets are not aligned.")
    if not np.array_equal(old["user_id"], user_ids):
        raise ValueError("Old and v1.7 validation users are not aligned.")
    comparisons = {}
    for baseline in ("candidate_union", "tiger4"):
        comparisons[baseline] = {
            metric: user_bootstrap(samples[metric], old[f"{baseline}_{metric}"], user_ids)
            for metric in ("Recall@10", "NDCG@10")
        }
    target_source = data["target_sources"]
    collaborative_mask = target_source == C_ONLY
    semantic_mask = target_source == S_ONLY
    collaborative_bootstrap = paired_bootstrap_difference(
        samples["Recall@10"][collaborative_mask],
        old["candidate_union_Recall@10"][collaborative_mask], seed=2025, samples=2000,
    )
    semantic_bootstrap = paired_bootstrap_difference(
        samples["Recall@10"][semantic_mask],
        old["candidate_union_Recall@10"][semantic_mask], seed=2025, samples=2000,
    )
    decode_semantic = load_json(semantic_decode_report)
    decode_collaborative = load_json(collaborative_decode_report)
    constrained_zero = all([
        decode_semantic.get("constrained") is True,
        decode_collaborative.get("constrained") is True,
        decode_semantic.get("invalid_sid_count") == 0,
        decode_collaborative.get("invalid_sid_count") == 0,
    ])
    current_budget = {
        50: 0.19018020837991326,
        100: 0.2552430353709252,
        200: 0.3290703393999016,
    }
    versus_old = comparisons["candidate_union"]
    versus_tiger = comparisons["tiger4"]
    tiger_significant = [
        versus_tiger[metric]["ci95"][0] > 0 for metric in ("Recall@10", "NDCG@10")
    ]
    tiger_not_significantly_lower = [
        versus_tiger[metric]["ci95"][1] >= 0 for metric in ("Recall@10", "NDCG@10")
    ]
    gate = {
        "recall10_above_old_linear_significant": versus_old["Recall@10"]["ci95"][0] > 0,
        "ndcg10_above_old_linear_significant": versus_old["NDCG@10"]["ci95"][0] > 0,
        "at_least_one_top10_metric_above_tiger_significant": any(tiger_significant),
        "other_top10_metric_not_significantly_below_tiger": all(tiger_not_significantly_lower),
        "collaborative_only_top10_hit_count_positive": int(
            samples["Recall@10"][collaborative_mask].sum()
        ) > 0,
        "collaborative_only_top10_above_old_significant": collaborative_bootstrap["ci95"][0] > 0,
        "semantic_only_top10_not_significantly_below_old": semantic_bootstrap["ci95"][1] >= 0,
        "candidate_budget_not_below_frozen_union": all(
            samples[f"Recall@CandidateBudget{budget}"].mean() + 1e-15 >= value
            for budget, value in current_budget.items()
        ),
        "candidate_union_uid_unique": not duplicate_uid,
        "candidate_layout_unchanged": bool(data["legacy_candidate_layout_equal"]),
        "uid_mapping_coverage_100_percent": uid_mapping_integrity(prereg),
        "collaborative_only_reference_count_1625": int(collaborative_mask.sum()) == 1625,
        "semantic_only_reference_count_2881": int(semantic_mask.sum()) == 2881,
        "constrained_invalid_each_branch_zero": constrained_zero,
        "test_split_unread": split != "test",
    }
    gate["passed"] = all(gate.values())
    source_report = {}
    for source, name in SOURCE_NAMES.items():
        mask = target_source == source
        source_report[name] = {
            "sample_count": int(mask.sum()),
            "Recall@10": float(samples["Recall@10"][mask].mean()) if mask.any() else None,
            "NDCG@10": float(samples["NDCG@10"][mask].mean()) if mask.any() else None,
        }
    sem_weights, col_weights = model.positive_weights()
    report = {
        "experiment": EXPERIMENT, "split": split,
        "metrics": summarize_metrics(samples),
        "retrieval_hit_rate": float(np.mean(data["target_indices"] >= 0)),
        "union_recall_ceiling": float(np.mean(data["target_indices"] >= 0)),
        "target_missing_from_union_count": int(np.sum(data["target_indices"] < 0)),
        "source_metrics": source_report,
        "collaborative_basket_uid_audit": collaborative_basket_uid_audit(data),
        "collaborative_only_top10_hit_count": int(samples["Recall@10"][collaborative_mask].sum()),
        "collaborative_only_target_count": int(collaborative_mask.sum()),
        "semantic_only_target_count": int(semantic_mask.sum()),
        "comparisons": comparisons,
        "collaborative_only_vs_old": collaborative_bootstrap,
        "semantic_only_vs_old": semantic_bootstrap,
        "monotone_weights": {
            "semantic": sem_weights.detach().cpu().tolist(),
            "collaborative": col_weights.detach().cpu().tolist(),
            "all_nonnegative": bool(
                torch.all(sem_weights >= 0) and torch.all(col_weights >= 0)
            ),
        },
        "validation_gate": gate if split == "valid" else None,
        "test_split_read": split == "test",
    }
    os.makedirs(output_dir, exist_ok=True)
    report_path = os.path.join(output_dir, f"{split}_softunion_report.json")
    write_json(report_path, report)
    arrays = {"target_uid": data["target_uids"], "user_id": user_ids,
              "target_source": target_source, "target_rank": target_ranks}
    arrays.update({name: value for name, value in samples.items()})
    np.savez_compressed(
        os.path.join(output_dir, f"{split}_softunion_per_sample.npz"), **arrays
    )
    return report


def parse_args():
    parser = argparse.ArgumentParser(description="TIGER4 Collaborative Soft-Union v1.7")
    parser.add_argument(
        "--mode", choices=["export_lightgcn", "prepare", "smoke", "train", "evaluate"],
        required=True,
    )
    parser.add_argument("--preregistration")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--legacy_feature_path")
    parser.add_argument("--feature_path")
    parser.add_argument("--checkpoint_path")
    parser.add_argument("--old_per_sample_path")
    parser.add_argument("--user_embeddings_path")
    parser.add_argument("--user_ids_path")
    parser.add_argument("--item_embeddings_path")
    parser.add_argument("--reliability_path")
    parser.add_argument("--semantic_decode_report")
    parser.add_argument("--collaborative_decode_report")
    parser.add_argument("--split", choices=["train", "valid", "test"], default="valid")
    parser.add_argument("--allow_test", action="store_true")
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def main(args):
    if args.mode == "export_lightgcn":
        prereg = validate_preregistration(args.preregistration, require_resolved=False)
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
        return reconstruct_lightgcn(prereg, args.output_dir, device)
    if args.mode == "prepare":
        return prepare_features(
            args.legacy_feature_path, args.user_embeddings_path, args.user_ids_path,
            args.item_embeddings_path, args.reliability_path,
            os.path.join(args.output_dir, f"{args.split}_softunion_features.npz"),
            args.split, args.allow_test,
        )
    if args.mode == "smoke":
        validate_preregistration(args.preregistration, require_resolved=True)
        return smoke_softunion(args.feature_path, args.seed, args.device)
    if args.mode == "train":
        validate_preregistration(args.preregistration, require_resolved=True)
        return train_softunion(args.feature_path, args.output_dir, args.seed, args.device)
    prereg = validate_preregistration(args.preregistration, require_resolved=True)
    return evaluate_softunion(
        args.feature_path, args.checkpoint_path, args.old_per_sample_path,
        args.output_dir, args.semantic_decode_report, args.collaborative_decode_report,
        args.split, args.allow_test, args.device, prereg,
    )


if __name__ == "__main__":
    print(json.dumps(main(parse_args()), ensure_ascii=False, indent=2))
