import os
import sys
import tempfile
import unittest

import numpy as np
import torch


MODEL_DIR = os.path.dirname(os.path.dirname(__file__))
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

from tiger4_collab_softunion_v1_7 import (  # noqa: E402
    C_ONLY,
    OVERLAP,
    S_ONLY,
    MonotoneSoftUnion,
    CyclingSourceSampler,
    item_reliability,
    nearest_rank_p95,
    prepare_features,
    query_groupwise_loss,
    tensor_data,
)


class SoftUnionV17Test(unittest.TestCase):
    def test_nearest_rank_p95_and_cold_reliability(self):
        degrees = np.arange(0, 101, dtype=np.int64)
        tau = nearest_rank_p95(degrees)
        self.assertEqual(tau, 95)
        reliability = item_reliability(degrees, tau)
        self.assertEqual(reliability[0], 0.0)
        self.assertAlmostEqual(reliability[95], 1.0)
        self.assertEqual(reliability[100], 1.0)

    def test_softunion_fallback_overlap_and_monotonicity(self):
        model = MonotoneSoftUnion(
            np.zeros(2), np.ones(2), np.zeros(3), np.ones(3)
        )
        semantic = torch.tensor([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
        collaborative = torch.tensor([
            [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
        ])
        source = torch.tensor([S_ONLY, C_ONLY, OVERLAP])
        score = model(semantic, collaborative, torch.ones(3), source)
        self.assertAlmostEqual(float(score[0]), 0.0, places=5)
        self.assertAlmostEqual(float(score[1]), 0.0, places=5)
        self.assertGreater(float(score[2]), float(score[0]))
        improved = collaborative.clone()
        improved[1] += 1.0
        improved_score = model(semantic, improved, torch.ones(3), source)
        self.assertGreater(float(improved_score[1]), float(score[1]))
        cold_score = model(
            semantic[1:2], collaborative[1:2], torch.zeros(1), torch.tensor([C_ONLY])
        )
        self.assertLess(float(cold_score[0]), -13.0)
        sem_weight, col_weight = model.positive_weights()
        self.assertTrue(torch.all(sem_weight >= 0))
        self.assertTrue(torch.all(col_weight >= 0))

    def test_prepare_drops_injected_neither_and_never_relabels_it(self):
        with tempfile.TemporaryDirectory() as directory:
            legacy_path = os.path.join(directory, "legacy.npz")
            user_path = os.path.join(directory, "users.npy")
            user_ids_path = os.path.join(directory, "user_ids.npy")
            item_path = os.path.join(directory, "items.npy")
            reliability_path = os.path.join(directory, "reliability.npy")
            output_path = os.path.join(directory, "train_softunion_features.npz")
            features = np.asarray([
                [-1, -2, 0.01, 0.00, 1, 0, 0],
                [-2, -1, 0.00, 0.01, 0, 1, 0],
                [-3, -3, 0.00, 0.00, 0, 0, 0],
            ], dtype=np.float32)
            np.savez_compressed(
                legacy_path, features=features,
                candidate_uids=np.asarray([1, 2, 3]), offsets=np.asarray([0, 3]),
                target_uids=np.asarray([3]), target_indices=np.asarray([2]),
                user_ids=np.asarray([7]), target_injected=np.asarray([True]),
            )
            np.save(user_path, np.asarray([[1.0, 0.0]], dtype=np.float32))
            np.save(user_ids_path, np.asarray([7], dtype=np.int64))
            np.save(item_path, np.asarray([
                [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]
            ], dtype=np.float32))
            np.save(reliability_path, np.ones(3, dtype=np.float32))
            report = prepare_features(
                legacy_path, user_path, user_ids_path, item_path,
                reliability_path, output_path, "train",
            )
            with np.load(output_path, allow_pickle=False) as value:
                self.assertEqual(value["candidate_uids"].tolist(), [1, 2])
                self.assertEqual(value["source_type"].tolist(), [S_ONLY, C_ONLY])
                self.assertEqual(value["target_indices"].tolist(), [-1])
                self.assertTrue(np.isnan(value["collaborative_logp"][0]))
                self.assertTrue(np.isnan(value["semantic_logp"][1]))
            self.assertEqual(report["legacy_neither_rows_removed"], 1)
            self.assertEqual(report["target_missing_from_union_count"], 1)
            self.assertEqual(report["ranker_train_eligible_rate"], 0.0)

    def test_groupwise_loss_uses_every_nonempty_negative_source(self):
        data = {
            "candidate_uids": np.arange(1, 6),
            "offsets": np.asarray([0, 5]),
            "target_indices": np.asarray([0]),
            "source_type": np.asarray([S_ONLY, S_ONLY, C_ONLY, C_ONLY, OVERLAP]),
            "semantic_logp": np.asarray([0.0, -1.0, np.nan, np.nan, -1.0]),
            "semantic_rr": np.asarray([0.01, 0.005, np.nan, np.nan, 0.005]),
            "collaborative_logp": np.asarray([np.nan, np.nan, -1.0, -2.0, -1.0]),
            "collaborative_rr": np.asarray([np.nan, np.nan, 0.01, 0.005, 0.005]),
            "lightgcn_user_item_dot": np.asarray([np.nan, np.nan, 0.5, 0.2, 0.4]),
            "item_reliability": np.ones(5),
        }
        model = MonotoneSoftUnion(np.zeros(2), np.ones(2), np.zeros(3), np.ones(3))
        tensors = tensor_data(data, torch.device("cpu"))
        loss = query_groupwise_loss(model, tensors, data, 0)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(loss), 0.0)

    def test_source_sampler_returns_32_queries_from_every_group(self):
        sampler = CyclingSourceSampler({
            S_ONLY: np.asarray([1, 2]),
            C_ONLY: np.asarray([3, 4, 5]),
            OVERLAP: np.asarray([6]),
        }, batch_size=32, seed=2025)
        for source in (S_ONLY, C_ONLY, OVERLAP):
            selected = sampler.take(source)
            self.assertEqual(len(selected), 32)
            self.assertTrue(set(selected).issubset(set(sampler.groups[source].tolist())))

    def test_validation_unknown_user_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            legacy_path = os.path.join(directory, "legacy.npz")
            features = np.asarray([[-1, -1, 0.01, 0.01, 1, 1, 1]], dtype=np.float32)
            np.savez_compressed(
                legacy_path, features=features, candidate_uids=np.asarray([1]),
                offsets=np.asarray([0, 1]), target_uids=np.asarray([1]),
                target_indices=np.asarray([0]), user_ids=np.asarray([99]),
            )
            paths = []
            for name, value in (
                ("users.npy", np.asarray([[1.0]], dtype=np.float32)),
                ("ids.npy", np.asarray([7])),
                ("items.npy", np.asarray([[1.0]], dtype=np.float32)),
                ("reliability.npy", np.asarray([1.0], dtype=np.float32)),
            ):
                path = os.path.join(directory, name)
                np.save(path, value)
                paths.append(path)
            with self.assertRaisesRegex(AssertionError, "absent from the frozen train graph"):
                prepare_features(
                    legacy_path, *paths,
                    os.path.join(directory, "valid_softunion_features.npz"), "valid",
                )

    def test_test_split_is_locked_before_feature_read(self):
        with self.assertRaisesRegex(ValueError, "Test split is locked"):
            prepare_features(None, None, None, None, None, None, "test", False)


if __name__ == "__main__":
    unittest.main()
