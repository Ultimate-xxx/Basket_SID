import os
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np


MODEL_DIR = os.path.dirname(os.path.dirname(__file__))
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

from collaborative_softcap_v1_6 import (  # noqa: E402
    build_collaborative_mapping,
    objective_parts,
    softcap_spherical_local_kmeans,
    spherical_kmeans_allow_empty,
)
from dataset import item2code  # noqa: E402
from tiger4_collab_fusion_v1_6 import (  # noqa: E402
    aggregate_by_user,
    candidate_union,
    ranked_metrics,
    stable_calibration_user,
    uid_branch_rankings,
)
from tiger4_collab_decode_v1_6 import main as decode_main  # noqa: E402
from tiger4_collab_fusion_v1_6 import prepare_features  # noqa: E402


class SoftCapCollaborativeV16Test(unittest.TestCase):
    def test_objective_has_frozen_capacity_and_singleton_terms(self):
        vectors = np.asarray([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        labels = np.asarray([0, 0, 1])
        parts = objective_parts(vectors, labels, alpha=0.1, beta=0.25)
        expected_capacity = ((2 - 1.5) ** 2 + (1 - 1.5) ** 2) / 16
        self.assertAlmostEqual(parts["cosine_distortion"], 0.0)
        self.assertAlmostEqual(parts["capacity_loss"], expected_capacity)
        self.assertEqual(parts["singleton_loss"], 1)
        self.assertAlmostEqual(parts["total"], 0.1 * expected_capacity + 0.25)

    def test_singleton_is_legal_but_maximum_size_is_hard(self):
        rng = np.random.RandomState(5)
        vectors = rng.normal(size=(33, 6))
        uids = np.arange(1, 34)
        labels, parts = softcap_spherical_local_kmeans(
            vectors, uids, clusters=3, restarts=2, max_iterations=3
        )
        sizes = np.bincount(labels, minlength=3)
        self.assertTrue(np.all(sizes >= 1))
        self.assertLessEqual(int(sizes.max()), 16)
        self.assertEqual(parts["singleton_loss"], int(np.sum(sizes == 1)))

    def test_empty_coarse_codes_are_not_repaired(self):
        vectors = np.ones((8, 3), dtype=np.float64)
        labels, _, _, requested = spherical_kmeans_allow_empty(
            vectors, np.arange(1, 9), maximum_clusters=4,
            restarts=2, max_iterations=5,
        )
        self.assertEqual(requested, 4)
        self.assertEqual(len(np.unique(labels)), 1)

    def test_local_mapping_is_deterministic(self):
        rng = np.random.RandomState(17)
        vectors = rng.normal(size=(24, 5))
        uids = np.arange(10, 34)
        left, _ = softcap_spherical_local_kmeans(
            vectors, uids, clusters=2, restarts=3, max_iterations=4
        )
        right, _ = softcap_spherical_local_kmeans(
            vectors, uids, clusters=2, restarts=3, max_iterations=4
        )
        np.testing.assert_array_equal(left, right)

    def test_cold_items_are_independent_singletons(self):
        rng = np.random.RandomState(23)
        embeddings = rng.normal(size=(25, 8))
        embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
        covered = np.ones(25, dtype=bool)
        covered[-3:] = False
        semantic = np.stack([
            np.arange(25) % 4,
            np.arange(25) % 5,
            np.arange(25) % 6,
            np.arange(25),
        ], axis=1)
        codes, groups, _, _, report = build_collaborative_mapping(
            embeddings, covered, semantic, seed=2025,
            maximum_coarse_clusters=2, first_n_init=2,
        )
        self.assertTrue(np.all(codes[-3:, 0] == 255))
        self.assertEqual(codes[-3:, 1].tolist(), [0, 1, 2])
        self.assertTrue(all(len(groups[(255, value)]) == 1 for value in range(3)))
        self.assertLessEqual(report["maximum_basket_size"], 16)
        self.assertTrue(report["offline_gate"]["passed"])

    def test_raw_zero_uses_layer_offset_and_never_pad(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "codes.npy")
            np.save(path, np.asarray([[0, 0], [1, 2]], dtype=np.int64))
            mapping, reverse = item2code(path, sid_depth=2)
        self.assertEqual(mapping[1], [1, 257])
        self.assertNotIn(0, mapping[1])
        self.assertEqual(reverse[(1, 257)], [1])

    def test_uid_candidate_union_and_branch_ranks(self):
        semantic = np.asarray([[1, 257, 513, 769], [2, 258, 514, 770]])
        collaborative = np.asarray([[3, 257], [4, 258]])
        sem_to_uid = {
            (1, 257, 513, 769): [10],
            (2, 258, 514, 770): [20],
        }
        col_to_uid = {(3, 257): [10, 30], (4, 258): [20]}
        sem_uids, col_uids, sem_rank, col_rank = uid_branch_rankings(
            semantic, collaborative, (sem_to_uid, col_to_uid)
        )
        self.assertEqual(sem_uids, [10, 20])
        self.assertEqual(col_uids, [10, 30, 20])
        self.assertEqual(sem_rank[20], 2)
        self.assertEqual(col_rank[30], 1)
        union, injected = candidate_union(sem_uids, col_uids)
        self.assertEqual(union, [10, 20, 30])
        self.assertFalse(injected)
        train_union, injected = candidate_union(union, [], target_uid=99)
        self.assertTrue(injected)
        self.assertEqual(train_union[-1], 99)

    def test_user_split_and_uid_metrics_are_deterministic(self):
        first = [stable_calibration_user(uid) for uid in range(100)]
        second = [stable_calibration_user(uid) for uid in range(100)]
        self.assertEqual(first, second)
        report, per_sample = ranked_metrics([[2, 1], [3, 4]], np.asarray([1, 3]))
        self.assertEqual(report["Recall@5"], 1.0)
        self.assertAlmostEqual(report["NDCG@5"], (1 / np.log2(3) + 1) / 2)
        self.assertEqual(per_sample["Recall@CandidateBudget50"].tolist(), [1.0, 1.0])
        users, values = aggregate_by_user(
            np.asarray([1.0, 0.0, 1.0]), np.asarray([7, 7, 9])
        )
        self.assertEqual(users.tolist(), [7, 9])
        self.assertEqual(values.tolist(), [0.5, 1.0])

    def test_test_split_is_locked_before_any_artifact_read(self):
        with self.assertRaisesRegex(ValueError, "Test split is locked"):
            decode_main(SimpleNamespace(split="test", allow_test=False))
        with self.assertRaisesRegex(ValueError, "Test feature extraction is locked"):
            prepare_features(SimpleNamespace(split="test", allow_test=False))


if __name__ == "__main__":
    unittest.main()
