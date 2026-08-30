import os
import sys
import tempfile
import unittest

import numpy as np
import torch
MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

from basket_metrics import (
    basket_size_group_report,
    build_whole_basket_candidates,
    evaluate_rankings,
    paired_bootstrap_difference,
)
from basket_v1 import (
    D2_BUDGET_BEAM,
    TOPK_BEAM,
    UNIQUE_BUDGET_BEAM,
    make_unique_baseline_dataset,
)
from dataset import item2code
from local_kmeans_v1_3 import (
    build_local_mapping,
    capacity_spherical_kmeans,
    constrained_assignment,
    second_residual,
)
from collaborative_basket_v1_4 import (
    balanced_cold_groups,
    build_collaborative_mapping,
    joint_partition_report,
    repair_coarse_clusters,
    sample_negatives,
)
from dual_fusion_v1_4 import (
    build_joint_candidates,
    build_round_robin_union,
    joint_mapping,
    rrf_joint_ranking,
)
from semantic_basket import (
    SemanticIDLogitsProcessor,
    SemanticIDTrie,
    _random_groups,
    _weighted_quantile_from_group_sizes,
    build_sid_mappings,
    giant_basket_threshold,
    interaction_weighted_singleton_rate,
    offset_sid,
)


class SemanticBasketTest(unittest.TestCase):
    def test_preregistered_beam_split(self):
        self.assertEqual(TOPK_BEAM, 20)
        self.assertEqual(D2_BUDGET_BEAM, 200)
        self.assertGreaterEqual(UNIQUE_BUDGET_BEAM, 260)

    def test_d2_mapping_is_one_to_many_and_layer_offset(self):
        codes = np.asarray(
            [[1, 2, 9, 0], [1, 2, 8, 0], [3, 4, 7, 0]],
            dtype=np.int64,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "codes.npy")
            np.save(path, codes)
            item_to_code, code_to_items = item2code(path, sid_depth=2)

        self.assertEqual(item_to_code[1], [2, 259])
        self.assertEqual(item_to_code[2], [2, 259])
        self.assertEqual(code_to_items[(2, 259)], [1, 2])
        self.assertEqual(code_to_items[(4, 261)], [3])

    def test_trie_enforces_layer_and_active_paths(self):
        sids = [(2, 259), (2, 260), (4, 261)]
        trie = SemanticIDTrie(sids, sid_depth=2)
        self.assertEqual(trie.allowed_tokens([0]), [2, 4])
        self.assertEqual(trie.allowed_tokens([0, 2]), [259, 260])
        self.assertEqual(trie.allowed_tokens([0, 4]), [261])
        self.assertEqual(trie.allowed_tokens([0, 2, 259]), [0])
        self.assertEqual(trie.allowed_tokens([0, 3]), [])

    def test_batched_logits_processor_matches_trie_language(self):
        trie = SemanticIDTrie([(1, 257), (1, 258), (2, 259)], sid_depth=2)
        processor = SemanticIDLogitsProcessor(trie)
        scores = torch.arange(2 * 300, dtype=torch.float32).reshape(2, 300)
        first = processor(torch.tensor([[0], [0]], dtype=torch.long), scores)
        for row in range(2):
            finite = set(torch.where(torch.isfinite(first[row]))[0].tolist())
            self.assertEqual(finite, {1, 2})

        constrained = processor(
            torch.tensor([[0, 1], [0, 2]], dtype=torch.long), scores
        )
        expected = ({257, 258}, {259})
        for row, allowed in enumerate(expected):
            finite = set(torch.where(torch.isfinite(constrained[row]))[0].tolist())
            self.assertEqual(finite, allowed)
            for token in allowed:
                self.assertEqual(constrained[row, token], scores[row, token])

    def test_second_residual_uses_frozen_codes_without_requantizing(self):
        encoded = torch.tensor([[10.0, 20.0], [30.0, 40.0]])
        codes = torch.tensor([[1, 0], [0, 1]])
        first = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        second = torch.tensor([[5.0, 6.0], [7.0, 8.0]])
        observed = second_residual(encoded, codes, first, second)
        expected = torch.tensor([[2.0, 10.0], [22.0, 30.0]])
        self.assertTrue(torch.equal(observed, expected))

    def test_capacity_assignment_enforces_two_to_sixteen(self):
        angles = np.linspace(0, 2 * np.pi, 33, endpoint=False)
        vectors = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        centers = vectors[[0, 11, 22]]
        labels = constrained_assignment(vectors, centers)
        sizes = np.bincount(labels, minlength=3)
        self.assertGreaterEqual(int(sizes.min()), 2)
        self.assertLessEqual(int(sizes.max()), 16)

    def test_capacity_spherical_kmeans_is_deterministic(self):
        rng = np.random.RandomState(9)
        vectors = rng.normal(size=(20, 4))
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        uids = np.arange(1, 21)
        first = capacity_spherical_kmeans(
            vectors, uids, clusters=2, seed=2025, restarts=3
        )
        second = capacity_spherical_kmeans(
            vectors, uids, clusters=2, seed=2025, restarts=3
        )
        self.assertTrue(np.array_equal(first[0], second[0]))
        self.assertTrue(np.allclose(first[1], second[1]))

    def test_local_mapping_keeps_small_baskets_and_fixed_depth(self):
        raw = np.zeros((23, 4), dtype=np.int64)
        raw[:20, 0] = 1
        raw[:20, 1] = 2
        raw[20:, 0] = 3
        raw[20:, 1] = 4
        rng = np.random.RandomState(10)
        residuals = rng.normal(size=(23, 6))
        residuals /= np.linalg.norm(residuals, axis=1, keepdims=True)
        local, groups, records, _, allowed, report = build_local_mapping(
            raw, residuals
        )
        self.assertEqual(local.shape, (23, 2))
        self.assertTrue(np.all(local[20:] == raw[20:, :2]))
        self.assertLessEqual(max(map(len, groups.values())), 16)
        self.assertTrue(all(2 <= row["member_count"] <= 16 for row in records))
        self.assertIn(str(1), allowed)
        self.assertEqual(report["uid_coverage"], 1.0)
        self.assertEqual(report["duplicate_uid_entries"], 0)

    def test_raw_local_rq2_zero_offsets_to_token_257_not_pad(self):
        raw = np.asarray([[5, 0], [5, 1]], dtype=np.int64)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "local.npy")
            np.save(path, raw)
            item_to_code, _ = item2code(path, sid_depth=2)
        self.assertEqual(item_to_code[1], [6, 257])
        self.assertNotEqual(item_to_code[1][1], 0)

    def test_unique_baseline_dataset_uses_explicit_four_token_code_path(self):
        class Args:
            dataset_path = "unused"
            code_path = "local-two-token.npy"
            unique_code_path = "frozen-four-token.npy"
            max_len = 20
            codebook_size = 256

        from unittest.mock import patch
        with patch("basket_v1.GenRecDataset") as dataset:
            make_unique_baseline_dataset(Args(), "valid")
        self.assertEqual(dataset.call_args.kwargs["code_path"], Args.unique_code_path)
        self.assertEqual(dataset.call_args.kwargs["history_sid_depth"], 4)
        self.assertEqual(dataset.call_args.kwargs["target_sid_depth"], 4)

    def test_basket_hit_equals_expanded_uid_hit(self):
        raw_codes = np.asarray([[1, 2], [1, 2], [3, 4]], dtype=np.int64)
        _, sid_to_uids = build_sid_mappings(raw_codes)
        target_sid = offset_sid(raw_codes[1])
        other_sid = offset_sid(raw_codes[2])
        report, _ = evaluate_rankings(
            topk_rankings=[[other_sid, target_sid]],
            budget_rankings=[[other_sid, target_sid]],
            target_sids=[target_sid],
            target_item_ids=[2],
            topk_list=[1, 2],
            candidate_budgets=[1, 2, 3],
            sid_to_uids=sid_to_uids,
        )
        self.assertEqual(
            report["fixed_topk"]["1"]["BasketHit"], 0.0
        )
        self.assertEqual(
            report["fixed_topk"]["2"]["BasketHit"], 1.0
        )
        self.assertEqual(
            report["fixed_candidate_budget"]["3"]["Recall@CandidateBudget3"], 1.0
        )

    def test_candidate_budget_keeps_whole_basket_and_first_exceeds(self):
        first = (1,)
        second = (2,)
        mapping = {
            first: list(range(1, 200)),
            second: list(range(200, 260)),
        }
        result = build_whole_basket_candidates([first, second], mapping, 200)
        self.assertEqual(result["actual_size"], 259)
        self.assertEqual(result["baskets_used"], 2)
        self.assertEqual(result["overflow"], 59)
        self.assertFalse(result["beam_exhausted"])

    def test_unique_beam_260_covers_maximum_matched_size_259(self):
        first, second = (1,), (2,)
        sid_to_uids = {
            first: list(range(1, 200)),
            second: list(range(200, 260)),
        }
        unique_sids = [(1000 + uid,) for uid in range(1, 261)]
        unique_mapping = {
            sid: [uid] for uid, sid in enumerate(unique_sids, start=1)
        }
        report, _ = evaluate_rankings(
            topk_rankings=[[first, second]],
            budget_rankings=[[first, second]],
            target_sids=[second],
            target_item_ids=[259],
            sid_to_uids=sid_to_uids,
            topk_list=[2],
            candidate_budgets=[200],
            matched_unique_rankings=[unique_sids],
            unique_sid_to_uids=unique_mapping,
        )
        record = report["fixed_candidate_budget"]["200"]
        self.assertEqual(record["actual_size_max"], 259)
        self.assertEqual(record["MatchedTIGERRecall"], 1.0)

    def test_retention_is_ratio_of_aggregate_recalls(self):
        d2_a, d2_b = (1,), (2,)
        unique_a, unique_b = (11,), (12,)
        report, _ = evaluate_rankings(
            topk_rankings=[[d2_a], [d2_a]],
            budget_rankings=[[d2_a], [d2_a]],
            target_sids=[d2_a, d2_b],
            target_item_ids=[1, 2],
            sid_to_uids={d2_a: [1], d2_b: [2]},
            topk_list=[1],
            candidate_budgets=[1],
            matched_unique_rankings=[[unique_a], [unique_b]],
            unique_sid_to_uids={unique_a: [1], unique_b: [2]},
        )
        record = report["fixed_candidate_budget"]["1"]
        self.assertEqual(record["Recall@CandidateBudget1"], 0.5)
        self.assertEqual(record["MatchedTIGERRecall"], 1.0)
        self.assertEqual(record["retention_rho"], 0.5)

    def test_item_weighted_quantile_and_size_matched_random_groups(self):
        sizes = np.asarray([1, 1, 2, 5])
        self.assertEqual(_weighted_quantile_from_group_sizes(sizes, 0.5), 5)
        groups = _random_groups(sizes, int(sizes.sum()), seed=7)
        self.assertEqual([len(group) for group in groups], sizes.tolist())
        self.assertEqual(len(set(np.concatenate(groups).tolist())), int(sizes.sum()))

    def test_weighted_singleton_and_strict_giant_definition(self):
        self.assertEqual(giant_basket_threshold(12101), 128.0)
        self.assertEqual(giant_basket_threshold(20000), 200.0)
        rate = interaction_weighted_singleton_rate(
            np.asarray([8, 2, 10]), np.asarray([True, False, False])
        )
        self.assertEqual(rate, 0.4)

    def test_group_lift_hit_share_dominance_and_robustness(self):
        per_sample = {
            "target_basket_size": np.asarray([1, 2, 5, 17]),
            "target_item_id": np.asarray([1, 2, 3, 4]),
            "target_sid_key": np.asarray(["a", "b", "c", "d"]),
            "basket_hit_at_10": np.asarray([0.0, 1.0, 1.0, 1.0]),
            "basket_ndcg_at_10": np.asarray([0.0, 1.0, 0.5, 0.25]),
        }
        popularity = {"basket_hit_at_10": np.zeros(4, dtype=np.float64)}
        report = basket_size_group_report(
            per_sample, popularity, np.asarray([1, 2, 3, 4])
        )
        diagnostics = report["large_basket_diagnostics"]
        self.assertAlmostEqual(
            diagnostics["HitShare_size_gt_16_among_non_singleton"], 1 / 3
        )
        self.assertAlmostEqual(diagnostics["Dominance"], 1.0)
        self.assertAlmostEqual(
            diagnostics["Robustness_remove_size_gt_16"], 1.0
        )

    def test_paired_bootstrap_is_deterministic(self):
        model = np.asarray([1, 1, 1, 0, 1], dtype=np.float64)
        baseline = np.asarray([0, 0, 1, 0, 0], dtype=np.float64)
        first = paired_bootstrap_difference(model, baseline, seed=2025, samples=200)
        second = paired_bootstrap_difference(model, baseline, seed=2025, samples=200)
        self.assertEqual(first, second)

    def test_full_sid_mapping_is_unique_after_collision_token(self):
        codes = np.asarray(
            [[1, 2, 3, 0], [1, 2, 3, 1], [1, 2, 4, 0]],
            dtype=np.int64,
        )
        _, sid_to_uids = build_sid_mappings(codes)
        self.assertEqual(len(sid_to_uids), len(codes))
        self.assertTrue(all(len(uids) == 1 for uids in sid_to_uids.values()))

    def test_lightgcn_negative_sampling_never_selects_observed_edge(self):
        users = np.asarray([0, 0, 1, 1], dtype=np.int64)
        items = np.asarray([0, 2, 1, 3], dtype=np.int64)
        observed = np.unique(users * 5 + items)
        negatives = sample_negatives(users, 5, observed, seed=2025)
        self.assertFalse(np.isin(users * 5 + negatives, observed).any())

    def test_cold_items_use_deterministic_balanced_groups(self):
        groups = balanced_cold_groups([9, 3, 7, 1, 2], maximum=2)
        self.assertEqual(groups, [[1, 2], [3, 7], [9]])
        flattened = [uid for group in groups for uid in group]
        self.assertEqual(flattened, [1, 2, 3, 7, 9])

    def test_collaborative_mapping_is_fixed_two_token_and_covers_cold(self):
        rng = np.random.RandomState(21)
        embeddings = rng.normal(size=(44, 8))
        embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
        covered = np.ones(44, dtype=bool)
        covered[-4:] = False
        semantic = np.stack([
            np.arange(44) % 4, np.arange(44) % 7
        ], axis=1).astype(np.int64)
        codes, groups, _, report = build_collaborative_mapping(
            embeddings, covered, semantic, seed=2025,
            coarse_clusters=2, first_n_init=2,
        )
        self.assertEqual(codes.shape, (44, 2))
        self.assertTrue(np.all(codes[-4:, 0] == 255))
        self.assertLessEqual(max(map(len, groups.values())), 16)
        self.assertGreaterEqual(report["minimum_active_basket_size"], 2)
        self.assertEqual(report["uid_coverage"], 1.0)
        self.assertEqual(report["duplicate_uid_entries"], 0)

    def test_joint_partition_entropy_cannot_exceed_either_component(self):
        semantic = np.asarray([[0, 0], [0, 0], [0, 1], [0, 1]])
        collaborative = np.asarray([[0, 0], [0, 1], [0, 0], [0, 1]])
        report = joint_partition_report(semantic, collaborative)
        self.assertEqual(report["joint_basket_count"], 4)
        self.assertEqual(report["joint_singleton_item_coverage"], 1.0)
        self.assertLessEqual(
            report["H_UID_given_joint_nats"],
            report["H_UID_given_semantic_nats"],
        )
        self.assertLessEqual(
            report["H_UID_given_joint_nats"],
            report["H_UID_given_collaborative_nats"],
        )

    def test_coarse_repair_restores_empty_and_singleton_clusters(self):
        rng = np.random.RandomState(31)
        vectors = rng.normal(size=(12, 5))
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        # Requested K=4, but label 3 is empty and label 2 is a singleton.
        labels = np.asarray([0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2])
        repaired = repair_coarse_clusters(
            labels, vectors, np.arange(1, 13), expected_clusters=4, seed=2025
        )
        sizes = np.bincount(repaired, minlength=4)
        self.assertEqual(len(sizes), 4)
        self.assertTrue(np.all(sizes >= 2))

    def test_rrf_fuses_only_existing_joint_baskets(self):
        semantic_item = {1: [1, 257], 2: [1, 257], 3: [2, 258]}
        collaborative_item = {1: [3, 257], 2: [4, 258], 3: [3, 257]}
        groups, semantic_children, collaborative_children = joint_mapping(
            semantic_item, collaborative_item
        )
        ranked = rrf_joint_ranking(
            [[1, 257], [2, 258]], [[3, 257], [4, 258]],
            semantic_children, collaborative_children, k=60,
        )
        observed = {row["joint_sid"] for row in ranked}
        self.assertEqual(observed, set(groups))
        built = build_joint_candidates(ranked, budget=2)
        self.assertGreaterEqual(built["actual_size"], 2)

    def test_rrf_uses_rank_201_for_missing_branch_not_hard_intersection(self):
        semantic_item = {1: [1, 257], 2: [2, 258]}
        collaborative_item = {1: [3, 257], 2: [4, 258]}
        groups, semantic_children, collaborative_children = joint_mapping(
            semantic_item, collaborative_item
        )
        ranked = rrf_joint_ranking(
            [[1, 257]], [[4, 258]], semantic_children, collaborative_children,
            k=60, missing_rank=201,
        )
        observed = {row["joint_sid"]: row for row in ranked}
        self.assertEqual(set(observed), set(groups))
        self.assertEqual(observed[((1, 257), (3, 257))]["collaborative_rank"], 201)
        self.assertEqual(observed[((2, 258), (4, 258))]["semantic_rank"], 201)

    def test_round_robin_union_keeps_whole_baskets_and_tracks_exclusive_paths(self):
        sem_a, sem_b = (1, 257), (2, 258)
        col_a, col_b = (3, 257), (4, 258)
        result = build_round_robin_union(
            [sem_a, sem_b], [col_a, col_b],
            ({sem_a: [1, 2], sem_b: [3]}, {col_a: [2, 4], col_b: [5]}),
            budget=3,
        )
        self.assertEqual(result["candidate_uids"], {1, 2, 4})
        self.assertEqual(result["semantic_uids"], {1, 2})
        self.assertEqual(result["collaborative_uids"], {2, 4})
        self.assertEqual(result["actual_size"], 3)


if __name__ == "__main__":
    unittest.main()
