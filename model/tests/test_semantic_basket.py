import os
import sys
import tempfile
import unittest

import numpy as np
import torch
from transformers import LogitsProcessorList


MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

from basket_metrics import (
    basket_size_group_report,
    build_whole_basket_candidates,
    evaluate_rankings,
    paired_bootstrap_difference,
)
from basket_v1 import D2_BUDGET_BEAM, TOPK_BEAM, UNIQUE_BUDGET_BEAM
from basket_cost_aware_v1_1 import (
    FIXED_LAMBDAS,
    BasketSizeCostLogitsProcessor,
)
from basket_frequency_aware_v1_2 import (
    FIXED_FREQUENCY_LAMBDAS,
    FIXED_SIZE_LAMBDA,
    BasketSizeFrequencyLogitsProcessor,
    basket_training_target_frequencies,
)
from adaptive_d2_d3_v1 import (
    AdaptiveSIDLogitsProcessor,
    AdaptiveSIDTrie,
    build_adaptive_sid_mappings,
    pack_rankings,
    parse_adaptive_output,
    unpack_rankings,
)
from dataset import item2code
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

    def test_cost_aware_penalty_is_applied_once_at_completed_d2_sid(self):
        mapping = {(1, 257): [1], (1, 258): [2, 3, 4, 5]}
        trie = SemanticIDTrie(mapping, sid_depth=2)
        cost = BasketSizeCostLogitsProcessor(mapping, cost_lambda=0.5)
        processors = LogitsProcessorList([
            SemanticIDLogitsProcessor(trie), cost
        ])
        scores = torch.full((1, 300), -10.0)
        scores[0, 257] = -0.1
        scores[0, 258] = 0.0

        first_step = cost(torch.tensor([[0]]), scores.clone())
        self.assertTrue(torch.equal(first_step, scores))

        completed = processors(torch.tensor([[0, 1]]), scores.clone())
        self.assertAlmostEqual(completed[0, 257].item(), -0.1, places=6)
        self.assertAlmostEqual(
            completed[0, 258].item(), -0.5 * np.log(4), places=6
        )
        self.assertGreater(completed[0, 257], completed[0, 258])
        finite = set(torch.where(torch.isfinite(completed[0]))[0].tolist())
        self.assertEqual(finite, {257, 258})

    def test_cost_aware_lambda_grid_is_frozen(self):
        self.assertEqual(FIXED_LAMBDAS, (0.25, 0.5, 0.75, 1.0))

    def test_frequency_aware_grids_are_frozen(self):
        self.assertEqual(FIXED_SIZE_LAMBDA, 1.0)
        self.assertEqual(FIXED_FREQUENCY_LAMBDAS, (0.1, 0.25, 0.5, 0.75))

    def test_frequency_penalty_matches_preregistered_formula_once(self):
        mapping = {(1, 257): [1], (1, 258): [2, 3, 4, 5]}
        frequencies = {(1, 257): 9, (1, 258): 40}
        processor = BasketSizeFrequencyLogitsProcessor(
            mapping,
            frequencies,
            size_lambda=1.0,
            frequency_lambda=0.25,
        )
        scores = torch.zeros((1, 300), dtype=torch.float64)
        self.assertTrue(torch.equal(processor(torch.tensor([[0]]), scores), scores))
        result = processor(torch.tensor([[0, 1]]), scores.clone())
        self.assertAlmostEqual(result[0, 257].item(), -0.25 * np.log1p(9), places=8)
        expected = -np.log(4) - 0.25 * np.log1p(40 / 4)
        self.assertAlmostEqual(result[0, 258].item(), expected, places=8)

    def test_frequency_penalty_rejects_lambda_s_above_one(self):
        with self.assertRaises(ValueError):
            BasketSizeFrequencyLogitsProcessor(
                {(1, 257): [1]}, {(1, 257): 2}, size_lambda=1.01
            )

    def test_basket_frequency_uses_training_targets_only(self):
        class FakeTrainDataset:
            mode = "train"
            data = [
                {"target_item_id": 1},
                {"target_item_id": 1},
                {"target_item_id": 2},
                {"target_item_id": 3},
            ]

        mapping = {(1, 257): [1, 2], (1, 258): [3]}
        self.assertEqual(
            basket_training_target_frequencies(FakeTrainDataset(), mapping),
            {(1, 257): 3, (1, 258): 1},
        )

        FakeTrainDataset.mode = "evaluation"
        with self.assertRaises(ValueError):
            basket_training_target_frequencies(FakeTrainDataset(), mapping)

    def test_adaptive_mapping_splits_only_d2_size_above_16(self):
        raw = np.zeros((20, 4), dtype=np.int64)
        raw[:17, 0] = 1
        raw[:17, 1] = 2
        raw[:9, 2] = 3
        raw[9:17, 2] = 4
        raw[17:, 0] = 5
        raw[17:, 1] = 6
        raw[17:, 2] = 7
        uid_to_sid, sid_to_uids, metadata = build_adaptive_sid_mappings(raw)
        self.assertTrue(all(len(uid_to_sid[uid]) == 3 for uid in range(1, 18)))
        self.assertTrue(all(len(uid_to_sid[uid]) == 2 for uid in range(18, 21)))
        self.assertEqual(sorted(map(len, sid_to_uids.values())), [3, 8, 9])
        self.assertEqual(metadata["large_split_d2_parent_count"], 1)
        self.assertEqual(metadata["uid_coverage"], 1.0)

    def test_adaptive_trie_terminates_small_d2_and_continues_large_d2(self):
        small = (1, 257)
        large_a = (2, 258, 513)
        large_b = (2, 258, 514)
        trie = AdaptiveSIDTrie([small, large_a, large_b])
        self.assertEqual(trie.allowed_tokens([0]), [1, 2])
        self.assertEqual(trie.allowed_tokens([0, 1]), [257])
        self.assertEqual(trie.allowed_tokens([0, 1, 257]), [0])
        self.assertEqual(trie.allowed_tokens([0, 2, 258]), [513, 514])

        processor = AdaptiveSIDLogitsProcessor(trie)
        scores = torch.arange(600, dtype=torch.float32).reshape(1, 600)
        result = processor(torch.tensor([[0, 2, 258]]), scores.clone())
        finite = set(torch.where(torch.isfinite(result[0]))[0].tolist())
        self.assertEqual(finite, {513, 514})
        self.assertEqual(result[0, 513], scores[0, 513])
        self.assertEqual(result[0, 514], scores[0, 514])

    def test_adaptive_output_and_serialization_preserve_variable_depth(self):
        self.assertEqual(parse_adaptive_output([1, 257, 0]), (1, 257))
        self.assertEqual(parse_adaptive_output([2, 258, 513]), (2, 258, 513))
        rankings = [[(1, 257), (2, 258, 513)]]
        tokens, lengths = pack_rankings(rankings)
        self.assertEqual(unpack_rankings(tokens, lengths), rankings)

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


if __name__ == "__main__":
    unittest.main()
