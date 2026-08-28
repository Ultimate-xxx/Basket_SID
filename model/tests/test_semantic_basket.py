import os
import sys
import tempfile
import unittest

import numpy as np


MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

from basket_experiment import evaluate_rankings
from dataset import item2code
from semantic_basket import SemanticIDTrie, build_sid_mappings, offset_sid


class SemanticBasketTest(unittest.TestCase):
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

    def test_basket_hit_equals_expanded_uid_hit(self):
        raw_codes = np.asarray([[1, 2], [1, 2], [3, 4]], dtype=np.int64)
        _, sid_to_uids = build_sid_mappings(raw_codes)
        target_sid = offset_sid(raw_codes[1])
        other_sid = offset_sid(raw_codes[2])
        report = evaluate_rankings(
            rankings=[[other_sid, target_sid]],
            target_sids=[target_sid],
            target_item_ids=[2],
            topk_list=[1, 2],
            candidate_budgets=[1, 2, 3],
            sid_to_uids=sid_to_uids,
        )
        self.assertEqual(
            report["fixed_basket_count"]["1"]["basket_hit"], 0.0
        )
        self.assertEqual(
            report["fixed_basket_count"]["2"]["basket_hit"], 1.0
        )
        self.assertEqual(
            report["fixed_candidate_budget"]["3"]["recall"], 1.0
        )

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
