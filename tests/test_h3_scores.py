import json
from pathlib import Path
import unittest

import numpy as np

from detection import extract_synthid_scores as adapter


class H3ExtractionTests(unittest.TestCase):
    def test_prespecified_decay_weights_favor_early_layers(self):
        self.assertTrue(hasattr(adapter, "decay_layer_weights"), "decay weights are missing")
        np.testing.assert_allclose(adapter.decay_layer_weights(2, 0.5), [2 / 3, 1 / 3])
        with self.assertRaisesRegex(ValueError, "decay"):
            adapter.decay_layer_weights(30, 0)

    def test_real_cpu_extraction_retains_counts_and_weighted_scores(self):
        config = json.loads(Path("configs/SynthID_m30_n5.json").read_text())
        tokens = [11, 22, 33, 44, 99, 11, 22, 33, 44, 98]
        rows = [{"id": "c4hf_7", "source": "human", "token_ids": tokens},
                {"id": "c4hf_8", "token_ids": tokens, "valid": False}]
        result = adapter.extract_records(rows, config, 0, "clean")
        self.assertEqual(len(result), 1)
        record = result[0]
        self.assertIn("layer_counts", record, "exact binomial baselines need unweighted counts")
        self.assertIn("scores_decay", record)
        self.assertEqual(record["doc_id"], "c4_7")
        self.assertEqual(record["raw_offset"], 4)
        self.assertEqual(record["raw_len"], 10)
        self.assertEqual(record["dedup_mask"], [True, True, True, True, True, False])
        np.testing.assert_allclose(np.asarray(record["layer_counts"]) / 30, record["scores"])
        self.assertAlmostEqual(sum(record["layer_weights"]), 1)
        self.assertNotEqual(record["scores"], record["scores_decay"])


if __name__ == "__main__":
    unittest.main()
