import json
from pathlib import Path
import unittest

try:
    import torch
    from synthid_cpu import (build_processor, cpu_sampling_table, g_values_and_mask, load_key_set,
                             reset, table_fingerprint)
except ImportError:  # the CPU-only analysis environment has no torch/transformers
    torch = None

from scripts.make_synthid_keys import make_keys, render

KEYS = Path("configs/SynthID_keys_20.json")
N5 = json.loads(Path("configs/SynthID_m30_n5.json").read_text())


class KeyFileTests(unittest.TestCase):
    def test_committed_key_file_is_reproducible(self):
        self.assertEqual(KEYS.read_text(encoding="utf-8"), render(make_keys()))

    def test_twenty_disjoint_key_sets_of_thirty_layers(self):
        sets = json.loads(KEYS.read_text())["key_sets"]
        self.assertEqual(sorted(sets, key=int), [str(i) for i in range(20)])
        flat = [k for keys in sets.values() for k in keys]
        self.assertTrue(all(len(keys) == 30 for keys in sets.values()))
        self.assertEqual(len(flat), len(set(flat)))


@unittest.skipIf(torch is None, "needs torch + transformers")
class CpuTableTests(unittest.TestCase):
    def setUp(self):
        self.keys, _ = load_key_set(KEYS, 0, N5["watermark"]["tournament_layers"])
        self.proc = build_processor(N5["watermark"], self.keys, "cpu")

    def test_processor_uses_the_cpu_table(self):
        w = N5["watermark"]
        expected = cpu_sampling_table(w["sampling_table_seed"], w["sampling_table_size"])
        self.assertTrue(torch.equal(self.proc.sampling_table.cpu(), expected))
        _, ones = table_fingerprint(expected)
        self.assertAlmostEqual(ones, 0.5, delta=0.01)

    def test_wrong_depth_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "expects 29 layers"):
            load_key_set(KEYS, 0, 29)

    def test_g_values_align_with_continuation_tokens(self):
        ids = list(range(100, 140)) + list(range(100, 110))   # second half repeats contexts
        g, mask = g_values_and_mask(self.proc, ids)
        n = N5["watermark"]["ngram_len"]
        self.assertEqual(len(g), len(ids) - n + 1)
        self.assertEqual(len(mask), len(g))
        self.assertTrue(all(len(v) == 30 and set(v) <= {0, 1} for v in g))
        self.assertTrue(all(mask[: 40 - n + 1]))                 # fresh contexts
        self.assertFalse(any(mask[40 - n + 1 + n - 1:]))        # repeated 4-token contexts

    def test_extractor_records_follow_the_raw_offset_convention(self):
        from detection.extract_synthid_scores import extract_records
        rows = [{"id": "c4_1", "source": "wm", "token_ids": list(range(200, 260))},
                {"id": "c4_2", "source": "wm", "token_ids": list(range(300, 360)), "valid": False}]
        records = extract_records(rows, N5, 0, "clean")
        self.assertEqual(len(records), 1)
        rec = records[0]
        self.assertEqual(rec["raw_offset"], N5["watermark"]["ngram_len"] - 1)
        self.assertEqual(rec["raw_offset"] + len(rec["scores"]), rec["raw_len"])
        self.assertTrue(all(0.0 <= x <= 1.0 for x in rec["scores"]))

    def test_reset_clears_generation_state(self):
        self.proc.state = object()
        reset(self.proc)
        self.assertIsNone(self.proc.state)


if __name__ == "__main__":
    unittest.main()
