import unittest
import json
from pathlib import Path

from c_eprocess.extract_flags import fingerprint, record_key, seq_of, validate_cache


class CacheTests(unittest.TestCase):
    def setUp(self):
        # Use an actual generated record from the midterm dataset for the cache bug.
        with Path("data/wm.jsonl").open() as handle:
            self.rows = [json.loads(next(handle))]
        self.seqs = [seq_of(self.rows[0], None)]
        self.identity = self.rows[0]["id"]
        n = len(self.rows[0]["token_ids"])
        self.cache = [{"id": self.identity, "doc_id": self.identity, "source": self.rows[0]["source"],
                       "attack_type": "clean", "config_signature": "key1",
                       "input_signature": fingerprint(self.seqs[0]),
                       "flags": [0] * n, "first_occurrence": [True] * n}]

    def test_same_key_can_resume(self):
        self.assertEqual(validate_cache(self.cache, self.rows, "key1", self.seqs), {record_key(self.rows[0])})

    def test_changed_source_attack_or_canonical_id_cannot_reuse_cached_labels(self):
        for changed in (dict(self.rows[0], source="nowm"),
                        dict(self.rows[0], attack_type="adaptive_proxy")):
            with self.assertRaisesRegex(ValueError, "absent from current input"):
                validate_cache(self.cache, [changed], "key1", self.seqs)
        with self.assertRaisesRegex(ValueError, "canonical document ID changed"):
            validate_cache(self.cache, [dict(self.rows[0], doc_id="c4_99999")], "key1", self.seqs)

    def test_adaptive_variants_coexist_and_changed_quality_metadata_fails(self):
        variants = [dict(self.rows[0], attack_type=a) for a in ("adaptive_proxy", "adaptive_oracle")]
        self.assertEqual(validate_cache([], variants, "key1", self.seqs * 2), set())
        with self.assertRaisesRegex(ValueError, "metadata sim changed"):
            validate_cache(self.cache, [dict(self.rows[0], sim=0.91)], "key1", self.seqs)

    def test_actual_key_reuse_failure_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "configuration mismatch"):
            validate_cache(self.cache, self.rows, "key2", self.seqs)
        changed = self.seqs[0][:-1] + [(self.seqs[0][-1] + 1) % 151936]
        with self.assertRaisesRegex(ValueError, "token IDs changed"):
            validate_cache(self.cache, self.rows, "key1", [changed])

    def test_bad_prefix_or_duplicate_records_fail(self):
        with self.assertRaisesRegex(ValueError, "c4_1.*prompt_ids"):
            seq_of({"id": "c4_1", "prompt_ids": [], "token_ids": [5]}, None)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_cache([], self.rows * 2, "key1", self.seqs * 2)


if __name__ == "__main__":
    unittest.main()
