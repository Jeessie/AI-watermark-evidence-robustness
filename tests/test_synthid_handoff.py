"""Audit the real Member 2 handoff against the frozen generation protocol."""
import json
from pathlib import Path
import unittest

from data_contract import doc_id, sha256_file


class RealSynthIDHandoffTests(unittest.TestCase):
    def test_both_real_panels_match_the_kgw_documents_and_prompts(self):
        original = [json.loads(s) for s in Path("data/wm.jsonl").read_text(encoding="utf-8").splitlines()]
        for n in (5, 2):
            with self.subTest(ngram_len=n):
                path = Path(f"data/wm_synthid_n{n}.jsonl")
                self.assertTrue(path.exists(), f"missing real SynthID panel: {path}")
                rows = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(len(rows), 200)
                self.assertEqual(len({doc_id(r) for r in rows}), 200)
                self.assertEqual([(doc_id(r), r["prompt_ids"]) for r in rows],
                                 [(doc_id(r), r["prompt_ids"]) for r in original])
                self.assertTrue(all(len(r["token_ids"]) == 600 and r["key_id"] == 0
                                    and r["watermark_family"] == "synthid" for r in rows))

    def test_manifests_match_frozen_keys_prompts_and_generation(self):
        for n in (5, 2):
            with self.subTest(ngram_len=n):
                config = json.loads(Path(f"configs/SynthID_m30_n{n}.json").read_text(encoding="utf-8"))
                manifest = json.loads(Path(f"data/wm_synthid_n{n}_manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(manifest["watermark"], config["watermark"])
                self.assertEqual(manifest["keys_sha256"], sha256_file(config["keys"]["material"]))
                self.assertEqual(manifest["prompts_sha256"], sha256_file(config["generation"]["prompts"]))
                for key in ("model", "model_revision", "new_tokens", "temperature", "repetition_penalty", "seed"):
                    self.assertEqual(manifest[key], config["generation"][key])
                self.assertEqual(manifest["key_id"], 0)
                self.assertTrue(manifest["model_weights_sha256"])
                self.assertTrue(manifest["model_assets_sha256"])


if __name__ == "__main__":
    unittest.main()
