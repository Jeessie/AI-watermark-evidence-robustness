import json
from pathlib import Path
import tempfile
import unittest

from scripts.run_h3_pipeline import ROOT, build_jobs, extract_job


class RunnerTests(unittest.TestCase):
    def test_missing_synthid_inputs_are_reported_without_fabricated_positives(self):
        with tempfile.TemporaryDirectory() as tmp:
            jobs, paths, blockers = build_jobs(tmp, [0], ["synthid_n5"], ["human_test", "wm"])
            self.assertTrue(any(j[1] == "human_test" for j in jobs))
            if not (ROOT / "data/wm_synthid_n5.jsonl").exists():
                self.assertFalse(any(role == "wm" for role, path in paths))
                self.assertEqual(blockers[0]["missing"], "data/wm_synthid_n5.jsonl")

    def test_synthid_controlled_uses_the_official_deepseek_handoff_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            jobs, paths, blockers = build_jobs(tmp, [0], ["synthid_n5"], ["controlled"])
            expected = (ROOT / "data/attack_final/deepseek_official" /
                        "attacked_synthid_n5_deepseek_official_wm.jsonl")
            if expected.exists():
                self.assertTrue(any(Path(job[2]) == expected for job in jobs))
                self.assertFalse(blockers)
            else:
                self.assertFalse(jobs)
                self.assertEqual(blockers[0]["missing"], expected.relative_to(ROOT).as_posix())

    def test_archived_flash_handoff_remains_reproducible(self):
        with tempfile.TemporaryDirectory() as tmp:
            jobs, paths, blockers = build_jobs(tmp, [0], ["synthid_n5"], ["controlled"],
                                               synthid_attacks="flash")
            expected = ROOT / "data/attack_final/flash/attacked_synthid_n5_flash_wm.jsonl"
            if expected.exists():
                self.assertTrue(any(Path(job[2]) == expected for job in jobs))
                self.assertFalse(blockers)
            else:
                self.assertFalse(jobs)
                self.assertEqual(blockers[0]["missing"], expected.relative_to(ROOT).as_posix())

    @unittest.skipUnless((ROOT / "MarkLLM" / "watermark").is_dir(),
                         "MarkLLM checkout is required for KGW extraction")
    def test_actual_kgw_extraction_and_checked_cache_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = folder / "input.jsonl"
            source.write_text(json.dumps({"id": "c4hf_8", "source": "human", "prompt_ids": [42],
                                          "token_ids": [11, 22, 11, 22]}) + "\n", encoding="utf-8")
            target = folder / "scores.jsonl"
            job = ("kgw", "human_test", source, str(ROOT / "configs/KGW_g025.json"), 0, str(target), None)
            result = extract_job(job)
            self.assertEqual(result[1:], (1, "extracted"))
            row = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(row["doc_id"], "c4_8")
            self.assertEqual(row["raw_len"], 4)
            self.assertEqual(row["dedup_mask"], [True, True, True, False])
            self.assertTrue({"flags", "first_occurrence", "hash_key", "config_signature", "input_signature"} <= row.keys())
            from detection.run_eval import curves
            self.assertEqual(curves([row], methods=["betmix"])["betmix"].shape, (1, 600))
            self.assertEqual(extract_job(job)[1:], (1, "cached"))
            # Corrupt output must trigger extraction instead of silently reusing it.
            target.write_text("corrupt\n", encoding="utf-8")
            self.assertEqual(extract_job(job)[1:], (1, "extracted"))


if __name__ == "__main__":
    unittest.main()
