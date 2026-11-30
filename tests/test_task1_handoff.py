import copy
import json
from pathlib import Path
import tempfile
import unittest

from data_contract import read_jsonl, sha256_file, validate_nowm_controls
from scripts.make_handoff_manifest import collect_paths
from scripts.verify_task1_handoff import verify_artifacts, verify_controls


class ModelControlContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = Path("data/task1")
        cls.rows = read_jsonl(folder / "nowm.jsonl")
        cls.prompts = read_jsonl(folder / "prompts.jsonl")
        cls.manifest = json.loads((folder / "manifest.json").read_text())
        cls.generation = json.loads((folder / "nowm_manifest.json").read_text())
        cls.hashes = {"prompts_sha256": sha256_file(folder / "prompts.jsonl"),
                      "wm_config_sha256": sha256_file("configs/KGW_g025.json")}

    def test_actual_archived_controls_satisfy_frozen_protocol(self):
        verify_controls(Path("."))

    def test_changed_generation_protocol_is_rejected(self):
        for field, wrong in (("model", "Qwen/Qwen2.5-1.5B-Instruct"), ("model_revision", "wrong"),
                             ("temperature", 0.9), ("seed", 42), ("new_tokens", 500),
                             ("prompts_sha256", "wrong"), ("model_weights_sha256", {})):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "generation manifest"):
                validate_nowm_controls(self.rows, self.prompts, self.manifest,
                    dict(self.generation, **{field: wrong}), **self.hashes)

    def test_actual_output_with_wrong_document_or_prompt_fails_specifically(self):
        rows = copy.deepcopy(self.rows)
        identity = rows[0]["id"]
        rows[0]["prompt_ids"][-1] += 1
        with self.assertRaisesRegex(ValueError, identity + ".*prompt token IDs changed"):
            validate_nowm_controls(rows, self.prompts, self.manifest, self.generation, **self.hashes)
        with self.assertRaisesRegex(ValueError, "differs from frozen prompt panel"):
            validate_nowm_controls(self.rows[:-1], self.prompts, self.manifest, self.generation, **self.hashes)


class HandoffIntegrityTests(unittest.TestCase):
    def test_published_manifest_covers_only_data_and_results(self):
        manifest = json.loads(Path("results/task1/handoff_manifest.json").read_text())
        self.assertEqual(manifest["schema_version"], 2)
        self.assertEqual(set(manifest["files_sha256"]), set(collect_paths()))
        for name in manifest["files_sha256"]:
            self.assertTrue(name.startswith(("data/", "results/", "configs/")), name)
            self.assertTrue(Path(name).is_file(), name)

    def test_matching_missing_and_changed_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "result.csv"
            path.write_text("rejections,n\n8,2000\n")
            manifest = {"files_sha256": {"result.csv": sha256_file(path)}}
            verify_artifacts(root, manifest)
            path.write_text("rejections,n\n0,2000\n")
            with self.assertRaisesRegex(ValueError, "hash mismatch: result.csv"):
                verify_artifacts(root, manifest)
            path.unlink()
            with self.assertRaisesRegex(ValueError, "file missing: result.csv"):
                verify_artifacts(root, manifest)

    def test_manifest_cannot_reference_files_outside_the_repository(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "outside repository"):
                verify_artifacts(tmp, {"files_sha256": {"../outside": "hash"}})


if __name__ == "__main__":
    unittest.main()
