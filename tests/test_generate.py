from pathlib import Path
import tempfile
import unittest

from generate import execution_settings, model_assets_sha256, validate_generation_inputs, validate_run_manifest


class GenerationTests(unittest.TestCase):
    def test_mps_generation_uses_cpu_detector_and_half_precision(self):
        self.assertEqual(execution_settings("mps", True, cuda_available=False, mps_available=True),
                         ("cpu", "float16"))
        self.assertEqual(execution_settings("cpu", False, cuda_available=False, mps_available=False),
                         ("cpu", "float32"))

    def test_unavailable_or_unsupported_accelerator_fails(self):
        for device, wm, cuda, mps in [("cuda", False, False, True), ("mps", False, False, True),
                                      ("mps", True, False, False)]:
            with self.assertRaises(ValueError):
                execution_settings(device, wm, cuda_available=cuda, mps_available=mps)

    def test_resume_rejects_changed_generation_configuration(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            validate_run_manifest(path, {"seed": 123}, False)
            validate_run_manifest(path, {"seed": 123}, True)
            with self.assertRaisesRegex(ValueError, "configuration changed: seed"):
                validate_run_manifest(path, {"seed": 42}, True)
            with self.assertRaisesRegex(ValueError, "no generation manifest"):
                validate_run_manifest(Path(tmp) / "missing.json", {"seed": 123}, True)

    def test_actual_prompt_count_cannot_silently_underfill_requested_controls(self):
        prompts = [{"id": "c4_1", "prompt_ids": [4]}]
        validate_generation_inputs(prompts, [], source="nowm", new_tokens=2, limit=1)
        with self.assertRaisesRegex(ValueError, "only 1 prompts.*requests 300"):
            validate_generation_inputs(prompts, [], source="nowm", new_tokens=2, limit=300)
        with self.assertRaisesRegex(ValueError, "c4_1.*token_ids has 1.*expected 2"):
            validate_generation_inputs(prompts, [{"id": "c4_1", "source": "nowm", "prompt_ids": [4],
                "token_ids": [5]}], source="nowm", new_tokens=2, limit=1)

    def test_tokenizer_or_generation_config_change_blocks_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tokenizer.json").write_text('{"version": 1}')
            (root / "generation_config.json").write_text('{"top_k": 0}')
            before = {"model_assets_sha256": model_assets_sha256(root)}
            for name in ("tokenizer.json", "generation_config.json"):
                original = (root / name).read_text()
                (root / name).write_text('{}')
                changed = {"model_assets_sha256": model_assets_sha256(root)}
                with tempfile.TemporaryDirectory() as manifests:
                    run = Path(manifests) / "run.json"
                    validate_run_manifest(run, before, False)
                    with self.assertRaisesRegex(ValueError, "model_assets_sha256"):
                        validate_run_manifest(run, changed, True)
                (root / name).write_text(original)


if __name__ == "__main__":
    unittest.main()
