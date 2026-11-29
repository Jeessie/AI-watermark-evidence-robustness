import unittest

from c_eprocess.summarize_calibration import format_percent, report_text


class ReportTests(unittest.TestCase):
    def setUp(self):
        common = {"source": "human", "detector": "betmix", "alpha": "0.01", "dedup": "True",
                  "raw_horizon": "600",
                  "n_keys": "20", "n_documents": "2000", "fpr": "0.004", "ci_lo": "0.002", "ci_hi": "0.007"}
        self.rows = [dict(common, scope="mean_fixed_keys")] + [dict(common, scope="per_key", key_id=str(i)) for i in range(20)]
        self.manifest = {"counts": {"human": 2000, "prompts": 300, "calibration": 1000, "test": 1000},
                         "continuation_len": 600, "prompt_len": 50}

    def test_pending_model_controls_cannot_be_labeled_complete(self):
        with self.assertRaisesRegex(ValueError, "not complete"):
            report_text(self.rows, [], self.manifest, require_complete=True)
        draft = report_text(self.rows, [], self.manifest)
        self.assertIn("Status: partial results", draft)

    def test_complete_controls_report_observed_key_failures(self):
        self.assertEqual(format_percent("0.02975"), "2.98%")
        self.assertEqual(format_percent("0.006325", 3), "0.633%")
        rows = self.rows + [dict(r, source="nowm", n_documents="300", fpr="0.02", ci_lo="0.01", ci_hi="0.04") for r in self.rows]
        with self.assertRaisesRegex(ValueError, "not complete"):
            report_text(rows, [], self.manifest, require_complete=True)
        rows += [dict(r, detector="bet") for r in rows]
        draft = report_text(rows, [], self.manifest, require_complete=True)
        self.assertIn("Status: complete control panels", draft)
        self.assertIn("2.00%–2.00% | 20", draft)
        with self.assertRaisesRegex(ValueError, "not complete"):
            report_text(rows[:-1], [], self.manifest, require_complete=True)

    def test_setup_uses_supplied_generation_metadata_and_reports_comparable_intervals(self):
        generation = {"model": "test/different-model", "model_revision": "revision-a",
                      "temperature": 0.9, "repetition_penalty": 1.2, "seed": 42}
        comparison = [{"detector": "betmix", "dedup": "True", "baseline_rejections": "4",
            "baseline_n": "500", "baseline_ci_lo": "0.0031152648", "baseline_ci_hi": "0.0203873598",
            "expanded_rejections": "8", "expanded_n": "2000", "expanded_ci_lo": "0.0020282222",
            "expanded_ci_hi": "0.0078735584", "relative_width_reduction": "0.66156"}]
        draft = report_text(self.rows, [], self.manifest, generation=generation, baseline_comparison=comparison)
        self.assertIn("different-model produced", draft)
        self.assertIn("temperature 0.9", draft)
        self.assertNotIn("Qwen2.5-1.5B produced", draft)
        self.assertIn("4/500", draft)
        self.assertIn("8/2000", draft)
        self.assertIn("66.16% narrower", draft)


if __name__ == "__main__":
    unittest.main()
