import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "attacks"))

from cloud_paraphrase import build_payload  # noqa: E402


def args(**overrides):
    values = dict(model="deepseek-v4.1-flash", temperature=0.7, top_p=1.0,
                  max_new_tokens=256, backend="cloud", reasoning_effort=None)
    values.update(overrides)
    return SimpleNamespace(**values)


class PayloadTests(unittest.TestCase):
    def test_cloud_backend_sends_reasoning_effort_none(self):
        payload = build_payload(args(reasoning_effort="none"), "  A sentence.  ", 0)
        self.assertEqual(payload["model"], "deepseek-v4.1-flash")
        self.assertEqual(payload["max_tokens"], 256)
        self.assertNotIn("max_completion_tokens", payload)
        self.assertEqual(payload["reasoning_effort"], "none")
        self.assertIn("<source>\nA sentence.\n</source>", payload["messages"][-1]["content"])

    def test_cloud_backend_omits_reasoning_effort_when_unset(self):
        payload = build_payload(args(), "A sentence.", 1)
        self.assertNotIn("reasoning_effort", payload)

    def test_openai_backend_defaults_to_none_for_gpt54(self):
        payload = build_payload(args(model="gpt-5.4-mini-2026-03-17", backend="openai"),
                                "A sentence.", 0)
        self.assertEqual(payload["max_completion_tokens"], 256)
        self.assertNotIn("max_tokens", payload)
        self.assertFalse(payload["store"])
        self.assertEqual(payload["reasoning_effort"], "none")

    def test_explicit_reasoning_effort_overrides_openai_default(self):
        payload = build_payload(args(model="gpt-5.4-mini-2026-03-17", backend="openai",
                                     reasoning_effort="high"), "A sentence.", 0)
        self.assertEqual(payload["reasoning_effort"], "high")


if __name__ == "__main__":
    unittest.main()
