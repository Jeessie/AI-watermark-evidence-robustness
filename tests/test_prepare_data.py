import unittest
import argparse
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

from data_contract import doc_id, read_jsonl, write_jsonl
from prepare_data import extend_assignments, main, prepare_extension


class ExtensionTests(unittest.TestCase):
    def setUp(self):
        self.prompts = [{"id": "c4_1", "prompt_ids": [1]}]
        self.humans = [{"id": "c4_2", "prompt_ids": [2], "token_ids": [3]}]
        self.pool = [(f"c4_{i}", [i, i + 1]) for i in range(1, 12)]

    def expand(self, **kwargs):
        return extend_assignments(self.prompts, self.humans, self.pool,
                                  n_prompts=2, n_human=5, n_calibration=3, **kwargs)

    def test_stable_preserved_disjoint_assignments(self):
        p, h, split = self.expand(seed=123)
        self.assertEqual((p, h, split), self.expand(seed=123))
        self.assertEqual(split["c4_2"], "calibration")
        self.assertEqual(list(split.values()).count("calibration"), 3)
        self.assertEqual(list(split.values()).count("test"), 2)
        self.assertFalse({i for i, _ in p} & set(split))
        self.assertNotIn("c4_1", split)
        self.assertEqual(self.prompts[0]["id"], "c4_1")

    def test_aliases_cannot_cross_splits(self):
        self.assertEqual(doc_id({"id": "c4hf_1"}), "c4_1")
        self.humans[0]["id"] = "c4hf_1"
        with self.assertRaisesRegex(ValueError, "overlap.*c4_1"):
            self.expand()

    def test_insufficient_candidates_and_duplicate_ids_fail(self):
        self.pool = self.pool[:3]
        with self.assertRaisesRegex(ValueError, "unused eligible"):
            self.expand()
        self.pool.append(self.pool[0])
        with self.assertRaisesRegex(ValueError, "duplicate document c4_1"):
            self.expand()


class PreparationBoundaryTests(unittest.TestCase):
    def test_requested_tokenizer_revision_is_actually_loaded(self):
        with patch("sys.argv", ["prepare_data.py", "--model", "test/model", "--model_revision", "pinned-revision",
                                "--extend_from", "data"]), \
             patch("transformers.AutoTokenizer.from_pretrained") as load, \
             patch("prepare_data.prepare_extension"):
            main()
        load.assert_called_once_with("test/model", revision="pinned-revision")

    def test_extension_verifies_source_and_refuses_overwrite(self):
        class Tokenizer:
            def __call__(self, text, **kwargs):
                return {"input_ids": [int(text), int(text) + 1, int(text) + 2]}

            def decode(self, ids):
                return " ".join(map(str, ids))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            baseline = root / "baseline"
            baseline.mkdir()
            prompts = [{"id": "c4_0", "prompt_ids": [0], "prompt_text": "0"}]
            humans = [{"id": "c4_1", "prompt_ids": [1], "token_ids": [2, 3], "text": "2 3", "source": "human"}]
            write_jsonl(baseline / "prompts.jsonl", prompts)
            write_jsonl(baseline / "human.jsonl", humans)
            source = root / "c4.json"
            source.write_text("".join(json.dumps({"text": str(i)}) + "\n" for i in range(6)))
            args = argparse.Namespace(extend_from=str(baseline), out_dir=str(root / "expanded"),
                c4_path=str(source), prompt_len=1, cont_len=2, max_scan=20,
                n_wm=2, n_human=3, n_calibration=2, seed=123, model="test-tokenizer",
                model_revision="test-revision", source_revision="test-source")
            prepare_extension(args, Tokenizer())
            self.assertEqual(read_jsonl(root / "expanded/prompts.jsonl")[0], prompts[0])
            self.assertEqual(read_jsonl(root / "expanded/human.jsonl")[0], humans[0])
            manifest = json.loads((root / "expanded/manifest.json").read_text())
            self.assertEqual(manifest["counts"], {"prompts": 2, "human": 3, "calibration": 2, "test": 1})
            with self.assertRaisesRegex(ValueError, "outputs already exist"):
                prepare_extension(args, Tokenizer())
            args.out_dir = str(root / "bad-source")
            source.write_text(source.read_text().replace('"text": "1"', '"text": "9"'))
            with self.assertRaisesRegex(ValueError, "c4_1.*differ from baseline"):
                prepare_extension(args, Tokenizer())
            self.assertFalse(Path(args.out_dir).exists())


if __name__ == "__main__":
    unittest.main()
