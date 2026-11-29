from pathlib import Path
import tempfile
import unittest

from data_contract import read_jsonl, token_ids


class InputBoundaryTests(unittest.TestCase):
    def test_bad_json_names_the_source_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "controls.jsonl"
            path.write_text('{"id":"c4_1"}\nnot-json\n')
            with self.assertRaisesRegex(ValueError, "controls.jsonl:2:"):
                read_jsonl(path)

    def test_boolean_negative_and_empty_tokens_name_the_document(self):
        for ids in ([True], [-1], []):
            with self.assertRaisesRegex(ValueError, "document c4_6390: token_ids"):
                token_ids({"id": "c4_6390", "token_ids": ids}, "token_ids")


if __name__ == "__main__":
    unittest.main()
