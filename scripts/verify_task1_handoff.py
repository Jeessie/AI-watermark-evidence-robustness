"""Verify the published Task 1 bundle using only the Python standard library.

Run from any directory: python3 /path/to/repo/scripts/verify_task1_handoff.py
No model, MarkLLM checkout, score caches, GPU, or network access is required.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_contract import (doc_id, read_jsonl, sha256_file, token_ids, unique_documents,  # noqa: E402
                           validate_nowm_controls)


def verify_artifacts(root, manifest):
    root = Path(root).resolve()
    for name, expected in manifest["files_sha256"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or Path(name).is_absolute():
            raise ValueError(f"handoff manifest: path outside repository: {name}")
        if not path.is_file():
            raise ValueError(f"handoff file missing: {name}")
        if sha256_file(path) != expected:
            raise ValueError(f"handoff file hash mismatch: {name}")


def verify_controls(root):
    root = Path(root)
    folder = root / "data/task1"
    manifest = json.loads((folder / "manifest.json").read_text())
    for name, expected in manifest["output_sha256"].items():
        if sha256_file(folder / name) != expected:
            raise ValueError(f"frozen data hash mismatch: data/task1/{name}")
    humans, prompts, nowm = [read_jsonl(folder / f"{name}.jsonl") for name in ("human", "prompts", "nowm")]
    if (len(humans), len(prompts), len(nowm)) != (2000, 300, 300):
        raise ValueError("Task 1 requires 2,000 human controls, 300 prompts, and 300 model controls")
    human_docs = unique_documents(humans, "human controls")
    split = manifest["human_split"]
    if set(human_docs) != set(split) or set(split.values()) != {"calibration", "test"}:
        raise ValueError("human controls and calibration/test manifest disagree")
    for label in ("calibration", "test"):
        expected = [r for r in humans if split[doc_id(r)] == label]
        if len(expected) != 1000 or read_jsonl(folder / f"human_{label}.jsonl") != expected:
            raise ValueError(f"human {label}: expected the frozen 1,000-document assignment")
    for row in humans:
        if row.get("source") != "human":
            raise ValueError(f"document {doc_id(row)}: expected source=human")
        token_ids(row, "prompt_ids", 50)
        token_ids(row, "token_ids", 600)
    for name, expanded in (("prompts.jsonl", prompts), ("human.jsonl", humans)):
        baseline = root / "data" / name
        if sha256_file(baseline) != manifest["baseline_sha256"][name]:
            raise ValueError(f"baseline data hash mismatch: data/{name}")
        rows = read_jsonl(baseline)
        if expanded[:len(rows)] != rows:
            raise ValueError(f"original baseline records changed in expanded {name}")
    if any(split.get(identity) != "calibration" for identity in manifest["baseline_human_ids"]):
        raise ValueError("previously inspected human controls entered the test set")
    generation = json.loads((folder / "nowm_manifest.json").read_text())
    validate_nowm_controls(nowm, prompts, manifest, generation,
        prompts_sha256=sha256_file(folder / "prompts.jsonl"),
        wm_config_sha256=sha256_file(root / "configs/KGW_g025.json"))
    keys = json.loads((root / "configs/keys_20.json").read_text())["keys"]
    if ([k["key_id"] for k in keys] != list(range(20))
            or len({k["hash_key"] for k in keys}) != 20):
        raise ValueError("key manifest must contain 20 distinct keys numbered 0–19")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    try:
        manifest = json.loads((args.root / "results/task1/handoff_manifest.json").read_text())
        verify_artifacts(args.root, manifest)
        verify_controls(args.root)
    except (ValueError, KeyError, OSError) as exc:
        print(f"Task 1 verification FAILED: {exc}", file=sys.stderr)
        return 1
    print(f"Task 1 handoff verified: {len(manifest['files_sha256'])} file hashes match.")
    print("2,000 humans; 1,000/1,000 split; 300 saved model controls; 20 fixed keys.")
    print("Scope: clean KGW calibration. Cross-family/attack evaluation awaits team integration.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
