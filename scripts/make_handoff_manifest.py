"""
Regenerate the Task 1 handoff inventory (`results/task1/handoff_manifest.json`).

Only the distributed **data and results** are hashed. Prose, code, and tests are versioned
by Git instead; hashing them made routine README/documentation edits fail the integrity
check. A teammate can therefore verify the bundle after any documentation change without
regenerating this manifest.

The manifest is a reviewed snapshot, not an independent statistical proof. When a data or
result file legitimately changes, review the change, rerun the verifier, and regenerate.

Usage (standard library only, from any directory):
  python3 scripts/make_handoff_manifest.py
  python3 scripts/make_handoff_manifest.py --check   # fail if regeneration would change it
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_contract import sha256_file  # noqa: E402

MANIFEST = ROOT / "results/task1/handoff_manifest.json"
PATTERNS = (
    "data/prompts.jsonl",
    "data/human.jsonl",
    "data/wm.jsonl",
    "data/task1/*.jsonl",
    "data/task1/manifest.json",
    "data/task1/nowm_manifest.json",
    "configs/KGW_g025.json",
    "configs/keys_20.json",
    "results/task1/*.csv",
    "results/task1/*.png",
    "results/task1/audit.json",
    "results/task1/run_manifest.json",
    "results/task1/report_draft.md",
)
SCOPE = ("Task 1 clean KGW calibration: frozen inputs, 2,000-human / 300-prompt / "
         "300-model-control bundle, 20 fixed keys, and the published CSVs/figure/draft. "
         "Cross-family and attacked evaluations are published separately under "
         "results/h3/ and results/signal_retention_summary.csv.")


def collect_paths(root=ROOT):
    paths = []
    for pattern in PATTERNS:
        matches = sorted(glob.glob(str(Path(root) / pattern)))
        if not matches:
            raise FileNotFoundError(f"handoff pattern matched nothing: {pattern}")
        paths.extend(matches)
    relative = []
    for path in paths:
        rel = Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
        if rel == "results/task1/handoff_manifest.json":
            continue
        relative.append(rel)
    if len(relative) != len(set(relative)):
        raise ValueError("duplicate handoff path")
    return sorted(relative)


def build_manifest(root=ROOT):
    files = {rel: sha256_file(Path(root) / rel) for rel in collect_paths(root)}
    return {
        "schema_version": 2,
        "scope": SCOPE,
        "path_policy": "distributed data/results only; code, docs, and tests are tracked by Git",
        "files_sha256": files,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="exit 1 if the manifest is stale")
    args = ap.parse_args()
    manifest = build_manifest()
    text = json.dumps(manifest, indent=2, sort_keys=False) + "\n"
    if args.check:
        current = MANIFEST.read_text() if MANIFEST.is_file() else ""
        if current != text:
            print("handoff manifest is stale; rerun scripts/make_handoff_manifest.py", file=sys.stderr)
            return 1
        print(f"handoff manifest is current ({len(manifest['files_sha256'])} files)")
        return 0
    MANIFEST.write_text(text)
    print(f"wrote {MANIFEST.relative_to(ROOT)} ({len(manifest['files_sha256'])} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
