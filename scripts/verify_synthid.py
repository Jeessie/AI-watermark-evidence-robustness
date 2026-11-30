"""
Cross-hardware determinism check for SynthID-Text scores (the SynthID counterpart of
`scripts/verify_kgw.py`).

Owned by Member 2. The KGW lesson: green lists must be identical on every machine, or a
watermark looks broken on the GPU you did not generate on. SynthID-Text has the same risk,
so every machine computes the g-values and we compare a fingerprint of the score vectors.

Implemented here
  * schema validation via `detection/extract_synthid_scores.py`
  * `g_values_md5`: an md5 over (doc_id, scores, dedup_mask) in sorted doc_id order, printed
    in the same style as `flags_md5` so equality across CPU / P100 / V100 / A40 is unambiguous

To compare machines, extract scores on each one first (g-values do not depend on the
device because synthid_cpu.py draws the sampling table on the CPU), then fingerprint:
  python detection/extract_synthid_scores.py --config configs/SynthID_m30_n5.json \
      --inputs data/wm_synthid_n5.jsonl --device cuda --out /tmp/flags_n5_gpu.jsonl

Usage
  python scripts/verify_synthid.py data/flags_synthid_n5.jsonl
  python scripts/verify_synthid.py data/flags_synthid_n5.jsonl data/flags_synthid_n2.jsonl

Record the printed digest (and the host/GPU/torch version) in the determinism log before
claiming cross-hardware agreement.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from detection.extract_synthid_scores import validate_score_record  # noqa: E402


def read_records(path):
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line, raw in enumerate(handle, 1):
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line}: invalid JSON ({exc})") from exc
            try:
                validate_score_record(row)
            except ValueError as exc:
                raise ValueError(f"{path}:{line}: {exc}") from exc
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no records")
    return rows


def g_values_md5(records):
    """Order-independent fingerprint of the score vectors and deduplication masks."""
    by_doc = {}
    for row in records:
        key = (str(row["doc_id"]), row["attack_type"], int(row["key_id"]))
        if key in by_doc:
            raise ValueError(f"duplicate record for doc/attack/key: {key}")
        by_doc[key] = [round(float(score), 8) for score in row["scores"]], [bool(m) for m in row["dedup_mask"]]
    payload = [[*key, by_doc[key]] for key in sorted(by_doc)]
    return hashlib.md5(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def summarize(path):
    records = read_records(path)
    scored = sum(sum(1 for flag in row["dedup_mask"] if flag) for row in records)
    total = sum(len(row["scores"]) for row in records)
    mean_score = sum(sum(row["scores"]) for row in records) / max(total, 1)
    return {
        "path": str(path),
        "documents": len(records),
        "attack_types": sorted({row["attack_type"] for row in records}),
        "scored_positions": scored,
        "total_positions": total,
        "mean_score": round(mean_score, 6),
        "g_values_md5": g_values_md5(records),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="SynthID score JSONL written by extract_synthid_scores.py")
    args = ap.parse_args()
    try:
        for path in args.files:
            summary = summarize(path)
            print(f"{summary['path']}: docs={summary['documents']} "
                  f"scored={summary['scored_positions']}/{summary['total_positions']} "
                  f"mean={summary['mean_score']:.4f} "
                  f"g_values_md5={summary['g_values_md5']}")
            print(f"  attack types: {', '.join(summary['attack_types'])}")
    except (ValueError, OSError) as exc:
        print(f"SynthID verification FAILED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
