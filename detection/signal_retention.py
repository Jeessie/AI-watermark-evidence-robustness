"""Paired signal retention for attacked watermark score records.

Signal retention is the fraction of the clean-text score offset that survives an attack:

    R = (q_attack - mu0) / (q_clean - mu0)

where ``q`` is the mean detector score over scored positions and ``mu0`` is the null mean
(0.25 for KGW green flags, 0.5 for SynthID layer means). ``R = 1`` means no signal was
lost, ``R = 0`` means the attacked text carries no measurable signal, and negative values
mean the attack moved the score below the null mean. It is a descriptive quantity: it does
not by itself establish detection power or a false-positive guarantee.

Inputs are the shared score JSONL files produced by ``detection/extract_flags.py`` or
``detection/extract_synthid_scores.py``. Clean and attacked records are paired by
``(watermark_family, experiment_id, key_id, doc_id)``.

Usage
  python detection/signal_retention.py \
      --clean artifacts/h3/scores/synthid_n5_k00_wm.jsonl \
      --attacked artifacts/h3/scores/synthid_n5_k00_controlled.jsonl \
                 artifacts/h3/scores/synthid_n5_k00_adaptive.jsonl \
      --out results/signal_retention.csv \
      --summary results/signal_retention_summary.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from detection.calibration import bootstrap_mean_ci  # noqa: E402
from detection.score_records import (  # noqa: E402
    condition_key, doc_key, read_score_records, sorted_conditions)


def score_mean(record, dedup=True):
    """Mean score over scored positions, using the family's deduplication mask."""
    scores = np.asarray(record.get("scores", record.get("flags")), dtype=float)
    mask = np.asarray(record.get("dedup_mask", record.get("first_occurrence")), dtype=bool)
    if scores.ndim != 1 or scores.shape != mask.shape or scores.size == 0:
        raise ValueError(f"{record.get('doc_id')}: scores/mask must be nonempty equal-length vectors")
    selected = scores[mask] if dedup else scores
    if selected.size == 0:
        raise ValueError(f"{record.get('doc_id')}: no scored positions after deduplication")
    return float(selected.mean()), int(selected.size)


def identity(record):
    return (record.get("watermark_family", "kgw"), record.get("experiment_id", "default"),
            int(record.get("key_id", 0)), str(record.get("doc_id", record.get("id"))))


def attack_key(record):
    frac = record.get("attack_frac", "")
    return (record.get("watermark_family", "kgw"), record.get("experiment_id", "default"),
            int(record.get("key_id", 0)), record.get("attack_type", "unknown"), frac)


def build_pairs(clean_paths, attacked_paths, dedup=True):
    """Return (per-document rows, summary rows, diagnostics)."""
    clean, clean_skipped = {}, 0
    for path in clean_paths:
        rows, skipped = read_score_records(path)
        clean_skipped += skipped
        for record in rows:
            key = doc_key(record)
            if key in clean:
                raise ValueError(f"duplicate clean record for {key}")
            q, n = score_mean(record, dedup)
            clean[key] = {"q": q, "n": n, "null_mean": float(record["null_mean"]),
                          "source": Path(path).as_posix()}

    groups, attack_skipped = {}, 0
    for path in attacked_paths:
        rows, skipped = read_score_records(path)
        attack_skipped += skipped
        for record in rows:
            groups.setdefault(condition_key(record), []).append((record, Path(path).as_posix()))

    detailed, summaries, diagnostics = [], [], {
        "clean_records": len(clean), "clean_skipped_invalid": clean_skipped,
        "attack_records": sum(len(items) for items in groups.values()),
        "attack_skipped_invalid": attack_skipped, "unpaired_attack_records": 0,
    }
    for group in sorted_conditions(groups):
        family, experiment, key_id, attack_type, attack_frac = group
        paired = []
        for record, source in groups[group]:
            key = doc_key(record)
            base = clean.get(key)
            if base is None:
                diagnostics["unpaired_attack_records"] += 1
                detailed.append({
                    "watermark_family": family, "experiment_id": experiment, "key_id": key_id,
                    "attack_type": attack_type, "attack_frac": attack_frac, "doc_id": key[3],
                    "null_mean": record.get("null_mean", ""), "n_scored_clean": "",
                    "n_scored_attack": "", "q_clean": "", "q_attack": "",
                    "signal_retention": "", "status": "missing_clean",
                    "clean_source": "", "attack_source": source,
                })
                continue
            q, n = score_mean(record, dedup)
            null_mean = float(record.get("null_mean", base["null_mean"]))
            if null_mean != base["null_mean"]:
                raise ValueError(f"{key}: clean and attacked records disagree on null_mean")
            offset = base["q"] - null_mean
            if abs(offset) <= 1e-12:
                retention, status = "", "degenerate_clean"
            else:
                retention, status = (q - null_mean) / offset, "ok"
            row = {
                "watermark_family": family, "experiment_id": experiment, "key_id": key_id,
                "attack_type": attack_type, "attack_frac": attack_frac, "doc_id": key[3],
                "null_mean": null_mean, "n_scored_clean": base["n"],
                "n_scored_attack": n, "q_clean": round(base["q"], 6),
                "q_attack": round(q, 6),
                "signal_retention": round(retention, 6) if retention != "" else "",
                "status": status, "clean_source": base["source"], "attack_source": source,
            }
            detailed.append(row)
            if status == "ok":
                paired.append(row)

        if not paired:
            continue
        values = np.asarray([row["signal_retention"] for row in paired], dtype=float)
        q_clean = np.asarray([row["q_clean"] for row in paired], dtype=float)
        q_attack = np.asarray([row["q_attack"] for row in paired], dtype=float)
        summaries.append({
            "watermark_family": family, "experiment_id": experiment, "key_id": key_id,
            "attack_type": attack_type, "attack_frac": attack_frac,
            "n_paired_documents": len(paired),
            "mean_q_clean": round(float(q_clean.mean()), 6),
            "mean_q_attack": round(float(q_attack.mean()), 6),
            "mean_signal_retention": round(float(values.mean()), 6),
            "median_signal_retention": round(float(np.median(values)), 6),
            "min_signal_retention": round(float(values.min()), 6),
            "max_signal_retention": round(float(values.max()), 6),
            "note": "descriptive paired score ratio; not a detection guarantee",
        })
    return detailed, summaries, diagnostics


def bootstrap_summary(summaries, detailed, *, n_boot=2000, seed=123):
    """Add a document bootstrap interval to each summary group.

    Resampling unit and percentiles come from :func:`detection.calibration.bootstrap_mean_ci`
    so a Signal Retention interval means the same thing as a clustered FPR interval.
    """
    grouped = {}
    for row in detailed:
        if row["status"] != "ok":
            continue
        key = (row["watermark_family"], row["experiment_id"], row["key_id"],
               row["attack_type"], row["attack_frac"])
        grouped.setdefault(key, []).append(float(row["signal_retention"]))
    for row in summaries:
        values = np.asarray(grouped.get((row["watermark_family"], row["experiment_id"],
                                         row["key_id"], row["attack_type"],
                                         row["attack_frac"]), []), dtype=float)
        if values.size < 2:
            row["ci_lo"], row["ci_hi"] = "", ""
            continue
        low, high = bootstrap_mean_ci(values, n_boot=n_boot, seed=seed)
        row["ci_lo"], row["ci_hi"] = round(float(low), 6), round(float(high), 6)
    return summaries


def write_csv(path, rows):
    path = Path(path)
    if not rows:
        raise ValueError(f"{path}: no rows to write")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path}: {len(rows)} rows", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clean", nargs="+", required=True, help="clean score JSONL files")
    parser.add_argument("--attacked", nargs="+", required=True, help="attacked score JSONL files")
    parser.add_argument("--out", default="results/signal_retention.csv",
                        help="per-document output")
    parser.add_argument("--summary", default="results/signal_retention_summary.csv",
                        help="per-condition aggregate output")
    parser.add_argument("--no-dedup", action="store_true",
                        help="score every position instead of first occurrences")
    parser.add_argument("--n_boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    if args.n_boot < 100:
        parser.error("--n_boot must be at least 100")

    detailed, summaries, diagnostics = build_pairs(args.clean, args.attacked,
                                                   dedup=not args.no_dedup)
    summaries = bootstrap_summary(summaries, detailed, n_boot=args.n_boot, seed=args.seed)
    write_csv(args.out, detailed)
    if summaries:
        write_csv(args.summary, summaries)
    print(json.dumps(diagnostics, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
