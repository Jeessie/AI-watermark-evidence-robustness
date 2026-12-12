"""Held-out alpha matching for any shared score family (KGW or SynthID-Text).

The Task 1 runner is KGW-specific because it re-extracts green lists per key. This runner
starts from already extracted score records, so the same held-out procedure works for
SynthID and for attacked positives:

  * fit the baseline threshold **per key**, on that key's calibration human text, so that
    its rejection rate equals the e-process rejection rate on that same split;
  * freeze the threshold and evaluate both detectors on the disjoint test split;
  * report clean-watermarked and attacked detection rates with the frozen threshold.

Fitting per key matters: a threshold fitted over pooled keys is not a per-key threshold,
and the Wilson interval attached to a per-key row would not describe it. Rows are joined by
``doc_id`` (docs/contracts/data_schema.md §1), never by list position.

The e-process peak is ``max_t M_t`` over the raw-token horizon. Baselines are p-values, so
the matched rule rejects when the p-value is at most the fitted lower-tail threshold.

Usage
  python detection/run_score_calibration.py \
      --calibration artifacts/h3_official/scores/synthid_n5_k00_human_calibration.jsonl \
      --test artifacts/h3_official/scores/synthid_n5_k00_human_test.jsonl \
      --positive artifacts/h3_official/scores/synthid_n5_k00_wm.jsonl \
      --attacked artifacts/h3_official/scores/synthid_n5_k00_controlled.jsonl \
                 artifacts/h3_official/scores/synthid_n5_k00_adaptive.jsonl \
      --out results/h3/calibration/synthid_n5_key0_alpha_match.csv
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from detection.calibration import heldout_match_values  # noqa: E402
from detection.run_eval import wilson  # noqa: E402
from detection.run_h3 import record_curves  # noqa: E402
from detection.score_records import (  # noqa: E402
    condition_key, document_id, group_by, read_score_records, run_key, sorted_conditions)

METHODS = ("nonadapt", "wadapt", "wmix", "avg", "bet", "betmix")
FIT_FIELDS = ("watermark_family", "experiment_id", "key_id", "method", "baseline", "alpha",
              "tail", "target_calibration_fpr", "threshold", "dedup", "raw_horizon",
              "calibration_baseline_fpr")


def _score(record, settings):
    """Peak e-value per method plus the one-shot baseline p-value for one record."""
    curves, _ = record_curves(record, **settings)
    out = {method: float(np.max(curves[method])) for method in settings["methods"]}
    baseline = "fixed_binomial" if record.get("watermark_family") == "synthid" else "fixed_z"
    out["baseline_pvalue"] = float(curves[baseline][-1])
    return out


def statistics(rows, settings, workers=1):
    """Score every row once and return aligned vectors, plus the document ids they follow."""
    if workers > 1 and len(rows) >= workers * 10:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            scored = list(pool.map(_score, rows, [settings] * len(rows), chunksize=8))
    else:
        scored = [_score(row, settings) for row in rows]
    names = list(settings["methods"]) + ["baseline_pvalue"]
    out = {name: np.asarray([item[name] for item in scored], dtype=float) for name in names}
    out["doc_id"] = [document_id(row) for row in rows]
    return out


def check_unique_documents(rows, label):
    """Reject a panel that evaluates the same document twice: every join would halve."""
    counts = Counter(document_id(row) for row in rows)
    duplicates = [value for value, count in counts.items() if count > 1]
    if duplicates:
        raise ValueError(f"{label}: duplicate document(s) {sorted(duplicates)[:3]}")
    return rows


def ratio_row(base, evaluation, condition, rejections, n, **extra):
    if n <= 0 or not 0 <= rejections <= n:
        raise ValueError(f"{evaluation}/{condition}: rejections {rejections} outside [0, {n}]")
    lo, hi = wilson(int(rejections), n)
    return dict(base, evaluation=evaluation, condition=condition, n=n,
                rejections=int(rejections), rate=float(rejections) / n,
                ci_lo=lo, ci_hi=hi, **extra)


def fit_rows(calibration, test, methods, settings, args, workers):
    """One held-out row per (key, method); the threshold is fitted inside the key only."""
    cal_by_key = group_by(calibration, run_key)
    test_by_key = group_by(test, run_key)
    rows = []
    for key in sorted(cal_by_key):
        family, experiment, key_id = key
        # Uniqueness is per key: one document appears under every key, never twice in one.
        cal_rows = check_unique_documents(cal_by_key[key], f"calibration/{key}")
        test_rows = check_unique_documents(test_by_key.get(key, []), f"test/{key}")
        if not test_rows:
            raise ValueError(f"{key}: no test records for this family/experiment/key")
        cal = statistics(cal_rows, settings, workers)
        held = statistics(test_rows, settings, workers)
        for method in methods:
            fit = heldout_match_values(cal[method], cal["baseline_pvalue"],
                                       held[method], held["baseline_pvalue"],
                                       alpha=args.alpha, tail="lower")
            rows.append(ratio_row(
                {"watermark_family": family, "experiment_id": experiment, "key_id": key_id,
                 "method": method, "baseline": "fixed_pvalue", "alpha": args.alpha,
                 "tail": fit["tail"], "target_calibration_fpr": fit["target_fpr"],
                 "threshold": fit["threshold"], "dedup": args.dedup,
                 "raw_horizon": args.horizon},
                "heldout", "human_test", int(fit["test_e_rejections"].sum()), len(test_rows),
                baseline_rejections=int(fit["test_baseline_rejections"].sum()),
                baseline_rate=float(fit["test_baseline_rejections"].mean()),
                calibration_baseline_fpr=fit["calibration_baseline_fpr"],
                note="threshold fitted on calibration only"))
    return rows


def panel_rows(rows, fits, methods, settings, args, workers, evaluation, label, group_key):
    """Score one panel group by group against the frozen per-key thresholds.

    Groups are visited in the same sorted order every run, so the same inputs always
    produce the same file rather than whatever order the JSONL happened to use.
    """
    groups = group_by(rows, group_key)
    out = []
    for key in sorted_conditions(groups):
        # Uniqueness is per condition: a nested-attack panel repeats each document once
        # per strength, which is legitimate, but twice in one strength is not.
        group_rows = check_unique_documents(groups[key], f"{evaluation}/{key}")
        run = key[:3]                                               # family, experiment, key
        condition = f"{key[3]}/{key[4]}" if len(key) > 3 else label
        extra = {"attack_type": key[3], "attack_frac": key[4]} if len(key) > 3 else {}
        stats = statistics(group_rows, settings, workers)
        for method in methods:
            fit_row = fits.get(run, {}).get(method)
            if fit_row is None:
                continue
            base = {field: fit_row[field] for field in FIT_FIELDS}
            base.update(extra)
            rejections = int((stats[method] >= 1 / args.alpha).sum())
            baseline = int((stats["baseline_pvalue"] <= fit_row["threshold"]).sum())
            out.append(ratio_row(base, evaluation, condition, rejections, len(group_rows),
                                 baseline_rejections=baseline,
                                 baseline_rate=float(baseline) / len(group_rows),
                                 calibration_baseline_fpr=fit_row["calibration_baseline_fpr"],
                                 note="frozen calibration threshold"))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calibration", required=True, help="null score JSONL (calibration split)")
    parser.add_argument("--test", required=True, help="null score JSONL (test split)")
    parser.add_argument("--positive", nargs="+", default=[], help="clean watermarked score JSONL")
    parser.add_argument("--attacked", nargs="+", default=[], help="attacked score JSONL")
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--horizon", type=int, default=600)
    parser.add_argument("--dedup", action="store_true", default=True)
    parser.add_argument("--no-dedup", dest="dedup", action="store_false")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", default="results/h3/calibration/alpha_match.csv")
    args = parser.parse_args(argv)
    methods = tuple(method for method in args.methods.split(",") if method)
    if not methods or set(methods) - set(METHODS):
        parser.error(f"methods must be a subset of {','.join(METHODS)}")
    settings = {"methods": methods, "horizon": args.horizon, "dedup": args.dedup}
    calibration, cal_skipped = read_score_records(args.calibration)
    test, test_skipped = read_score_records(args.test)
    if not calibration or not test:
        parser.error("calibration and test score files must be nonempty")

    rows = fit_rows(calibration, test, methods, settings, args, args.workers)
    fits = {}
    for row in rows:
        fits.setdefault((row["watermark_family"], row["experiment_id"], row["key_id"]),
                        {})[row["method"]] = row

    positives, positive_skipped = [], 0
    for path in args.positive:
        found, skipped = read_score_records(path)
        positives.extend(found)
        positive_skipped += skipped
    attacks, attacked_skipped = [], 0
    for path in args.attacked:
        found, skipped = read_score_records(path)
        attacks.extend(found)
        attacked_skipped += skipped

    if positives:
        rows.extend(panel_rows(positives, fits, methods, settings, args, args.workers,
                               "positive", "clean_watermarked", run_key))
    if attacks:
        rows.extend(panel_rows(attacks, fits, methods, settings, args, args.workers,
                               "attacked", "attacked", condition_key))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    for row in rows[1:]:
        for name in row:
            if name not in fields:
                fields.append(name)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out}: {len(rows)} rows")
    print(json.dumps({"calibration_skipped_invalid": cal_skipped,
                      "test_skipped_invalid": test_skipped,
                      "positive_skipped_invalid": positive_skipped,
                      "attacked_skipped_invalid": attacked_skipped}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
