"""
C8: practical deployment table — "how much text do I need before I can act?"

Owned by Member 6. The final table must be keyed by (watermark family, attack type,
detector, alpha) and report L*_raw, the smallest **raw-token** budget at which the
detector reaches the target detection rate. This module implements the aggregation that
turns raw-token power curves into that table; it does not produce the curves.

Implemented here
  * reading and validating raw-token power CSVs
    (`condition,detector,alpha,raw_token_budget,detected,total,...`)
  * `first_budget_at`: L* = first budget with rate >= target, or ">max" when the curve
    never reaches it — never silently interpolated
  * writing a table with provenance and `threshold_policy` columns

Inputs
  * `detection/run_h3.py` emits raw-token power curves for clean KGW/SynthID, KGW attacks,
    and the official DeepSeek SynthID n5 controlled/adaptive and n2 controlled attacks.
  * Reviewed split inputs are under `results/h3/deployment/inputs/`; the combined official
    curves are under `results/h3/attacks/synthid_deepseek_official/full/`.
  * `detection/run_eval.py` now also emits a raw-token clock. Null rows are skipped.
  * Existing H3 curves use nominal thresholds; every row is labeled `nominal_unfitted`.
    Calibrated deployment curves remain future work.

Usage
  python scripts/build_deployment_table.py
  # or one split at a time:
  python detection/deployment_table.py \
      --power results/h3/deployment/inputs/kgw_g025_clean.csv \
      --watermark-family kgw --attack-type clean \
      --out results/deployment_table_kgw_clean.csv

  python detection/deployment_table.py --help
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

REQUIRED_COLUMNS = ("detector", "alpha", "raw_token_budget", "detected", "total")
OUTPUT_COLUMNS = ("watermark_family", "experiment_id", "attack_type", "condition", "detector",
                  "alpha", "target", "threshold_policy", "L_star_raw", "rate_at_L_star",
                  "max_budget_tested", "n_docs", "source_file", "note")
TARGET_RATE = 0.9
# The published H3 curves use nominal thresholds. This is a constant, not a flag: a single
# legal value in a CLI is a promise the code cannot keep. Calibrated curves will need a
# second value here, together with the evidence that justifies it.
THRESHOLD_POLICY = "nominal_unfitted"


def read_curve(path, attack_type=None):
    """Read one raw-token power CSV and validate the contract.

    ``attack_type`` overrides the per-row value; a combined H3 curve carries its own, and a
    split legacy file may predate the column. Either way every returned row carries an
    ``attack_type``, and :func:`build_rows` refuses rows that do not.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"power curve not found: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = [column for column in REQUIRED_COLUMNS if column not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: missing columns {', '.join(missing)}")
        rows = []
        for line, raw in enumerate(reader, 2):
            try:
                detected, total = int(raw["detected"]), int(raw["total"])
                budget, alpha = int(raw["raw_token_budget"]), float(raw["alpha"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line}: non-numeric field ({exc})") from exc
            if total <= 0 or not 0 <= detected <= total:
                raise ValueError(f"{path}:{line}: detected/total out of range")
            if budget <= 0:
                raise ValueError(f"{path}:{line}: raw_token_budget must be positive")
            rows.append({
                "condition": raw.get("condition") or "all",
                "role": raw.get("role") or "",
                "experiment_id": raw.get("experiment_id") or "",
                "attack_type": attack_type or raw.get("attack_type") or "",
                "detector": raw["detector"],
                "alpha": alpha,
                "budget": budget,
                "detected": detected,
                "total": total,
            })
    if not rows:
        raise ValueError(f"{path}: no data rows")
    return rows


def first_budget_at(rows, target=TARGET_RATE):
    """Smallest budget whose observed detection rate reaches `target`.

    Ties and gaps are reported honestly: if no tested budget reaches the target, the
    returned L* is None and the caller records ">max" instead of extrapolating.
    """
    if not 0 < target <= 1:
        raise ValueError("target must lie in (0, 1]")
    for row in sorted(rows, key=lambda item: item["budget"]):
        if row["detected"] / row["total"] >= target:
            return row
    return None


def build_rows(curves, watermark_family, target=TARGET_RATE, threshold_policy=THRESHOLD_POLICY):
    """One output row per (source, condition, experiment, detector, alpha, attack).

    The attack type is read from the rows, so a combined curve and a stamped split curve
    take the same code path; there is no "use the argument instead" sentinel to get wrong.
    """
    out = []
    for source, rows in curves:
        groups = {}
        for row in rows:
            if row.get("role") == "null":
                continue
            attack = row.get("attack_type")
            if not attack:
                raise ValueError(f"{source}: attack_type is required on every row "
                                 f"(pass it to read_curve for pre-column split files)")
            groups.setdefault((row["condition"], row.get("experiment_id", ""),
                               row["detector"], row["alpha"], attack), []).append(row)
        for (condition, experiment, detector, alpha, attack), group in sorted(groups.items()):
            hit = first_budget_at(group, target)
            max_budget = max(row["budget"] for row in group)
            if hit is None:
                note = "target not reached within tested budgets"
                l_star, rate = f">{max_budget}", ""
            else:
                note = ""
                l_star, rate = str(hit["budget"]), round(hit["detected"] / hit["total"], 4)
            out.append({
                "watermark_family": watermark_family,
                "experiment_id": experiment,
                "attack_type": attack,
                "condition": condition,
                "detector": detector,
                "alpha": alpha,
                "target": target,
                "threshold_policy": threshold_policy,
                "L_star_raw": l_star,
                "rate_at_L_star": rate,
                "max_budget_tested": max_budget,
                "n_docs": max(row["total"] for row in group),
                "source_file": Path(source).as_posix(),
                "note": note,
            })
    return out


def write_table(rows, out_path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return out_path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--power", nargs="+", default=None,
                    help="raw-token power CSVs (condition,detector,alpha,raw_token_budget,detected,total)")
    ap.add_argument("--watermark-family", default=None, help="kgw or synthid (metadata for the output)")
    ap.add_argument("--attack-type", default=None,
                    help="clean / nested_25 / ... / adaptive_proxy; omit to use the input column")
    ap.add_argument("--target", type=float, default=TARGET_RATE, help="detection rate defining L*")
    ap.add_argument("--out", default="results/deployment_table.csv")
    args = ap.parse_args()

    if not args.power:
        print("blocked: no raw-token power curves supplied.", file=sys.stderr)
        print("Needed: CSVs with columns " + ",".join(REQUIRED_COLUMNS), file=sys.stderr)
        print("Run with --power <file> [<file> ...] using detection/run_h3.py outputs or another raw-token curve.", file=sys.stderr)
        return 2
    if not args.watermark_family:
        ap.error("--watermark-family is required with --power")

    curves = [(path, read_curve(path, args.attack_type)) for path in args.power]
    rows = build_rows(curves, args.watermark_family, args.target)
    out_path = write_table(rows, args.out)
    print(f"wrote {out_path} ({len(rows)} rows); threshold_policy={THRESHOLD_POLICY}")
    print("caveat: H3 curves use nominal thresholds; calibrated rows still need run_eval raw-token output")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
