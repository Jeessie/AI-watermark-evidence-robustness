"""
C8 (partial): practical deployment table — "how much text do I need before I can act?"

Owned by Member 6. The final table must be keyed by (watermark family, attack type,
detector, alpha) and report L*_raw, the smallest **raw-token** budget at which the
detector reaches the target detection rate. This module implements the aggregation that
turns raw-token power curves into that table; it does not produce the curves.

Implemented here
  * reading and validating raw-token power CSVs
    (`condition,detector,alpha,raw_token_budget,detected,total,...`)
  * `first_budget_at`: L* = first budget with rate >= target, or ">max" when the curve
    never reaches it — never silently interpolated
  * writing `results/deployment_table.csv` with provenance columns

Inputs and remaining work
  * `detection/run_h3.py` emits raw-token power curves for clean KGW, clean SynthID n5/n2,
    and the existing KGW attacks. Reviewed split inputs are under
    `results/h3/deployment/inputs/`.
  * `detection/run_eval.py` still keys its old power/stopping tables by deduplicated
    positions; porting the shared raw-token clock there remains Member 6 work.
  * Existing H3 curves use nominal thresholds; calibrated curves and SynthID attacked rows
    are still missing. Pass one family/attack per invocation and use a separate output
    path per split, then concatenate the reviewed rows.

Usage
  python detection/deployment_table.py \
      --power results/h3/deployment/inputs/kgw_g025_clean.csv \
      --watermark-family kgw --attack-type clean \
      --out results/deployment_table_kgw_clean.csv

  python detection/deployment_table.py \
      --power results/h3/deployment/inputs/synthid_m30_n5_clean.csv \
      --watermark-family synthid --attack-type clean \
      --out results/deployment_table_synthid_n5_clean.csv

  python detection/deployment_table.py --help
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

REQUIRED_COLUMNS = ("detector", "alpha", "raw_token_budget", "detected", "total")
OUTPUT_COLUMNS = ("watermark_family", "attack_type", "condition", "detector", "alpha", "target",
                  "L_star_raw", "rate_at_L_star", "max_budget_tested", "n_docs",
                  "source_file", "note")


def read_curve(path):
    """Read one raw-token power CSV and validate the contract."""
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
                "detector": raw["detector"],
                "alpha": alpha,
                "budget": budget,
                "detected": detected,
                "total": total,
            })
    if not rows:
        raise ValueError(f"{path}: no data rows")
    return rows


def first_budget_at(rows, target=0.9):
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


def build_rows(curves, watermark_family, attack_type, target=0.9):
    """One output row per (source, condition, detector, alpha)."""
    out = []
    for source, rows in curves:
        groups = {}
        for row in rows:
            groups.setdefault((row["condition"], row["detector"], row["alpha"]), []).append(row)
        for (condition, detector, alpha), group in sorted(groups.items()):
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
                "attack_type": attack_type,
                "condition": condition,
                "detector": detector,
                "alpha": alpha,
                "target": target,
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
    ap.add_argument("--attack-type", default=None, help="clean / nested_25 / nested_50 / nested_100 / adaptive_proxy / ...")
    ap.add_argument("--target", type=float, default=0.9, help="detection rate defining L* (default 0.9)")
    ap.add_argument("--out", default="results/deployment_table.csv")
    args = ap.parse_args()

    if not args.power:
        print("blocked: no raw-token power curves supplied.", file=sys.stderr)
        print("Needed: CSVs with columns " + ",".join(REQUIRED_COLUMNS), file=sys.stderr)
        print("Run with --power <file> [<file> ...] using detection/run_h3.py outputs or another raw-token curve.", file=sys.stderr)
        return 2
    if not args.watermark_family or not args.attack_type:
        ap.error("--watermark-family and --attack-type are required with --power")

    curves = [(path, read_curve(path)) for path in args.power]
    rows = build_rows(curves, args.watermark_family, args.attack_type, args.target)
    out_path = write_table(rows, args.out)
    print(f"wrote {out_path} ({len(rows)} rows)")
    print("caveat: H3 curves use nominal thresholds; calibrated rows still need run_eval raw-token output")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
