"""Build the reviewed deployment table from every available raw-token power curve.

Each row answers: at the nominal threshold, which is the smallest raw-token budget at
which a detector reaches the target detection rate? Curves that never reach the target
are reported as ``>max``, never interpolated.

The default input set is the published H3 result tree. Pass one or more
``FAMILY:ATTACK:PATH`` entries to override it; use ``auto`` as ATTACK when the input
already carries an ``attack_type`` column (the combined H3 power curve does).

The target rate, the threshold-policy label and the aggregation itself are shared with
``detection/deployment_table.py``; this script only knows where the published curves live.

Usage
  python scripts/build_deployment_table.py
  python scripts/build_deployment_table.py \
      --input synthid:auto:results/h3/attacks/synthid_deepseek_official/power_curve.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from detection.deployment_table import (  # noqa: E402
    TARGET_RATE, THRESHOLD_POLICY, build_rows, read_curve, write_table)

DEFAULT_INPUTS = (
    ("kgw", None, "results/h3/deployment/inputs/kgw_g025_clean.csv"),
    ("kgw", None, "results/h3/deployment/inputs/kgw_g025_nested_25.csv"),
    ("kgw", None, "results/h3/deployment/inputs/kgw_g025_nested_50.csv"),
    ("kgw", None, "results/h3/deployment/inputs/kgw_g025_nested_100.csv"),
    ("kgw", None, "results/h3/deployment/inputs/kgw_g025_adaptive_proxy.csv"),
    ("synthid", None, "results/h3/attacks/synthid_deepseek_official/full/power_curve.csv"),
)


def parse_input(value):
    parts = value.split(":", 2)
    if len(parts) != 3 or not all(parts):
        raise argparse.ArgumentTypeError("expected FAMILY:ATTACK:PATH")
    family, attack, path = parts
    return family, None if attack == "auto" else attack, Path(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", action="append", type=parse_input, default=None,
                        help="FAMILY:ATTACK:PATH; ATTACK=auto uses the input column")
    parser.add_argument("--out", default="results/deployment_table.csv")
    args = parser.parse_args()

    specs = args.input or [(family, attack, ROOT / path)
                           for family, attack, path in DEFAULT_INPUTS]
    by_family, missing = {}, []
    for family, attack, path in specs:
        path = Path(path) if Path(path).is_absolute() else ROOT / path
        if not path.is_file():
            missing.append(str(path))
            continue
        by_family.setdefault((family, attack), []).append((path, read_curve(path, attack)))
    if missing:
        raise SystemExit("missing input(s):\n  " + "\n  ".join(missing))

    rows = []
    for (family, attack), curves in sorted(by_family.items(), key=lambda item: str(item[0])):
        rows.extend(build_rows(curves, family, TARGET_RATE))
    rows.sort(key=lambda row: (row["watermark_family"], row["experiment_id"],
                               row["attack_type"], row["condition"], row["detector"],
                               row["alpha"]))
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    write_table(rows, out)
    print(f"wrote {out} ({len(rows)} rows); threshold_policy={THRESHOLD_POLICY}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
