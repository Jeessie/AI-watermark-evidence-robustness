"""
Freeze the SynthID-Text key material: 20 key sets (key_id 0..19), each a list of
`depth` integers, one per tournament layer (transformers' `SynthIDTextWatermarkingConfig.keys`).

The keys come from a fixed numpy seed, so rerunning this script reproduces the file byte for
byte. Generation uses key_id 0; the other 19 are for the null-calibration key sweep.
KGW hash keys (configs/keys_20.json) are a different format and must not be reused here.

  python scripts/make_synthid_keys.py                 # writes configs/SynthID_keys_20.json
  python scripts/make_synthid_keys.py --check         # verify the committed file is reproducible
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "configs/SynthID_keys_20.json"
SEED = 544004          # CSCI 544, group 4
N_KEY_SETS = 20
DEPTH = 30             # tournament layers, must match configs/SynthID_m30_n*.json
LOW, HIGH = 1, 2**31 - 1


def make_keys(seed=SEED, n_sets=N_KEY_SETS, depth=DEPTH):
    rng = np.random.default_rng(seed)
    key_sets = {}
    used = set()
    for key_id in range(n_sets):
        keys = []
        while len(keys) < depth:
            k = int(rng.integers(LOW, HIGH))
            if k not in used:          # no integer is shared within or across key sets
                used.add(k)
                keys.append(k)
        key_sets[str(key_id)] = keys
    return {
        "schema_version": 1,
        "watermark_family": "synthid",
        "generator": f"numpy.random.default_rng({seed}).integers({LOW}, {HIGH}), duplicates skipped",
        "seed": seed,
        "depth": depth,
        "key_sets": key_sets,
    }


def render(payload):
    return json.dumps(payload, indent=2) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--check", action="store_true", help="compare against the existing file instead of writing")
    args = ap.parse_args()

    text = render(make_keys())
    out = Path(args.out)
    if args.check:
        if not out.is_file() or out.read_text(encoding="utf-8") != text:
            print(f"{out}: does not match the frozen generator (seed {SEED})", file=sys.stderr)
            return 1
        print(f"{out}: reproducible")
    else:
        out.write_text(text, encoding="utf-8")
        print(f"wrote {out}")
    print(f"sha256 {hashlib.sha256(text.encode()).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
