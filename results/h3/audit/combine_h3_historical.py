"""Historical combination script for the reviewed H3 outputs (audit only).

The original run combined a controls/KGW segment under ``h3/`` with a late SynthID
segment under ``synthid_positive/h3/``. Those paths refer to the original workspace and
are not part of the published tree. This file is kept as provenance evidence; use
``scripts/run_h3_pipeline.py`` for new runs.
"""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
sys.path.insert(0, str(PROJECT))
from detection.run_h3 import plot_results

out, positive = HERE / "h3", HERE / "synthid_positive/h3"
main = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
new = json.loads((positive / "run_manifest.json").read_text(encoding="utf-8"))
assert main["protocol"] == new["protocol"] and main["dedup"] == new["dedup"]
assert "execution_segments" not in main, "already combined"

for name in ("stopping.csv", "power_curve.csv", "stops.csv"):
    target, extra = out / name, positive / name
    pending = out / (name + ".combined.partial")
    with target.open("rb") as source, extra.open("rb") as additional, pending.open("wb") as result:
        assert source.readline() == additional.readline(), f"different CSV schema: {name}"
        source.seek(0)
        shutil.copyfileobj(source, result)
        shutil.copyfileobj(additional, result)
    pending.replace(target)

def runtime_hash(commit, name):
    return hashlib.sha256(subprocess.check_output(["git", "show", f"{commit}:detection/{name}"], cwd=PROJECT)).hexdigest()

main["execution_segments"] = {
    "controls_and_kgw": {
        "runtime_commit": "41563f1",
        "runtime_code_sha256": {name: runtime_hash("41563f1", name) for name in ("eprocess.py", "run_h3.py")},
        "note": "Existing 10/20/100 crossing decisions reused. Later output-only saturation cannot change them.",
        "equivalence_evidence": "logs/overflow_equivalence.json",
    },
    "real_synthid_clean": {"input_commit": "b1ba032", "code_sha256": new["code_sha256"],
                           "note": "Real 200x600 n5/n2; rerun after the finite-output fix; matching CPU fingerprints."},
}
main["source_hashes_at_finalize"] = main.pop("code_sha256")
main["inputs_sha256"].update(new["inputs_sha256"])
main["excluded_invalid"].update(new["excluded_invalid"])
main["upstream_handoff_commit"] = "b1ba0326e2c5c893355e04501334470d2e8d48b5"
(out / "run_manifest.json").write_text(json.dumps(main, indent=2), encoding="utf-8")

with (out / "stopping.csv").open(encoding="utf-8") as handle:
    summaries = list(csv.DictReader(handle))
with (out / "power_curve.csv").open(encoding="utf-8") as handle:
    powers = list(csv.DictReader(handle))
for row in powers:
    row.update(alpha=float(row["alpha"]), key_id=int(row["key_id"]),
               raw_token_budget=int(row["raw_token_budget"]), rate=float(row["rate"]))
plot_results(summaries, powers, out)

with (out / "stops.csv").open(encoding="utf-8") as handle:
    stop_rows = sum(1 for _ in csv.DictReader(handle))
with (out / "fpr_key_bootstrap.csv").open(encoding="utf-8") as handle:
    bootstrap = list(csv.DictReader(handle))
assert len(summaries) == 5220, len(summaries)
assert len(powers) == 52200, len(powers)
assert stop_rows == 3900000, stop_rows
assert len(bootstrap) == 252, len(bootstrap)
assert all(int(row["n_keys"]) == 20 for row in bootstrap)
audit = {"input_score_files": len(main["inputs_sha256"]), "stopping_rows": len(summaries),
         "power_rows": len(powers), "per_document_stop_rows": stop_rows,
         "fixed_20key_bootstrap_rows": len(bootstrap), "complete_available_matrix": True}
(out / "output_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
(HERE / "blockers.json").write_text(json.dumps([
    {"owner": "Member 4", "missing": "Real SynthID n5/n2 nested_25/50/100 attacked JSONLs with valid/quality/provenance"},
    {"owner": "Member 5", "missing": "Real SynthID adaptive_proxy JSONL; adaptive_oracle/cross_llm_2round when implemented"},
    {"owner": "Members 1/6", "follow_up": "Held-out alpha-matched integration; this H3 runner reports nominal thresholds"},
], indent=2), encoding="utf-8")
print(json.dumps(audit, indent=2))
