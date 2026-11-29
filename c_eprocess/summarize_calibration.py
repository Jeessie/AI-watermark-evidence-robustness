"""Write a factual report draft from Task 1 CSVs; never infer a theoretical guarantee."""
import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path


def read_table(path):
    with open(path, encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def format_percent(value, precision=2):
    percentage = Decimal(str(value)) * 100
    rounded = percentage.quantize(Decimal(1).scaleb(-precision), rounding=ROUND_HALF_UP)
    return f"{rounded:.{precision}f}%"


def report_text(fprs, matches, manifest, *, generation=None, baseline_comparison=(), require_complete=False):
    primary = [r for r in fprs if float(r["alpha"]) == 0.01 and r["dedup"] == "True"
               and r["detector"] in ("betmix", "bet")]
    aggregate = [r for r in primary if r["scope"] == "mean_fixed_keys"]
    complete = {(r["source"], r["detector"]) for r in aggregate} == {
        (source, detector) for source in ("human", "nowm") for detector in ("betmix", "bet")} and all(
        int(r["n_keys"]) == 20 and int(r["n_documents"]) == (2000 if r["source"] == "human" else 300)
        for r in aggregate)
    for row in aggregate:
        keys = [r for r in primary if r["scope"] == "per_key" and r["source"] == row["source"]
                and r["detector"] == row["detector"]]
        complete = complete and len(keys) == 20 and {int(r["key_id"]) for r in keys} == set(range(20))
    if require_complete and not complete:
        raise ValueError("report: full 2,000-human / 300-model / 20-key results are not complete")
    if not aggregate:
        raise ValueError("report: no primary calibration results")
    horizons = {int(r["raw_horizon"]) for r in primary}
    if len(horizons) != 1:
        raise ValueError("report: mixed raw-token horizons")
    horizon = horizons.pop()
    counts = manifest["counts"]
    if generation:
        setup = (f"{Path(generation['model']).name} produced unwatermarked controls with "
                 f"temperature {generation['temperature']}, repetition penalty {generation['repetition_penalty']}, "
                 f"and seed {generation['seed']}. Model revision: `{generation['model_revision']}`. ")
    else:
        setup = "Model-generation provenance was not supplied to this draft. "
    lines = ["# Task 1 report draft", "",
        "Status: complete control panels." if complete else "Status: partial results; model controls or keys remain pending.", "",
        "## Experimental setup", "",
        f"We prepared {counts['human']:,} human continuations and {counts['prompts']} generation prompts from C4. "
        f"Every continuation contains {manifest['continuation_len']} tokens after a {manifest['prompt_len']}-token context. Original document assignments were "
        f"preserved. The human set was split into {counts['calibration']:,} calibration and {counts['test']:,} "
        "test documents; all previously examined humans were assigned to calibration. Generation prompts and "
        "human controls came from disjoint documents. " + setup + "The saved JSONL and generation manifest retain "
        "output token IDs, model-weight hashes, hardware, precision, and sampling parameters.", "",
        f"We evaluated fixed secret keys at a common {horizon}-raw-token horizon, applying bigram deduplication "
        "within that prefix. False-positive intervals for the mean over fixed keys used document-clustered "
        "bootstrap: each resampled document retained all its key outcomes. Per-key Wilson intervals were "
        "also reported. For alpha matching, z thresholds were fitted on calibration documents and frozen "
        "before evaluating the independent test split. Both held-out false-positive rates were reported.", "",
        "## Calibration results relevant to H1/H4", "",
        "At nominal alpha = 1%, with deduplication enabled:", "",
        "| Controls | Detector | Documents | Keys | Mean FPR [cluster bootstrap 95% CI] | Per-key FPR range | Keys with observed FPR > 1% |",
        "| --- | --- | ---: | ---: | --- | --- | ---: |"]
    pct = format_percent
    for row in aggregate:
        per_key = [r for r in primary if r["source"] == row["source"]
                   and r["detector"] == row["detector"] and r["scope"] == "per_key"]
        values = [float(r["fpr"]) for r in per_key]
        lines.append(f"| {row['source']} | {row['detector']} | {row['n_documents']} | {row['n_keys']} | "
            f"{pct(row['fpr'])} [{pct(row['ci_lo'])}, {pct(row['ci_hi'])}] | "
            f"{pct(min(values))}–{pct(max(values))} | {sum(v > 0.01 for v in values)} |")
    comparison = next((r for r in baseline_comparison if r["detector"] == "betmix" and str(r["dedup"]) == "True"), None)
    if comparison:
        r = comparison
        lines += ["", "For the original key, the same-estimand sample-size comparison used pointwise 95% Wilson intervals: "
            f"{r['baseline_rejections']}/{r['baseline_n']} false positives "
            f"[{pct(r['baseline_ci_lo'])}, {pct(r['baseline_ci_hi'])}] versus "
            f"{r['expanded_rejections']}/{r['expanded_n']} "
            f"[{pct(r['expanded_ci_lo'])}, {pct(r['expanded_ci_hi'])}]. "
            f"The interval was {pct(r['relative_width_reduction'])} narrower. "
            "This compares the same key, detector, deduplication setting, and raw-token budget; "
            "the 20-key mean bootstrap interval estimates a different quantity."]
    baselines = [r for r in fprs if r["scope"] == "mean_fixed_keys" and r["dedup"] == "True"
                 and float(r["alpha"]) == 0.01 and r["detector"] in ("fixed_z", "peeking_z")]
    if baselines:
        lines += ["", "Raw-score z baselines at the same reading budget:", "",
                  "| Controls | Detector | Mean FPR [cluster bootstrap 95% CI] |",
                  "| --- | --- | --- |"]
        for row in baselines:
            lines.append(f"| {row['source']} | {row['detector']} | {pct(row['fpr'])} "
                         f"[{pct(row['ci_lo'])}, {pct(row['ci_hi'])}] |")
        lines += ["", f"Fixed-z makes one decision at {horizon} raw tokens; peeking-z checks every prefix. "
                  "Both use raw scores. The held-out threshold-matched comparison below is reported separately."]
    lines += ["", "Deduplication sensitivity at the same raw-token budget:", ""]
    for row in aggregate:
        raw = next((r for r in fprs if r["scope"] == "mean_fixed_keys" and r["source"] == row["source"]
                    and r["detector"] == row["detector"] and r["dedup"] == "False"
                    and float(r["alpha"]) == 0.01), None)
        if raw is not None:
            lines.append(f"- {row['source']} / {row['detector']}: mean FPR was "
                         f"{pct(row['fpr'], 3)} with deduplication and "
                         f"{pct(raw['fpr'], 3)} without it.")
    lines += ["", "For the original generation key (key 0), held-out alpha matching gave:", "",
        "| Detector | Dedup | Calibration target FPR | Test e-process FPR | Test fixed-z FPR | Watermarked e-process / fixed-z power |",
        "| --- | --- | --- | --- | --- | --- |"]
    for row in matches:
        if row["key_id"] == "0":
            power = f"{pct(row['wm_tpr_e'])} / {pct(row['wm_tpr_z'])}" if row["wm_tpr_e"] else "not evaluated"
            lines.append(f"| {row['detector']} | {row['dedup']} | {pct(row['target_calibration_fpr'])} | "
                f"{pct(row['test_e_fpr'])} | {pct(row['test_z_fpr'])} | {power} |")
    lines += ["", "These are empirical calibration results conditional on the fixed key collection. "
        "They do not prove the e-process conditional-null assumptions or calibrate an any-key rejection rule. "
        "The calibration findings support reduced uncertainty and lower observed FPR with deduplication in this "
        "KGW experiment; they do not establish FPR control for every fixed key. "
        "Intervals for individual keys are pointwise. Zero-event bootstrap intervals can collapse to zero; "
        "consult the per-key Wilson upper bounds before interpreting those cells. Deduplication on/off "
        "results, held-out event counts and intervals, and the complete per-key table are provided in "
        "`dedup_ablation.csv`, `alpha_match_oos.csv`, and `fpr_20key_bootstrap.csv`. Align the final H1/H4 "
        "wording with the team's agreed hypotheses before inserting this draft into the report.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", default="results/task1")
    parser.add_argument("--manifest", default="data/task1/manifest.json")
    parser.add_argument("--nowm_manifest", default="data/task1/nowm_manifest.json")
    parser.add_argument("--require_complete", action="store_true")
    args = parser.parse_args()
    directory = Path(args.dir)
    text = report_text(read_table(directory / "fpr_20key_bootstrap.csv"),
                       read_table(directory / "alpha_match_oos.csv"),
                       json.loads(Path(args.manifest).read_text()),
                       generation=json.loads(Path(args.nowm_manifest).read_text()),
                       baseline_comparison=read_table(directory / "baseline_ci_comparison.csv"),
                       require_complete=args.require_complete)
    target = directory / "report_draft.md"
    target.write_text(text, encoding="utf-8")
    print(f"wrote {target}")


if __name__ == "__main__":
    main()
