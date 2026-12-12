"""H3 comparison on shared score records, with a common raw-token reading budget.

This is the primary raw-token runner: every curve is indexed by raw continuation tokens and
carries the deduplicated position count alongside it. ``run_eval.py`` also emits raw-clock
legacy tables for the Task 1 figures; prefer this runner for anything reported as an H3
number. No thresholds are fitted here. Output includes nominal FPR, stopping quantiles
conditional on detection, censoring, per-document stops and power curves suitable for
deployment_table.py.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import scipy
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from detection import eprocess as ep
from detection.calibration import cluster_bootstrap
from detection.extract_synthid_scores import decay_layer_weights
from detection.run_eval import wilson

METHODS = ("nonadapt", "wadapt", "wmix", "avg", "bet", "betmix")


def expand_raw(values, positions, horizon, initial):
    """Carry evidence across masked positions, warmup and the end of the text."""
    out = np.full(horizon, initial, dtype=float)
    indices = np.searchsorted(positions, np.arange(horizon), side="right") - 1
    valid = indices >= 0
    out[valid] = np.asarray(values)[indices[valid]]
    return out


def _upper_tail(z):
    """1 - Phi(z), the one-sided p-value of the fixed-z baseline.

    The detector keeps the legacy name ``fixed_z`` in the published tables, but what it
    stores is a p-value: the comparison is ``p <= alpha``, not ``z > threshold``.
    """
    return ndtr(-np.asarray(z, dtype=float))


def record_curves(record, methods=METHODS, horizon=600, dedup=True, n_grid=201, decay=0.9):
    """Return wealth/p-value curves and scored-position counts on the RAW token clock."""
    family = record.get("watermark_family", "kgw")
    if family not in ("kgw", "synthid"):
        raise ValueError(f"unknown watermark family {family!r}")
    mean = record.get("null_mean", 0.25)
    if mean != (0.25 if family == "kgw" else 0.5):
        raise ValueError(f"wrong null_mean for {family}")
    scores = np.asarray(record.get("scores", record.get("flags")), dtype=float)
    mask = np.asarray(record.get("dedup_mask", record.get("first_occurrence")), dtype=bool)
    offset = int(record.get("raw_offset", 0))
    raw_len = int(record.get("raw_len", scores.size + offset))
    if scores.ndim != 1 or scores.shape != mask.shape or offset < 0 or scores.size + offset != raw_len:
        raise ValueError("score/mask/raw_offset/raw_len alignment mismatch")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("scores must lie in [0,1]")
    positions = np.arange(scores.size) + offset
    keep = positions < horizon
    if dedup:
        keep &= mask
    positions, selected = positions[keep], scores[keep]
    seed = ep.doc_seed(record.get("doc_id", record.get("id")))
    if family == "synthid":
        layers = int(record.get("tournament_layers", 30))
        counts = np.asarray(record.get("layer_counts", np.rint(scores * layers)))
        if counts.shape != scores.shape or not np.allclose(counts / layers, scores, rtol=0, atol=1e-12):
            raise ValueError("SynthID layer_counts must match equal-weight scores")
        p = ep.synthid_pvalues(counts[keep], layers, seed=seed)
        baseline = ep.synthid_frequentist_curve(counts[keep], layers)
        baseline_name = "binomial"
    else:
        if not np.isin(scores, [0, 1]).all():
            raise ValueError("KGW scores must be binary")
        p = ep.pvalues(selected, seed=seed)
        baseline = _upper_tail(ep.z_curve(selected))
        baseline_name = "z"

    functions = {"nonadapt": ep.eprocess_nonadaptive, "wadapt": ep.eprocess_weight_adaptive,
                 "wmix": ep.eprocess_wadapt_mix, "avg": ep.eprocess_average, "og": ep.eprocess_og}
    out = {}
    for method in methods:
        if method in ("bet", "betmix"):
            function = ep.eprocess_bet if method == "bet" else ep.eprocess_bet_mix
            values = function(selected, null_mean=mean, n_grid=n_grid)
        elif method in functions:
            values = functions[method](p) if p.size else np.array([])
        else:
            raise ValueError(f"unknown method {method}")
        out[method] = expand_raw(values, positions, horizon, 1.0)
    if family == "synthid" and "scores_decay" in record:
        weights = decay_layer_weights(layers, decay)
        if not np.allclose(record["layer_weights"], weights, rtol=0, atol=1e-12):
            raise ValueError("stored layer weights differ from the prespecified H3 weights")
        weighted = np.asarray(record["scores_decay"], dtype=float)
        if weighted.shape != scores.shape:
            raise ValueError("scores_decay length mismatch")
        for method in ("bet", "betmix"):
            if method in methods:
                function = ep.eprocess_bet if method == "bet" else ep.eprocess_bet_mix
                values = function(weighted[keep], null_mean=mean, n_grid=n_grid)
                out[method + "_decay"] = expand_raw(values, positions, horizon, 1.0)
    out["fixed_" + baseline_name] = expand_raw(baseline, positions, horizon, 1.0)
    out["peeking_" + baseline_name] = out["fixed_" + baseline_name].copy()
    kept = np.searchsorted(positions, np.arange(horizon), side="right")
    return out, kept


def first_stops(curves, detector, alpha):
    curves = np.asarray(curves)
    if detector.startswith("fixed_"):
        return np.where(curves[:, -1] <= alpha, curves.shape[1], -1)
    crossed = curves <= alpha if detector.startswith("peeking_") else curves >= 1 / alpha
    return np.where(crossed.any(axis=1), crossed.argmax(axis=1) + 1, -1)


def stopping_summary(stops):
    stops = np.asarray(stops)
    found = stops[stops >= 1]
    return {"n_docs": len(stops), "detected": len(found), "p_no_stop": 1 - len(found) / len(stops),
            "p50_raw_detected": float(np.median(found)) if len(found) else "",
            "p90_raw_detected": float(np.quantile(found, 0.9)) if len(found) else ""}


def _job(args):
    record, settings = args
    return record_curves(record, **settings)


def write_csv(path, rows, *, append=False):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    needs_header = not append or not path.exists() or path.stat().st_size == 0
    with path.open("a" if append else "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        if needs_header:
            writer.writeheader()
        writer.writerows(rows)


def evaluate_files(paths, out, protocol, workers=1, dedup=True):
    """Evaluate each family/config/key/cohort/attack group on exactly its valid documents."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    inputs, excluded = {}, {}
    for role, path in paths:
        path = Path(path)
        inputs[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        excluded[str(path)] = sum(row.get("valid", True) is not True for row in rows)
        for row in rows:
            if row.get("valid", True) is not True:
                continue
            key = (role, row.get("cohort", path.stem), row.get("watermark_family", "kgw"),
                   row.get("experiment_id", "kgw_g025"), row.get("key_id", 0), row.get("attack_type", "clean"))
            groups[key].append(row)
    summaries, powers, rejection_panels = [], [], defaultdict(dict)
    settings = {"methods": protocol["methods"], "horizon": protocol["raw_horizon"],
                "dedup": dedup, "n_grid": protocol["n_grid"], "decay": protocol["synthid_layer_decay"]}
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        ordered = sorted(groups.items(), key=lambda item: ({"wm": 0, "attacked": 1, "null": 2}[item[0][0]], item[0][1:]))
        for group_index, (key, rows) in enumerate(ordered):
            per_doc = []
            role, cohort, family, experiment, key_id, attack = key
            ids = [r.get("doc_id", r.get("id")) for r in rows]
            if len(ids) != len(set(ids)):
                raise ValueError(f"duplicate documents in {key}")
            print(f"{family}/{experiment}/key{key_id}/{cohort}/{attack}: {len(rows)} docs", flush=True)
            jobs = ((row, settings) for row in rows)
            computed = list(pool.map(_job, jobs, chunksize=10)) if pool else list(map(_job, jobs))
            base = {"role": role, "cohort": cohort, "watermark_family": family, "experiment_id": experiment,
                    "key_id": key_id, "attack_type": attack, "dedup": dedup,
                    "raw_horizon": protocol["raw_horizon"], "threshold_policy": "nominal_unfitted"}
            for method in computed[0][0]:
                curves = np.array([item[0][method] for item in computed])
                for alpha in protocol["alphas"]:
                    stop = first_stops(curves, method, alpha)
                    summary = stopping_summary(stop)
                    if method.startswith("fixed_"):
                        summary["p50_raw_detected"] = summary["p90_raw_detected"] = ""
                    lo, hi = wilson(summary["detected"], len(rows))
                    summaries.append(dict(base, detector=method, alpha=alpha, **summary,
                                          rate=summary["detected"] / len(rows), ci_lo=lo, ci_hi=hi))
                    for doc, value in zip(ids, stop):
                        per_doc.append(dict(base, detector=method, alpha=alpha, doc_id=doc, stop_raw=int(value)))
                    if role == "null":
                        panel_key = (cohort, family, experiment, attack, dedup, method, alpha)
                        rejection_panels[panel_key][key_id] = dict(zip(ids, (stop >= 1).astype(int).tolist()))
                    for budget in protocol["lengths"]:
                        if budget > settings["horizon"]:
                            continue
                        if method.startswith("fixed_"):
                            found = curves[:, budget - 1] <= alpha
                        else:
                            found = (stop >= 1) & (stop <= budget)
                        detected = int(found.sum())
                        lo, hi = wilson(detected, len(rows))
                        condition = f"{family}/{experiment}/key{key_id}/{cohort}/{attack}"
                        powers.append(dict(base, condition=condition, detector=method, alpha=alpha,
                                           raw_token_budget=budget,
                                           mean_scored_positions=float(np.mean([c[1][budget - 1] for c in computed])),
                                           detected=detected, total=len(rows), rate=detected / len(rows),
                                           ci_lo=lo, ci_hi=hi))
            # Keep every completed group; an interruption loses at most one group.
            write_csv(out / "stopping.csv", summaries)
            write_csv(out / "power_curve.csv", powers)
            write_csv(out / "stops.csv", per_doc, append=group_index > 0)
    finally:
        if pool:
            pool.shutdown()

    bootstrap = []
    for key, panel in rejection_panels.items():
        cohort, family, experiment, attack, dedup, method, alpha = key
        keys = sorted(panel)
        ids = sorted(panel[keys[0]])
        if any(set(panel[k]) != set(ids) for k in keys):
            raise ValueError(f"incomplete document x key panel for {key}")
        matrix = [[panel[k][doc] for k in keys] for doc in ids]
        result = cluster_bootstrap(matrix, n_boot=1000, seed=123)
        bootstrap.append({"cohort": cohort, "watermark_family": family, "experiment_id": experiment,
                          "attack_type": attack, "dedup": dedup, "detector": method, "alpha": alpha,
                          "n_docs": len(ids), "n_keys": len(keys), "key_ids": ";".join(map(str, keys)),
                          "mean_fpr": result["mean"], "ci_lo": float(result["mean_ci"][0]),
                          "ci_hi": float(result["mean_ci"][1]), "n_boot": 1000})
    write_csv(out / "fpr_key_bootstrap.csv", bootstrap)
    manifest = {"protocol": protocol, "dedup": dedup, "inputs_sha256": inputs, "excluded_invalid": excluded,
                "python": sys.version, "numpy": np.__version__,
                "scipy": scipy.__version__,
                "code_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                [Path(__file__), ROOT / "detection/eprocess.py"]},
                "limits": ["Nominal unfitted thresholds; held-out FPR is measured, not forced to alpha.",
                           "Quantiles condition on detection; no-stop rate uses all valid documents.",
                           "Fixed tests make a separate one-shot decision at each declared budget.",
                           "Bootstrap averages fixed keys; not an ANY-of-keys decision."]}
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return summaries, powers


def plot_results(summaries, powers, out):
    import os
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(out.resolve() / "matplotlib-cache"))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skipped h3_power.png (tables are complete)",
              file=sys.stderr)
        return

    clean = [r for r in powers if r["role"] == "wm" and r["alpha"] == 0.01 and r["key_id"] == 0]
    families = sorted({r["experiment_id"] for r in clean})
    if not families:
        return
    colors = dict(zip(sorted({r["detector"] for r in clean}), plt.get_cmap("tab20").colors))
    fig, axes = plt.subplots(1, len(families), figsize=(6 * len(families), 4), squeeze=False)
    for axis, family in zip(axes[0], families):
        for method in sorted({r["detector"] for r in clean if r["experiment_id"] == family}):
            rows = [r for r in clean if r["experiment_id"] == family and r["detector"] == method]
            rows.sort(key=lambda r: r["raw_token_budget"])
            style = "--" if method.startswith("fixed_") else ":" if method.startswith("peeking_") else "-"
            axis.plot([r["raw_token_budget"] for r in rows], [r["rate"] for r in rows],
                      label=method, color=colors[method], linestyle=style)
        title = f"{family}, N={rows[0]['total']}, dedup={rows[0]['dedup']}\nnominal alpha=.01"
        axis.set(title=title, xlabel="Raw continuation tokens read",
                 ylabel="Detection rate", ylim=(0, 1.02))
        axis.legend(fontsize=8)
        axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(Path(out) / "h3_power.png", dpi=180)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for role in ("null", "wm", "attacked"):
        ap.add_argument("--" + role, nargs="*", default=[])
    ap.add_argument("--out", default="artifacts/h3/tables")
    ap.add_argument("--protocol", default="configs/h3_detector.json")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--no-dedup", action="store_true")
    args = ap.parse_args()
    paths = [(role, path) for role in ("null", "wm", "attacked") for path in getattr(args, role)]
    if not paths:
        ap.error("at least one score JSONL is required")
    protocol = json.loads(Path(args.protocol).read_text(encoding="utf-8"))
    summaries, powers = evaluate_files(paths, args.out, protocol, args.workers, not args.no_dedup)
    plot_results(summaries, powers, args.out)
    print(f"wrote H3 comparison to {args.out}")


if __name__ == "__main__":
    main()
