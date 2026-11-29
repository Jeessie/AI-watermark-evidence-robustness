"""Render the Task 1 fixed-key calibration figure from audited CSV results."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", default="results/task1")
    args = parser.parse_args()
    directory = Path(args.dir)
    with open(directory / "fpr_20key_bootstrap.csv", encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r["dedup"] == "True" and float(r["alpha"]) == 0.01]
    sources = sorted({r["source"] for r in rows})
    methods = [m for m in ("betmix", "bet") if any(r["detector"] == m for r in rows)]
    if not sources or not methods:
        raise ValueError("no deduplicated betmix/bet results at alpha=0.01")
    fig, axes = plt.subplots(len(sources), len(methods), squeeze=False,
                             figsize=(7 * len(methods), 4 * len(sources)), constrained_layout=True)
    for i, source in enumerate(sources):
        for j, method in enumerate(methods):
            ax = axes[i, j]
            subset = [r for r in rows if r["source"] == source and r["detector"] == method]
            keys = sorted([r for r in subset if r["scope"] == "per_key"], key=lambda r: int(r["key_id"]))
            aggregate = next(r for r in subset if r["scope"] == "mean_fixed_keys")
            x = np.array([int(r["key_id"]) for r in keys])
            y = np.array([float(r["fpr"]) for r in keys])
            lo = np.array([float(r["wilson_lo"]) for r in keys])
            hi = np.array([float(r["wilson_hi"]) for r in keys])
            ax.errorbar(x, y, yerr=np.array([np.maximum(0, y-lo), np.maximum(0, hi-y)]),
                        fmt="o", color="#234d79", capsize=3, label="Per-key FPR (Wilson 95% CI)")
            ax.axhspan(float(aggregate["ci_lo"]), float(aggregate["ci_hi"]), color="#65a98b",
                       alpha=0.2, label="Mean across fixed keys: document bootstrap 95% CI")
            ax.axhline(float(aggregate["fpr"]), color="#398667", linewidth=1)
            ax.axhline(0.01, color="#ae493c", linestyle="--", label="Nominal alpha = 1%")
            ax.set(title=f"{source}: {method}, dedup on, {keys[0]['n_documents']} documents",
                   xlabel="Frozen key index", ylabel="False-positive rate", xticks=x)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=2))
            ax.set_ylim(bottom=0)
            ax.grid(axis="y", alpha=0.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.01),
               ncol=3, frameon=False)
    output = directory / "fpr_20key.png"
    fig.savefig(output, dpi=180, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
