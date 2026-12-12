"""Generate publication-ready figures for the CSCI 544 final report.

Every number is read directly from the frozen CSVs in ``results/``. Outputs are written
to ``report/figures/`` as both vector PDF (for LaTeX) and 300-dpi PNG (for quick review).

Usage
  python scripts/make_final_figures.py
"""
from __future__ import annotations

import csv
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "report" / "figures"
os.environ.setdefault("MPLCONFIGDIR", str((ROOT / "artifacts" / "mpl-cache").resolve()))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Clean, colorblind-friendly palette
BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
PURPLE = "#CC79A7"
SKY = "#56B4E9"
GRAY = "#666666"

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def save(fig: plt.Figure, name: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT_DIR / (name + '.pdf')} and .png")


def fig1_calibration_peeking() -> None:
    """20-key false positive calibration & peeking inflation (KGW and SynthID, alpha=1%)."""
    kgw_rows = read_csv(ROOT / "results/task1/fpr_20key_bootstrap.csv")
    h3_rows = read_csv(ROOT / "results/h3/tables/fpr_key_bootstrap.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Panel A: KGW 20-key human (2,000 docs)
    kgw_detectors = [
        ("bet", "Bet\n(e-proc)"),
        ("betmix", "Betmix\n(e-proc)"),
        ("fixed_z", "Fixed-z\n(one-shot)"),
        ("peeking_z", "Peeking-z\n(invalid)"),
    ]
    vals, lo, hi, colors = [], [], [], []
    for det, _ in kgw_detectors:
        matches = [
            r for r in kgw_rows
            if r["source"] == "human" and r["split"] == "all" and r["dedup"] == "True"
            and r["detector"] == det and float(r["alpha"]) == 0.01
            and r["scope"] == "mean_fixed_keys"
        ]
        r = matches[0]
        v = float(r["fpr"]) * 100
        vals.append(v)
        lo.append(max(0.0, v - float(r["ci_lo"]) * 100))
        hi.append(max(0.0, float(r["ci_hi"]) * 100 - v))
        colors.append(RED if det == "peeking_z" else ORANGE if det == "fixed_z" else BLUE)

    x = np.arange(len(kgw_detectors))
    ax1.bar(x, vals, yerr=[lo, hi], color=colors, capsize=3, width=0.58)
    ax1.axhline(1.0, ls="--", c="k", lw=1.0, label="Nominal α = 1%")
    ax1.set_xticks(x)
    ax1.set_xticklabels([label for _, label in kgw_detectors])
    ax1.set_ylabel("Mean FPR over 20 fixed keys (%)")
    ax1.set_title("A. KGW on 2,000 human texts (20 keys, dedup on)")
    ax1.set_ylim(0, 24.5)
    ax1.legend(loc="upper left", frameon=False)
    for i, v in enumerate(vals):
        ax1.text(i, v + hi[i] + 0.5, f"{v:.2f}%", ha="center", va="bottom", fontsize=8)

    # Panel B: SynthID n5 & n2 20-key human_test (1,000 docs, nominal)
    sid_detectors = [
        ("betmix", "Betmix"),
        ("betmix_decay", "Betmix\n(decay)"),
        ("avg", "Avg\n(e-proc)"),
        ("fixed_binomial", "Fixed\nbinom."),
        ("peeking_binomial", "Peeking\nbinom."),
    ]
    x2 = np.arange(len(sid_detectors))
    w = 0.36
    for offset, exp_id, label, col in [
        (-w / 2, "synthid_m30_n5", "SynthID n5 (m=30)", BLUE),
        (w / 2, "synthid_m30_n2", "SynthID n2 (m=30)", GREEN),
    ]:
        v_list, lo_list, hi_list = [], [], []
        for det, _ in sid_detectors:
            matches = [
                r for r in h3_rows
                if r["cohort"] == "human_test" and r["experiment_id"] == exp_id
                and r["dedup"] == "True" and r["detector"] == det
                and float(r["alpha"]) == 0.01
            ]
            r = matches[0]
            v = float(r["mean_fpr"]) * 100
            v_list.append(v)
            lo_list.append(max(0.0, v - float(r["ci_lo"]) * 100))
            hi_list.append(max(0.0, float(r["ci_hi"]) * 100 - v))
        bars = ax2.bar(x2 + offset, v_list, yerr=[lo_list, hi_list], width=w,
                       color=col, capsize=2.5, label=label, alpha=0.92)
        for bar, v, h in zip(bars, v_list, hi_list):
            ax2.text(bar.get_x() + bar.get_width() / 2, v + h + 0.25, f"{v:.2f}%",
                     ha="center", va="bottom", fontsize=7)

    ax2.axhline(1.0, ls="--", c="k", lw=1.0, label="Nominal α = 1%")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([label for _, label in sid_detectors])
    ax2.set_ylabel("Mean FPR over 20 fixed keys (%)")
    ax2.set_title("B. SynthID-Text on 1,000 human test texts (20 keys, dedup on)")
    ax2.set_ylim(0, 12.5)
    ax2.legend(loc="upper left", frameon=False)

    fig.tight_layout()
    save(fig, "fig1_calibration_peeking")


def fig2_dedup_ablation() -> None:
    """Hypothesis 4: Deduplication ON vs OFF across KGW and SynthID n2/n5."""
    kgw_rows = read_csv(ROOT / "results/task1/dedup_ablation.csv")
    sid_rows = read_csv(ROOT / "results/h3/calibration/synthid_dedup_ablation.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # Panel A: KGW (mean over 20 keys, 2,000 humans, alpha=1%)
    groups = [("betmix", "human", "Betmix\n(human)"), ("bet", "human", "Bet\n(human)"),
              ("betmix", "nowm", "Betmix\n(model)"), ("bet", "nowm", "Bet\n(model)")]
    x = np.arange(len(groups))
    w = 0.35
    for offset, dedup_val, label, col in [
        (-w / 2, "True", "Dedup ON", BLUE),
        (w / 2, "False", "Dedup OFF", RED),
    ]:
        vals = []
        for det, src, _ in groups:
            sub = [
                float(r["fpr"]) * 100 for r in kgw_rows
                if r["source"] == src and r["detector"] == det
                and r["dedup"] == dedup_val and float(r["alpha"]) == 0.01
            ]
            vals.append(float(np.mean(sub)))
        bars = ax1.bar(x + offset, vals, width=w, color=col, label=label, alpha=0.92)
        for bar, v in zip(bars, vals):
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.03, f"{v:.2f}%",
                     ha="center", va="bottom", fontsize=7.5)
    ax1.axhline(1.0, ls="--", c="k", lw=1.0, label="Nominal α = 1%")
    ax1.set_xticks(x)
    ax1.set_xticklabels([g[2] for g in groups])
    ax1.set_ylabel("Mean FPR over 20 fixed keys (%)")
    ax1.set_title("A. KGW bigram deduplication (20 keys, α = 1%)")
    ax1.set_ylim(0, 1.45)
    ax1.legend(loc="upper right", frameon=False)

    # Panel B: SynthID n2 vs n5 on 2,000 humans (key 0, alpha=1%)
    sid_groups = [
        ("synthid_m30_n2", "betmix", "n2\nBetmix"),
        ("synthid_m30_n2", "avg", "n2\nAvg"),
        ("synthid_m30_n2", "fixed_binomial", "n2\nFixed bin."),
        ("synthid_m30_n5", "betmix", "n5\nBetmix"),
        ("synthid_m30_n5", "avg", "n5\nAvg"),
        ("synthid_m30_n5", "fixed_binomial", "n5\nFixed bin."),
    ]
    x2 = np.arange(len(sid_groups))
    for offset, dedup_val, label, col in [
        (-w / 2, "True", "Dedup ON", BLUE),
        (w / 2, "False", "Dedup OFF", RED),
    ]:
        vals = []
        for exp_id, det, _ in sid_groups:
            matches = [
                r for r in sid_rows
                if r["experiment_id"] == exp_id and r["cohort"] == "human_all"
                and r["detector"] == det and r["dedup"] == dedup_val
                and float(r["alpha"]) == 0.01
            ]
            vals.append(float(matches[0]["fpr"]) * 100)
        bars = ax2.bar(x2 + offset, vals, width=w, color=col, label=label, alpha=0.92)
        for bar, v in zip(bars, vals):
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.04, f"{v:.2f}%",
                     ha="center", va="bottom", fontsize=7)
    ax2.axvline(2.5, ls=":", c=GRAY, lw=0.9)
    ax2.axhline(1.0, ls="--", c="k", lw=1.0, label="Nominal α = 1%")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([g[2] for g in sid_groups])
    ax2.set_ylabel("FPR on 2,000 humans, key 0 (%)")
    ax2.set_title("B. SynthID n-gram deduplication: n2 vs n5 (key 0, α = 1%)")
    ax2.set_ylim(0, 2.15)
    ax2.legend(loc="upper right", frameon=False)

    fig.tight_layout()
    save(fig, "fig2_dedup_ablation")


def fig3_h3_family_ordering() -> None:
    """H2 & H3: Raw-token detection curves across KGW, SynthID n5, and SynthID n2."""
    kgw_clean = read_csv(ROOT / "results/h3/deployment/inputs/kgw_g025_clean.csv")
    kgw_100 = read_csv(ROOT / "results/h3/deployment/inputs/kgw_g025_nested_100.csv")
    kgw_adap = read_csv(ROOT / "results/h3/deployment/inputs/kgw_g025_adaptive_proxy.csv")
    sid_all = read_csv(ROOT / "results/h3/attacks/synthid_deepseek_official/full/power_curve.csv")

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.7), sharey=True)

    def plot_curve(ax, rows, det, color, ls, label, marker=None):
        pts = sorted(
            [(int(r["raw_token_budget"]), float(r["rate"])) for r in rows
             if r["detector"] == det and float(r["alpha"]) == 0.01],
            key=lambda p: p[0],
        )
        if not pts:
            return
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, linestyle=ls,
                linewidth=1.8, marker=marker, markersize=3.5, label=label)

    # Panel A: KGW
    ax = axes[0]
    plot_curve(ax, kgw_clean, "betmix", BLUE, "-", "Betmix (clean)")
    plot_curve(ax, kgw_clean, "avg", ORANGE, "--", "Avg (clean)")
    plot_curve(ax, kgw_100, "betmix", BLUE, "-", "Betmix (ctrl 100%)", marker="o")
    plot_curve(ax, kgw_100, "avg", ORANGE, "--", "Avg (ctrl 100%)", marker="s")
    plot_curve(ax, kgw_adap, "betmix", GREEN, "-", "Betmix (adaptive)", marker="^")
    plot_curve(ax, kgw_adap, "avg", RED, "--", "Avg (adaptive)", marker="v")
    ax.axhline(0.9, ls=":", c=GRAY, lw=1.0)
    ax.set_title("A. KGW (Betmix earlier than Avg)")
    ax.set_xlabel("Raw continuation tokens read")
    ax.set_ylabel("Detection rate (nominal α = 1%, key 0)")
    ax.set_xlim(0, 610)
    ax.set_ylim(0, 1.03)
    ax.grid(alpha=0.2)
    ax.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=7.5)

    # Panel B: SynthID n5
    ax = axes[1]
    n5_clean = [r for r in sid_all if r["experiment_id"] == "synthid_m30_n5" and r["cohort"] == "wm"]
    n5_100 = [r for r in sid_all if r["experiment_id"] == "synthid_m30_n5" and r["attack_type"] == "nested_100"]
    n5_adap = [r for r in sid_all if r["experiment_id"] == "synthid_m30_n5" and r["attack_type"] == "adaptive_proxy"]
    plot_curve(ax, n5_clean, "betmix", BLUE, "-", "Betmix (clean)")
    plot_curve(ax, n5_clean, "avg", ORANGE, "--", "Avg (clean)")
    plot_curve(ax, n5_100, "betmix", BLUE, "-", "Betmix (ctrl 100%)", marker="o")
    plot_curve(ax, n5_100, "avg", ORANGE, "--", "Avg (ctrl 100%)", marker="s")
    plot_curve(ax, n5_adap, "betmix", GREEN, "-", "Betmix (adaptive)", marker="^")
    plot_curve(ax, n5_adap, "avg", RED, "--", "Avg (adaptive)", marker="v")
    ax.axhline(0.9, ls=":", c=GRAY, lw=1.0)
    ax.set_title("B. SynthID n5 (Avg earlier on all conditions)")
    ax.set_xlabel("Raw continuation tokens read")
    ax.set_xlim(0, 610)
    ax.grid(alpha=0.2)
    ax.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=7.5)

    # Panel C: SynthID n2
    ax = axes[2]
    n2_clean = [r for r in sid_all if r["experiment_id"] == "synthid_m30_n2" and r["cohort"] == "wm"]
    n2_100 = [r for r in sid_all if r["experiment_id"] == "synthid_m30_n2" and r["attack_type"] == "nested_100"]
    n2_adap = [r for r in sid_all if r["experiment_id"] == "synthid_m30_n2" and r["attack_type"] == "adaptive_proxy"]
    plot_curve(ax, n2_clean, "betmix", BLUE, "-", "Betmix (clean)")
    plot_curve(ax, n2_clean, "avg", ORANGE, "--", "Avg (clean)")
    plot_curve(ax, n2_100, "betmix", BLUE, "-", "Betmix (ctrl 100%)", marker="o")
    plot_curve(ax, n2_100, "avg", ORANGE, "--", "Avg (ctrl 100%)", marker="s")
    plot_curve(ax, n2_adap, "betmix", GREEN, "-", "Betmix (adaptive)", marker="^")
    plot_curve(ax, n2_adap, "avg", RED, "--", "Avg (adaptive)", marker="v")
    ax.axhline(0.9, ls=":", c=GRAY, lw=1.0)
    ax.set_title("C. SynthID n2 (Avg earlier on all conditions)")
    ax.set_xlabel("Raw continuation tokens read")
    ax.set_xlim(0, 610)
    ax.grid(alpha=0.2)
    ax.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=7.5)

    fig.tight_layout()
    save(fig, "fig3_h3_family_ordering")


def fig4_signal_retention_deployment() -> None:
    """Signal Retention R (descriptive) and nominal L*_raw deployment budgets."""
    sr_rows = read_csv(ROOT / "results/signal_retention_summary.csv")
    dep_rows = read_csv(ROOT / "results/deployment_table.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 3.8), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # Panel A: Signal Retention R
    attacks = [("nested_25", "Ctrl 25%"), ("nested_50", "Ctrl 50%"),
               ("nested_100", "Ctrl 100%"), ("adaptive_proxy", "Adaptive")]
    x = np.arange(len(attacks))
    series = [
        ("kgw_g025", "KGW (OpenAI attacker)", BLUE, "o"),
        ("synthid_m30_n2", "SynthID n2 (DeepSeek attacker)", GREEN, "s"),
        ("synthid_m30_n5", "SynthID n5 (DeepSeek attacker)", RED, "^"),
    ]
    for exp_id, label, col, marker in series:
        xs, ys, lo, hi = [], [], [], []
        for idx, (atk, _) in enumerate(attacks):
            matches = [r for r in sr_rows if r["experiment_id"] == exp_id and r["attack_type"] == atk]
            if not matches:
                continue
            r = matches[0]
            y = float(r["mean_signal_retention"])
            xs.append(idx)
            ys.append(y)
            lo.append(max(0.0, y - float(r["ci_lo"])))
            hi.append(max(0.0, float(r["ci_hi"]) - y))
        ax1.errorbar(xs, ys, yerr=[lo, hi], color=col, marker=marker, markersize=5,
                     capsize=3, linewidth=1.8, label=label)
    ax1.set_xticks(x)
    ax1.set_xticklabels([a[1] for a in attacks])
    ax1.set_ylabel("Signal Retention R (paired mean ± 95% CI)")
    ax1.set_title("A. Descriptive Signal Retention R (different cloud attackers)")
    ax1.set_ylim(0, 1.0)
    ax1.grid(alpha=0.2)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=7.5)

    # Panel B: Nominal L*_raw at alpha=1%, target=90%
    conditions = [
        ("kgw_g025", "clean", "KGW\nclean"),
        ("kgw_g025", "nested_100", "KGW\nctrl 100%"),
        ("kgw_g025", "adaptive_proxy", "KGW\nadaptive"),
        ("synthid_m30_n2", "clean", "n2\nclean"),
        ("synthid_m30_n2", "nested_100", "n2\nctrl 100%"),
        ("synthid_m30_n2", "adaptive_proxy", "n2\nadaptive"),
        ("synthid_m30_n5", "clean", "n5\nclean"),
        ("synthid_m30_n5", "nested_100", "n5\nctrl 100%"),
        ("synthid_m30_n5", "adaptive_proxy", "n5\nadaptive"),
    ]
    x2 = np.arange(len(conditions))
    w = 0.36
    for offset, det, label, col in [
        (-w / 2, "betmix", "Betmix", BLUE),
        (w / 2, "avg", "Avg e-process", ORANGE),
    ]:
        heights, labels_txt, censored = [], [], []
        for exp_id, atk, _ in conditions:
            matches = [
                r for r in dep_rows
                if r["experiment_id"] == exp_id and r["attack_type"] == atk
                and r["detector"] == det and float(r["alpha"]) == 0.01
            ]
            raw_val = matches[0]["L_star_raw"]
            if raw_val.startswith(">"):
                heights.append(640)
                labels_txt.append(">600")
                censored.append(True)
            else:
                heights.append(int(raw_val))
                labels_txt.append(raw_val)
                censored.append(False)
        bars = ax2.bar(x2 + offset, heights, width=w, color=col, label=label, alpha=0.92)
        for bar, h, txt, is_cens in zip(bars, heights, labels_txt, censored):
            if is_cens:
                bar.set_hatch("//")
                bar.set_edgecolor("k")
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 10, txt,
                     ha="center", va="bottom", fontsize=7,
                     fontweight="bold" if is_cens else "normal")

    ax2.axhline(600, ls="--", c=GRAY, lw=1.0, label="600-token horizon")
    ax2.axvline(2.5, ls=":", c=GRAY, lw=0.9)
    ax2.axvline(5.5, ls=":", c=GRAY, lw=0.9)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([c[2] for c in conditions], fontsize=7.5)
    ax2.set_ylabel("Nominal L*_raw for 90% detection (tokens)")
    ax2.set_title("B. Nominal deployment budget L*_raw (α = 1%, nominal_unfitted)")
    ax2.set_ylim(0, 720)
    ax2.legend(loc="upper left", frameon=False, fontsize=7.5)

    fig.tight_layout()
    save(fig, "fig4_signal_retention_deployment")


def main() -> None:
    fig1_calibration_peeking()
    fig2_dedup_ablation()
    fig3_h3_family_ordering()
    fig4_signal_retention_deployment()


if __name__ == "__main__":
    main()
