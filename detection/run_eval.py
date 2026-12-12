"""
C4 / C6 / C10 numbers straight from flags_*.jsonl (numpy only, no torch).

  python detection/run_eval.py --null data/flags_human.jsonl \
                                --wm   data/flags_wm.jsonl \
                                --attacked data/flags_attacked_wm.jsonl \
                                --out results/

Produces, in --out:

  fpr.csv           C4: false positive rate of every detector on null texts,
                    dedup on/off, with a Wilson 95% interval (alpha in {0.10,0.05,0.01})
  power_curve.csv   C6: rejection rate vs token count, fixed-length z vs e-processes
  stopping.csv      C6: quantiles of the e-process stopping time (in tokens)
  stops.csv         C6: the same, one line per document (feeds the fig-4 histogram)
  alpha_match.csv   C6: same comparison after matching the ACTUAL false positive rate
                    (the fixed z threshold is calibrated on the null texts, one look at n=600)
  attack.csv        C10: rejection rate by attack_frac x token count, plus L* = the smallest
                    n reaching 90%, or "unreliable", and the raw green ratio
  power_curve_raw.csv  the same power question on the RAW continuation-token clock;
                    every row states the raw budget and the deduplicated position count
  stopping_raw.csv     raw-token stopping-time quantiles, with the position count
  stops_raw.csv        per-document raw-token stop positions, keyed by doc_id
  attack_raw.csv       the attack table on the RAW continuation-token clock

Everything is a plain csv so the plots are somebody else's five lines of matplotlib.
Curves are cached per (file, dedup) because the OG e-process is the expensive part.
"""
import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eprocess as ep  # noqa: E402

ALL_METHODS = ["nonadapt", "wadapt", "og", "avg", "bet", "betmix"]
LENGTHS = (25, 50, 75, 100, 150, 200, 300, 400, 500, 600)
ALPHAS = (0.10, 0.05, 0.01)
QUANTILES = (10, 25, 50, 75, 90)
DEFAULT_ALPHA = 0.01
TARGET_RATE = 0.9
# The raw-token tables are always computed with deduplication on; the column says so
# instead of leaving the reader to assume it (docs/contracts/data_schema.md §6).
DEDUP_TAG = "dedup"


# --------------------------------------------------------------------------- #
def load(path):
    recs = [json.loads(line) for line in open(path, encoding="utf-8")]
    recs = [r for r in recs if r.get("valid", True)]
    print(f"  {path}: {len(recs)} texts")
    return recs


def pad(M, T):
    """Pad each curve with its last value so all documents have length T.

    Padding is the right thing for "did it reject by time t" questions: a text with fewer
    than t tokens cannot gather more evidence after its last token.
    """
    T = max(T, max(len(m) for m in M))
    return np.array([np.concatenate([m, np.full(T - len(m), m[-1])])[:T] for m in M])


def kept_counts(recs, dedup=True, T=600):
    """Cumulative number of scored positions after reading each raw token.

    A scored position is not a raw token. ``raw_offset`` tokens are read before the first
    scored position (SynthID-Text: ``ngram_len - 1`` context tokens), and a repeated n-gram
    (dedup on) or a burned warmup position adds to the reading budget without adding
    evidence. The raw index of scored position ``j`` is therefore ``raw_offset + j``;
    ignoring the offset makes the same budget mean two different clocks. ``T`` is the raw
    horizon, and positions past it are not read.
    """
    if T < 1:
        raise ValueError("raw horizon must be positive")
    rows = []
    for record in recs:
        mask = np.asarray(record.get("dedup_mask", record.get("first_occurrence")), dtype=bool)
        offset = int(record.get("raw_offset", 0))
        if offset < 0:
            raise ValueError("raw_offset must be nonnegative")
        scored = mask if dedup else np.ones(mask.size, dtype=bool)
        positions = np.arange(mask.size) + offset
        counts = np.zeros(T, dtype=np.int64)
        counts[positions[scored & (positions < T)]] = 1     # positions increase strictly
        rows.append(np.cumsum(counts))
    return np.array(rows)


def raw_prefix(curve, cumulative, budget):
    """Value of a dedup-index running maximum at a RAW token budget.

    Reads with no scored position yet return the initial e-value 1.
    """
    curve, cumulative = np.asarray(curve), np.asarray(cumulative)
    indices = cumulative[:, budget - 1] - 1
    out = np.ones(curve.shape[0])
    valid = indices >= 0
    out[valid] = curve[np.arange(curve.shape[0])[valid], indices[valid]]
    return out


def raw_stops(curve, cumulative, alpha):
    """First RAW token position whose running-max evidence crosses 1/alpha."""
    curve, cumulative = np.asarray(curve), np.asarray(cumulative)
    crossed = curve >= 1.0 / alpha
    stops = []
    for row in range(curve.shape[0]):
        hits = np.flatnonzero(crossed[row])
        if hits.size == 0:
            stops.append(-1)
            continue
        kept = hits[0] + 1
        position = int(np.searchsorted(cumulative[row], kept, side="left")) + 1
        stops.append(position if position <= cumulative.shape[1] else -1)
    return np.array(stops)


def curves(recs, methods=ALL_METHODS, dedup=True, T=600):
    """M_t for every e-process, plus the running z statistic (raw tokens and deduped)."""
    out = {m: [] for m in methods}
    z_all, z_ded = [], []
    for r in recs:
        # The shared schema names these `scores`/`dedup_mask`; the KGW extractor also writes
        # the legacy `flags`/`first_occurrence` aliases. Read both so one record works here.
        flags = np.asarray(r["scores"] if "scores" in r else r["flags"], dtype=np.float64)
        mask = r["dedup_mask"] if "dedup_mask" in r else r["first_occurrence"]
        keep = np.asarray(mask, dtype=bool)
        f = flags[keep] if dedup else flags
        doc = r["doc_id"] if "doc_id" in r else r["id"]
        p = ep.pvalues(f, mode="rand", seed=ep.doc_seed(doc))      # one draw per text
        if "nonadapt" in methods:
            out["nonadapt"].append(ep.eprocess_nonadaptive(p))
        if "wadapt" in methods:
            out["wadapt"].append(ep.eprocess_weight_adaptive(p))
        if "og" in methods:
            out["og"].append(ep.eprocess_og(p))
        if "avg" in methods:
            out["avg"].append(ep.eprocess_average(p))
        if "bet" in methods:
            out["bet"].append(ep.eprocess_bet(f))
        if "betmix" in methods:
            out["betmix"].append(ep.eprocess_bet_mix(f))
        z_all.append(ep.z_curve(flags))
        z_ded.append(ep.z_curve(f))
    res = {k: pad(v, T) for k, v in out.items()}
    res["z"] = pad(z_all, T)
    res["z_dedup"] = pad(z_ded, T)
    return res


class CurveCache:
    """One computation per (file, dedup); every table reuses it."""

    def __init__(self, methods):
        self.methods = methods
        self.cache = {}
        self.kept = {}

    def get(self, path, recs, dedup=True):
        key = (path, dedup)
        if key not in self.cache:
            self.cache[key] = curves(recs, self.methods, dedup)
            self.kept[key] = kept_counts(recs, dedup)
        return self.cache[key]

    def cumulative(self, path, recs, dedup=True):
        self.get(path, recs, dedup)
        return self.kept[(path, dedup)]


def by(M):
    """Running maximum: "did it reject by time t" is a question about max_{s<=t} M_s.

    An e-process is not monotone (the betting and adaptive versions can go down when a token is
    red), so comparing M_t itself would make the detection rate fall as t grows. Ville's
    inequality is about sup_t M_t, so the running maximum is the right statistic.
    """
    return np.maximum.accumulate(np.asarray(M), axis=1)


def wilson(k, n, z=1.96):
    """95% interval for a binomial proportion. Use the upper bound, not the point estimate."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def l_star(budgets, tprs, target=TARGET_RATE):
    """First tested budget reaching ``target``; never interpolated, never extrapolated."""
    return next((n for n, tpr in zip(budgets, tprs) if tpr >= target), "unreliable")


def green_ratio(recs):
    """Mean share of green/sampled positions, the attack-strength control column."""
    return round(float(np.mean([np.mean(r["flags"]) for r in recs])), 4)


def fixed_z_tprs(c, budgets):
    """One-shot fixed-z detection rate at each budget, against the nominal threshold."""
    threshold = ep.z_threshold(DEFAULT_ALPHA)
    return [float(np.mean(c["z"][:, n - 1] > threshold)) for n in budgets]


def mean_positions(cumulative, budget):
    """Mean deduplicated position count a reader has consumed at a raw budget."""
    return round(float(np.mean(cumulative[:, budget - 1])), 4)


def write_csv(path, header, rows):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(",".join(header) + "\n")
        for r in rows:
            fh.write(",".join(str(x) for x in r) + "\n")
    print(f"  wrote {path} ({len(rows)} rows)")


# --------------------------------------------------------------------------- #
def table_fpr(files, cc, out_dir):
    rows = []
    for path, recs in files:
        for dedup in (True, False):
            c = cc.get(path, recs, dedup)
            tag = "dedup" if dedup else "raw"
            for m in cc.methods:
                for a in ALPHAS:
                    k = int((c[m].max(1) >= 1.0 / a).sum())
                    lo, hi = wilson(k, len(recs))
                    rows.append([os.path.basename(path), tag, "eprocess_" + m, a,
                                 k, len(recs), round(k / len(recs), 4), round(lo, 4), round(hi, 4)])
            for zname in ("z", "z_dedup"):
                for a in ALPHAS:
                    k = int((c[zname].max(1) > ep.z_threshold(a)).sum())
                    lo, hi = wilson(k, len(recs))
                    rows.append([os.path.basename(path), tag, "peeking_" + zname, a,
                                 k, len(recs), round(k / len(recs), 4), round(lo, 4), round(hi, 4)])
            for n in LENGTHS:                       # valid only at this single length
                for a in ALPHAS:
                    k = int((c["z"][:, n - 1] > ep.z_threshold(a)).sum())
                    lo, hi = wilson(k, len(recs))
                    rows.append([os.path.basename(path), tag, f"fixed_z_n{n}", a,
                                 k, len(recs), round(k / len(recs), 4), round(lo, 4), round(hi, 4)])
    write_csv(os.path.join(out_dir, "fpr.csv"),
              ["file", "dedup", "detector", "alpha", "k", "N", "fpr", "ci_lo", "ci_hi"], rows)


def table_power(files, cc, out_dir):
    rows, stops_rows, per_doc = [], [], []
    for path, recs in files:
        c = cc.get(path, recs, True)
        for m in cc.methods:
            M = c[m]
            for n in LENGTHS:
                rows.append([os.path.basename(path), "eprocess_" + m, n,
                             round(float(np.mean(by(M)[:, n - 1] >= 1.0 / DEFAULT_ALPHA)), 4)])
            for rec, x in zip(recs, M):          # per-document stop time -> fig 4 (histogram)
                st = ep.first_cross(x, DEFAULT_ALPHA)
                per_doc.append([os.path.basename(path), "eprocess_" + m, rec["id"],
                                -1 if st is None else st, len(rec["flags"])])
            got = [s for s in (ep.first_cross(x, DEFAULT_ALPHA) for x in M) if s is not None]
            for q in QUANTILES:
                stops_rows.append([os.path.basename(path), "eprocess_" + m, f"p{q}",
                                   int(np.percentile(got, q)) if got else -1])
            stops_rows.append([os.path.basename(path), "eprocess_" + m, "p_no_stop",
                               round(1 - len(got) / len(M), 4)])
        for n, tpr in zip(LENGTHS, fixed_z_tprs(c, LENGTHS)):
            rows.append([os.path.basename(path), "fixed_z", n, round(tpr, 4)])
        rows.append([os.path.basename(path), "peeking_z", 600,
                     round(float(np.mean((c["z"] > ep.z_threshold(DEFAULT_ALPHA)).any(1))), 4)])
    write_csv(os.path.join(out_dir, "power_curve.csv"), ["file", "detector", "n", "tpr"], rows)
    write_csv(os.path.join(out_dir, "stopping.csv"),
              ["file", "detector", "quantile", "value"], stops_rows)
    write_csv(os.path.join(out_dir, "stops.csv"),
              ["file", "detector", "id", "stop", "n_tokens"], per_doc)


def table_power_raw(files, cc, out_dir):
    """Power and stopping on the raw continuation-token clock.

    Detection curves are computed once on the deduplicated sequence, then re-indexed at
    every raw budget. This reports exactly what a reader could prove after reading the
    first ``n`` tokens, without mixing dedup positions and raw positions. Every row states
    the raw budget *and* the deduplicated position count it consumes, so one number can
    never be read on two clocks (docs/contracts/data_schema.md §6); rows are keyed by
    ``doc_id``.
    """
    rows, stops_rows, per_doc = [], [], []
    for path, recs in files:
        name = os.path.basename(path)
        c = cc.get(path, recs, True)
        cumulative = cc.cumulative(path, recs, True)

        def quantiles(detector, stops):
            got = [int(s) for s in stops if s >= 1]
            for q in QUANTILES:
                budget = int(np.percentile(got, q)) if got else -1
                stops_rows.append([name, DEDUP_TAG, detector, f"p{q}", budget,
                                   mean_positions(cumulative, budget) if budget >= 1 else ""])
            stops_rows.append([name, DEDUP_TAG, detector, "p_no_stop",
                               round(1 - len(got) / len(stops), 4),
                               mean_positions(cumulative, cumulative.shape[1])])

        def documents(detector, stops):
            for index, (rec, stop) in enumerate(zip(recs, stops)):
                per_doc.append([name, DEDUP_TAG, detector, rec.get("doc_id", rec["id"]),
                                int(stop), len(rec["flags"]), int(cumulative[index, -1])])

        for method in cc.methods:
            curve = by(c[method])
            for n in LENGTHS:
                tpr = float(np.mean(raw_prefix(curve, cumulative, n) >= 1.0 / DEFAULT_ALPHA))
                rows.append([name, DEDUP_TAG, "eprocess_" + method, n,
                             mean_positions(cumulative, n), round(tpr, 4)])
            stops = raw_stops(curve, cumulative, DEFAULT_ALPHA)
            documents("eprocess_" + method, stops)
            quantiles("eprocess_" + method, stops)
        raw_z = [float(np.mean(raw_prefix(by(c["z"]), cumulative, n) > ep.z_threshold(DEFAULT_ALPHA)))
                 for n in LENGTHS]
        for n, tpr in zip(LENGTHS, raw_z):
            rows.append([name, DEDUP_TAG, "fixed_z", n, mean_positions(cumulative, n), round(tpr, 4)])
        peeking = c["z"] > ep.z_threshold(DEFAULT_ALPHA)
        peeking_stops = np.where(peeking.any(1), peeking.argmax(1) + 1, -1)
        rows.append([name, DEDUP_TAG, "peeking_z", 600,
                     mean_positions(cumulative, 600), round(float(np.mean(peeking.any(1))), 4)])
        documents("peeking_z", peeking_stops)
        quantiles("peeking_z", peeking_stops)
    write_csv(os.path.join(out_dir, "power_curve_raw.csv"),
              ["file", "dedup", "detector", "raw_token_budget", "mean_scored_positions", "tpr"], rows)
    write_csv(os.path.join(out_dir, "stopping_raw.csv"),
              ["file", "dedup", "detector", "quantile", "value", "scored_positions"], stops_rows)
    write_csv(os.path.join(out_dir, "stops_raw.csv"),
              ["file", "dedup", "detector", "doc_id", "stop_raw", "raw_len", "scored_positions"],
              per_doc)


def table_attack_raw(files, cc, out_dir):
    """Attack-strength table on the raw continuation-token clock.

    Same rows as :func:`table_attack`, read at a raw budget instead of a dedup position,
    so every row states both the budget and the deduplicated position count it consumes.
    """
    rows = []
    for path, recs in files:
        name = os.path.basename(path)
        for frac in sorted({r.get("attack_frac", 0.0) for r in recs}):
            sub = [r for r in recs if r.get("attack_frac", 0.0) == frac]
            if not sub:
                continue
            c = curves(sub, cc.methods, True)
            cumulative = kept_counts(sub, True)
            green = green_ratio(sub)
            for method in [x for x in ("avg", "bet", "betmix") if x in cc.methods]:
                tprs = [float(np.mean(raw_prefix(by(c[method]), cumulative, n) >= 1.0 / DEFAULT_ALPHA))
                        for n in LENGTHS]
                for n, tpr in zip(LENGTHS, tprs):
                    rows.append([name, DEDUP_TAG, frac, "eprocess_" + method, n,
                                 mean_positions(cumulative, n), round(tpr, 4)])
                rows.append([name, DEDUP_TAG, frac, "eprocess_" + method, "L*", "",
                             l_star(LENGTHS, tprs)])
                rows.append([name, DEDUP_TAG, frac, "eprocess_" + method, "green_ratio", "", green])
            for n, tpr in zip(LENGTHS, (float(np.mean(raw_prefix(by(c["z"]), cumulative, n)
                                                    > ep.z_threshold(DEFAULT_ALPHA)))
                                        for n in LENGTHS)):
                rows.append([name, DEDUP_TAG, frac, "fixed_z", n,
                             mean_positions(cumulative, n), round(tpr, 4)])
    write_csv(os.path.join(out_dir, "attack_raw.csv"),
              ["file", "dedup", "attack_frac", "detector", "raw_token_budget",
               "mean_scored_positions", "tpr"], rows)


def table_alpha_match(null_files, wm_files, cc, out_dir):
    """Same ACTUAL false positive rate for both detectors, then compare power at n=600.

    The fixed-length z-test has no scale-free threshold, but its threshold can be
    calibrated on the null texts: take the (1 - fpr) quantile of z_600 on human text.
    This is the fair comparison TA asked for; report both this and the nominal-alpha one.
    """
    rows = []
    for m in [x for x in ("avg", "bet", "betmix") if x in cc.methods]:
        nulls = null_files[0][1]
        cnull = cc.get(null_files[0][0], nulls, True)
        fpr = float(np.mean(cnull[m].max(1) >= 1.0 / DEFAULT_ALPHA))
        thr = float(np.quantile(cnull["z"][:, -1], 1 - max(fpr, 1e-3)))
        for path, recs in wm_files:
            c = cc.get(path, recs, True)
            rows.append([os.path.basename(path), "eprocess_" + m, round(fpr, 4), round(thr, 4),
                         round(float(np.mean(c[m].max(1) >= 1.0 / DEFAULT_ALPHA)), 4),
                         round(float(np.mean(c["z"][:, -1] > thr)), 4)])
        print(f"  alpha-matched on {m}: actual FPR {fpr:.4f}, z threshold {thr:.3f}")
    write_csv(os.path.join(out_dir, "alpha_match.csv"),
              ["file", "eprocess", "actual_fpr", "z_threshold", "tpr_eprocess", "tpr_z_fixed"],
              rows)


def table_attack(files, cc, out_dir):
    rows = []
    for path, recs in files:
        name = os.path.basename(path)
        for frac in sorted({r.get("attack_frac", 0.0) for r in recs}):
            sub = [r for r in recs if r.get("attack_frac", 0.0) == frac]
            if not sub:
                continue
            c = curves(sub, cc.methods, True)
            green = green_ratio(sub)
            for m in [x for x in ("avg", "bet", "betmix") if x in cc.methods]:
                tprs = [float(np.mean(by(c[m])[:, n - 1] >= 1.0 / DEFAULT_ALPHA)) for n in LENGTHS]
                for n, tpr in zip(LENGTHS, tprs):
                    rows.append([name, frac, "eprocess_" + m, n, round(tpr, 4)])
                rows.append([name, frac, "eprocess_" + m, "L*", l_star(LENGTHS, tprs)])
                rows.append([name, frac, "eprocess_" + m, "green_ratio", green])
            for n, tpr in zip(LENGTHS, fixed_z_tprs(c, LENGTHS)):
                rows.append([name, frac, "fixed_z", n, round(tpr, 4)])
    write_csv(os.path.join(out_dir, "attack.csv"),
              ["file", "attack_frac", "detector", "n", "tpr"], rows)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--null", nargs="+", default=None, help="flags_*.jsonl of null texts")
    ap.add_argument("--wm", nargs="+", default=None, help="flags_*.jsonl of watermarked texts")
    ap.add_argument("--attacked", nargs="+", default=None, help="flags of attacked texts")
    ap.add_argument("--out", default="results")
    ap.add_argument("--only", default=None,
                    help="comma list of tables: fpr,power,raw,match,attack,attack_raw")
    ap.add_argument("--methods", default=",".join(ALL_METHODS),
                    help="subset of nonadapt,wadapt,og,avg,bet (drop og/avg to go ~5x faster)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    only = set(args.only.split(",")) if args.only else {"fpr", "power", "raw", "match", "attack", "attack_raw"}
    methods = [m for m in args.methods.split(",") if m]
    cc = CurveCache(methods)

    null_files = [(p, load(p)) for p in (args.null or [])]
    wm_files = [(p, load(p)) for p in (args.wm or [])]
    att_files = [(p, load(p)) for p in (args.attacked or [])]

    if "fpr" in only and null_files:
        print("C4: false positive rate on null texts")
        table_fpr(null_files, cc, args.out)
    if "power" in only and wm_files:
        print("C6: power vs token count, stopping times")
        table_power(wm_files, cc, args.out)
    if "raw" in only and wm_files:
        print("C6: raw-token power and stopping times")
        table_power_raw(wm_files, cc, args.out)
    if "match" in only and null_files and wm_files:
        print("C6: matched actual FPR")
        table_alpha_match(null_files, wm_files, cc, args.out)
    if "attack" in only and att_files:
        print("C10: attacked texts")
        table_attack(att_files, cc, args.out)
    if "attack_raw" in only and att_files:
        print("C10: attacked texts on the raw-token clock")
        table_attack_raw(att_files, cc, args.out)


if __name__ == "__main__":
    main()
