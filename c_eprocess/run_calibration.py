"""Task 1 KGW calibration runner. See docs/task1_calibration.md for the full workflow.

Optional flag extraction uses the existing CPU KGW implementation. Evaluation reuses
run_eval.curves; e-processes see only the declared raw-token prefix before deduplication.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "c_eprocess"))
from data_contract import (doc_id, fingerprint, kgw_signature, read_jsonl, sha256_file,
                           token_ids, unique_documents, validate_nowm_controls, write_json)
from calibration import cluster_bootstrap, heldout_match
import run_eval as evaluation


def read_keys(path):
    keys = json.loads(Path(path).read_text())["keys"]
    if not 1 <= len(keys) <= 20:
        raise ValueError(f"{path}: expected 1..20 keys")
    if [k.get("key_id") for k in keys] != list(range(len(keys))):
        raise ValueError(f"{path}: key_id must be contiguous starting at zero")
    hashes = [k.get("hash_key") for k in keys]
    if any(type(k) is not int or k <= 0 for k in hashes) or len(set(hashes)) != len(hashes):
        raise ValueError(f"{path}: hash keys must be unique positive integers")
    return keys


def validate_split(manifest, humans):
    by_id = unique_documents(humans, "human controls")
    split = manifest["human_split"]
    if set(by_id) != set(split):
        bad = sorted(set(by_id) ^ set(split))[0]
        raise ValueError(f"split manifest: document {bad} missing from human data or manifest")
    if set(split.values()) != {"calibration", "test"}:
        raise ValueError("split manifest must contain nonempty calibration and test sets")
    overlap = set(by_id) & set(manifest["prompt_doc_ids"])
    if overlap:
        raise ValueError(f"split manifest: human/prompt overlap {sorted(overlap)[0]}")
    for identity in manifest["baseline_human_ids"]:
        if split.get(identity) != "calibration":
            raise ValueError(f"split manifest: previously examined human {identity} must be in calibration")
    return split


def load_panel(path, originals, key, config, vocab_size):
    """Require a complete, uniquely identified panel and the expected scoring provenance."""
    rows = read_jsonl(path)
    by_id = unique_documents(rows, str(path))
    expected = unique_documents(originals, "source texts")
    if set(by_id) != set(expected):
        bad = sorted(set(by_id) ^ set(expected))[0]
        raise ValueError(f"{path}: incomplete panel; document {bad} differs from source")
    cfg = dict(config, hash_key=key["hash_key"])
    signature = kgw_signature(cfg, vocab_size, key["key_id"])
    ordered = []
    for original in originals:
        identity = doc_id(original)
        row = by_id[identity]
        if (row.get("watermark_family") != "kgw" or row.get("key_id") != key["key_id"]
                or row.get("hash_key") != key["hash_key"] or row.get("null_mean") != 0.25
                or row.get("config_signature") != signature):
            raise ValueError(f"{path}: document {identity}: wrong key/family/configuration")
        seq = token_ids(original, "prompt_ids")[-1:] + token_ids(original, "token_ids")
        if row.get("input_signature") != fingerprint(seq):
            raise ValueError(f"{path}: document {identity}: source token IDs changed")
        if row.get("raw_len") != len(seq) - 1 or row.get("valid", True) is not True:
            raise ValueError(f"{path}: document {identity}: invalid length or excluded record")
        if row.get("scores") != row.get("flags") or row.get("dedup_mask") != row.get("first_occurrence"):
            raise ValueError(f"{path}: document {identity}: legacy/unified score fields disagree")
        ordered.append(row)
    return ordered


def document_statistics(rows, methods, horizon, dedup):
    """Score only real raw prefixes, never pad short documents to a fixed test horizon."""
    prefixes = []
    for row in rows:
        identity = doc_id(row)
        flags, mask = row.get("flags"), row.get("first_occurrence")
        if (not isinstance(flags, list) or not isinstance(mask, list) or len(flags) != len(mask)
                or any(type(x) is not int or x not in (0, 1) for x in flags)
                or any(type(x) is not bool for x in mask) or not any(mask)):
            raise ValueError(f"document {identity}: invalid KGW flags/dedup mask")
        if len(flags) < horizon:
            raise ValueError(f"document {identity}: {len(flags)} raw tokens; fixed horizon requires {horizon}")
        prefixes.append(dict(row, flags=flags[:horizon], first_occurrence=mask[:horizon]))
    curves = evaluation.curves(prefixes, methods=methods, dedup=dedup, T=horizon)
    result = {m: curves[m].max(axis=1) for m in methods}
    result["fixed_z"] = curves["z"][:, horizon - 1]
    result["peeking_z"] = curves["z"].max(axis=1)
    result["kept_positions"] = np.array([sum(r["first_occurrence"]) if dedup else horizon for r in prefixes])
    return result


def cached_statistics(path, rows, methods, horizon, dedup, workers=1):
    signature = fingerprint({"flags": sha256_file(path), "methods": methods, "raw_horizon": horizon,
                             "document_order": [doc_id(row) for row in rows],
                             "dedup": dedup, "run_eval": sha256_file(ROOT / "c_eprocess/run_eval.py"),
                             "eprocess": sha256_file(ROOT / "c_eprocess/eprocess.py"),
                             "data_contract": sha256_file(ROOT / "data_contract.py"),
                             "runner": sha256_file(__file__), "numpy": np.__version__})
    cache = Path(str(path) + f".{'dedup' if dedup else 'raw'}.stats.npz")
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            if str(data["signature"]) == signature:
                return {m: data[m].copy() for m in methods + ["fixed_z", "peeking_z", "kept_positions"]}
    if workers > 1 and len(rows) >= workers * 20:
        size = (len(rows) + workers - 1) // workers
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = [pool.submit(document_statistics, rows[i:i + size], methods, horizon, dedup)
                    for i in range(0, len(rows), size)]
            chunks = [job.result() for job in jobs]
        result = {name: np.concatenate([chunk[name] for chunk in chunks]) for name in chunks[0]}
    else:
        result = document_statistics(rows, methods, horizon, dedup)
    np.savez(cache, signature=signature, **result)
    return result


def write_table(path, rows):
    if not rows:
        raise ValueError(f"{path}: no result rows")
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path}: {len(rows)} rows", flush=True)


def fpr_rows(panel, keys, *, source, dedup, detector, alpha, horizon, n_boot, seed):
    result = cluster_bootstrap(panel, n_boot=n_boot, seed=seed)
    common = {"source": source, "split": "all", "dedup": dedup, "detector": detector,
              "alpha": alpha, "raw_horizon": horizon, "n_documents": len(panel),
              "n_keys": len(keys), "n_boot": n_boot, "bootstrap_seed": seed}
    rows = []
    for j, key in enumerate(keys):
        k = int(panel[:, j].sum())
        lo, hi = evaluation.wilson(k, len(panel))
        rows.append(dict(common, scope="per_key", key_id=key["key_id"], hash_key=key["hash_key"],
                         rejections=k, evaluations=len(panel), fpr=float(result["per_key"][j]),
                         ci_lo=float(result["per_key_ci"][0, j]), ci_hi=float(result["per_key_ci"][1, j]),
                         wilson_lo=lo, wilson_hi=hi, zero_events=k == 0))
    rows.append(dict(common, scope="mean_fixed_keys", key_id="", hash_key="",
                     rejections=int(panel.sum()), evaluations=int(panel.size), fpr=result["mean"],
                     ci_lo=float(result["mean_ci"][0]), ci_hi=float(result["mean_ci"][1]),
                     wilson_lo="", wilson_hi="", zero_events=not panel.any()))
    return rows


def evaluate(args):
    keys = read_keys(args.keys)
    manifest = json.loads(Path(args.manifest).read_text())
    human = read_jsonl(args.human)
    split = validate_split(manifest, human)
    if sha256_file(args.human) != manifest["output_sha256"]["human.jsonl"]:
        raise ValueError(f"{args.human}: hash differs from frozen data manifest")
    config = json.loads(Path(args.wm_config).read_text())
    if config["gamma"] != 0.25:
        raise ValueError("Task 1 KGW runner requires gamma=0.25; other watermark families need their own adapter")
    methods = args.methods.split(",")
    if not methods or len(set(methods)) != len(methods) or set(methods) - set(evaluation.ALL_METHODS):
        raise ValueError(f"unknown or duplicate detector methods: {args.methods}")
    source_data = {"human": (args.human, human)}
    generation = None
    if args.nowm:
        nowm = read_jsonl(args.nowm)
        generation = json.loads(Path(args.nowm_manifest).read_text())
        validate_nowm_controls(nowm, read_jsonl(args.prompts), manifest, generation,
            prompts_sha256=sha256_file(args.prompts), wm_config_sha256=sha256_file(args.wm_config))
        source_data["nowm"] = (args.nowm, nowm)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cal_mask = np.array([split[doc_id(r)] == "calibration" for r in human])
    test_mask = ~cal_mask
    all_fpr, matches, ablations, baseline_comparison = [], [], [], []
    wm_stats = {}
    if args.wm:
        wm = read_jsonl(args.wm)
        if set(unique_documents(wm, "watermarked positives")) & set(split):
            raise ValueError("watermarked generation prompts overlap human controls")
        if keys[0]["hash_key"] != config["hash_key"]:
            raise ValueError("key_id=0 must be the watermark generation key for positive power comparisons")
        wm_path = Path(args.flags_dir) / f"k{keys[0]['hash_key']}" / "wm.jsonl"
        if args.extract:
            extract(args, args.wm, wm_path, keys[0])
        wm_panel = load_panel(wm_path, wm, keys[0], config, args.vocab_size)
        for dedup in (True, False):
            wm_stats[dedup] = cached_statistics(wm_path, wm_panel, methods, args.horizon, dedup, args.workers)
    for source, (source_path, originals) in source_data.items():
        stats_by_mode = {True: [], False: []}
        for key in keys:
            path = Path(args.flags_dir) / f"k{key['hash_key']}" / f"{source}.jsonl"
            if args.extract:
                extract(args, source_path, path, key)
            panel = load_panel(path, originals, key, config, args.vocab_size)
            for dedup in (True, False):
                print(f"scoring {source} key {key['key_id'] + 1}/{len(keys)}, dedup={dedup}", flush=True)
                stats = cached_statistics(path, panel, methods, args.horizon, dedup, args.workers)
                stats_by_mode[dedup].append(stats)
                if source == "human" and key["key_id"] == 0:
                    baseline_mask = np.array([doc_id(r) in set(manifest["baseline_human_ids"]) for r in human])
                    for method in methods:
                        rejected = stats[method] >= 1 / evaluation.DEFAULT_ALPHA
                        old_k, old_n = int(rejected[baseline_mask].sum()), int(baseline_mask.sum())
                        new_k, new_n = int(rejected.sum()), len(rejected)
                        old_ci, new_ci = evaluation.wilson(old_k, old_n), evaluation.wilson(new_k, new_n)
                        old_width, new_width = old_ci[1] - old_ci[0], new_ci[1] - new_ci[0]
                        baseline_comparison.append({"source": source, "key_id": 0, "hash_key": key["hash_key"],
                            "detector": method, "dedup": dedup, "alpha": evaluation.DEFAULT_ALPHA,
                            "raw_horizon": args.horizon, "interval": "pointwise Wilson 95%",
                            "baseline_rejections": old_k, "baseline_n": old_n,
                            "baseline_ci_lo": old_ci[0], "baseline_ci_hi": old_ci[1],
                            "expanded_rejections": new_k, "expanded_n": new_n,
                            "expanded_ci_lo": new_ci[0], "expanded_ci_hi": new_ci[1],
                            "relative_width_reduction": 1 - new_width / old_width})
                if source == "human":
                    for method in methods:
                        fit = heldout_match(stats[method][cal_mask], stats["fixed_z"][cal_mask],
                                            stats[method][test_mask], stats["fixed_z"][test_mask])
                        e_rej, z_rej = fit["test_e_rejections"], fit["test_z_rejections"]
                        e_ci = evaluation.wilson(int(e_rej.sum()), len(e_rej))
                        z_ci = evaluation.wilson(int(z_rej.sum()), len(z_rej))
                        power_e = power_z = ""
                        if key["key_id"] == 0 and dedup in wm_stats:
                            positive = wm_stats[dedup]
                            power_e = float(np.mean(positive[method] >= 1 / evaluation.DEFAULT_ALPHA))
                            power_z = float(np.mean(positive["fixed_z"] > fit["z_threshold"]))
                        matches.append({"key_id": key["key_id"], "hash_key": key["hash_key"],
                            "dedup": dedup, "detector": method, "alpha": evaluation.DEFAULT_ALPHA,
                            "raw_horizon": args.horizon, "n_calibration": int(cal_mask.sum()),
                            "n_test": int(test_mask.sum()), "target_calibration_fpr": fit["target_fpr"],
                            "z_threshold": fit["z_threshold"], "calibration_z_fpr": fit["calibration_z_fpr"],
                            "test_e_rejections": int(e_rej.sum()), "test_e_fpr": float(e_rej.mean()),
                            "test_e_ci_lo": e_ci[0], "test_e_ci_hi": e_ci[1],
                            "test_z_rejections": int(z_rej.sum()), "test_z_fpr": float(z_rej.mean()),
                            "test_z_ci_lo": z_ci[0], "test_z_ci_hi": z_ci[1],
                            "n_wm": len(wm) if power_e != "" else 0,
                            "wm_tpr_e": power_e, "wm_tpr_z": power_z})
        for dedup, stats_list in stats_by_mode.items():
            for method in methods + ["fixed_z", "peeking_z"]:
                for alpha in evaluation.ALPHAS:
                    if method in methods:
                        panel = np.column_stack([s[method] >= 1 / alpha for s in stats_list])
                    else:
                        panel = np.column_stack([s[method] > evaluation.ep.z_threshold(alpha) for s in stats_list])
                    all_fpr.extend(fpr_rows(panel, keys, source=source, dedup=dedup, detector=method,
                                           alpha=alpha, horizon=args.horizon, n_boot=args.n_boot, seed=args.seed))
            for j, key in enumerate(keys):
                for method in methods:
                    positive = wm_stats.get(dedup) if key["key_id"] == 0 else None
                    ablations.append({"source": source, "key_id": key["key_id"], "hash_key": key["hash_key"],
                        "dedup": dedup, "detector": method, "alpha": evaluation.DEFAULT_ALPHA,
                        "raw_horizon": args.horizon, "n_documents": len(originals),
                        "fpr": float(np.mean(stats_list[j][method] >= 1 / evaluation.DEFAULT_ALPHA)),
                        "mean_scored_positions": float(stats_list[j]["kept_positions"].mean()),
                        "wm_tpr": float(np.mean(positive[method] >= 1 / evaluation.DEFAULT_ALPHA))
                                  if positive is not None else ""})
    write_table(out / "fpr_20key_bootstrap.csv", all_fpr)
    write_table(out / "alpha_match_oos.csv", matches)
    write_table(out / "dedup_ablation.csv", ablations)
    write_table(out / "baseline_ci_comparison.csv", baseline_comparison)
    write_json(out / "run_manifest.json", {
        "arguments": vars(args), "keys_sha256": sha256_file(args.keys),
        "split_manifest_sha256": sha256_file(args.manifest),
        "inputs_sha256": {source: sha256_file(path) for source, (path, _) in source_data.items()},
        "watermarked_sha256": sha256_file(args.wm) if args.wm else None,
        "generation_manifest_sha256": sha256_file(args.nowm_manifest) if generation else None,
        "prompts_sha256": sha256_file(args.prompts) if generation else None,
        "code_sha256": {str(p.relative_to(ROOT)): sha256_file(p) for p in (
            Path(__file__).resolve(), ROOT / "c_eprocess/calibration.py", ROOT / "c_eprocess/run_eval.py",
            ROOT / "c_eprocess/eprocess.py", ROOT / "c_eprocess/extract_flags.py", ROOT / "kgw_cpu.py",
            ROOT / "data_contract.py")},
        "numpy_version": np.__version__, "python_version": sys.version,
        "bootstrap_estimand": "document-sampling uncertainty, conditional on these fixed keys",
        "bootstrap_zero_event_note": "Percentile intervals collapse at zero events; per-key Wilson bounds are also reported.",
        "any_key_decision_evaluated": False,
    })


def extract(args, source, destination, key):
    command = [sys.executable, str(ROOT / "c_eprocess/extract_flags.py"), str(source),
               "--out", str(destination), "--hash_key", str(key["hash_key"]),
               "--key_id", str(key["key_id"]), "--wm_config", args.wm_config,
               "--markllm_dir", args.markllm_dir, "--vocab_size", str(args.vocab_size),
               "--batch", str(args.extract_batch)]
    subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--human", default="data/task1/human.jsonl")
    parser.add_argument("--manifest", default="data/task1/manifest.json")
    parser.add_argument("--nowm", help="optional 300 source=nowm model controls")
    parser.add_argument("--nowm_manifest", default="data/task1/nowm_manifest.json")
    parser.add_argument("--prompts", default="data/task1/prompts.jsonl")
    parser.add_argument("--wm", help="optional positives generated with key_id=0")
    parser.add_argument("--keys", default="configs/keys_20.json")
    parser.add_argument("--flags_dir", default="data/task1/flags")
    parser.add_argument("--out", default="results/task1")
    parser.add_argument("--methods", default="betmix,bet", help="subset of run_eval.ALL_METHODS")
    parser.add_argument("--horizon", type=int, default=600, help="common raw-token prefix before dedup")
    parser.add_argument("--n_boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--extract", action="store_true", help="extract/resume KGW flags before evaluating")
    parser.add_argument("--markllm_dir", default="MarkLLM")
    parser.add_argument("--wm_config", default="configs/KGW_g025.json")
    parser.add_argument("--vocab_size", type=int, default=151936)
    parser.add_argument("--extract_batch", type=int, default=2000,
                        help="documents per extraction batch; lower this if memory is limited")
    parser.add_argument("--workers", type=int, default=4, help="CPU processes for independent document scoring")
    args = parser.parse_args()
    if args.horizon < 1 or args.n_boot < 100 or min(args.extract_batch, args.workers) < 1:
        parser.error("--horizon, --extract_batch, --workers must be positive and --n_boot >= 100")
    evaluate(args)


if __name__ == "__main__":
    main()
