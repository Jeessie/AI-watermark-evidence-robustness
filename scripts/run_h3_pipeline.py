"""Reproducible H3 score extraction and evaluation, entirely inside the project.

No model downloads or API calls. Missing attack handoffs are recorded as blockers.

Example: python scripts/run_h3_pipeline.py --keys 0 --workers 10

Use --keys all for the frozen 20-key null panel. Watermarked positives use key 0.
Reviewed outputs are published under results/h3/; this runner writes scratch space
under artifacts/h3/ by default.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# The official DeepSeek rerun supersedes the earlier third-party `flash` handoff for the
# SynthID attack cohorts. Keep the old paths reachable for reproducing archived numbers.
SYNTHID_ATTACK_PATHS = {
    "official": {
        "controlled": "data/attack_final/deepseek_official/attacked_{family}_deepseek_official_wm.jsonl",
        "adaptive": "data/attack_final/deepseek_official/attacked_adaptive_{family}.jsonl",
    },
    "flash": {
        "controlled": "data/attack_final/flash/attacked_{family}_flash_wm.jsonl",
        "adaptive": "data/attacked_adaptive_{family}.jsonl",
    },
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def worker_init():
    import torch
    torch.set_num_threads(1)


def kgw_score_record(row, flags, mask, config, key_id, sequence):
    """Shared schema plus the legacy KGW fields used by run_eval/calibration."""
    from data_contract import doc_id, fingerprint, kgw_signature
    from detection.extract_flags import attack_type

    record = {"doc_id": doc_id(row), "id": row["id"], "source": row.get("source"),
              "watermark_family": "kgw", "experiment_id": "kgw_g025", "key_id": key_id,
              "hash_key": config["hash_key"], "attack_type": attack_type(row), "null_mean": config["gamma"],
              "scores": flags, "flags": flags, "dedup_mask": mask, "first_occurrence": mask,
              "raw_len": len(flags), "raw_offset": 0,
              "config_signature": kgw_signature(config, 151936, key_id),
              "input_signature": fingerprint(sequence)}
    for field in ("attack_frac", "actual_attack_frac", "attack_strength", "passes", "attacker",
                  "orig_id", "valid", "sim", "token_edit_ratio"):
        if field in row:
            record[field] = row[field]
    return record


def extract_job(job):
    from data_contract import doc_id, fingerprint

    family, cohort, path, config_path, key_id, out, limit = job
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    code = [ROOT / "detection/extract_synthid_scores.py", ROOT / "detection/extract_flags.py",
            ROOT / "synthid_cpu.py", ROOT / "kgw_cpu.py", Path(__file__)]
    frozen_keys = ROOT / ("configs/keys_20.json" if family == "kgw" else "configs/SynthID_keys_20.json")
    signature = fingerprint({"source_sha256": digest(path), "config": config, "key_id": key_id,
                             "keys_sha256": digest(frozen_keys), "limit": limit,
                             "protocol_sha256": digest(ROOT / "configs/h3_detector.json"),
                             "code_sha256": {p.name: digest(p) for p in code}})
    out = Path(out)
    meta = out.with_suffix(".meta.json")
    if out.exists() and meta.exists():
        saved = json.loads(meta.read_text(encoding="utf-8"))
        if saved["signature"] == signature and saved["output_sha256"] == digest(out):
            return str(out), saved["documents"], "cached"
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    invalid = sum(row.get("valid", True) is not True for row in rows)
    rows = [row for row in rows if row.get("valid", True) is True]
    if limit:
        rows = rows[:limit]
    if family == "kgw":
        from detection.extract_flags import load_kgw, seq_of, flags_for, first_occurrence
        keys = json.loads(frozen_keys.read_text(encoding="utf-8"))["keys"]
        hash_key = next(k["hash_key"] for k in keys if k["key_id"] == key_id)
        config = dict(config, hash_key=hash_key)
        kgw = load_kgw(str(ROOT / "MarkLLM"), config_path, 151936, "cpu", hash_key)
        # flags_for groups all occurrences by previous token, so each green list is
        # used once. The generation LRU otherwise retains thousands of full randperm
        # storage tensors per worker (a slice retains the underlying allocation).
        from kgw_cpu import patch_kgw_cpu
        patch_kgw_cpu(kgw, cache_size=0)
        sequences = [seq_of(row, None) for row in rows]
        flags = flags_for(kgw, sequences, 151936, "cpu")
        masks = first_occurrence(sequences)
        records = [kgw_score_record(row, f, mask, config, key_id, sequence)
                   for row, f, mask, sequence in zip(rows, flags, masks, sequences)]
    else:
        from detection.extract_synthid_scores import extract_records
        protocol = json.loads((ROOT / "configs/h3_detector.json").read_text(encoding="utf-8"))
        records = extract_records(rows, config, key_id, "clean", decay=protocol["synthid_layer_decay"])
    for record in records:
        record["cohort"] = cohort
    out.parent.mkdir(parents=True, exist_ok=True)
    pending = out.with_suffix(".partial")
    with pending.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, separators=(",", ":")) + "\n")
    pending.replace(out)
    meta.write_text(json.dumps({"signature": signature, "output_sha256": digest(out),
                                "source": str(path), "documents": len(records),
                                "excluded_invalid": invalid}, indent=2), encoding="utf-8")
    return str(out), len(records), "extracted"


def build_jobs(out, keys, families, cohorts, limit=None, *, synthid_attacks="official"):
    if synthid_attacks not in SYNTHID_ATTACK_PATHS:
        raise ValueError(f"unknown synthid attack source: {synthid_attacks!r}")
    common = {"human_calibration": ("null", "data/task1/human_calibration.jsonl"),
              "human_test": ("null", "data/task1/human_test.jsonl"),
              "nowm": ("null", "data/task1/nowm.jsonl")}
    jobs, paths, blockers = [], [], []
    for family in families:
        config = ROOT / ("configs/KGW_g025.json" if family == "kgw" else
                         f"configs/SynthID_m30_{family.removeprefix('synthid_')}.json")
        if family == "kgw":
            sources = dict(common,
                           wm=("wm", "data/wm.jsonl"),
                           controlled=("attacked", "data/attack_final/openai/attacked_kgw_openai_wm.jsonl"),
                           adaptive=("attacked", "data/attacked_adaptive_kgw.jsonl"))
        else:
            attack_paths = SYNTHID_ATTACK_PATHS[synthid_attacks]
            sources = dict(common,
                           wm=("wm", f"data/wm_{family}.jsonl"),
                           controlled=("attacked", attack_paths["controlled"].format(family=family)),
                           adaptive=("attacked", attack_paths["adaptive"].format(family=family)))
        for cohort in cohorts:
            if cohort not in sources:
                blockers.append({"family": family, "cohort": cohort, "missing": "unknown cohort",
                                 "owner": "pipeline"})
                continue
            role, relative = sources[cohort]
            path = ROOT / relative
            if not path.exists():
                owner = ("SynthID generation workstream" if family != "kgw" else
                         "KGW generation workstream") if role == "wm" else (
                         "attack workstreams (Members 4/5)" if role == "attacked" else
                         "calibration workstream (Member 1)")
                blockers.append({"family": family, "cohort": cohort, "missing": relative,
                                 "owner": owner})
                continue
            for key in (keys if role == "null" else [0]):
                suffix = f"_pilot{limit}" if limit else ""
                target = Path(out) / "scores" / f"{family}_k{key:02d}_{cohort}{suffix}.jsonl"
                jobs.append((family, cohort, path, str(config), key, str(target), limit))
                paths.append((role, str(target)))
    return jobs, paths, blockers

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keys", nargs="+", default=["0"], help="key IDs, or all")
    ap.add_argument("--families", nargs="+", choices=("kgw", "synthid_n5", "synthid_n2"),
                    default=["kgw", "synthid_n5", "synthid_n2"])
    ap.add_argument("--cohorts", nargs="+", default=["human_calibration", "human_test", "nowm", "wm", "controlled", "adaptive"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, help="pilot only; full runs leave this unset")
    ap.add_argument("--stage", choices=("scores", "eval", "all"), default="all")
    ap.add_argument("--synthid-attacks", choices=tuple(SYNTHID_ATTACK_PATHS), default="official",
                    help="SynthID attacked inputs: official DeepSeek rerun (default) or archived flash handoff")
    ap.add_argument("--out", default="artifacts/h3")
    args = ap.parse_args()
    out = Path(args.out).resolve()
    if not out.is_relative_to(ROOT):
        ap.error("--out must stay inside this project")
    out.mkdir(parents=True, exist_ok=True)
    keys = list(range(20)) if args.keys == ["all"] else [int(k) for k in args.keys]
    if not keys or any(key not in range(20) for key in keys):
        ap.error("keys must be frozen IDs 0..19")
    jobs, paths, blockers = build_jobs(out, keys, args.families, args.cohorts, args.limit,
                                       synthid_attacks=args.synthid_attacks)
    (out / "blockers.json").write_text(json.dumps(blockers, indent=2), encoding="utf-8")
    print(f"{len(jobs)} score files; missing handoffs: {len(blockers)}", flush=True)
    if args.stage in ("scores", "all"):
        with ProcessPoolExecutor(max_workers=args.workers, initializer=worker_init) as pool:
            futures = [pool.submit(extract_job, job) for job in jobs]
            for future in as_completed(futures):
                path, count, state = future.result()
                print(f"  {state}: {Path(path).name}, {count} documents", flush=True)
    if args.stage in ("eval", "all"):
        from detection.run_h3 import evaluate_files, plot_results
        protocol = json.loads((ROOT / "configs/h3_detector.json").read_text(encoding="utf-8"))
        summaries, powers = evaluate_files(paths, out / "tables", protocol, args.workers)
        plot_results(summaries, powers, out / "figures")
    print(f"Outputs: {out}; blockers: {out / 'blockers.json'}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    main()
