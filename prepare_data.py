"""
Step A1: build prompts (for watermarked generation) and human-written negatives from C4.

No GPU needed. Output:
  data/prompts.jsonl  - n_wm docs:    first PROMPT_LEN tokens -> prompt for generation
  data/human.jsonl    - n_human docs: PROMPT_LEN-token context + next CONT_LEN tokens of human text
The two sets come from disjoint documents.

Usage:
  python prepare_data.py --c4_path MarkLLM/dataset/c4/c4.json          # local copy bundled with MarkLLM
  python prepare_data.py --c4_path hf                                   # stream allenai/c4 realnewslike from HuggingFace
"""
import argparse
import json
import os
import random
from pathlib import Path

from data_contract import (doc_id, read_jsonl, sha256_file, token_ids,
                           unique_documents, write_json, write_jsonl)


def iter_c4(c4_path):
    if c4_path == "hf":
        from datasets import load_dataset
        ds = load_dataset("allenai/c4", "realnewslike", split="validation", streaming=True)
        for i, row in enumerate(ds):
            yield f"c4hf_{i}", row["text"]
    else:
        with open(c4_path) as f:
            for i, line in enumerate(f):
                yield f"c4_{i}", json.loads(line)["text"]


def extend_assignments(prompts, humans, candidates, *, n_prompts, n_human,
                       n_calibration, seed=123):
    """Preserve baseline rows and keep all previously inspected humans in calibration.

    candidates contains (C4 ID, token IDs) pairs, already checked against the baseline.
    Selection and splitting are independent of detector scores.
    """
    pids = unique_documents(prompts, "baseline prompts")
    hids = unique_documents(humans, "baseline humans")
    overlap = pids.keys() & hids.keys()
    if overlap:
        raise ValueError(f"baseline prompt/human overlap: {sorted(overlap)[0]}")
    if n_prompts < len(prompts) or n_human < len(humans):
        raise ValueError("target counts cannot discard baseline documents")
    if not len(humans) <= n_calibration < n_human:
        raise ValueError("calibration count must include baseline humans and leave a nonempty test set")
    excluded = pids.keys() | hids.keys()
    fresh, seen = [], set()
    for identity, ids in candidates:
        identity = doc_id({"id": identity})
        if identity in seen:
            raise ValueError(f"candidate source: duplicate document {identity}")
        seen.add(identity)
        if identity not in excluded:
            fresh.append((identity, ids))
    needed_p = n_prompts - len(prompts)
    needed_h = n_human - len(humans)
    if len(fresh) < needed_p + needed_h:
        raise ValueError(f"source has {len(fresh)} unused eligible documents; need {needed_p + needed_h}")
    random.Random(seed).shuffle(fresh)
    new_prompts = fresh[:needed_p]
    new_humans = fresh[needed_p:needed_p + needed_h]
    cal_ids = set(hids) | {identity for identity, _ in new_humans[:n_calibration - len(humans)]}
    split = {identity: "calibration" if identity in cal_ids else "test"
             for identity in list(hids) + [identity for identity, _ in new_humans]}
    return new_prompts, new_humans, split


def prepare_extension(args, tok):
    baseline = Path(args.extend_from)
    destination = Path(args.out_dir)
    if destination.resolve() == baseline.resolve():
        raise ValueError("--out_dir must differ from --extend_from; baseline data is immutable")
    targets = [destination / name for name in (
        "prompts.jsonl", "human.jsonl", "human_calibration.jsonl", "human_test.jsonl", "manifest.json")]
    if any(path.exists() for path in targets):
        raise ValueError(f"{destination}: expanded outputs already exist; choose a new output directory")
    prompts = read_jsonl(baseline / "prompts.jsonl")
    humans = read_jsonl(baseline / "human.jsonl")
    known = unique_documents(prompts + humans, "baseline")
    for row in prompts + humans:
        token_ids(row, "prompt_ids", args.prompt_len)
    for row in humans:
        token_ids(row, "token_ids", args.cont_len)
    verified, candidates = set(), []
    for i, (identity, text) in enumerate(iter_c4(args.c4_path)):
        if i >= args.max_scan:
            break
        ids = tok(text, add_special_tokens=False)["input_ids"]
        identity = doc_id({"id": identity})
        if identity in known:
            old = known[identity]
            expected = old["prompt_ids"] + old.get("token_ids", [])
            if ids[:len(expected)] != expected:
                raise ValueError(f"source document {identity}: token IDs differ from baseline; check corpus order/tokenizer")
            verified.add(identity)
        if len(ids) >= args.prompt_len + args.cont_len:
            candidates.append((identity, ids[:args.prompt_len + args.cont_len]))
    missing = known.keys() - verified
    if missing:
        raise ValueError(f"source did not verify baseline document {sorted(missing)[0]}; increase --max_scan or check corpus")
    new_p, new_h, split = extend_assignments(
        prompts, humans, candidates, n_prompts=args.n_wm, n_human=args.n_human,
        n_calibration=args.n_calibration, seed=args.seed)
    for identity, ids in new_p:
        p = ids[:args.prompt_len]
        prompts.append({"id": identity, "prompt_ids": p, "prompt_text": tok.decode(p)})
    for identity, ids in new_h:
        p, c = ids[:args.prompt_len], ids[args.prompt_len:]
        humans.append({"id": identity, "source": "human", "prompt_ids": p,
                       "token_ids": c, "text": tok.decode(c)})
    destination.mkdir(parents=True, exist_ok=True)
    write_jsonl(targets[0], prompts)
    write_jsonl(targets[1], humans)
    write_jsonl(targets[2], [r for r in humans if split[doc_id(r)] == "calibration"])
    write_jsonl(targets[3], [r for r in humans if split[doc_id(r)] == "test"])
    manifest = {
        "schema_version": 1, "seed": args.seed, "model": args.model,
        "model_revision": args.model_revision,
        "tokenizer_sha256": {name: sha256_file(Path(args.model) / name)
                             for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")
                             if (Path(args.model) / name).is_file()},
        "prompt_len": args.prompt_len, "continuation_len": args.cont_len,
        "source": {"path": args.c4_path, "revision": args.source_revision,
                   "sha256": sha256_file(args.c4_path) if args.c4_path != "hf" else None},
        "baseline_sha256": {name: sha256_file(baseline / name)
                            for name in ("prompts.jsonl", "human.jsonl")},
        "output_sha256": {p.name: sha256_file(p) for p in targets[:4]},
        "baseline_prompt_ids": [doc_id(r) for r in read_jsonl(baseline / "prompts.jsonl")],
        "baseline_human_ids": [doc_id(r) for r in read_jsonl(baseline / "human.jsonl")],
        "prompt_doc_ids": [doc_id(r) for r in prompts], "human_split": split,
        "counts": {"prompts": len(prompts), "human": len(humans),
                   "calibration": sum(s == "calibration" for s in split.values()),
                   "test": sum(s == "test" for s in split.values())},
    }
    write_json(targets[4], manifest)
    print(f"wrote stable expansion to {destination}: {manifest['counts']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--c4_path", default="MarkLLM/dataset/c4/c4.json")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--prompt_len", type=int, default=50)
    ap.add_argument("--cont_len", type=int, default=600)
    ap.add_argument("--n_wm", type=int, default=200)
    ap.add_argument("--n_human", type=int, default=500)
    ap.add_argument("--max_scan", type=int, default=20000, help="stop scanning C4 after this many docs")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--out_dir", default="data")
    ap.add_argument("--extend_from", help="preserve prompts/humans from this baseline directory")
    ap.add_argument("--n_calibration", type=int, default=1000)
    ap.add_argument("--source_revision", help="record immutable C4 source revision in the manifest")
    ap.add_argument("--model_revision", help="pinned tokenizer revision recorded in the expansion manifest")
    args = ap.parse_args()

    if min(args.prompt_len, args.cont_len, args.n_wm, args.n_human, args.max_scan) <= 0:
        ap.error("lengths, counts, and max_scan must be positive")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.model_revision)
    if args.extend_from:
        prepare_extension(args, tok)
        return
    need = args.prompt_len + args.cont_len
    n_total = args.n_wm + args.n_human

    # Keep only documents long enough to give a full prompt + full human continuation.
    pool = []
    for n_seen, (doc_id, text) in enumerate(iter_c4(args.c4_path)):
        if n_seen >= args.max_scan or len(pool) >= 3 * n_total:
            break
        ids = tok(text, add_special_tokens=False)["input_ids"]
        if len(ids) >= need:
            pool.append((doc_id, ids[:need]))
    print(f"scanned {n_seen} docs, {len(pool)} have >= {need} tokens")
    if len(pool) < n_total:
        raise SystemExit(f"only {len(pool)} long docs, need {n_total}; lower n_wm/n_human or cont_len")

    random.Random(args.seed).shuffle(pool)
    wm_docs, human_docs = pool[:args.n_wm], pool[args.n_wm:n_total]

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "prompts.jsonl"), "w") as f:
        for doc_id, ids in wm_docs:
            p = ids[:args.prompt_len]
            f.write(json.dumps({"id": doc_id, "prompt_ids": p, "prompt_text": tok.decode(p)}) + "\n")

    with open(os.path.join(args.out_dir, "human.jsonl"), "w") as f:
        for doc_id, ids in human_docs:
            p, c = ids[:args.prompt_len], ids[args.prompt_len:]
            f.write(json.dumps({
                "id": doc_id, "source": "human",
                "prompt_ids": p, "token_ids": c, "text": tok.decode(c),
            }) + "\n")

    print(f"wrote {len(wm_docs)} prompts and {len(human_docs)} human texts to {args.out_dir}/")


if __name__ == "__main__":
    main()
