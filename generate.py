"""
Step A2: generate KGW-watermarked continuations (GPU).

Reads data/prompts.jsonl, writes data/wm.jsonl (or data/nowm.jsonl with --no_watermark).
Each record: id, source, prompt_ids, token_ids (exactly --new_tokens tokens), text.
Resumable: ids already in the output file are skipped, so a killed or timed-out job loses at most one batch.
Throughput is appended to logs/throughput.jsonl (needed for the GPU-hour / cost estimate).

Usage (on a GPU node, e.g. via scripts/run_generate.slurm on CARC, from the project folder):
  python generate.py --markllm_dir MarkLLM --limit 10      # pilot: 10 texts, check speed
  python generate.py --markllm_dir MarkLLM                 # all prompts
  python generate.py --markllm_dir MarkLLM --no_watermark --limit 50   # optional: unwatermarked model text
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList

from kgw_cpu import patch_kgw_cpu
from data_contract import sha256_file, token_ids, unique_documents, write_json


def load_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(l) for l in f]


def execution_settings(device, no_watermark, *, cuda_available, mps_available, cuda_bf16=False):
    """Choose inference/scoring devices without constructing framework state."""
    if device == "cuda":
        if not cuda_available:
            raise ValueError("CUDA is unavailable; use --device cpu, or --device mps on an Apple Silicon Mac")
        return device, "bfloat16" if cuda_bf16 else "float16"
    if device == "mps":
        if not no_watermark or not mps_available:
            raise ValueError("MPS requires an available Apple GPU and --no_watermark; KGW generation uses CPU/CUDA")
        return "cpu", "float16"
    if device == "cpu":
        return "cpu", "float32"
    raise ValueError(f"unsupported generation device {device!r}")


def validate_run_manifest(path, config, existing_output):
    """A requested provenance manifest must agree before appending any generation."""
    if os.path.exists(path):
        previous = json.load(open(path, encoding="utf-8"))
        if previous != config:
            changed = sorted(k for k in config.keys() | previous.keys() if config.get(k) != previous.get(k))
            raise ValueError(f"{path}: generation configuration changed: {', '.join(changed)}")
    elif existing_output:
        raise ValueError(f"{path}: existing output has no generation manifest; use a new output path")
    else:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        write_json(path, config)


def model_assets_sha256(model_path):
    """Fingerprint tokenizer and model/generation configuration used on resume."""
    return {p.name: sha256_file(p) for p in sorted(Path(model_path).iterdir())
            if p.is_file() and p.suffix in (".json", ".txt", ".model", ".tiktoken")}


def validate_generation_inputs(prompts, existing, *, source, new_tokens, limit):
    prompt_docs = unique_documents(prompts, "generation prompts")
    if not prompt_docs:
        raise ValueError("generation prompts: no records")
    for row in prompts:
        token_ids(row, "prompt_ids")
    if limit is not None and limit > len(prompts):
        raise ValueError(f"only {len(prompts)} prompts; --limit requests {limit}")
    existing_docs = unique_documents(existing, "generation output")
    for identity, row in existing_docs.items():
        if identity not in prompt_docs or row.get("source") != source:
            raise ValueError(f"generation output: document {identity}: wrong source or absent from prompts")
        if row["prompt_ids"] != prompt_docs[identity]["prompt_ids"]:
            raise ValueError(f"generation output: document {identity}: prompt token IDs changed")
        token_ids(row, "token_ids", new_tokens)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--markllm_dir", default="MarkLLM")
    ap.add_argument("--wm_config", default="configs/KGW_g025.json")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--prompts", default="data/prompts.jsonl")
    ap.add_argument("--out", default=None)
    ap.add_argument("--new_tokens", type=int, default=600)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--repetition_penalty", type=float, default=1.1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no_watermark", action="store_true")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--device", choices=("cuda", "cpu", "mps"), default="cuda")
    ap.add_argument("--run_manifest", help="freeze generation provenance and validate it on resume")
    ap.add_argument("--model_revision", help="pinned Hugging Face revision (also recorded for local snapshots)")
    args = ap.parse_args()

    wm_config = os.path.abspath(args.wm_config)
    sys.path.insert(0, os.path.abspath(args.markllm_dir))
    from watermark.auto_watermark import AutoWatermark
    from utils.transformers_config import TransformersConfig

    out_path = args.out or ("data/nowm.jsonl" if args.no_watermark else "data/wm.jsonl")
    source = "nowm" if args.no_watermark else "wm"
    prompts = load_jsonl(args.prompts)
    existing = load_jsonl(out_path)
    validate_generation_inputs(prompts, existing, source=source, new_tokens=args.new_tokens, limit=args.limit)
    device = args.device
    if args.new_tokens < 1 or args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        ap.error("new_tokens, batch_size, and limit must be positive")
    try:
        score_device, dtype_name = execution_settings(device, args.no_watermark,
            cuda_available=torch.cuda.is_available(), mps_available=torch.backends.mps.is_available(),
            cuda_bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    except ValueError as exc:
        ap.error(str(exc))
    torch.manual_seed(args.seed)

    # Load from the local snapshot path: with HF_HUB_OFFLINE=1, transformers 4.57 still tries
    # to query the Hub when given a repo id (tokenizer regex patch) and crashes.
    model_path = args.model
    if not os.path.isdir(model_path):
        from huggingface_hub import snapshot_download
        model_path = snapshot_download(args.model, revision=args.model_revision,
                                       local_files_only=bool(os.environ.get("HF_HUB_OFFLINE")))

    tok = AutoTokenizer.from_pretrained(model_path)
    dtype = getattr(torch, dtype_name)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype).to(device).eval()

    # vocab_size must match the logits dimension (151936 for Qwen2.5), not len(tokenizer).
    # Detection later must use the same value.
    # The unwatermarked MPS path needs KGW only for its CPU sanity check. MarkLLM
    # constructs a torch.Generator, which MPS does not implement.
    tc = TransformersConfig(model=model, tokenizer=tok, vocab_size=model.config.vocab_size, device=score_device)
    kgw = AutoWatermark.load("KGW", algorithm_config=wm_config, transformers_config=tc)
    patch_kgw_cpu(kgw)  # draw green lists on CPU so detection matches on any GPU / machine (see kgw_cpu.py)
    processors = None if args.no_watermark else LogitsProcessorList([kgw.logits_processor])

    if args.run_manifest:
        validate_run_manifest(args.run_manifest, {
            "model": args.model, "model_revision": args.model_revision,
            "model_weights_sha256": {name: sha256_file(os.path.join(model_path, name))
                                     for name in sorted(os.listdir(model_path)) if name.endswith(".safetensors")},
            "model_assets_sha256": model_assets_sha256(model_path),
            "prompts_sha256": sha256_file(args.prompts), "source": source,
            "new_tokens": args.new_tokens, "temperature": args.temperature,
            "repetition_penalty": args.repetition_penalty, "seed": args.seed,
            "batch_size": args.batch_size, "device": device, "dtype": dtype_name,
            "wm_config_sha256": sha256_file(wm_config), "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
        }, bool(existing))
    done = {r["id"] for r in existing}
    todo = [p for p in prompts if p["id"] not in done]
    if args.limit is not None:
        todo = todo[: max(0, args.limit - len(done))]
    print(f"{len(done)} done, {len(todo)} to generate -> {out_path}")

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    t0, n_new = time.time(), 0

    with open(out_path, "a") as fout:
        for b in range(0, len(todo), args.batch_size):
            batch = todo[b: b + args.batch_size]
            # Left-pad prompt ids ourselves so the last position is always a real prompt token.
            L = max(len(p["prompt_ids"]) for p in batch)
            input_ids = torch.tensor([[pad_id] * (L - len(p["prompt_ids"])) + p["prompt_ids"] for p in batch], device=device)
            attn = torch.tensor([[0] * (L - len(p["prompt_ids"])) + [1] * len(p["prompt_ids"]) for p in batch], device=device)

            with torch.no_grad():
                out = model.generate(
                    input_ids=input_ids, attention_mask=attn,
                    logits_processor=processors,
                    do_sample=True, temperature=args.temperature, top_p=1.0, top_k=0,
                    repetition_penalty=args.repetition_penalty,
                    min_new_tokens=args.new_tokens, max_new_tokens=args.new_tokens,
                    pad_token_id=pad_id,
                )
            gen = out[:, L:].tolist()
            for p, ids in zip(batch, gen):
                fout.write(json.dumps({
                    "id": p["id"], "source": source,
                    "prompt_ids": p["prompt_ids"], "token_ids": ids,
                    "text": tok.decode(ids, skip_special_tokens=True),
                }) + "\n")
            fout.flush()
            n_new += len(batch) * args.new_tokens
            el = time.time() - t0
            print(f"  {b + len(batch)}/{len(todo)}  {n_new / el:.0f} tok/s  elapsed {el / 60:.1f} min")

    el = time.time() - t0
    if n_new:
        os.makedirs("logs", exist_ok=True)
        with open("logs/throughput.jsonl", "a") as f:
            f.write(json.dumps({
                "gpu": torch.cuda.get_device_name(0) if device == "cuda" else device, "model": args.model, "source": source,
                "device": device, "dtype": str(dtype), "seed": args.seed,
                "temperature": args.temperature, "repetition_penalty": args.repetition_penalty,
                "new_tokens_per_text": args.new_tokens,
                "batch_size": args.batch_size, "texts": len(todo), "new_tokens": n_new,
                "seconds": round(el, 1), "tok_per_s": round(n_new / el, 1),
            }) + "\n")

    # Sanity check: watermarked z should be far above 4, human z near 0.
    print("\nsanity check (z-score on the first 3 texts of each file):")
    for path in [out_path, "data/human.jsonl"]:
        for r in load_jsonl(path)[:3]:
            ids = torch.tensor(r["prompt_ids"][-1:] + r["token_ids"], device=score_device)  # last prompt token seeds the first green list
            z, flags = kgw.utils.score_sequence(ids)
            green = sum(f == 1 for f in flags) / len(r["token_ids"])
            print(f"  {r['source']:6s} {r['id']:12s} z={z:6.2f}  green={green:.2f}")


if __name__ == "__main__":
    main()
