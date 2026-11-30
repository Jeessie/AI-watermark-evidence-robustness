"""
Step A3 (skeleton): generate SynthID-Text watermarked continuations.

Owned by Member 2. The experimental protocol is frozen in
`configs/SynthID_m30_n5.json` (main run, ngram_len = 5) and
`configs/SynthID_m30_n2.json` (short-context ablation, ngram_len = 2).

What is implemented here
  * config loading + validation with actionable error messages
  * prompt-panel validation (same 50-token prompts as the KGW run)
  * `--dry-run`, which prints exactly what would be generated and writes nothing
  * generation with the upstream transformers SynthID-Text logits processor, wrapped by
    synthid_cpu.py (CPU sampling table, skip_first_ngram_calls=True); same base model,
    sampling settings, left padding, resume-by-id, and per-batch flushing as generate.py
  * a provenance manifest (output.manifest) checked on every resume, and a sanity check
    that prints the mean layer score of watermarked vs. human text

Usage
  python generate_synthid.py --config configs/SynthID_m30_n5.json --dry-run
  python generate_synthid.py --config configs/SynthID_m30_n5.json --limit 2 --dry-run
  python generate_synthid.py --config configs/SynthID_m30_n5.json --limit 10   # pilot
  python generate_synthid.py --config configs/SynthID_m30_n5.json              # all 200 (resumes)

See docs/contracts/data_schema.md for the produced JSONL record.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
PROMPT_TOKENS = 50
REQUIRED_TOP_LEVEL = ("schema_version", "experiment_id", "watermark_family", "null_mean",
                      "watermark", "keys", "generation", "output")
REQUIRED_WATERMARK = ("ngram_len", "tournament_layers")
REQUIRED_GENERATION = ("model", "model_revision", "prompts", "new_tokens", "temperature",
                       "repetition_penalty", "seed")


def load_config(path):
    """Load and validate one SynthID experiment config."""
    path = Path(path)
    config = json.loads(path.read_text(encoding="utf-8"))
    validate_config(config, source=str(path))
    return config


def validate_config(config, source="<config>"):
    """Reject configs that would make the run unreproducible or cross-family ambiguous."""
    for field in REQUIRED_TOP_LEVEL:
        if field not in config:
            raise ValueError(f"{source}: missing required field `{field}`")
    if config["watermark_family"] != "synthid":
        raise ValueError(f"{source}: watermark_family must be 'synthid', got {config['watermark_family']!r}")
    if config["null_mean"] != 0.5:
        raise ValueError(f"{source}: SynthID-Text null_mean must be 0.5")
    for field in REQUIRED_WATERMARK:
        if field not in config["watermark"]:
            raise ValueError(f"{source}: missing watermark.{field}")
    for field in REQUIRED_GENERATION:
        if field not in config["generation"]:
            raise ValueError(f"{source}: missing generation.{field}")
    layers = config["watermark"]["tournament_layers"]
    if not isinstance(layers, int) or layers < 1:
        raise ValueError(f"{source}: watermark.tournament_layers must be a positive integer")
    if config["generation"]["new_tokens"] != 600:
        raise ValueError(f"{source}: the frozen protocol uses exactly 600 continuation tokens")
    keys = config["keys"]
    if "key_ids" not in keys or keys["key_ids"] != list(range(len(keys["key_ids"]))):
        raise ValueError(f"{source}: keys.key_ids must be 0..N-1 without gaps")
    if len(keys["key_ids"]) != 20:
        raise ValueError(f"{source}: the plan freezes 20 SynthID keys")
    for field in ("path", "manifest", "scores"):
        if field not in config["output"]:
            raise ValueError(f"{source}: missing output.{field}")
    material = str(keys.get("material", ""))
    if not material or material.startswith("TODO"):
        print(f"WARNING {source}: SynthID key material is not frozen yet ({material or 'missing'}); "
              "generation and score extraction stay blocked.", file=sys.stderr)


def read_prompts(path, limit=None):
    """Read the frozen prompt panel and validate the 50-token prompt contract."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"prompt file not found: {path}")
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line, raw in enumerate(handle, 1):
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line}: invalid JSON ({exc})") from exc
            prompt_ids = row.get("prompt_ids")
            if not isinstance(prompt_ids, list) or len(prompt_ids) != PROMPT_TOKENS:
                raise ValueError(f"{path}:{line}: prompt_ids must contain exactly {PROMPT_TOKENS} tokens")
            if "id" not in row:
                raise ValueError(f"{path}:{line}: missing `id`")
            rows.append(row)
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"{path}: duplicate prompt ids")
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        rows = rows[:limit]
    if not rows:
        raise ValueError(f"{path}: no prompts available")
    return rows


def dry_run(config, prompts, out_path):
    """Print the frozen protocol without writing any data."""
    watermark = config["watermark"]
    generation = config["generation"]
    print(f"experiment        : {config['experiment_id']}")
    print(f"watermark family  : {config['watermark_family']} (null_mean={config['null_mean']})")
    print(f"tournament layers : {watermark['tournament_layers']}")
    print(f"ngram_len         : {watermark['ngram_len']}")
    print(f"keys              : {len(config['keys']['key_ids'])} ids (0..{len(config['keys']['key_ids']) - 1})")
    print(f"model             : {generation['model']} @ {generation['model_revision']}")
    print(f"sampling          : {generation['new_tokens']} new tokens, temperature {generation['temperature']}, "
          f"repetition_penalty {generation['repetition_penalty']}, seed {generation['seed']}")
    print(f"prompts           : {len(prompts)} documents from {generation['prompts']}")
    print(f"output (planned)  : {out_path}")
    print(f"manifest (planned): {config['output']['manifest']}")
    print("status            : dry run only; no model loaded, no files written")
    print(f"key material      : {config['keys'].get('material')}")


def build_watermarking_config(config, key_id):
    """Processor arguments for synthid_cpu.build_processor (one integer key per layer)."""
    from synthid_cpu import load_key_set

    watermark = config["watermark"]
    keys, keys_sha256 = load_key_set(ROOT / config["keys"]["material"], key_id, watermark["tournament_layers"])
    for field in ("sampling_table_seed", "sampling_table_size", "context_history_size", "skip_first_ngram_calls"):
        if field not in watermark:
            raise ValueError(f"missing watermark.{field}")
    if watermark["skip_first_ngram_calls"] is not True:
        raise ValueError("the scoring convention requires skip_first_ngram_calls = true (see synthid_cpu.py)")
    return watermark, keys, keys_sha256


def generate_records(config, prompts, out_path, key_id=0, batch_size=None, device="cuda"):
    """Batched SynthID-Text generation with resume and a provenance manifest."""
    import time

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList

    from data_contract import doc_id, sha256_file
    from generate import (execution_settings, load_jsonl, model_assets_sha256,
                          validate_generation_inputs, validate_run_manifest)
    from synthid_cpu import build_processor, reset, table_fingerprint

    gen = config["generation"]
    new_tokens = gen["new_tokens"]
    batch_size = batch_size or gen.get("batch_size", 16)
    watermark, keys, keys_sha256 = build_watermarking_config(config, key_id)

    all_prompts = load_jsonl(gen["prompts"])
    existing = load_jsonl(out_path)
    validate_generation_inputs(all_prompts, existing, source="wm", new_tokens=new_tokens, limit=None)
    # A resumed run may land on another GPU type: keep float16 everywhere so the manifest holds.
    device, dtype_name = execution_settings(device, False, cuda_available=torch.cuda.is_available(),
                                            mps_available=False, cuda_bf16=False)
    torch.manual_seed(gen["seed"])

    model_path = gen["model"]
    if not Path(model_path).is_dir():
        from huggingface_hub import snapshot_download
        model_path = snapshot_download(gen["model"], revision=gen.get("model_revision"),
                                       local_files_only=bool(os.environ.get("HF_HUB_OFFLINE")))
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=getattr(torch, dtype_name)).to(device).eval()
    proc = build_processor(watermark, keys, device)
    table_md5, table_ones = table_fingerprint(proc.sampling_table)

    validate_run_manifest(config["output"]["manifest"], {
        "experiment_id": config["experiment_id"], "watermark_family": "synthid", "key_id": key_id,
        "keys_sha256": keys_sha256, "watermark": watermark,
        "sampling_table_md5": table_md5, "sampling_table_ones": table_ones,
        "model": gen["model"], "model_revision": gen.get("model_revision"),
        "model_weights_sha256": {p.name: sha256_file(p) for p in sorted(Path(model_path).iterdir())
                                 if p.name.endswith(".safetensors")},
        "model_assets_sha256": model_assets_sha256(model_path),
        "prompts_sha256": sha256_file(gen["prompts"]), "new_tokens": new_tokens,
        "temperature": gen["temperature"], "repetition_penalty": gen["repetition_penalty"],
        "seed": gen["seed"], "batch_size": batch_size, "device": device, "dtype": dtype_name,
        "torch": torch.__version__, "transformers": __import__("transformers").__version__,
    }, bool(existing))

    done = {r["id"] for r in existing}
    todo = [p for p in prompts if p["id"] not in done]
    print(f"{len(done)} done, {len(todo)} to generate -> {out_path}  "
          f"(sampling table md5={table_md5}, ones={table_ones:.6f})")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    t0, n_new = time.time(), 0
    with open(out_path, "a", encoding="utf-8") as fout:
        for b in range(0, len(todo), batch_size):
            batch = todo[b:b + batch_size]
            width = max(len(p["prompt_ids"]) for p in batch)
            input_ids = torch.tensor([[pad_id] * (width - len(p["prompt_ids"])) + p["prompt_ids"] for p in batch],
                                     device=device)
            attn = torch.tensor([[0] * (width - len(p["prompt_ids"])) + [1] * len(p["prompt_ids"]) for p in batch],
                                device=device)
            reset(proc)  # the processor keeps per-sequence context state across steps
            with torch.no_grad():
                out = model.generate(
                    input_ids=input_ids, attention_mask=attn,
                    logits_processor=LogitsProcessorList([proc]),
                    do_sample=True, temperature=gen["temperature"], top_p=1.0, top_k=0,
                    repetition_penalty=gen["repetition_penalty"],
                    min_new_tokens=new_tokens, max_new_tokens=new_tokens, pad_token_id=pad_id,
                )
            for p, ids in zip(batch, out[:, width:].tolist()):
                fout.write(json.dumps({
                    "id": p["id"], "doc_id": doc_id(p), "source": "wm",
                    "watermark_family": "synthid", "experiment_id": config["experiment_id"], "key_id": key_id,
                    "prompt_ids": p["prompt_ids"], "token_ids": ids,
                    "text": tok.decode(ids, skip_special_tokens=True),
                }) + "\n")
            fout.flush()
            n_new += len(batch) * new_tokens
            elapsed = time.time() - t0
            print(f"  {b + len(batch)}/{len(todo)}  {n_new / elapsed:.0f} tok/s  elapsed {elapsed / 60:.1f} min",
                  flush=True)

    if n_new:
        Path("logs").mkdir(exist_ok=True)
        with open("logs/throughput.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "gpu": torch.cuda.get_device_name(0) if device == "cuda" else device,
                "model": gen["model"], "source": "wm", "watermark": config["experiment_id"],
                "device": device, "dtype": dtype_name, "batch_size": batch_size, "texts": len(todo),
                "new_tokens": n_new, "seconds": round(time.time() - t0, 1),
                "tok_per_s": round(n_new / (time.time() - t0), 1),
                "max_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device == "cuda" else None,
            }) + "\n")
    sanity_check(config, key_id, out_path)


def sanity_check(config, key_id, out_path, human_path="data/human.jsonl", n=3):
    """Mean layer score over deduplicated positions: watermarked >> 0.5, human ~ 0.5."""
    import math

    from detection.extract_synthid_scores import compute_g_values_and_mask, mean_layer_scores

    layers = config["watermark"]["tournament_layers"]
    print("\nsanity check (mean layer score over deduplicated positions; z vs. 0.5):")
    for path in (out_path, human_path):
        rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()[:n]]
        for row in rows:
            g, mask = compute_g_values_and_mask(row["token_ids"], config, key_id)
            kept = [s for s, m in zip(mean_layer_scores(g), mask) if m]
            mean = sum(kept) / len(kept)
            z = (sum(kept) - 0.5 * len(kept)) / math.sqrt(len(kept) * 0.25 / layers)
            print(f"  {row.get('source', '?'):6s} {row['id']:12s} kept={len(kept):3d}  mean={mean:.3f}  z={z:6.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs/SynthID_m30_n5.json"))
    ap.add_argument("--limit", type=int, default=None, help="first N prompts (pilot); default generation.document_count")
    ap.add_argument("--out", default=None, help="override output.path")
    ap.add_argument("--key_id", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=None, help="override generation.batch_size")
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    config = load_config(args.config)
    # The first document_count prompts are the 200 KGW prompts (data/prompts.jsonl), in order.
    count = config["generation"].get("document_count")
    prompts = read_prompts(config["generation"]["prompts"], args.limit if args.limit is not None else count)
    out_path = args.out or config["output"]["path"]
    if args.key_id not in config["keys"]["key_ids"]:
        ap.error(f"--key_id {args.key_id} is not in the frozen key set")

    if args.dry_run:
        dry_run(config, prompts, out_path)
        return 0
    generate_records(config, prompts, out_path, args.key_id, args.batch_size, args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
