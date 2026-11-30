"""
Step A3 (skeleton): generate SynthID-Text watermarked continuations.

Owned by Member 2. The experimental protocol is frozen in
`configs/SynthID_m30_n5.json` (main run, ngram_len = 5) and
`configs/SynthID_m30_n2.json` (short-context ablation, ngram_len = 2).

What is implemented here
  * config loading + validation with actionable error messages
  * prompt-panel validation (same 50-token prompts as the KGW run)
  * `--dry-run`, which prints exactly what would be generated and writes nothing
  * the output-record schema shared with `detection/extract_synthid_scores.py`

What is NOT implemented yet (checked by the acceptance sheet, not silently faked)
  * `build_watermarking_config()`: map this project config onto the pinned upstream
    SynthID-Text API (transformers `SynthIDTextWatermarkingConfig` or the DeepMind
    package). Verify the upstream argument names before writing them down.
  * `generate_records()`: batched generation with the same base model, sampling
    settings, and resume semantics as `generate.py`.
  * `write_generation_manifest()`: reuse the fingerprinting helpers in `generate.py`
    (model asset hashes, prompt hash, hardware/precision, library versions) so the
    SynthID manifests are checked the same way as `data/task1/nowm_manifest.json`.

Until those exist, this entry point exits non-zero instead of emitting data that
cannot be reproduced. When the implementation lands, delete the corresponding
"blocked" branch in `main()` and add a real run to `docs/plan/tracker.md`.

Usage
  python generate_synthid.py --config configs/SynthID_m30_n5.json --dry-run
  python generate_synthid.py --config configs/SynthID_m30_n5.json --limit 2 --dry-run
  python generate_synthid.py --config configs/SynthID_m30_n5.json          # not available yet

See docs/contracts/data_schema.md for the produced JSONL record.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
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
    if str(config['keys'].get('material', '')).startswith('TODO'):
        print("blocker           : frozen SynthID key material is missing")


def build_watermarking_config(config, key_id):
    """TODO(member 2): construct the upstream SynthID-Text watermarking config."""
    raise NotImplementedError(
        "SynthID-Text watermarking config is not wired to upstream yet. "
        "Pin the package version, freeze the key material (configs/SynthID_keys_20.json), "
        "then implement this function and add its unit test."
    )


def generate_records(config, prompts, out_path, key_id=0):
    """TODO(member 2): batched generation with resume + provenance manifest."""
    raise NotImplementedError(
        "SynthID-Text generation loop is not implemented. Mirror generate.py: batched sampling, "
        "resume by id, JSONL flushed per batch, and a manifest fingerprinting model assets, "
        "prompt panel hash, hardware, precision, and library versions."
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs/SynthID_m30_n5.json"))
    ap.add_argument("--limit", type=int, default=None, help="first N prompts (dry-run pilot)")
    ap.add_argument("--out", default=None, help="override output.path")
    ap.add_argument("--key_id", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    config = load_config(args.config)
    prompts = read_prompts(config["generation"]["prompts"], args.limit)
    out_path = args.out or config["output"]["path"]
    if args.key_id not in config["keys"]["key_ids"]:
        ap.error(f"--key_id {args.key_id} is not in the frozen key set")

    if args.dry_run:
        dry_run(config, prompts, out_path)
        return 0
    try:
        generate_records(config, prompts, out_path, args.key_id)
    except NotImplementedError as exc:
        print(f"blocked: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
