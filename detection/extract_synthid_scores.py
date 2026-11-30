"""
C2: SynthID-Text -> shared scores, exact binary counts and prespecified layer weights.

Owned by the detection workstream; the SynthID generation workstream supplies the
panels. The output schema is frozen in
docs/contracts/data_schema.md, so KGW and SynthID-Text feed the same evaluation code.

Implemented here
  * `mean_layer_scores` / `weighted_layer_scores`: turn the m per-layer binary g-values of
    one position into the bounded score used by the betting e-process. Ideal-null mean
    is .5. The fixed CPU table's marginal fraction of ones does not itself prove a
    conditional-mean bound on real text; measure held-out FPR for each configuration.
  * `compute_g_values_and_mask`: upstream transformers g-values through synthid_cpu.py
    (CPU sampling table, identical on every machine) plus the upstream repetition mask,
    cross-checked against the pure-Python `dedup_mask_from_contexts`.
  * Context convention (matches generation): continuation tokens only; position j is raw
    continuation token j + raw_offset with raw_offset = ngram_len - 1; a position is
    deduplicated when its (ngram_len - 1)-token context occurred earlier in the continuation.
    Turning dedup off still scores only these len(raw) - raw_offset positions.
  * `build_record` / `validate_score_record`: schema enforcement before anything is written.

Usage
  python detection/extract_synthid_scores.py --config configs/SynthID_m30_n5.json --dry-run
  python detection/extract_synthid_scores.py --config configs/SynthID_m30_n5.json \
      --inputs data/wm_synthid_n5.jsonl --out data/flags_synthid_n5.jsonl
  python detection/extract_synthid_scores.py --config configs/SynthID_m30_n5.json \
      --inputs data/attack_final/openai/attacked_synthid_n5_openai_wm.jsonl \
      --out data/flags_attacked_synthid_n5.jsonl       # attack_type is read from each row

Downstream: detection/run_h3.py consumes these records using null_mean=.5.
  Exact-binomial/p-value baselines use layer_counts, never the weighted score.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

FIELDS = ("doc_id", "watermark_family", "key_id", "attack_type", "null_mean",
          "scores", "dedup_mask", "raw_len")
ATTACK_TYPES = ("clean", "nested_25", "nested_50", "nested_100", "adaptive_proxy",
                "adaptive_oracle", "cross_llm_2round")


def _as_vectors(g_values, name="g_values"):
    """Validate a rectangular list of binary layer vectors and return (m, t)."""
    if not g_values or not isinstance(g_values[0], list):
        raise ValueError(f"{name}: expected a non-empty list of per-position layer vectors")
    layers = len(g_values[0])
    for index, vector in enumerate(g_values):
        if not isinstance(vector, list) or len(vector) != layers:
            raise ValueError(f"{name}[{index}]: inconsistent number of tournament layers")
        if any(value not in (0, 1) for value in vector):
            raise ValueError(f"{name}[{index}]: layer g-values must be binary (0/1)")
    return layers, len(g_values)


def mean_layer_scores(g_values):
    """gbar_t = (1/m) * sum_l g_{t,l}, one bounded score per position, E_H0 = 0.5."""
    layers, positions = _as_vectors(g_values)
    return [sum(vector) / layers for vector in g_values]


def weighted_layer_scores(g_values, weights):
    """gtilde_t = sum_l w_l g_{t,l}; requires non-negative weights summing to 1."""
    layers, positions = _as_vectors(g_values)
    if len(weights) != layers:
        raise ValueError(f"weights: expected {layers} values, got {len(weights)}")
    if any(weight < 0 for weight in weights):
        raise ValueError("weights: layer weights must be non-negative")
    if abs(sum(weights) - 1.0) > 1e-9:
        raise ValueError(f"weights: must sum to 1, got {sum(weights)}")
    return [sum(w * g for w, g in zip(weights, vector)) for vector in g_values]


def decay_layer_weights(layers, decay=0.9):
    """Prespecified geometric weights; no fitting on calibration or test documents."""
    if layers < 1 or not math.isfinite(decay) or not 0 < decay <= 1:
        raise ValueError("layers must be positive and decay must lie in (0, 1]")
    weights = [decay ** index for index in range(layers)]
    total = sum(weights)
    return [weight / total for weight in weights]


def dedup_mask_from_contexts(token_ids, ngram_len):
    """True where the (ngram_len - 1)-token context of a scored position is new.

    Scored positions follow the generation convention in synthid_cpu.py: continuation tokens
    only, starting at token index ngram_len - 1 (the first ngram_len - 1 tokens are not
    watermarked), so position j belongs to token j + ngram_len - 1. The upstream generator
    leaves a token unwatermarked when its context occurred earlier in the continuation, so
    such positions are excluded. This pure-Python version cross-checks the upstream mask.
    """
    if ngram_len < 2:
        raise ValueError("ngram_len must be at least 2")
    token_ids = list(token_ids)
    seen, mask = set(), []
    for t in range(ngram_len - 1, len(token_ids)):
        context = tuple(token_ids[t - ngram_len + 1:t])
        mask.append(context not in seen)
        seen.add(context)
    return mask


def build_record(doc_id, watermark_family, key_id, attack_type, null_mean,
                 scores, dedup_mask, raw_len, raw_offset=0):
    """Assemble one schema-valid record; raises before anything is written."""
    if watermark_family != "synthid":
        raise ValueError("watermark_family must be 'synthid' for this adapter")
    if attack_type not in ATTACK_TYPES:
        raise ValueError(f"attack_type must be one of {ATTACK_TYPES}")
    if null_mean != 0.5:
        raise ValueError("SynthID-Text records use null_mean = 0.5")
    if len(scores) != len(dedup_mask):
        raise ValueError(f"scores/dedup_mask length mismatch: {len(scores)} vs {len(dedup_mask)}")
    if not scores:
        raise ValueError("empty score vector")
    if any(not (0.0 <= float(score) <= 1.0) for score in scores):
        raise ValueError("scores must lie in [0, 1]")
    record = {
        "doc_id": str(doc_id),
        "watermark_family": "synthid",
        "key_id": int(key_id),
        "attack_type": attack_type,
        "null_mean": 0.5,
        "scores": [float(score) for score in scores],
        "dedup_mask": [bool(flag) for flag in dedup_mask],
        "raw_len": int(raw_len),
        "raw_offset": int(raw_offset),
    }
    validate_score_record(record)
    return record


def validate_score_record(record):
    """Schema check shared with scripts/verify_synthid.py."""
    missing = [field for field in FIELDS if field not in record]
    if missing:
        raise ValueError(f"missing fields: {', '.join(missing)}")
    if record["watermark_family"] != "synthid":
        raise ValueError("watermark_family must be 'synthid'")
    if record["attack_type"] not in ATTACK_TYPES:
        raise ValueError(f"unknown attack_type: {record['attack_type']!r}")
    if record["null_mean"] != 0.5:
        raise ValueError("null_mean must be 0.5")
    scores, mask = record["scores"], record["dedup_mask"]
    if not isinstance(scores, list) or not isinstance(mask, list) or len(scores) != len(mask):
        raise ValueError("scores/dedup_mask must be equal-length lists")
    if any(not (0.0 <= float(score) <= 1.0) for score in scores):
        raise ValueError("scores must lie in [0, 1]")
    if int(record["raw_len"]) < len(scores):
        raise ValueError("raw_len cannot be smaller than the number of scored positions")
    # Position j is raw continuation token j + raw_offset (ngram_len - 1 for SynthID).
    if "raw_offset" in record and int(record["raw_offset"]) + len(scores) != int(record["raw_len"]):
        raise ValueError("raw_offset + number of scored positions must equal raw_len")
    return record


_PROCESSORS = {}


def compute_g_values_and_mask(token_ids, config, key_id, device="cpu"):
    """Upstream SynthID-Text g-values (n_pos x m, binary) and repetition mask for one continuation.

    Uses synthid_cpu.py, so the sampling table is the CPU one used at generation and the
    result is identical on every machine. The upstream mask is checked against
    dedup_mask_from_contexts(); a mismatch means the context convention drifted.
    """
    from synthid_cpu import build_processor, g_values_and_mask, load_key_set

    watermark = config["watermark"]
    from data_contract import fingerprint

    keys, keys_sha = load_key_set(ROOT / config["keys"]["material"], key_id, watermark["tournament_layers"])
    cache_key = (fingerprint(watermark), keys_sha, int(key_id), str(device))
    if cache_key not in _PROCESSORS:
        _PROCESSORS[cache_key] = build_processor(watermark, keys, device)
    g_values, mask = g_values_and_mask(_PROCESSORS[cache_key], token_ids)
    if mask != dedup_mask_from_contexts(token_ids, watermark["ngram_len"]):
        raise ValueError("upstream repetition mask disagrees with dedup_mask_from_contexts()")
    return g_values, mask


def extract_records(rows, config, key_id, attack_type, device="cpu", *, decay=0.9):
    """Score records from a generation/attack JSONL; invalid attack rows are skipped."""
    from data_contract import doc_id as canonical_doc_id, fingerprint, sha256_file

    offset = config["watermark"]["ngram_len"] - 1
    layers = config["watermark"]["tournament_layers"]
    weights = decay_layer_weights(layers, decay)
    signature = fingerprint({"config": config, "key_id": key_id, "layer_weights": weights,
                             "keys_sha256": sha256_file(ROOT / config["keys"]["material"])})
    out = []
    for row in rows:
        if row.get("valid", True) is not True:
            continue
        token_ids = row["token_ids"]
        g_values, mask = compute_g_values_and_mask(token_ids, config, key_id, device)
        record = build_record(canonical_doc_id(row), "synthid", key_id,
                              row.get("attack_type", attack_type), config["null_mean"],
                              mean_layer_scores(g_values), mask, len(token_ids), raw_offset=offset)
        record.update(id=row["id"], source=row.get("source"), experiment_id=config["experiment_id"],
                      tournament_layers=layers, layer_counts=[sum(vector) for vector in g_values],
                      scores_decay=weighted_layer_scores(g_values, weights), layer_weights=weights,
                      config_signature=signature, input_signature=fingerprint(token_ids))
        out.append(record)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", nargs="+", default=None,
                    help="generation JSONL with prompt_ids, token_ids, text (one record per document)")
    ap.add_argument("--config", default=str(ROOT / "configs/SynthID_m30_n5.json"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--key_id", type=int, default=0)
    ap.add_argument("--attack_type", default="clean", choices=list(ATTACK_TYPES))
    ap.add_argument("--device", default="cpu", help="g-values are identical on every device")
    ap.add_argument("--decay", type=float, default=0.9, help="prespecified geometric layer decay")
    ap.add_argument("--tokenizer", help="required if attacked records contain text without token_ids")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if config.get("null_mean") != 0.5 or config.get("watermark_family") != "synthid":
        ap.error(f"{args.config} is not a SynthID-Text config")
    layers = config["watermark"]["tournament_layers"]
    ngram_len = config["watermark"]["ngram_len"]

    if args.dry_run:
        print(f"config            : {args.config}")
        print(f"tournament layers : {layers} binary g-values per scored position")
        print(f"ngram_len         : {ngram_len} (dedup context window)")
        print(f"keys              : {len(config['keys']['key_ids'])} (using key_id={args.key_id})")
        print(f"score             : mean over layers -> [0, 1], null_mean = 0.5")
        print(f"output (planned)  : {args.out or config['output']['scores']}")
        print("status            : dry run only; no files written")
        return 0

    if not args.inputs:
        ap.error("--inputs is required unless --dry-run is used")
    rows = [json.loads(line) for path in args.inputs
            for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    missing_ids = [row for row in rows if row.get("valid", True) is True and "token_ids" not in row]
    if missing_ids:
        if not args.tokenizer:
            ap.error("records without token_ids require --tokenizer matching the frozen generator")
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
        for row in missing_ids:
            row["token_ids"] = tokenizer.encode(row["text"], add_special_tokens=False)
    records = extract_records(rows, config, args.key_id, args.attack_type, args.device, decay=args.decay)
    out = Path(args.out or config["output"]["scores"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    print(f"wrote {len(records)} records ({len(rows) - len(records)} invalid skipped) to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
