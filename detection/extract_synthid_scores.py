"""
C2 (skeleton): SynthID-Text -> the shared e-process score JSONL.

Owned by Member 3, with Member 2 supplying generation. The output schema is frozen in
docs/contracts/data_schema.md, so KGW and SynthID-Text feed the same evaluation code.

Implemented here (no torch, unit-tested)
  * `mean_layer_scores` / `weighted_layer_scores`: turn the m per-layer binary g-values of
    one position into the bounded score used by the betting e-process. Under H0 every
    g_{t,l} is Bernoulli(0.5), so E[gbar_t] = 0.5 for the equal-weight mean and for any
    non-negative layer weights that sum to 1.
  * `dedup_mask_from_contexts`: first-occurrence mask over n-gram contexts.
  * `build_record` / `validate_score_record`: schema enforcement before anything is written.

Not implemented yet (fails loudly instead of writing unreproducible scores)
  * `compute_g_values_and_mask`: call the pinned upstream implementation
    (google-deepmind/synthid-text or transformers) and return the m binary g-values per
    scored position. The upstream mask must be cross-checked against our dedup mask.
  * `main` generation path: needs a tokenizer and the upstream package; only `--dry-run`
    is available until Member 2's generator exists.

Usage
  python detection/extract_synthid_scores.py --config configs/SynthID_m30_n5.json --dry-run
  python detection/extract_synthid_scores.py --config configs/SynthID_m30_n5.json \
      --inputs data/wm_synthid_n5.jsonl --out data/flags_synthid_n5.jsonl

Downstream
  `detection/eprocess.py` currently hard-codes the KGW null mean gamma = 0.25. Member 3
  must add the bounded-mean mixture for null_mean = 0.5 before these records can be scored
  (`eprocess_bet_mix` is not reusable as-is). See docs/plan/tracker.md.
"""
from __future__ import annotations

import argparse
import json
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


def dedup_mask_from_contexts(prompt_ids, token_ids, ngram_len):
    """True for the first occurrence of each n-gram context window ending at that token.

    The context for the first continuation token includes the tail of the prompt, exactly
    like the KGW extractor seeds the first green list with prompt_ids[-1]. A repeated
    context is the same random event counted twice, so it is excluded from scoring.
    """
    if ngram_len < 1:
        raise ValueError("ngram_len must be positive")
    stream = list(prompt_ids) + list(token_ids)
    offset = len(prompt_ids)
    seen = set()
    mask = []
    for index in range(len(token_ids)):
        position = offset + index
        window = tuple(stream[max(0, position - ngram_len + 1):position + 1])
        mask.append(window not in seen)
        seen.add(window)
    return mask


def build_record(doc_id, watermark_family, key_id, attack_type, null_mean,
                 scores, dedup_mask, raw_len):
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
    return record


def compute_g_values_and_mask(prompt_ids, token_ids, config, key_id):
    """TODO(member 2/3): call the pinned upstream SynthID-Text implementation.

    Return one list of m binary g-values per scored position. Prefer the upstream mask and
    assert it equals `dedup_mask_from_contexts(...)` on at least one full document; a
    mismatch means the context convention (prompt prefix, n-gram window) is wrong.
    """
    raise NotImplementedError(
        "SynthID-Text g-values need the pinned upstream package. Implement this function, "
        "then cross-check its mask against dedup_mask_from_contexts() before generating scores."
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", nargs="+", default=None,
                    help="generation JSONL with prompt_ids, token_ids, text (one record per document)")
    ap.add_argument("--config", default=str(ROOT / "configs/SynthID_m30_n5.json"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--key_id", type=int, default=0)
    ap.add_argument("--attack_type", default="clean", choices=list(ATTACK_TYPES))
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
        print("status            : dry run only; upstream g-values are not implemented yet")
        return 0

    if not args.inputs:
        ap.error("--inputs is required unless --dry-run is used")
    raise SystemExit(
        "SynthID-Text score extraction is not implemented yet: compute_g_values_and_mask() "
        "must be wired to the pinned upstream package first. See docs/plan/tracker.md (Member 3)."
    )


if __name__ == "__main__":
    raise SystemExit(main())
