#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME="$PWD/.cache/huggingface"

python="${ATTACK_PYTHON:-python3}"
pilot_dir=data/attack_pilot_openai
final_dir=data/attack_final
final_cache=data/paraphrase_cache.jsonl

usage() {
    cat <<'USAGE'
Usage:
  bash attacks/run_attack.sh pilot          Run or replay the OpenAI pilot and check its outputs
  bash attacks/run_attack.sh final          Run the full KGW and human OpenAI/local comparison
  bash attacks/run_attack.sh synthid        Run OpenAI rewrites on the n5 and n2 SynthID inputs
  bash attacks/run_attack.sh check [FILES]  Validate outputs and report candidate rejection rates
  bash attacks/run_attack.sh review [ARGS]  Open the interactive audit
  bash attacks/run_attack.sh [FLAGS]        Pass flags directly to attacks/attack.py

ATTACK_DEVICE defaults to cpu for pilot and cuda for final and synthid.
Check without files writes data/attack_final/quality_summary.json.
ATTACK_PYTHON defaults to python3 on PATH. Set it to use another interpreter.
The OpenAI backend accepts an exported OPENAI_API_KEY or attacks/.env.
SynthID overrides: SYNTHID_BACKEND, SYNTHID_MODEL, SYNTHID_API_BASE,
SYNTHID_REASONING_EFFORT (default none), SYNTHID_OUT_DIR, SYNTHID_TAG_PREFIX,
SYNTHID_CACHE, SYNTHID_CONTEXTS (default "n5 n2"), SYNTHID_PILOT_CACHE.
A context whose outputs already validate is reused, never regenerated: the plan
marks n5 controlled complete. Every run is gated on reasoning_tokens = 0 and on a
single model configuration across conditions.
Use --help for the attacks/attack.py flags.
USAGE
}

check_outputs() {
    "$python" attacks/check_attacks.py --verify-tokens --candidate-outcomes "$@"
}

# The plan's precondition for any full run: the pilot must show reasoning_tokens = 0.
require_pilot_usage() {
    local cache="${SYNTHID_PILOT_CACHE:-$pilot_dir/paraphrase_cache.jsonl}"
    if [[ -s "$cache" ]]; then
        "$python" attacks/check_cost_model.py usage "$cache" --require-zero-reasoning
    else
        printf 'notice: no pilot cache at %s; the reasoning-token gate runs after the rewrite.\n' \
            "$cache" >&2
    fi
}

case "${1:-}" in
    pilot)
        if (( $# != 1 )); then usage >&2; exit 2; fi
        "$python" attacks/attack.py --backend openai --device "${ATTACK_DEVICE:-cpu}" --limit 2 --workers 4 \
            --out-dir "$pilot_dir" --cache "$pilot_dir/paraphrase_cache.jsonl"
        # The pilot exists to prove the thinking budget is zero before spending the budget.
        "$python" attacks/check_cost_model.py usage "$pilot_dir/paraphrase_cache.jsonl" \
            --require-zero-reasoning
        check_outputs "$pilot_dir/attacked_kgw_openai_wm.jsonl" \
            "$pilot_dir/attacked_kgw_openai_human.jsonl"
        ;;
    final)
        if (( $# != 1 )); then usage >&2; exit 2; fi
        require_pilot_usage
        "$python" attacks/attack.py --backend openai --device "${ATTACK_DEVICE:-cuda}" --limit 200 \
            --inputs data/wm.jsonl data/human.jsonl \
            --out-dir "$final_dir/openai" --cache "$final_cache"
        "$python" attacks/attack.py --backend local --device "${ATTACK_DEVICE:-cuda}" --limit 200 \
            --inputs data/wm.jsonl data/human.jsonl --output-tag kgw_local \
            --out-dir "$final_dir/local"
        "$python" attacks/check_cost_model.py usage "$final_cache" --require-zero-reasoning
        bash attacks/run_attack.sh check
        ;;
    synthid)
        if (( $# != 1 )); then usage >&2; exit 2; fi
        # The plan marks n5 controlled complete: rerun a context only when asked for.
        contexts="${SYNTHID_CONTEXTS:-n5 n2}"
        for context in $contexts; do
            input="data/wm_synthid_${context}.jsonl"
            if [[ ! -s "$input" ]]; then
                printf 'Missing SynthID input: %s\n' "$input" >&2
                exit 1
            fi
        done
        # Defaults reproduce the pinned OpenAI run. The official DeepSeek rerun uses:
        #   SYNTHID_BACKEND=cloud SYNTHID_MODEL=deepseek-flash \
        #   SYNTHID_API_BASE=https://api.deepseek.com SYNTHID_REASONING_EFFORT=none \
        #   SYNTHID_OUT_DIR=data/attack_final/deepseek_official \
        #   SYNTHID_TAG_PREFIX=attacked_synthid SYNTHID_CACHE=data/paraphrase_cache_synthid.jsonl
        backend="${SYNTHID_BACKEND:-openai}"
        out_dir="${SYNTHID_OUT_DIR:-$final_dir/openai}"
        cache="${SYNTHID_CACHE:-$final_cache}"
        tag_prefix="${SYNTHID_TAG_PREFIX:-synthid}"
        # The plan disables thinking for every run; default it instead of hoping an env var
        # is set, because an unset var silently buys reasoning tokens.
        reasoning="${SYNTHID_REASONING_EFFORT:-none}"
        extra=(--reasoning-effort "$reasoning")
        [[ -n "${SYNTHID_MODEL:-}" ]] && extra+=(--model "$SYNTHID_MODEL")
        [[ -n "${SYNTHID_API_BASE:-}" ]] && extra+=(--api-base "$SYNTHID_API_BASE")
        require_pilot_usage
        outputs=()
        for context in $contexts; do
            tag="${tag_prefix}_${context}_${backend}"
            output="$out_dir/${tag}_wm.jsonl"
            outputs+=("$output")
            if [[ -s "$output" ]] && "$python" attacks/check_attacks.py "$output" >/dev/null 2>&1; then
                printf 'Reusing completed %s (not rerun)\n' "$output"
                continue
            fi
            "$python" attacks/attack.py --backend "$backend" --device "${ATTACK_DEVICE:-cuda}" \
                --limit 200 --watermark-family synthid --output-tag "$tag" \
                --inputs "data/wm_synthid_${context}.jsonl" \
                --out-dir "$out_dir" --cache "$cache" "${extra[@]}"
        done
        # Cost-model gates before any number can be quoted from these files.
        "$python" attacks/check_cost_model.py usage "$cache" --require-zero-reasoning
        "$python" attacks/check_cost_model.py config "${outputs[@]}"
        check_outputs "${outputs[@]}"
        ;;
    check)
        shift
        if (( $# )); then
            check_outputs "$@"
        else
            shopt -s nullglob
            summary=$(check_outputs \
                "$final_dir/local/attacked_kgw_local_wm.jsonl" \
                "$final_dir/local/attacked_kgw_local_human.jsonl" \
                "$final_dir/openai/attacked_kgw_openai_wm.jsonl" \
                "$final_dir/openai/attacked_kgw_openai_human.jsonl" \
                "$final_dir/openai"/attacked_synthid_*.jsonl)
            printf '%s\n' "$summary" > "$final_dir/quality_summary.json"
            printf 'Wrote %s/quality_summary.json\n' "$final_dir"
        fi
        ;;
    review)
        shift
        exec "$python" attacks/manual_review.py "$@"
        ;;
    help)
        usage
        ;;
    *)
        "$python" attacks/attack.py "$@"
        ;;
esac
