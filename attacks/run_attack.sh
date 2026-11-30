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
Use --help for the attacks/attack.py flags.
USAGE
}

check_outputs() {
    "$python" attacks/check_attacks.py --verify-tokens --candidate-outcomes "$@"
}

case "${1:-}" in
    pilot)
        if (( $# != 1 )); then usage >&2; exit 2; fi
        "$python" attacks/attack.py --backend openai --device "${ATTACK_DEVICE:-cpu}" --limit 2 --workers 4 \
            --out-dir "$pilot_dir" --cache "$pilot_dir/paraphrase_cache.jsonl"
        check_outputs "$pilot_dir/attacked_kgw_openai_wm.jsonl" \
            "$pilot_dir/attacked_kgw_openai_human.jsonl"
        ;;
    final)
        if (( $# != 1 )); then usage >&2; exit 2; fi
        "$python" attacks/attack.py --backend openai --device "${ATTACK_DEVICE:-cuda}" --limit 200 \
            --inputs data/wm.jsonl data/human.jsonl \
            --out-dir "$final_dir/openai" --cache "$final_cache"
        "$python" attacks/attack.py --backend local --device "${ATTACK_DEVICE:-cuda}" --limit 200 \
            --inputs data/wm.jsonl data/human.jsonl --output-tag kgw_local \
            --out-dir "$final_dir/local"
        bash attacks/run_attack.sh check
        ;;
    synthid)
        if (( $# != 1 )); then usage >&2; exit 2; fi
        for context in n5 n2; do
            input="data/wm_synthid_${context}.jsonl"
            if [[ ! -s "$input" ]]; then
                printf 'Missing SynthID input: %s\n' "$input" >&2
                exit 1
            fi
        done
        for context in n5 n2; do
            "$python" attacks/attack.py --backend openai --device "${ATTACK_DEVICE:-cuda}" --limit 200 \
                --watermark-family synthid --output-tag "synthid_${context}_openai" \
                --inputs "data/wm_synthid_${context}.jsonl" \
                --out-dir "$final_dir/openai" --cache "$final_cache"
        done
        check_outputs "$final_dir/openai/attacked_synthid_n5_openai_wm.jsonl" \
            "$final_dir/openai/attacked_synthid_n2_openai_wm.jsonl"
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
