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
  bash B/run_attack.sh pilot          Run or replay the OpenAI pilot and check its outputs
  bash B/run_attack.sh final          Run the full KGW and human OpenAI/local comparison
  bash B/run_attack.sh synthid        Run OpenAI rewrites on the n5 and n2 SynthID inputs
  bash B/run_attack.sh check [FILES]  Validate outputs and report candidate rejection rates
  bash B/run_attack.sh review [ARGS]  Open the interactive audit
  bash B/run_attack.sh [FLAGS]        Pass flags directly to B/attack.py

ATTACK_DEVICE defaults to cpu for pilot and cuda for final and synthid.
Check without files writes data/attack_final/quality_summary.json.
ATTACK_PYTHON defaults to python3 on PATH. Set it to use another interpreter.
The OpenAI backend accepts an exported OPENAI_API_KEY or B/.env.
Use --help for the B/attack.py flags.
USAGE
}

check_outputs() {
    "$python" B/check_attacks.py --verify-tokens --candidate-outcomes "$@"
}

case "${1:-}" in
    pilot)
        if (( $# != 1 )); then usage >&2; exit 2; fi
        "$python" B/attack.py --backend openai --device "${ATTACK_DEVICE:-cpu}" --limit 2 --workers 4 \
            --out-dir "$pilot_dir" --cache "$pilot_dir/paraphrase_cache.jsonl"
        check_outputs "$pilot_dir/attacked_kgw_openai_wm.jsonl" \
            "$pilot_dir/attacked_kgw_openai_human.jsonl"
        ;;
    final)
        if (( $# != 1 )); then usage >&2; exit 2; fi
        "$python" B/attack.py --backend openai --device "${ATTACK_DEVICE:-cuda}" --limit 200 \
            --inputs data/wm.jsonl data/human.jsonl \
            --out-dir "$final_dir/openai" --cache "$final_cache"
        "$python" B/attack.py --backend local --device "${ATTACK_DEVICE:-cuda}" --limit 200 \
            --inputs data/wm.jsonl data/human.jsonl --output-tag kgw_local \
            --out-dir "$final_dir/local"
        bash B/run_attack.sh check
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
            "$python" B/attack.py --backend openai --device "${ATTACK_DEVICE:-cuda}" --limit 200 \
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
        exec "$python" B/manual_review.py "$@"
        ;;
    help)
        usage
        ;;
    *)
        "$python" B/attack.py "$@"
        ;;
esac
