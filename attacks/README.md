# Paraphrase attacks

Code for the controlled and adaptive rewrite attacks. Results and operating guides live in `docs/`:

- Controlled nested paraphrase results: [docs/reports/attack_results.md](../docs/reports/attack_results.md)
- Adaptive proxy results: [docs/reports/adaptive_attack_results.md](../docs/reports/adaptive_attack_results.md)
- Pipeline operation and audit: [docs/guides/paraphrase_attacks.md](../docs/guides/paraphrase_attacks.md)
- Shared schema: [docs/contracts/data_schema.md](../docs/contracts/data_schema.md)

## Files

```text
attack.py               controlled nested paraphrase (local or cloud backend)
cloud_paraphrase.py     pinned-snapshot chat client, retries, JSONL response cache
paraphrase_quality.py   numeric equivalence, length checks, MiniLM cosine, bidirectional NLI
adaptive_attack.py      adaptive proxy search; adaptive_oracle and cross_llm_2round are TODO
check_attacks.py        attacked-JSONL contract, nesting, coverage, rejection attribution
manual_review.py        side-by-side audit; writes configs/attack_manual_review.json
apply_attack_review.py  apply recorded decisions to attacked JSONL
sanity_attack.py        KGW detection sanity check of original vs attacked text
run_attack.sh           pilot / final / synthid / check / review entry points
run_adaptive_attack.sh  adaptive attack entry point
setup_attack_env.sh     conda env with attack dependencies
requirements-attack.txt attack-only dependencies
```

## Backends

The **cloud** backend is the default for new runs. It pins
`gpt-5.4-mini-2026-03-17`, requests three candidates per sentence with three prompt styles
(temperature 0.7, top-p 1.0), retries transient errors, and stores every request and raw
response in the cache so reruns cost nothing and do not drift. Candidates must pass the
numeric-equivalence, word-count, single-line, completeness, MiniLM (≥ 0.75), and
bidirectional NLI checks; the passing candidate with the highest token edit ratio wins.

The local backend (`Qwen/Qwen2.5-1.5B-Instruct`) preserves the midterm behaviour (one retry,
no NLI) and exists to reproduce the 68.6 % coverage baseline and its rejection attribution.
It is not the backend used for new report numbers.

## Run

From the repository root:

```bash
# Pilot: two KGW and two human documents, replayable from the cache.
bash attacks/run_attack.sh pilot

# Full comparison: 200 KGW + 200 human, cloud and local arms.
bash attacks/run_attack.sh final

# Contract check + candidate rejection attribution.
bash attacks/run_attack.sh check

# Human audit (60–100 records across sources and strengths).
bash attacks/run_attack.sh review --original data/wm.jsonl \
    --attacked data/attack_final/openai/attacked_kgw_openai_wm.jsonl \
    --attack-frac 1.0 --count 10 --seed 123

# Adaptive proxy.
bash attacks/run_adaptive_attack.sh --device cuda --workers 32 --limit 200 \
    --out data/attacked_adaptive_kgw.jsonl --cache data/paraphrase_cache.jsonl
```

Credentials: `OPENAI_API_KEY` in the environment or in the git-ignored `attacks/.env`. Set
`ATTACK_PYTHON` to choose the interpreter. Run jobs that share a cache sequentially; a
changed configuration requires a new output path (the scripts refuse to append).

SynthID rewrites (`bash attacks/run_attack.sh synthid`) wait on `data/wm_synthid_n5.jsonl` and
`data/wm_synthid_n2.jsonl` from Member 2.

## Outputs

- `data/attack_final/openai/`: committed controlled KGW run (600 records, all valid).
- `data/attack_final/local/`: local baseline (created by `run_attack.sh final`).
- `data/attack_final/quality_summary.json`: coverage and rejection rates per source/strength.
- `data/paraphrase_cache.jsonl`: shared cloud response cache (replay source of truth).
- `data/attacked_adaptive_kgw.jsonl`: adaptive proxy output for the 200 KGW documents.

Detection uses only `valid=true` rows; invalid records stay in the JSONL and in the
summary. Attack text is neither padded nor truncated: the detector takes the available
prefix, and stopping times must be mapped to raw tokens.
