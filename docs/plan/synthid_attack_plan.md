# SynthID attacked-set execution plan

Status: the SynthID **n5 controlled** run is complete. This note records its actual cost
and quality, then plans the remaining n2 controlled and n5 adaptive runs. The provider URL
is withheld; the published attack rows use a redacted `api_base`.

> **Update (2026-12-11):** the official DeepSeek rerun completed n5 controlled, n5 adaptive
> and n2 controlled under one fixed attacker. Reviewed data are in
> `data/attack_final/deepseek_official/` and full H3 tables in
> `results/h3/attacks/synthid_deepseek_official/full/`. Only **n2 adaptive** remains. The
> request-count and cost notes below are retained as the original planning record.

## The short answer

The attack itself is **not a multi-day compute job**. With a working API key, the pinned
model snapshot and the semantic-quality models installed, both SynthID configurations can
be attacked in roughly:

| Scope | New API calls | Wall-clock estimate | Status |
| --- | ---: | ---: | --- |
| Controlled nested, n5 only | 10,917 | ~15–40 min | **Done**: 10,965 calls, 600/600 valid, ~$0.75 (archived flash run) |
| Controlled nested, n5 + n2 | 22,320 | ~30–80 min | **Done** in the official rerun: 600/600 valid per config |
| Controlled + adaptive proxy, n5 + n2 | ~43,000 unique calls | ~2–4 h | n5 controlled/adaptive and n2 controlled done; n2 adaptive pending |

Add roughly 20–40 minutes for H3 score extraction and evaluation. The pipeline now accepts
the official paths by default (`--synthid-attacks official`); no code change is needed.

For the remaining runs, the constraints are:

1. The cloud endpoint and key must be supplied through environment variables.
2. The model/snapshot must stay fixed for the remaining SynthID runs. If it changes, rerun
   the n5 controlled baseline before comparing attack fractions.
3. `sentence-transformers` is installed in the local `.venv` at the pinned
   `3.3.1` / `transformers 4.46.3` combination; the MiniLM, NLI and tokenizer downloads are
   cached under `.cache/huggingface`.
4. The current machine is CPU-only. Use `--device cpu`; NLI/embedding time is included in
   the ranges above.

## Completed n5 controlled run

The third-party cloud endpoint was used with `deepseek-v4.1-flash` and
`reasoning_effort = "none"`. The full run took two attempts because the first process was
interrupted; cache reuse made the resume lossless.

| Item | Value |
| --- | ---: |
| Documents | 200 |
| Rows | 600 (200 x 25/50/100%) |
| Valid rows | 600 |
| Requests | 10,965 |
| Prompt tokens | 1,034,240 |
| Completion tokens | 363,536 |
| Reasoning tokens | 0 |
| Estimated list cost | **$0.7465** at $0.30/M input + $1.20/M output |
| 100% coverage | 94.2% |
| 100% `token_kept` | 57.7% |
| 100% document similarity | 0.944 |

Published attack: `data/attack_final/flash/attacked_synthid_n5_flash_wm.jsonl`.
Published H3 tables and quality: `results/h3/attacks/synthid_n5_controlled/`.

The attack model differs from the KGW attack model. Within-SynthID detector comparisons
are valid; cross-family attack-strength comparisons are not controlled.

## Exact request count

The controlled attack requests three candidates per eligible complete sentence. Counts were
computed from the committed SynthID panels and the existing cache:

| Input | Documents | Eligible sentences | Candidate calls | Cache hits | New calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| `data/wm_synthid_n5.jsonl` | 200 | 3,672 | 11,016 | 99 | **10,917** |
| `data/wm_synthid_n2.jsonl` | 200 | 3,851 | 11,553 | 150 | **11,403** |
| Total | 400 | 7,523 | 22,569 | 249 | **22,320** |

The cache hit rate is about 1%. The existing KGW cache cannot be reused because the
SynthID continuations are different text, even though they share prompts and document IDs.

Adaptive proxy adds a second round on the sentences improved in round 1. The KGW run
improved 4,265/4,492 sentences, so a similar SynthID run would add roughly 20,000–21,000
new calls. If controlled runs go first, adaptive round 1 reuses their cache exactly; only
round 2 is new.

## Runtime basis and uncertainty

The committed KGW controlled run contains 200 documents and 13,476 candidate calls. Its
per-document `elapsed_seconds` is about 3.47 s, duplicated across the three output rows, so
the implied wall time is about 12 minutes if that field includes the API calls. That is a
useful lower bound, not a guarantee: the cache may have been warmed by an earlier run, and
the original run may have had different API latency and rate limits.

Use a range rather than a point estimate:

- **Optimistic:** ~20–30 min for both controlled runs at 8 workers with fast responses.
- **Realistic:** ~45–90 min including retries, rate limits and CPU semantic checks.
- **With adaptive:** ~2–4 h total.
- **If the model snapshot is unavailable:** add a full KGW baseline rerun, which is another
  controlled run of the same size and pushes the job to a day or more.

Token volume is small. The existing cache averages about 93 prompt tokens and 29 completion
tokens per call, so 22,320 calls are roughly 2.1M prompt tokens and 0.65M completion tokens.
At mini-model pricing this is normally dollars, not hundreds of dollars; confirm the actual
snapshot price before launching.

### Thinking / reasoning tokens

The estimate above is **non-thinking**. All 26,151 records in the committed KGW cache were
produced with `reasoning_effort = "none"` and report
`completion_tokens_details.reasoning_tokens = 0`. The 29-token average is visible answer
tokens only.

This matters for a custom base URL. The `cloud` backend does not currently send
`reasoning_effort`; if the provider defaults to a thinking mode, hidden reasoning tokens
are usually billed as output tokens and can multiply the cost. The rewrite task is a short
sentence transformation; thinking is unnecessary and should be explicitly disabled
(for example with `reasoning_effort: "none"` / `"minimal"`, or the provider's equivalent
`enable_thinking: false`).

Sensitivity for n5 controlled (10,917 calls, 1.02M input tokens), at $0.40/M input and
$1.60/M output:

| Reasoning tokens per call | Output tokens | Estimated cost |
| ---: | ---: | ---: |
| 0 | 0.32M | $0.92 |
| 100 | 1.41M | $2.66 |
| 300 | 3.59M | $6.16 |
| 500 | 5.78M | $9.65 |

At $2.50/M input and $10/M output, the same rows are $5.72, $16.64, $38.47 and $60.31.
Do not launch the full run until the pilot's `usage` block shows
`reasoning_tokens = 0` (or is explicitly included in the projection).

## Prerequisites

From the repository root:

```bash
# 1. API key. The official OpenAI backend reads OPENAI_API_KEY or attacks/.env.
export OPENAI_API_KEY=...
# or: printf 'OPENAI_API_KEY=%s\n' "$KEY" > attacks/.env

# A custom OpenAI-compatible base URL uses the cloud backend and its own variable.
export PARAPHRASE_API_KEY=...

# 2. Attack dependencies and models
# Already installed in this checkout at the pinned combination:
#   sentence-transformers 3.3.1, transformers 4.46.3, tokenizers 0.20.3
# The first run downloaded:
#   sentence-transformers/all-MiniLM-L6-v2
#   cross-encoder/nli-deberta-v3-base
#   Qwen/Qwen2.5-1.5B tokenizer
```

The environment has `torch 2.5.1+cpu`, `transformers 4.46.3`, `tokenizers 0.20.3`,
`sentence-transformers 3.3.1` and `scipy 1.18.1`. Do not install an unpinned
`sentence-transformers`: it can upgrade `transformers` and break the SynthID code.

## Commands

### Controlled nested attack

The convenience script runs both n5 and n2:

```bash
ATTACK_PYTHON=.venv/bin/python ATTACK_DEVICE=cpu bash attacks/run_attack.sh synthid
```

For a faster n5-only run:

```bash
.venv/bin/python attacks/attack.py \
  --backend openai --device cpu --workers 8 --limit 200 \
  --watermark-family synthid --output-tag synthid_n5_openai \
  --inputs data/wm_synthid_n5.jsonl \
  --out-dir data/attack_final/openai \
  --cache data/paraphrase_cache.jsonl
```

Output:

```text
data/attack_final/openai/attacked_synthid_n5_openai_wm.jsonl
```

The n2 command is identical with `n2` in the input and tag. The cache is shared, so running
n5 and n2 sequentially is safe and resumable.

### Adaptive proxy

After the controlled run, reuse the same cache for round 1:

```bash
.venv/bin/python attacks/adaptive_attack.py \
  --input data/wm_synthid_n5.jsonl \
  --out data/attacked_adaptive_synthid_n5.jsonl \
  --watermark-family synthid --device cpu --workers 8 --limit 200 \
  --cache data/paraphrase_cache.jsonl
```

Repeat for n2 with a separate `--out`. The adaptive runner refuses to share the KGW default
output path, so the explicit SynthID path is required.

### Validate before scoring

```bash
.venv/bin/python attacks/check_attacks.py --verify-tokens --candidate-outcomes \
  data/attack_final/openai/attacked_synthid_n5_openai_wm.jsonl \
  data/attack_final/openai/attacked_synthid_n2_openai_wm.jsonl

.venv/bin/python attacks/check_attacks.py --verify-tokens --candidate-outcomes \
  data/attacked_adaptive_synthid_n5.jsonl data/attacked_adaptive_synthid_n2.jsonl
```

Before the full run, inspect the pilot's provider usage. Use a separate cache for this
provider so the totals are not mixed with the KGW cache:

```bash
.venv/bin/python - <<'USAGE'
import json
prompt = completion = reasoning = 0
for line in open("data/paraphrase_cache_synthid.jsonl", encoding="utf-8"):
    usage = json.loads(line)["response"]["usage"]
    prompt += usage["prompt_tokens"]
    completion += usage["completion_tokens"]
    reasoning += (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
print({"prompt": prompt, "completion": completion, "reasoning": reasoning})
USAGE
```

If `reasoning` is nonzero, stop and disable thinking before launching 200 documents.

Checks to report:

- 600 rows per controlled config (200 documents x 3 fractions), with valid counts.
- 25% paraphrased indices are a subset of 50%, which are a subset of 100%.
- 100% target coverage should be at least 90% of eligible sentences; report `token_kept`.
- Every attacked row has `valid`, `attack_type`, `prompt_ids`, `token_ids` and
  `candidate_outcomes`.
- Invalid records are counted, not silently dropped from the denominator.

## H3 integration

The scoring extractor reads `attack_type` from each attacked row, so no change is needed in
`detection/extract_synthid_scores.py`. `scripts/run_h3_pipeline.py::build_jobs` now maps the
SynthID `controlled` and `adaptive` cohorts to family-specific paths:

```text
controlled -> data/attack_final/flash/attacked_<family>_flash_wm.jsonl
adaptive   -> data/attacked_adaptive_<family>.jsonl
```

The n5 controlled run is complete:

```bash
.venv/bin/python scripts/run_h3_pipeline.py   --families synthid_n5 --cohorts controlled   --keys 0 --workers 8 --out artifacts/h3_synthid_n5
```

Published outputs: `results/h3/attacks/synthid_n5_controlled/`.

For the remaining n2 controlled and n5 adaptive runs:

```bash
.venv/bin/python scripts/run_h3_pipeline.py   --families synthid_n2 --cohorts controlled   --keys 0 --workers 8 --out artifacts/h3

.venv/bin/python scripts/run_h3_pipeline.py   --families synthid_n5 --cohorts adaptive \
  --keys 0 --workers 8 --out artifacts/h3
```

Expected score volume: 200 documents x 3 controlled fractions x 600 positions x 30 layers
per config, plus the adaptive rows. This is CPU work but small relative to the API calls.
Publish only reviewed tables; keep score caches under git-ignored `artifacts/h3/`.

## Recommended scope

The minimum cross-family evidence is now complete:

1. **Done:** n5 controlled nested 25/50/100.
2. **Next:** n5 adaptive proxy. Round 1 should hit the controlled cache; only round 2 is
   new, about 10,000 calls and roughly $0.7 at the measured price.
3. **Then:** n2 controlled. About 11,400 calls and roughly $0.8.
4. **Defer:** `adaptive_oracle` and `cross_llm_2round`. They are separate implementations
   and would delay the remaining SynthID evidence.

## Decision rule

- n5 controlled is complete; do not rerun it unless the model or cache changes.
- Run n5 adaptive next: it is the strongest remaining test and reuses the controlled cache.
- Run n2 controlled after that only if the short-context ablation is needed for the report.
- Keep the same model and `reasoning_effort = "none"` for all remaining runs; changing
  either invalidates direct comparisons with the completed n5 controlled result.
