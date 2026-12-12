# Member 5 adaptive proxy results

The first Member 5 experiment implements `adaptive_proxy` in [adaptive_attack.py](../../attacks/adaptive_attack.py). It proposes three rewrites per eligible sentence using the pinned OpenAI snapshot from Member 4. It applies the shared numeric, cosine similarity, and bidirectional entailment checks against the original sentence in every round. It keeps a candidate when its token edit ratio against the original exceeds that of the current rewrite. The next round starts from the improved rewrites. The KGW detector runs after the search finishes.

## KGW pilot results

The two documents are the same KGW examples used in the controlled-paraphrase pilot. The run reused the first-round responses and requested a second round for sentences successfully rewritten in the first round. Both final documents passed automatic quality checks.

| Document | Rewritten / eligible | Token kept after one round | Token kept after two rounds | New unigram share | Final cosine similarity | KGW z after one round | KGW z after two rounds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c4_6390` | 25 / 27 | 0.640 | 0.572 | 0.207 | 0.973 | 11.68 | 10.49 |
| `c4_559` | 20 / 20 | 0.682 | 0.597 | 0.210 | 0.965 | 9.37 | 7.58 |

Token kept measures the fraction of original token positions matched by `SequenceMatcher`. New unigram share measures the fraction of distinct rewritten token IDs absent from the stored original token IDs. The z-scores use each version’s full token sequence, with original prompt context and without deduplication. Both two-round outputs exceeded the midterm threshold of 4. A two-document full-length comparison cannot establish a detection-power curve or an estimate of minimum reading length.

## Reproduce the pilot

Use an environment with the attack dependencies and set `ATTACK_PYTHON` if you want an interpreter other than `python3`. OpenAI credentials can come from `attacks/.env` or the environment. Supply the pilot response cache at the specified path to replay the same candidates. On a fresh workspace, first copying the controlled-paraphrase pilot cache there reuses its first-round requests. The default CPU device is sufficient for this pilot.

```bash
bash attacks/run_adaptive_attack.sh --limit 2 \
    --out data/attack_pilot_adaptive/attacked_adaptive_kgw.jsonl \
    --cache data/attack_pilot_adaptive/paraphrase_cache.jsonl
```

The output carries a distinct attacked record ID, the original ID, the stable document ID, the attack type, the watermark family, the source, and round-level candidate and edit statistics. The saved pilot also includes `attack_strength.csv` and the KGW flag files in `data/attack_pilot_adaptive/`. The full KGW proxy run is reported below.

## Full KGW adaptive-proxy run

All 200 original KGW documents produced one adaptive-proxy output, and all 200 passed automatic document-level checks. The run rewrote 4,265 of 4,492 eligible sentences. Average coverage across documents was 95.5%. The first round retained 67.6% of original token positions on average, and the second round brought that down to 58.6%. The final outputs had a mean new-unigram share of 20.6% and a mean document cosine similarity of 0.960.

| Detector at nominal α = 0.01 | Clean (L^*) | Adaptive proxy (L^*) | Adaptive detections by 600 raw tokens |
| --- | ---: | ---: | ---: |
| Fixed-length z-test | 25 | 150 | 200 / 200 |
| Betmix with bigram deduplication | 50 | 300 | 198 / 200 |

Here (L^*) is the first budget on the tested grid of 25, 50, 75, 100, 150, 200, 300, 400, 500, and 600 raw tokens that reaches at least 90% detection. Fixed-z applies the one-sided 1% normal threshold once to the available prefix at each budget. Betmix rejects at its first crossing of 100, mapped back to the raw-token position of the corresponding first-occurrence bigram. Both detectors use the text available up to the budget. Both exceeded 90% by 600 tokens after rewriting. The comparison uses nominal thresholds and clean positives paired by document, with empirical false-positive calibration left to the final evaluation. At the stricter midterm full-document threshold of (z>4), detection declined from 200/200 to 197/200.

Files for the detector and report teams:

- [Adaptive KGW JSONL](../../data/attacked_adaptive_kgw.jsonl) and [OpenAI response cache](../../data/paraphrase_cache.jsonl)
- [Per-document attack metrics](../../results/attacks/adaptive_proxy_kgw/attack_strength.csv), [raw-token detection rates](../../results/attacks/adaptive_proxy_kgw/raw_token_power.csv), and [summary](../../results/attacks/adaptive_proxy_kgw/quality_summary.json)

Reproduce the generation and feature extraction from the repository root. The default cache and output paths let the runner resume the same configuration.

```bash
bash attacks/run_adaptive_attack.sh --device cuda --workers 32 --limit 200
"${ATTACK_PYTHON:-python3}" detection/extract_flags.py \
    data/wm.jsonl --out data/flags_kgw_adaptive_clean.jsonl
"${ATTACK_PYTHON:-python3}" detection/extract_flags.py \
    data/attacked_adaptive_kgw.jsonl --out data/flags_attacked_adaptive_kgw.jsonl
HF_HOME="$PWD/.cache/huggingface" "${ATTACK_PYTHON:-python3}" detection/attack_strength.py \
    data/attacked_adaptive_kgw.jsonl --orig data/wm.jsonl \
    --tokenizer Qwen/Qwen2.5-1.5B --out results/attacks/adaptive_proxy_kgw/attack_strength.csv
```

Detector-aware search and cross-model paragraph rewriting are pending. The official DeepSeek rerun completes the SynthID n5 controlled and adaptive attacks and the n2 controlled attack under `results/h3/attacks/synthid_deepseek_official/`. In the n5 adaptive run, mean sentence coverage is 93.5% and mean `token_kept` is 47.5%; at nominal alpha = 1% `avg` detects 184/200 by 600 raw tokens (median 194.5) and Betmix 168/200 (median 274). Betmix does not reach 90% within 600 tokens on this condition. SynthID n2 adaptive remains missing.

## Paired comparison with a single round

The [full controlled KGW run](attack_results.md#kgw-全量-openai-一轮改写) provides
one-round outputs for all 200 documents. Using the same raw-token grid, nominal
1% thresholds, and paired documents, the second round shifted Betmix's first
grid budget at 90% detection from 150 to 300 raw tokens. At 150 tokens, detection
dropped from 182/200 to 146/200. At 600 tokens, both conditions detected 198/200
using the available prefix. Fixed-z's first grid budget at 90% rose from 100 to
150 tokens. See the [paired power curves](../../results/attacks/controlled_kgw/paired_raw_token_power.csv).
