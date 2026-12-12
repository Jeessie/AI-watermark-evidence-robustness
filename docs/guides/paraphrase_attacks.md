# Paraphrase attacks: controlled rewriting and semantic quality

The controlled 25%, 50%, and 100% sentence-rewrite experiments cover KGW, SynthID-Text, and human controls. Acceptance requires at least 90% actual sentence coverage at the 100% setting, a rejection-rate comparison against the midterm local baseline, and a manual audit of 60–100 attacked records. See the [final report plan](../plan/final_report_plan.md).

## What is implemented

- [attack.py](../../attacks/attack.py) preserves the seeded sentence order and shares the same accepted replacements across all three nested strengths. At each strength, a sentence with no passing candidate stays as written in the source. The unfinished final sentence is excluded from the eligible sentence count.
- The OpenAI backend uses the pinned `gpt-5.4-mini-2026-03-17` snapshot. It requests three candidates per sentence by default using three rewrite prompts, temperature 0.7, and top-p 1. The [cloud client](../../attacks/cloud_paraphrase.py) runs concurrent requests, retries transient errors, and saves the request parameters and raw responses in JSONL for replay. The local `Qwen/Qwen2.5-1.5B-Instruct` backend preserves the midterm filters and gives failed sentences one retry.
- The OpenAI [quality checks](../../attacks/paraphrase_quality.py) screen for unchanged text, malformed output, extreme word-count changes, and numeric drift. The numeric check handles forms such as `1,000` and `1000`, `ten` and `10`, and `first` and `1st`. Surviving candidates need MiniLM cosine similarity of at least 0.75 and an entailment prediction in both directions from `cross-encoder/nli-deberta-v3-base`. The pipeline selects the passing candidate with the highest token edit ratio.
- [check_attacks.py](../../attacks/check_attacks.py) checks the JSONL contract and nesting, then reports coverage, similarity, token edit and length ratios, and rejection counts and rates. [manual_review.py](../../attacks/manual_review.py) compares changed passages side by side and saves review decisions by experiment and document.

## Verified pilot results

The live OpenAI pilot used the first two KGW and first two human documents, with local quality checks on CPU. All 12 document-strength records passed automatic document-level quality checks.

| Source at 100% target | Documents | Mean actual sentence coverage | Rewritten / eligible sentences | Candidates passing sentence checks |
| --- | ---: | ---: | ---: | ---: |
| KGW | 2 | 96.3% | 45 / 47 | 128 / 141 |
| Human | 2 | 100.0% | 40 / 40 | 116 / 120 |

Mean coverage is the average of each document’s `n_paraphrased / n_eligible`, so it can differ from the pooled sentence ratio. A cache-only CPU rerun covers all 200 KGW documents and reaches 95.5% mean coverage at the 100% target. It also reports the number and share of original tokens in the skipped trailing fragment. The official DeepSeek rerun covers SynthID n5 controlled and adaptive and n2 controlled; the 100% target reaches 93.5% (n5), 93.5% (n5 adaptive) and 92.9% (n2) mean coverage. Remaining gaps are the full human cloud run, SynthID n2 adaptive, the local-baseline rejection comparison, and the 60–100 record manual audit. Clean SynthID inputs are a handoff from Member 2. See the [attack results report](../reports/attack_results.md) and [official rerun](../../results/h3/attacks/synthid_deepseek_official/README.md).

## Reproduce the pilot

Run the commands from the repository root. The pipeline is merged into `main`; pull the current checkout, no patch is needed.

Use your own Python environment with the attack dependencies available. The script uses `python3` from your current environment. Set `ATTACK_PYTHON` to select a different interpreter, for example `ATTACK_PYTHON=.venv/bin/python bash attacks/run_attack.sh pilot`.

Export `OPENAI_API_KEY` or put it in the Git-ignored `attacks/.env`. A fresh run makes billable API requests and downloads the public Hugging Face models and tokenizer on first use. Reusing the pilot cache gives the same candidates. A fresh cache gives a new sample from the pinned model.

```bash
bash attacks/run_attack.sh pilot
```

The pilot command runs or replays the two-document-per-source OpenAI pilot, verifies the outputs, and prints the quality summary.

## Run the final comparison

The workflow uses the first 200 KGW and human documents for both the OpenAI and local runs. CUDA is the default for the full runs. Set `ATTACK_DEVICE=cpu` if CUDA is unavailable. To reuse the pilot responses, initialize `data/paraphrase_cache.jsonl` from the pilot cache before the first full run.

```bash
bash attacks/run_attack.sh final
```

Once both clean SynthID files are available, run the two SynthID configurations. Each input should use the generation JSONL fields `id`, `source` (`wm` for watermarked text), `text`, and `prompt_ids`. Preserve `doc_id` if the generator provides it.

```bash
bash attacks/run_attack.sh synthid
bash attacks/run_attack.sh check
```

The SynthID command expects `data/wm_synthid_n5.jsonl` and `data/wm_synthid_n2.jsonl`. Set
`SYNTHID_CONTEXTS` (for example `SYNTHID_CONTEXTS=n2`) to run one configuration; a context
whose outputs already validate is reused, not regenerated. `SYNTHID_REASONING_EFFORT`
defaults to `none`, because an unset variable silently buys thinking tokens the plan does
not budget. Before the rewrite the pilot cache must show `reasoning_tokens = 0`, and after
it `attacks/check_cost_model.py` rejects the run if any request reported reasoning tokens or
if the conditions disagree on model, backend or reasoning effort. The check command writes
`data/attack_final/quality_summary.json` from the KGW and human comparison and any completed
SynthID runs. Pass explicit JSONL paths to check a subset and print its summary.

Rerun with the same inputs and device to resume. Completed records are skipped and cached API responses are reused. Run jobs sharing the same cache sequentially. For alternative inputs or settings, use the direct runner flags with a new output path. See `bash attacks/run_attack.sh --help`.

For the comparison table, use `actual_attack_frac` on the 100% rows for coverage and `candidate_rates` for the rejection breakdown. Each candidate contributes one outcome, based on the first check it fails. The denominator is the number of candidates generated for the selected sentences in that strength. The three strengths reuse candidates, so keep their totals separate. The committed midterm JSONL lacks per-candidate rejection counts. The local rerun supplies those counts.

## Audit and deliver

Run the interactive audit after generation completes. The example samples ten KGW records from the 100% condition. Repeat with the corresponding original and attacked files for human and SynthID text and with other attack strengths to reach 60–100 reviewed records. Record the sample counts by source and strength.

```bash
bash attacks/run_attack.sh review \
    --original data/wm.jsonl \
    --attacked data/attack_final/openai/attacked_kgw_openai_wm.jsonl \
    --attack-frac 1.0 --count 10 --seed 123 \
    --decisions configs/attack_manual_review.json
```

Flag concrete meaning changes such as altered names, numbers, negation, or certainty. The tool records the decision and reason and updates validity in the attacked JSONL. Manual approval preserves any automatic rejection. Rerun the quality summary after review.

Hand off the clean and attacked JSONLs, candidate cache, quality summary, and review decisions. The attacked JSONL has stable `id` and `doc_id`, `watermark_family`, `attack_type` (`nested_25`, `nested_50`, or `nested_100`), `prompt_ids`, and the attacked text and token IDs. Evaluation should use the matching clean input and retain only `valid=true` rows for detection, while reporting invalid counts in the quality summary. Human controls can be reused for detector-specific scoring. The detector team supplies the per-token scores and deduplication masks.

Report the final coverage, candidate rejection rates, and human audit outcomes in [attack_results.md](../reports/attack_results.md) and the final report’s **Controlled Paraphrasing Fix & Semantic Quality Audit** section.
