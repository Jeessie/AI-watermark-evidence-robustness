# Data contract: files, records, and evaluation conventions

This contract is frozen before SynthID-Text and the adaptive attacks are wired in, so that
KGW and SynthID records flow through the same `detection/` code. Change it only with a
reviewed PR that updates every producer, consumer, and test.

## 1. Canonical document identity

- `doc_id` is the join key for every paired comparison (clean vs. attacked, Signal
  Retention, document-clustered bootstrap).
- `c4hf_N` and `c4_N` denote the same C4 source document. The canonical identity helper is
  `data_contract.doc_id()`; every rewrite inherits the original document's `doc_id`.
- A document's calibration/test split is inherited from `data/task1/manifest.json` and is
  immutable. Never re-split after inspecting outcomes.
- Prompt documents and human-control documents are disjoint by construction; keep it that way
  when expanding the corpus.

## 2. Frozen paths (hash-pinned, do not move or rewrite)

| Path | Role | Integrity |
| --- | --- | --- |
| `data/prompts.jsonl` | 200 × 50-token midterm prompts | `data/task1/manifest.json` → `baseline_sha256` |
| `data/human.jsonl` | 500 × 600-token midterm human controls | same |
| `data/wm.jsonl` | 200 × 600-token KGW watermarked positives (key 0) | same |
| `data/task1/` | 300 prompts, 2,000 humans, 1,000/1,000 split, 300 model controls, manifests | `data/task1/manifest.json` → `output_sha256` |
| `configs/KGW_g025.json`, `configs/keys_20.json` | KGW detector configuration and 20 fixed keys | `results/task1/audit.json`, generation manifest |
| `results/task1/` | Published Task 1 calibration artefacts, figures, draft | `results/task1/handoff_manifest.json` |

Verification:

```bash
python3 scripts/verify_task1_handoff.py   # standard library only, no model
python scripts/verify_kgw.py data/wm.jsonl data/human.jsonl   # needs torch + MarkLLM
```

`flags_md5` must be `wm=5d98d773dd` and `human=6375f943cb`. A mismatch means the KGW green
lists were rebuilt incorrectly, not that the data changed.

## 3. Generation records (clean text)

KGW watermarked and unwatermarked model controls:

| Field | Type | Meaning |
| --- | --- | --- |
| `id` | str | record identity; `c4_N` for the midterm set |
| `source` | str | `wm`, `nowm`, or `human` |
| `prompt_ids` | list[int] | 50-token prompt prefix; the last token seeds the first KGW green list |
| `token_ids` | list[int] | exactly 600 continuation tokens |
| `text` | str | decoded continuation |

Generation parameters are frozen: base model `Qwen/Qwen2.5-1.5B`, revision
`8faed761d45a263340a0528343f099c05c9a4323`, `new_tokens = 600`, `temperature = 0.7`,
`repetition_penalty = 1.1`, `seed = 123`, left padding. Every generation writes a manifest
with model/asset hashes, prompt hash, hardware, precision, and library versions; appending
under changed settings is refused.

SynthID-Text generation uses the same base protocol and records
`watermark_family = "synthid"`, `ngram_len`, `tournament_layers`, `key_id`, and the frozen
key material hash. Generated paths: `data/wm_synthid_n5.jsonl`, `data/wm_synthid_n2.jsonl`
(configs `configs/SynthID_m30_n5.json`, `configs/SynthID_m30_n2.json`), each with a
`_manifest.json`. Cross-hardware score fingerprints are in `logs/synthid_verification.log`;
`generate_synthid.py --dry-run` shows the protocol.

## 4. Score records (the shared detector input)

Written by `detection/extract_flags.py` (KGW) and
`detection/extract_synthid_scores.py` (SynthID). One JSON object per line:

| Field | Type | KGW | SynthID-Text |
| --- | --- | --- | --- |
| `doc_id` | str | canonical document id | canonical document id |
| `watermark_family` | str | `"kgw"` | `"synthid"` |
| `key_id` | int | 0–19 from `configs/keys_20.json` | 0–19 from the frozen SynthID key set |
| `attack_type` | str | `clean` / `nested_25` / `nested_50` / `nested_100` / `adaptive_proxy` / `adaptive_oracle` / `cross_llm_2round` | same |
| `null_mean` | float | `0.25` (= γ) | `0.5` |
| `scores` | list[float] | per-token green flag 0/1 | `gbar_t = (1/m) Σ_l g_{t,l} ∈ [0, 1]` |
| `dedup_mask` | list[bool] | first occurrence of each `(w_{t-1}, w_t)` bigram | first occurrence of the `(ngram_len - 1)`-token context, within the continuation |
| `raw_len` | int | number of continuation tokens | number of continuation tokens |
| `raw_offset` | int | `0` (may be absent) | `ngram_len - 1`; score `j` belongs to raw continuation token `j + raw_offset` |
| `layer_counts` | optional list[int] | — | Exact unweighted count of binary g-values at each position |
| `tournament_layers` | optional int | — | Number of binary g-values per scored position (30) |
| `scores_decay`, `layer_weights` | optional lists | — | Prespecified weighted score and normalized geometric weights; `scores` remains the equal-weight mean |

KGW records also carry the legacy fields `id`, `source`, `flags`,
`first_occurrence`, and provenance signatures (`hash_key`, `config_signature`,
`input_signature`) so the midterm evaluation code keeps working. Do not drop them.

SynthID-Text conventions (`synthid_cpu.py`, `detection/extract_synthid_scores.py`):

- The upstream generator starts every sequence from an all-zero context, not the prompt, so
  generation sets `skip_first_ngram_calls = True`: the first `ngram_len - 1` continuation
  tokens carry no watermark and are not scored. Detection uses continuation tokens only, for
  watermarked, human, unwatermarked, and attacked text alike.
- A token whose `(ngram_len - 1)`-token context already occurred earlier in the continuation
  was left unwatermarked at generation; it has `dedup_mask = false`. This is the upstream
  rule. The KGW-style rule (context plus current token) is a superset of kept positions and
  may be reported as a sensitivity check.
- Dedup off still scores exactly the `raw_len - raw_offset` positions; nothing is padded.
- The sampling table is drawn on the CPU for reproducibility; cross-hardware equality
  still needs matching verification logs. Its fraction of ones is 0.499008 (seed 123,
  size 65536). That marginal fraction alone does not establish the per-step conditional
  null-mean bound required by betting. Real fixed-key text needs empirical calibration.

Rules:

- `len(scores) == len(dedup_mask)`, and every score lies in `[0, 1]`.
- `raw_len >= len(scores)` and, when `raw_offset` is present, `raw_offset + len(scores) ==
  raw_len`; stopping times map through the **raw** token stream (`raw position = j +
  raw_offset + 1` tokens read), not the deduplicated position count.
- Invalid or manually rejected attack rows are excluded from detection (`valid = true`
  only) but retained in the JSONL and counted in the quality summary.
- Cache reuse is provenance-checked. A changed key, text, or detector configuration requires
  a fresh output path; caches are never reused across a change.
- H3 exact-binomial and generic p-value baselines use unweighted `layer_counts`, not the
  decay-weighted score. A predeclared single look and repeated-prefix peeking are distinct
  decision rules. H3 merged power `condition` isolates family/config/key/cohort/attack so
  `deployment_table.py` cannot combine unrelated curves.

## 5. Attack records

Controlled paraphrase (`attacks/attack.py`) and adaptive proxy (`attacks/adaptive_attack.py`) share:

| Field | Meaning |
| --- | --- |
| `id` | attacked-record id; adaptive records use `<orig_id>:<method>` |
| `orig_id` | original document id (adaptive) |
| `doc_id` | canonical document id, inherited |
| `source` | `wm`, `nowm`, or `human` |
| `watermark_family` | `kgw` or `synthid` |
| `attack_type` | enum above; controlled runs use `nested_{25,50,100}` |
| `attack_frac` | nominal fraction of eligible sentences selected |
| `prompt_ids` | original prompt ids, unchanged |
| `text`, `token_ids` | attacked text and its tokenization |
| `n_sent`, `n_eligible`, `n_paraphrased`, `paraphrased_indices` | sentence accounting; the unfinished final fragment is not eligible |
| `actual_attack_frac` | `n_paraphrased / n_eligible`; the coverage number to report |
| `sim` | document-level MiniLM cosine to the original |
| `token_edit_ratio` | 1 − `SequenceMatcher` token match ratio |
| `token_kept` | matched original token fraction (higher = weaker attack) |
| `len_ratio` | attacked/original token length |
| `skipped_tail_tokens`, `skipped_tail_token_frac` | token share in the unfinished final fragment (controlled runs) |
| `unigram_new`, `passes`, `rounds` | adaptive-only strength/round bookkeeping |
| `candidate_outcomes` | per-candidate first rejection reason; controlled runs tally the document, the adaptive proxy sums its rounds |
| `valid` | automatic + manual verdict; detection uses only `true` |
| `config_hash`, `attack_config` | frozen run configuration; appending under a different hash is refused |

`nested_25 / 50 / 100` are nested: the 50 % run reuses the accepted sentences of the 25 %
run, and the 100 % run reuses both. Report coverage as the mean of per-document
`actual_attack_frac`, and also report the pooled sentence ratio when they differ.

Manual review (`attacks/manual_review.py`) writes decisions to
`configs/attack_manual_review.json` and updates `valid` in the attacked JSONL. A manual
rejection always wins over an automatic pass. Record the sample size by source and strength
in the quality summary.

## 6. Evaluation outputs

| File | Columns / meaning |
| --- | --- |
| `fpr.csv` | `file, dedup, detector, alpha, k, N, fpr, ci_lo, ci_hi` |
| `power_curve.csv` | `file, detector, n, tpr` over the tested budgets |
| `power_curve_raw.csv` | `file, dedup, detector, raw_token_budget, mean_scored_positions, tpr` |
| `stopping.csv` / `stops.csv` | stopping-time quantiles and per-document stopping positions |
| `stopping_raw.csv` | `file, dedup, detector, quantile, value, scored_positions`; `value` is the raw-token budget, or the no-stop rate for `p_no_stop` |
| `stops_raw.csv` | `file, dedup, detector, doc_id, stop_raw, raw_len, scored_positions` |
| `attack.csv` | `file, attack_frac, detector, n, tpr`, plus `L*` and `green_ratio` rows |
| `attack_raw.csv` | `file, dedup, attack_frac, detector, raw_token_budget, mean_scored_positions, tpr`, plus `L*` and `green_ratio` rows |
| `alpha_match.csv` | z threshold matched to the empirical e-process FPR, plus both TPRs |
| `signal_retention.csv` | one row per attacked document: `q_clean`, `q_attack`, `R` |
| `signal_retention_summary.csv` | per-condition `R` mean/median and document-bootstrap CI |
| `deployment_table.csv` | `L*_raw` by family/experiment/attack/detector/alpha; carries `threshold_policy` |
| task 1 CSVs | `fpr_20key_bootstrap.csv`, `alpha_match_oos.csv`, `dedup_ablation.csv`, `baseline_ci_comparison.csv` (see `docs/guides/kgw_calibration.md`) |
| raw-token attack curves | `condition, detector, alpha, raw_token_budget, detected, total, rate, ci_lo, ci_hi` |
| H3 outputs | `results/h3/tables/{stopping,power_curve,fpr_key_bootstrap}.csv`, `results/h3/figures/h3_power.png`, `results/h3/deployment/inputs/*.csv`, `results/h3/attacks/synthid_n5_controlled/`, `results/h3/attacks/synthid_deepseek_official/`; scratch score caches and `stops.csv` live under git-ignored `artifacts/h3/` |
| held-out score calibration | `results/h3/calibration/*_alpha_match.csv`: threshold fitted per key on calibration, evaluated on test and attacked panels |

Conventions:

- Every raw-clock row states **both** the raw budget and the deduplicated position count
  (`raw_token_budget` + `mean_scored_positions`, or `stop_raw` + `scored_positions`) and
  carries a `dedup` tag, so one number is never readable on two clocks.
- Held-out thresholds are fitted **per key**, on that key's calibration rows only. A
  threshold fitted over pooled keys does not describe any single key's reported interval.
- α grid: 0.10, 0.05, 0.01. Default reported α is 0.01 unless stated.
- Default clean horizon: the first 600 **raw** continuation tokens, with deduplication applied
  inside that prefix. Fixed-z makes one decision at that horizon; peeking-z checks every
  prefix; e-processes stop at the first crossing of `1/α`.
- `L*` is the first tested budget whose observed detection rate reaches the target
  (90 % for the deployment table). Never interpolate; report `>max` when it is never reached.
- Intervals: Wilson for a single key/sample; document-clustered bootstrap (resample
  documents, keep all keys and variants together) for a mean over fixed keys. Never apply a
  binomial interval to the correlated aggregate.
- Claims are conditional on the frozen keys and the frozen design. The 20 keys are fixed
  experimental keys, not a random-key population. An ANY-of-20 decision needs its own
  multiplicity control.

## 7. Adding a new watermark, attack, or detector

1. Add its config under `configs/` with an explicit `watermark_family`, `null_mean`, and
   key policy. Never reuse KGW integer hash keys for another family.
2. Emit generation records with the frozen prompt/generation protocol and a manifest.
3. Emit score records through the shared schema; write the legacy fields too if KGW code
   still reads them.
4. Set `attack_type` to an enum value in this document. Add it to `ATTACK_TYPES` in
   `detection/extract_synthid_scores.py` and to the KGW extractor's mapping if needed.
5. Add a test that rejects the wrong family, null mean, key id, or score range.
6. Run calibration on the **calibration** split, freeze thresholds, then evaluate the test
   split and attacks.
7. Update `docs/plan/tracker.md` and the report draft with the new artifacts.
