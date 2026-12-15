# Frozen numbers for the final report

Status: snapshot for report drafting. Every number below is conditional on the frozen
prompts, keys, splits, detector protocol, and attack settings. Do not re-quote a number
without its source file. Nominal H3 results are not alpha-matched operating points.

## 1. Calibration (KGW, alpha = 1%, dedup on)

Source: `results/task1/report_draft.md`, `results/task1/fpr_20key_bootstrap.csv`.

| Controls | Detector | Documents | Keys | Mean FPR [cluster bootstrap 95% CI] | Per-key range |
| --- | --- | ---: | ---: | --- | --- |
| human | Betmix | 2,000 | 20 | 0.63% [0.56%, 0.71%] | 0.10%–1.40% |
| human | Bet | 2,000 | 20 | 0.37% [0.31%, 0.43%] | 0.10%–1.05% |
| model | Betmix | 300 | 20 | 0.58% [0.40%, 0.78%] | 0.00%–1.33% |
| model | Bet | 300 | 20 | 0.27% [0.15%, 0.40%] | 0.00%–0.67% |

Raw-score baselines on the same human controls: one-shot fixed-z 2.98% [2.80%, 3.16%],
uncorrected peeking-z 20.64% [20.22%, 21.06%]. The mean over 20 fixed keys is not an
any-key or ANY-of-20 guarantee.

Held-out key 0: calibration target 0.60%, test Betmix FPR 0.20%, watermarked TPR 100% at
600 tokens. Source: `results/task1/alpha_match_oos.csv`.

### SynthID n-gram deduplication ablation (key 0, 2,000 humans, alpha = 1%)

Source: `results/h3/calibration/synthid_dedup_ablation.csv` (pooled `human_calibration` + `human_test`, key 0, nominal α = 1%).

| Config | Dedup | Mean scored positions | Betmix FPR | `avg` FPR | Fixed binomial FPR | Peeking binomial FPR |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| SynthID n2 | ON | 301.1 | 0.05% (1/2,000) | 0.05% (1/2,000) | 0.60% (12/2,000) | 10.25% (205/2,000) |
| SynthID n2 | OFF | 599.0 | 0.55% (11/2,000) | 0.45% (9/2,000) | 1.75% (35/2,000) | 13.15% (263/2,000) |
| SynthID n5 | ON | 581.7 | 0.05% (1/2,000) | 0.10% (2/2,000) | 0.40% (8/2,000) | 10.25% (205/2,000) |
| SynthID n5 | OFF | 596.0 | 0.10% (2/2,000) | 0.15% (3/2,000) | 0.45% (9/2,000) | 10.65% (213/2,000) |

Short-context `n2` repeats nearly half of all positions on 600-token human text, so disabling deduplication inflates false positives sharply (e.g., `fixed_binomial` 0.60% → 1.75%, `betmix` 0.05% → 0.55%). Long-context `n5` repeats only ~2.4% of positions, so deduplication has minimal effect on its FPR.

## 2. Attack quality

| Condition | Documents | Valid | Mean 100% coverage | Mean `token_kept` | Mean similarity |
| --- | ---: | ---: | ---: | ---: | ---: |
| KGW controlled | 200 | 600/600 | 95.5% | 0.677 | 0.967 |
| KGW adaptive proxy | 200 | 200/200 | 95.5% | 0.586 | 0.960 |
| SynthID n5 controlled | 200 | 600/600 | 93.5% | 0.565 | 0.942 |
| SynthID n5 adaptive | 200 | 200/200 | 93.5% | 0.475 | 0.933 |
| SynthID n2 controlled | 200 | 600/600 | 92.9% | 0.543 | 0.949 |
| SynthID n2 adaptive | 200 | 200/200 | 93.3% | 0.472 | 0.942 |

Sources: `results/attacks/controlled_kgw/quality_summary.json`,
`results/attacks/adaptive_proxy_kgw/quality_summary.json`,
`results/h3/attacks/synthid_deepseek_official/rewrite_quality.csv`.

### Local 1.5B-retry1 vs. Cloud Best-of-3 rejection attribution (KGW, 100% target, 4,492 eligible sentences)

Source: `results/attacks/local_vs_cloud_attribution.csv`.

| Outcome | Local 1.5B-retry1 (6,509 attempts) | Cloud Best-of-3 (13,476 candidates) |
| --- | ---: | ---: |
| `accepted` | 2,984 (45.84%) | 11,801 (87.57%) |
| `low_sim` | 2,579 (39.62%) | 434 (3.22%) |
| `nli_fail` | — (no NLI gate) | 192 (1.42%) |
| `num_drift` | 585 (8.99%) | 379 (2.81%) |
| `word_ratio` | 241 (3.70%) | 70 (0.52%) |
| `identical` | 7 (0.11%) | 544 (4.04%) |
| `incomplete` | 73 (1.12%) | 53 (0.39%) |
| `newline` | 40 (0.61%) | 3 (0.02%) |

Mean document coverage rises from 68.2% (2,984/4,492 rewritten) on local `Qwen2.5-1.5B-Instruct` to 95.5% (4,265/4,492 rewritten) on Cloud Best-of-3, while adding a bidirectional NLI gate that intercepts 192 semantic reversals missed by cosine similarity alone.

## 3. H3 detector comparison (nominal alpha = 1%, key 0, raw tokens)

| Condition | Detector | Detected by 600 | Median raw stop | p90 raw stop | `L*_raw` |
| --- | --- | ---: | ---: | ---: | ---: |
| KGW clean | Betmix | 200/200 | 17 | 39 | 50 |
| KGW clean | avg | 200/200 | 32 | 60.1 | 75 |
| KGW controlled 100% | Betmix | 198/200 | 61.5 | 142.6 | 150 |
| KGW controlled 100% | avg | 198/200 | 93 | 205.1 | 300 |
| KGW adaptive | Betmix | 198/200 | 89.5 | 226.3 | 300 |
| KGW adaptive | avg | 195/200 | 154 | 356.8 | 400 |
| SynthID n5 clean | Betmix | 200/200 | 33 | 41 | 50 |
| SynthID n5 clean | avg | 200/200 | 15 | 22 | 25 |
| SynthID n5 controlled 100% | Betmix | 192/200 | 189.5 | 450.8 | 600 |
| SynthID n5 controlled 100% | avg | 195/200 | 124 | 371.2 | 500 |
| SynthID n5 adaptive | Betmix | 168/200 | 274 | 502 | >600 |
| SynthID n5 adaptive | avg | 184/200 | 194.5 | 432.8 | 600 |
| SynthID n2 clean | Betmix | 200/200 | 32 | 43 | 50 |
| SynthID n2 clean | avg | 200/200 | 11.5 | 21 | 25 |
| SynthID n2 controlled 100% | Betmix | 200/200 | 95 | 226.2 | 300 |
| SynthID n2 controlled 100% | avg | 200/200 | 45.5 | 144.3 | 150 |
| SynthID n2 adaptive | Betmix | 200/200 | 124 | 263.4 | 300 |
| SynthID n2 adaptive | avg | 200/200 | 61 | 186 | 200 |

Sources: `docs/reports/h3_results.md`, `results/h3/attacks/synthid_deepseek_official/full/stopping.csv`,
`results/deployment_table.csv`. `L*` is the first tested budget reaching 90% detection on
the 25/50/75/100/150/200/300/400/500/600 grid.

Verdict: H3 (Betmix earlier than the generic average e-process) holds for the tested KGW
conditions and does not hold for SynthID, where `avg` is earlier on every condition. The
ordering survives the official SynthID controlled and adaptive attacks.

### Held-out alpha matching (SynthID key 0)

Thresholds were fitted on the 1,000-document human calibration split and frozen on the
1,000-document test split. Sources: `results/h3/calibration/synthid_n5_key0_alpha_match.csv`,
`results/h3/calibration/synthid_n2_key0_alpha_match.csv`. These are single-key results, not
the 20-key Task 1 design.

| Config | Detector | Test e-process FPR | Test baseline FPR | Clean TPR | n5/n2 controlled 100% TPR |
| --- | --- | ---: | ---: | ---: | ---: |
| n5 | avg | 0.0% | 0.4% | 100% | 97.5% |
| n5 | Betmix | 0.1% | 0.1% | 100% | 96.0% |
| n5 | avg (adaptive) | — | — | — | 92.0% |
| n5 | Betmix (adaptive) | — | — | — | 84.0% |
| n2 | avg | 0.1% | 0.2% | 100% | 100% |
| n2 | Betmix | 0.1% | 0.2% | 100% | 100% |
| n2 | avg (adaptive) | — | — | — | 100% |
| n2 | Betmix (adaptive) | — | — | — | 100% |

## 4. Signal retention

`R = (q_attack - mu0) / (q_clean - mu0)`, paired by document. Source:
`results/signal_retention_summary.csv`.

| Family/config | Attack | Mean R | 95% document-bootstrap CI |
| --- | --- | ---: | --- |
| KGW | nested 25% | 0.871 | 0.865–0.877 |
| KGW | nested 50% | 0.758 | 0.750–0.765 |
| KGW | nested 100% | 0.527 | 0.516–0.538 |
| KGW | adaptive proxy | 0.430 | 0.419–0.442 |
| SynthID n5 | nested 25% | 0.769 | 0.759–0.779 |
| SynthID n5 | nested 50% | 0.588 | 0.576–0.601 |
| SynthID n5 | nested 100% | 0.263 | 0.245–0.282 |
| SynthID n5 | adaptive proxy | 0.204 | 0.186–0.223 |
| SynthID n2 | nested 25% | 0.841 | 0.834–0.849 |
| SynthID n2 | nested 50% | 0.705 | 0.694–0.715 |
| SynthID n2 | nested 100% | 0.442 | 0.427–0.456 |
| SynthID n2 | adaptive proxy | 0.388 | 0.374–0.403 |

`R` is descriptive. It does not by itself imply a detection rate or a false-positive
guarantee.

## 5. Deployment table

Source: `results/deployment_table.csv`. Every row is `threshold_policy=nominal_unfitted`.
At alpha = 1%, target 90% detection:

| Family/config | Attack | Detector | `L*_raw` |
| --- | --- | --- | ---: |
| KGW | clean | fixed-z | 25 |
| KGW | clean | Betmix | 50 |
| KGW | controlled 100% | fixed-z | 100 |
| KGW | controlled 100% | Betmix | 150 |
| KGW | adaptive | fixed-z | 200 |
| KGW | adaptive | Betmix | 300 |
| SynthID n5 | clean | fixed-binomial | 25 |
| SynthID n5 | clean | Betmix | 50 |
| SynthID n5 | controlled 100% | avg | 500 |
| SynthID n5 | controlled 100% | Betmix | 600 |
| SynthID n5 | adaptive | avg | 600 |
| SynthID n5 | adaptive | Betmix | >600 |
| SynthID n2 | clean | avg | 25 |
| SynthID n2 | clean | Betmix | 50 |
| SynthID n2 | controlled 100% | avg | 150 |
| SynthID n2 | controlled 100% | Betmix | 300 |
| SynthID n2 | adaptive | avg | 200 |
| SynthID n2 | adaptive | Betmix | 300 |

## 6. Claims that require a qualifier

- The 20 keys are fixed experimental keys, not a random sample. The 0.63% KGW FPR is a
  mean over those keys, not a guarantee for every key or an ANY-of-20 rule.
- H3 uses nominal thresholds and key 0 for power. Nominal is not alpha-matched.
- SynthID attacked runs use DeepSeek-V4.1-Flash-1017; KGW attacks use a different cloud
  model. Within-family detector comparisons are valid; cross-family attack-strength
  comparisons are not controlled.
- The ideal-null simulation validates the implementation, not real-text calibration.
- `adaptive_oracle` and `cross_llm_2round` are deferred to Future Work.
- The human controlled cloud run and the 60–100 record manual audit are incomplete; the
  midterm local human attack arm remains the human false-positive control.
