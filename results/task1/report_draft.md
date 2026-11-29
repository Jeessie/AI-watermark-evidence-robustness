# Task 1 report draft

Status: complete control panels.

## Experimental setup

We prepared 2,000 human continuations and 300 generation prompts from C4. Every continuation contains 600 tokens after a 50-token context. Original document assignments were preserved. The human set was split into 1,000 calibration and 1,000 test documents; all previously examined humans were assigned to calibration. Generation prompts and human controls came from disjoint documents. Qwen2.5-1.5B produced unwatermarked controls with temperature 0.7, repetition penalty 1.1, and seed 123. Model revision: `8faed761d45a263340a0528343f099c05c9a4323`. The saved JSONL and generation manifest retain output token IDs, model-weight hashes, hardware, precision, and sampling parameters.

We evaluated fixed secret keys at a common 600-raw-token horizon, applying bigram deduplication within that prefix. False-positive intervals for the mean over fixed keys used document-clustered bootstrap: each resampled document retained all its key outcomes. Per-key Wilson intervals were also reported. For alpha matching, z thresholds were fitted on calibration documents and frozen before evaluating the independent test split. Both held-out false-positive rates were reported.

## Calibration results relevant to H1/H4

At nominal alpha = 1%, with deduplication enabled:

| Controls | Detector | Documents | Keys | Mean FPR [cluster bootstrap 95% CI] | Per-key FPR range | Keys with observed FPR > 1% |
| --- | --- | ---: | ---: | --- | --- | ---: |
| human | betmix | 2000 | 20 | 0.63% [0.56%, 0.71%] | 0.10%–1.40% | 1 |
| human | bet | 2000 | 20 | 0.37% [0.31%, 0.43%] | 0.10%–1.05% | 1 |
| nowm | betmix | 300 | 20 | 0.58% [0.40%, 0.78%] | 0.00%–1.33% | 1 |
| nowm | bet | 300 | 20 | 0.27% [0.15%, 0.40%] | 0.00%–0.67% | 0 |

For the original key, the same-estimand sample-size comparison used pointwise 95% Wilson intervals: 4/500 false positives [0.31%, 2.04%] versus 8/2000 [0.20%, 0.79%]. The interval was 66.16% narrower. This compares the same key, detector, deduplication setting, and raw-token budget; the 20-key mean bootstrap interval estimates a different quantity.

Raw-score z baselines at the same reading budget:

| Controls | Detector | Mean FPR [cluster bootstrap 95% CI] |
| --- | --- | --- |
| human | fixed_z | 2.98% [2.80%, 3.16%] |
| human | peeking_z | 20.64% [20.22%, 21.06%] |
| nowm | fixed_z | 2.10% [1.75%, 2.47%] |
| nowm | peeking_z | 19.05% [18.12%, 19.97%] |

Fixed-z makes one decision at 600 raw tokens; peeking-z checks every prefix. Both use raw scores. The held-out threshold-matched comparison below is reported separately.

Deduplication sensitivity at the same raw-token budget:

- human / betmix: mean FPR was 0.633% with deduplication and 1.085% without it.
- human / bet: mean FPR was 0.370% with deduplication and 0.775% without it.
- nowm / betmix: mean FPR was 0.583% with deduplication and 0.800% without it.
- nowm / bet: mean FPR was 0.267% with deduplication and 0.550% without it.

For the original generation key (key 0), held-out alpha matching gave:

| Detector | Dedup | Calibration target FPR | Test e-process FPR | Test fixed-z FPR | Watermarked e-process / fixed-z power |
| --- | --- | --- | --- | --- | --- |
| betmix | True | 0.60% | 0.20% | 0.40% | 100.00% / 100.00% |
| bet | True | 0.20% | 0.10% | 0.00% | 100.00% / 100.00% |
| betmix | False | 0.80% | 0.40% | 0.60% | 100.00% / 100.00% |
| bet | False | 0.40% | 0.30% | 0.40% | 100.00% / 100.00% |

These are empirical calibration results conditional on the fixed key collection. They do not prove the e-process conditional-null assumptions or calibrate an any-key rejection rule. The calibration findings support reduced uncertainty and lower observed FPR with deduplication in this KGW experiment; they do not establish FPR control for every fixed key. Intervals for individual keys are pointwise. Zero-event bootstrap intervals can collapse to zero; consult the per-key Wilson upper bounds before interpreting those cells. Deduplication on/off results, held-out event counts and intervals, and the complete per-key table are provided in `dedup_ablation.csv`, `alpha_match_oos.csv`, and `fpr_20key_bootstrap.csv`. Align the final H1/H4 wording with the team's agreed hypotheses before inserting this draft into the report.
