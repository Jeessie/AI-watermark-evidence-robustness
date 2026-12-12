# Unified e-process methodology and H3

The unified H3 implementation is merged on `main` on top of `b1ba032`. Protocol:
`configs/h3_detector.json`. Reproducible commands, interfaces and limitations:
[h3_handoff.md](../guides/h3_handoff.md). Reviewed outputs are tracked under
`results/h3/`.

## E-process adaptation (report-ready text)

We represent KGW evidence by binary green-list indicators with null target mean 0.25.
For SynthID-Text, each scored continuation position contributes 30 binary tournament
g-values. The primary score is their equal-weight mean; a prespecified sensitivity
variant uses normalized geometric weights proportional to `0.9**l`, where layer index
`l` starts at zero. Both SynthID variants use null target mean 0.5. We did not select
weights using calibration or test outcomes.

For a bounded score `s_t`, the betting mixture averages 200 portfolios with wealth
`product_{u<=t} [1 + lambda_j (s_u - mu_0)]`, using a positive grid below `1/mu_0`.
The adaptive betting comparator selects its next weight using past observations only.
The KGW default implementation remains unchanged. This construction is an e-process
under a per-step conditional null-mean upper bound. We do not infer that bound for
natural fixed-key text solely from the sampling table's marginal fraction of ones,
context deduplication, bootstrap intervals or simulation.

To handle very strong real SynthID evidence, we keep the complete cumulative log wealth
and saturate only the returned floating-point representation below the float64 maximum.
This avoids an exponentiation overflow while preserving the reported 10/20/100 threshold
crossings, including after wealth later falls back into range.

We compare Betmix with the generic average e-process (`avg`), weight-adaptive mixing
(`wadapt`), fixed calibrator mixture (`wmix`), fixed-weight nonadaptive betting
(`nonadapt`) and adaptive bounded-score betting (`bet`). Generic methods use the same
document-seeded randomized upper-tail p-value sequence. For SynthID, a token's
unweighted count `K_t` is transformed using `P(Binomial(30,.5)>K_t) + U*P(X=K_t)`.
Decay-weighted sums are not treated as binomial counts. The Frequentist comparator
uses the exact inclusive binomial tail over all unmasked binary layers, matching the
statistic of the official detector. A separate peeking control repeatedly applies
that fixed-sample test at each prefix without correcting for repeated looks.

All methods read the same document prefix of at most 600 original continuation tokens.
The SynthID warmup (`ngram_len-1` tokens) and repeated contexts consume reading budget
but add no evidence. We preserve these positions when mapping evidence to stopping
times. We report median/p90 stopping times conditional on detection alongside the
fraction not detected within the horizon. A one-shot baseline is evaluated once at
each separately declared budget and has no sequential stopping quantile.

## KGW H3 results at nominal alpha .01

All rows use 200 paired source documents per condition, key 0, deduplication enabled
and raw continuation-token budgets. Quantiles use linear interpolation. Different
methods' conditional quantiles can involve different detected subsets; the full
denominator and non-detection rates remain explicit.

| Condition | Method | Median raw stop | p90 raw stop | Detected by 600 | No detection |
| --- | --- | ---: | ---: | ---: | ---: |
| Clean | Betmix | 17 | 39 | 200/200 | 0% |
| Clean | avg | 32 | 60.1 | 200/200 | 0% |
| Controlled 25% target | Betmix | 22 | 55 | 200/200 | 0% |
| Controlled 25% target | avg | 38.5 | 82.1 | 200/200 | 0% |
| Controlled 50% target | Betmix | 29 | 74.3 | 200/200 | 0% |
| Controlled 50% target | avg | 48 | 116 | 199/200 | 0.5% |
| Controlled 100% target | Betmix | 61.5 | 142.6 | 198/200 | 1% |
| Controlled 100% target | avg | 93 | 205.1 | 198/200 | 1% |
| Adaptive proxy | Betmix | 89.5 | 226.3 | 198/200 | 1% |
| Adaptive proxy | avg | 154 | 356.8 | 195/200 | 2.5% |

These observations favor earlier Betmix detection on the available KGW conditions
at the nominal threshold. They do not establish equal empirical FPR across methods.
The complete local CSV also reports `wmix`, `wadapt`, `nonadapt`, `bet`, and fixed/peeking
z controls. The repeated-prefix and fixed z statistics here use the same deduplicated
sequence, explicitly distinguishing this comparison from a raw-score z baseline.

The human control panels are frozen, disjoint 1,000-document calibration/test cohorts,
with 300 saved unwatermarked model outputs evaluated separately under 20 fixed keys.
No threshold is fitted in this H3 runner. Its measured nominal FPR must accompany power
results; it is not the team's out-of-sample alpha-matched analysis. Full controls and
document-clustered fixed-key intervals are complete in the `results/h3/` outputs.

At nominal alpha .01, the held-out 1,000-human cohort gives the following means over
20 fixed keys (percent; document-clustered bootstrap 95% CI, 1,000 resamples):

| Configuration | Betmix equal FPR | avg FPR | Betmix decay FPR |
| --- | ---: | ---: | ---: |
| KGW | 0.610 [0.515, 0.715] | 0.185 [0.125, 0.250] | — |
| SynthID m30 n5 | 0.185 [0.130, 0.245] | 0.105 [0.065, 0.150] | 0.325 [0.250, 0.400] |
| SynthID m30 n2 | 0.060 [0.030, 0.095] | 0.145 [0.095, 0.200] | 0.175 [0.120, 0.240] |

These are measured nominal FPRs, not matched operating points or 20,000 independent
trials. The SynthID one-shot binomial means are 0.520% (n5) and 0.680% (n2), while
uncorrected binomial peeking gives 10.345% and 9.130%, respectively. The full CSV retains
per-key Wilson intervals and the 300-model-control cohort. A fixed-key average below
1% does not establish control for every key or for an ANY-of-20 decision; the worst
KGW held-out key's observed Betmix FPR is 1.3% (key 17).

## Ideal SynthID null verification

With 2,000 simulated independent 30-layer positions per 600-token document, seed 544,
and nominal alpha .01:

| Detector | False positives | FPR |
| --- | ---: | ---: |
| Betmix equal layers | 7/2,000 | 0.35% |
| Betmix decay layers | 7/2,000 | 0.35% |
| Generic avg | 3/2,000 | 0.15% |
| wmix | 13/2,000 | 0.65% |
| Fixed binomial, one look | 18/2,000 | 0.90% |
| Peeking binomial, uncorrected | 248/2,000 | 12.40% |

`simulation/synthid_null.csv` contains the complete detector/alpha grid and Wilson CIs.
This verifies an ideal-null implementation and illustrates the peeking failure. It is
not evidence of real SynthID detection power or calibration on natural text.

## Real SynthID clean-text H3

The SynthID generation handoff provides both 200-document panels with exactly the KGW
IDs/prompts, 600 continuation tokens and key 0. Manifests match the frozen keys, prompt
hash and generation parameters. Local CPU recomputation exactly matches the reported
CPU/P100/V100/A40 fingerprints. The following results are real generated text, not
simulated positive scores. Every listed method detects all 200 documents by 600 raw
tokens at nominal alpha .01, so all listed no-stop rates are zero.

| Configuration | Method | Median raw stop | p90 raw stop |
| --- | --- | ---: | ---: |
| SynthID m30 n5 | Betmix equal | 33 | 41 |
| SynthID m30 n5 | Betmix decay | 28.5 | 37.1 |
| SynthID m30 n5 | avg | 15 | 22 |
| SynthID m30 n5 | wmix | 16 | 22 |
| SynthID m30 n5 | wadapt | 14 | 21 |
| SynthID m30 n5 | nonadapt | 30 | 40 |
| SynthID m30 n2 | Betmix equal | 32 | 43 |
| SynthID m30 n2 | Betmix decay | 27 | 35.1 |
| SynthID m30 n2 | avg | 11.5 | 21 |
| SynthID m30 n2 | wmix | 13 | 20 |
| SynthID m30 n2 | wadapt | 11 | 19 |
| SynthID m30 n2 | nonadapt | 29 | 40.1 |

H3 is therefore not uniformly supported across watermark families at the nominal
threshold: Betmix detects earlier than `avg` for the tested KGW conditions, while `avg`
detects earlier for both clean SynthID configurations. Prespecified decay improves
SynthID Betmix over its equal-weight version but does not reverse that ordering.
One possible explanation is that the generic methods use the full 30-layer binomial
null, whereas bounded-mean betting uses only a bounded score and its null mean. This
explanation is an interpretation, not an ablation establishing causality. Comparisons
must retain the accompanying empirical FPR and their different null assumptions.

## Real SynthID n5 controlled-attack H3

> **Superseded for main claims.** The official DeepSeek rerun below uses one fixed model for
> n5 controlled, n5 adaptive and n2 controlled. The third-party `flash` run in this section is
> retained as an archived sensitivity check; do not mix its numbers with the official rerun.

The first SynthID attacked set is now complete: 200 n5 documents at the 25/50/100% nested
targets, 600 rows, all valid. The attack used a third-party OpenAI-compatible cloud
endpoint with `deepseek-v4.1-flash` and `reasoning_effort = "none"`; the endpoint URL is
withheld from the published rows. This is **not** the model used for the KGW attacks, so
cross-family attack-strength comparisons are confounded and should not be made.

At the 100% target, mean sentence coverage is 94.2%, mean `token_kept` is 57.7%, and mean
document similarity is 0.944. Candidate acceptance is 80.7%; the largest rejection reasons
are low similarity (7.8%), numeric drift (5.4%), word-ratio failure (3.2%), and NLI failure
(1.7%).

| Attack | Method | Detected by 600 | Median raw stop | p90 raw stop | `L*_raw` |
| --- | --- | ---: | ---: | ---: | ---: |
| Clean | Betmix | 200/200 | 33 | 41 | 50 |
| Clean | avg | 200/200 | 15 | 22 | 25 |
| Nested 25% | Betmix | 200/200 | 39 | 83 | 100 |
| Nested 25% | avg | 200/200 | 17 | 55.1 | 75 |
| Nested 50% | Betmix | 200/200 | 62 | 138.3 | 150 |
| Nested 50% | avg | 200/200 | 28 | 112.7 | 150 |
| Nested 100% | Betmix | 190/200 | 188.5 | 412.4 | 500 |
| Nested 100% | avg | 199/200 | 116 | 350.8 | 400 |

All rows use nominal alpha = 1%, key 0, deduplication on. `L*_raw` is the first tested
budget reaching 90% detection on the 25/50/75/100/150/200/300/400/500/600 grid. The
family-dependent H3 pattern survives the attack: `avg` remains earlier than Betmix at
every attacked fraction. The prespecified decay variant improves Betmix over equal
weights but still needs the full 600-token budget to reach 90% after the 100% attack.

At nested 100%, `avg` detects nine documents that Betmix misses, while Betmix detects none
that `avg` misses (exact McNemar p = 0.0039). The paired detection-rate difference is 4.5
percentage points (document-bootstrap 95% CI 2.0–7.5), and the median raw-stop difference is
82.5 tokens with censoring (bootstrap 95% CI 51–107). This is not a threshold artifact on
n5: on the clean human test cohort, `avg` also has the lower nominal 1% FPR (0.105%,
CI 0.065–0.150) than Betmix (0.185%, CI 0.130–0.245). The n2 panel reverses that FPR
ordering (`avg` 0.145% versus Betmix 0.060%), so the n5 result should not be generalized to
n2 without alpha matching. These are nominal comparisons; no held-out SynthID alpha matching
is available.

## Official DeepSeek SynthID rerun

The official rerun uses `deepseek-flash` (DeepSeek-V4.1-Flash-1017) with
`reasoning_effort = "none"` for all three SynthID cohorts, so within-family and cross-attack
comparisons share one attacker. The formal pipeline run reproduces the published summary;
reviewed full tables are under `results/h3/attacks/synthid_deepseek_official/full/`.

At nominal alpha = 1%, key 0, deduplication on, 200 documents per condition:

| Configuration | Attack | Detector | Detected by 600 | Median raw stop | `L*_raw` |
| --- | --- | --- | ---: | ---: | ---: |
| n5 | clean | `avg` | 200/200 | 15 | 25 |
| n5 | clean | Betmix | 200/200 | 33 | 50 |
| n5 | controlled 25% | `avg` | 200/200 | 17 | 75 |
| n5 | controlled 50% | `avg` | 200/200 | 26 | 150 |
| n5 | controlled 100% | `avg` | 195/200 | 124 | 500 |
| n5 | controlled 100% | Betmix | 192/200 | 189.5 | 600 |
| n5 | adaptive proxy | `avg` | 184/200 | 194.5 | 600 |
| n5 | adaptive proxy | Betmix | 168/200 | 274 | >600 |
| n2 | clean | `avg` | 200/200 | 11.5 | 25 |
| n2 | clean | Betmix | 200/200 | 32 | 50 |
| n2 | controlled 100% | `avg` | 200/200 | 45.5 | 150 |
| n2 | controlled 100% | Betmix | 200/200 | 95 | 300 |

Three points follow. First, the family-dependent H3 ordering persists: `avg` is earlier than
Betmix on every SynthID condition. Second, n2 is materially easier than n5 after the same
100% target, which is consistent with the shorter context weakening the attack. Third, the
strongest attack (n5 adaptive) is the only condition where a tested detector fails to reach
90% within 600 raw tokens: Betmix does not, while `avg` reaches 92% exactly at 600.

Signal retention tells the same story more directly:

| Configuration | Attack | Mean `R` | Document-bootstrap 95% CI |
| --- | --- | ---: | --- |
| n5 | controlled 25% | 0.769 | 0.759--0.779 |
| n5 | controlled 50% | 0.577 | 0.575--0.601 |
| n5 | controlled 100% | 0.262 | 0.244--0.281 |
| n5 | adaptive proxy | 0.204 | 0.187--0.224 |
| n2 | controlled 100% | 0.442 | 0.427--0.457 |

`R` is the fraction of the clean score offset that survives: n5 adaptive leaves about 20%,
while n2 controlled 100% leaves about 44%. `R` is descriptive and does not by itself imply a
detection rate. Source: `results/signal_retention_summary.csv`.

Held-out alpha matching for SynthID key 0 is a single-key result, not the 20-key Task 1
design. Thresholds are fitted per key, on that key's 1,000-document human calibration rows,
and frozen on the 1,000-document test split. At alpha = 1%, n5 test FPR is 0.0% for `avg` and 0.1% for
Betmix (baseline 0.4% / 0.1%); n2 is 0.1% for both (baseline 0.2%). Clean TPR is 100/100.
After n5 controlled 100%, `avg` is 195/200 and Betmix 192/200; after n5 adaptive, `avg` is
184/200 and Betmix 168/200. n2 controlled 100% is 200/200 for both. Sources:
`results/h3/calibration/synthid_n5_key0_alpha_match.csv` and
`results/h3/calibration/synthid_n2_key0_alpha_match.csv`. Keep these separate from the
nominal H3 tables.

## Remaining upstream dependency

The n5 adaptive and n2 controlled blockers are resolved by the official rerun. The only
remaining SynthID attack cell is n2 adaptive proxy. `adaptive_oracle` and
`cross_llm_2round` remain unimplemented and are deferred to future work.

## Audit trail

Reviewed outputs are under `results/h3/`: `tables/stopping.csv`, `tables/power_curve.csv`,
`tables/fpr_key_bootstrap.csv`, `figures/h3_power.png`, `deployment/inputs/`,
`attacks/synthid_n5_controlled/`, and the `audit/` provenance set. The large per-document `stops.csv` and score caches are regenerable
scratch files and stay under git-ignored `artifacts/h3/`. Per-key intervals are Wilson;
aggregate intervals resample documents while retaining the fixed-key panel. Neither a mean-key interval nor a
successful simulation is a guarantee for every key or an ANY-of-20 decision.
