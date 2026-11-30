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

## Remaining upstream dependency

SynthID controlled/adaptive attack H3 awaits Members 4/5's attacked JSONLs, quality
verdicts and provenance. The clean-data blocker is resolved. No cross-family robustness
conclusion is drawn from clean-text results alone, and no simulated attack substitutes
for the missing real attacked inputs. Held-out alpha-matched integration remains a
Member 1/6 handoff beyond this runner's nominal-threshold comparison.

## Audit trail

Reviewed outputs are under `results/h3/`: `tables/stopping.csv`, `tables/power_curve.csv`,
`tables/fpr_key_bootstrap.csv`, `figures/h3_power.png`, `deployment/inputs/` and the
`audit/` provenance set. The large per-document `stops.csv` and score caches are regenerable
scratch files and stay under git-ignored `artifacts/h3/`. Per-key intervals are Wilson;
aggregate intervals resample documents while retaining the fixed-key panel. Neither a mean-key interval nor a
successful simulation is a guarantee for every key or an ANY-of-20 decision.
