# Member 3: unified e-process methodology and H3

Local implementation and experiments based on upstream `main` `5c3ccbf`. Protocol:
`configs/h3_detector.json`. Reproducible commands, interfaces and limitations:
[member3_handoff.md](../guides/member3_handoff.md).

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
document-clustered fixed-key intervals are in the local `h3/` outputs when the run finishes.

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

## Blocked part of H3

Real SynthID H3 remains incomplete until Member 2 supplies both 200-document generated
sets, their provenance manifests and matching CPU/GPU fingerprint logs. Members 4/5
then supply the corresponding controlled/adaptive attacks. Current real human and
unwatermarked texts provide SynthID null controls only. We do not substitute KGW
watermarked text or simulated scores for missing SynthID positives. Cross-family H3
and equal-vs-decay power conclusions remain open.

## Audit trail

All local outputs are under `artifacts/member3/`, including score-file provenance,
`h3/stopping.csv`, `stops.csv`, `power_curve.csv`, `fpr_key_bootstrap.csv`, the raw-token
figure and manifests. Per-key intervals are Wilson; aggregate intervals resample
documents while retaining the fixed-key panel. Neither a mean-key interval nor a
successful simulation is a guarantee for every key or an ANY-of-20 decision.
