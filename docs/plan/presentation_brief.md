# Final presentation brief

Status: slide-ready evidence brief, updated after the SynthID n5 controlled run. It is not
the final report text. Every number below is conditional on the frozen keys, prompts,
splits and detector design.

## One-sentence thesis

We treat a watermark decision as **evidence under optional stopping**, not as a one-shot
score. On KGW, the e-process controls false positives on real human text and keeps detecting
after controlled and adaptive rewriting. On SynthID-Text, clean and controlled-attacked text
remain detectable, but the same detector ranking does not hold across families; SynthID
adaptive-proxy and n2 attacks are not yet measured.

## Scope: what this deck can and cannot claim

| In scope | Evidence |
| --- | --- |
| KGW clean calibration on 2,000 humans + 300 model controls, 20 fixed keys | `results/task1/` |
| KGW controlled paraphrase (25/50/100%) and adaptive proxy | `results/attacks/`, `data/attack_final/openai/`, `data/attacked_adaptive_kgw.jsonl` |
| SynthID-Text n5/n2 clean generation and cross-hardware extraction | `data/wm_synthid_n*.jsonl`, `logs/synthid_verification.log` |
| H3 comparison on clean KGW/SynthID, KGW attacks, and SynthID n5 controlled attack, nominal thresholds | `results/h3/` |
| Raw-token stopping and nominal `L*` implications | `results/h3/tables/`, `results/h3/deployment/inputs/`, `results/h3/attacks/synthid_n5_controlled/` |
| Out of scope | Why |
| --- | --- |
| SynthID adaptive-proxy and n2 attacked results | Not delivered yet |
| Alpha-matched SynthID and attacked operating points | H3 runner uses nominal thresholds |
| `adaptive_oracle`, `cross_llm_2round` | Not implemented |
| Human controlled cloud full run and local rejection attribution | Only midterm local human arm is committed |
| Signal Retention `R`, final calibrated deployment table | Not implemented |
| LaTeX report | Not started |

## Ten-slide outline

### 1. Title and question

**When does AI-watermark evidence hold up? How much text is needed to prove a watermark
survives rewriting?**

State the unit of analysis: a document, a fixed key, a raw-token reading budget, and a
decision that may be made at any prefix.

### 2. Why a score is not evidence

At nominal alpha = 1%, 600 raw tokens, deduplication on:

| Detector | Human FPR | 95% CI |
| --- | ---: | ---: |
| Betmix e-process | **0.63%** | 0.56%–0.71% |
| fixed-z, one look | 2.98% | 2.80%–3.16% |
| peeking-z, every prefix | **20.64%** | 20.22%–21.06% |

Message: checking a fixed-z statistic after every token inflates false positives by an
order of magnitude. This is the motivation for anytime-valid evidence.

Caveat: the 0.63% is a mean over 20 fixed keys, not an any-key or ANY-of-20 guarantee.

### 3. Protocol

- KGW: binary green-list indicators, `null_mean = 0.25`, first-occurrence bigram dedup.
- SynthID: 30 tournament layers per position, equal-weight mean, `null_mean = 0.5`,
  first-occurrence n-gram mask.
- 2,000 human controls, 300 unwatermarked model controls, 20 frozen keys.
- 200 paired watermarked documents for power; key 0; raw continuation-token horizon 600.
- Controlled paraphrase: 25/50/100% sentence targets, cloud Best-of-3 with semantic gates.
- Adaptive proxy: two rounds, token-edit objective, same quality gates.
- H3 runner does **not fit thresholds**. Its results are nominal; alpha-matched results
  are a separate calibration analysis.

### 4. KGW calibration

Use the table from slide 2 plus:

- Betmix human FPR 0.63% [0.56, 0.71]; model controls 0.58% [0.40, 0.78].
- Worst per-key point estimates: 1.4% human, 1.33% model.
- Held-out key-0 alpha matching: calibration target 0.60%, test e-process FPR 0.20%,
  watermarked e-process TPR 100% at 600 tokens.

Message: the mean is close to nominal, but the fixed-key spread is real. Do not turn a
mean into a universal guarantee.

### 5. KGW survives rewriting, but the budget rises

| Condition | Coverage | Mean `token_kept` | Betmix detections by 600 | Betmix median stop |
| --- | ---: | ---: | ---: | ---: |
| Clean | — | — | 200/200 | 17 |
| Controlled 100% | 95.5% | 67.7% | 198/200 | 61.5 |
| Adaptive proxy | 95.5% | 58.6% | 198/200 | 89.5 |

Nominal alpha = 1%, key 0. From clean to adaptive proxy, the first tested grid budget
reaching 90% detection moves from 50 to 300 raw tokens for Betmix, and from 25 to 150 for
fixed-z.

Message: the attack removes a lot of signal, but it does not make KGW undetectable within
600 raw tokens. The practical cost is a longer text requirement.

Do not say: "95.5% coverage means the watermark is removed." It does not.

### 6. SynthID clean is detectable and reproducible

- n5 and n2: 200 documents x 600 tokens each.
- CPU/P100/V100/A40 `g_values_md5` match:
  - n5 `f9741efc…`
  - n2 `d6b1b4ed…`
- Nominal alpha = 1%, key 0, 200/200 detected by 600 tokens.

| Configuration | Betmix median stop | `avg` median stop | Betmix decay median |
| --- | ---: | ---: | ---: |
| SynthID n5 | 33 | 15 | 28.5 |
| SynthID n2 | 32 | 11.5 | 27 |

Message: clean SynthID evidence is strong and reproducible, but Betmix is **not** the
earliest detector on this family.

Add the controlled attack result:

- 200 documents, three nested fractions, all 600 rows valid.
- 100% target: mean sentence coverage 94.2%, mean `token_kept` 57.7%, mean document
  similarity 0.944.
- Nominal alpha = 1%, key 0: `avg` detects 199/200 by 600 tokens (median 116); Betmix
  detects 190/200 (median 188.5); `L*_raw` is 400 for `avg` and 500 for Betmix.
- The attack used a different cloud model from the KGW runs. Within-family detector
  comparisons are valid; cross-family attack-strength comparisons are not controlled.

### 7. H3 is family-dependent

- KGW: Betmix earlier than `avg` (17 vs 32 median raw tokens).
- SynthID n5: `avg` earlier (15 vs 33).
- SynthID n2: `avg` earlier (11.5 vs 32).
- SynthID n5 controlled 100%: `avg` earlier (116 vs 188.5 median, 199/200 vs 190/200).
- Prespecified decay weights improve SynthID Betmix but do not reverse the ordering.

Message: H3 is supported on the tested KGW conditions and not supported as a universal
claim across watermark families. The likely explanation is that generic methods use the
full 30-layer binomial null, while bounded-mean betting uses only a bounded score and its
null mean. This is an interpretation, not a causal ablation.

### 8. Deployment implication

At nominal alpha = 1%, target 90% detection, using the tested raw-token grid:

| Condition | Detector | `L*_raw` |
| --- | --- | ---: |
| KGW clean | fixed-z | 25 |
| KGW clean | Betmix | 50 |
| KGW controlled 100% | fixed-z | 100 |
| KGW controlled 100% | Betmix | 150 |
| KGW adaptive proxy | fixed-z | 150 |
| KGW adaptive proxy | Betmix | 300 |
| SynthID n5 clean | avg | 25 |
| SynthID n5 clean | Betmix | 50 |
| SynthID n5 controlled 100% | avg | 400 |
| SynthID n5 controlled 100% | Betmix | 500 |

These are **nominal** and not calibrated operating points. The SynthID attacked rows use a
different cloud model from the KGW rows; compare detectors within a family, not attack
strength across families. They are still useful for the
talk's "so what": strong rewriting roughly triples to sextuples the text budget on this
grid, and the e-process is not automatically the shortest detector at a fixed nominal
threshold.

If a table is needed in the appendix, generate it from
`results/h3/deployment/inputs/` with `detection/deployment_table.py`, label every row
`nominal_unfitted`, and do not mix it with alpha-matched calibration.

### 9. Limitations

Put these on one slide, not in speaker notes:

- No SynthID adaptive-proxy/n2 attacked sets: no cross-family robustness claim.
- The SynthID attacked run uses a different cloud model from the KGW attacks; do not compare
  attack-strength or `L*` magnitudes across families.
- H3 power uses key 0; FPR uses the 20-key panel. These answer different questions.
- Nominal thresholds are not alpha-matched operating points.
- The e-process guarantee is conditional on the per-step null-mean bound; real fixed-key
  text is not proven to satisfy it by the sampling table alone.
- 20 fixed keys are not a random sample; the mean is not an ANY-of-20 guarantee.
- Human controlled cloud run and the 60–100 record manual audit are incomplete.
- Signal Retention and the final calibrated deployment table are not available.

### 10. Takeaways and next questions

- Anytime-valid evidence changes the false-positive story: peeking is the dominant risk.
- KGW remains detectable after strong rewriting, at a higher raw-token cost.
- SynthID clean and controlled-attacked text are detectable; detector ranking is
  family-dependent, and the ordering survives the controlled attack.
- The next decisive experiments are SynthID adaptive proxy and n2 controlled.
- The next methodological step is a calibrated, raw-token deployment table and Signal
  Retention.

## Safe and unsafe wording

| Safe | Unsafe |
| --- | --- |
| "Mean FPR over 20 fixed KGW keys is 0.63% at nominal 1%." | "FPR is guaranteed at most 1% for every key." |
| "Uncorrected peeking-z rejects 20.6% of human controls." | "The e-process eliminates all peeking risk." |
| "KGW is still detected in 198/200 documents after adaptive proxy within 600 raw tokens." | "The adaptive attack fails to remove the watermark." |
| "SynthID clean n5/n2 are detected 200/200 by 600 tokens." | "SynthID is robust to rewriting." |
| "After the n5 controlled 100% attack, `avg` detects 199/200 and Betmix 190/200 by 600 tokens." | "SynthID attacked robustness is fully characterized." |
| "Betmix is earlier on KGW; `avg` is earlier on clean and controlled-attacked SynthID n5." | "Betmix is the best detector across families." |
| "H3 is not uniformly supported across families." | "H3 is supported." |
| "H3 results use nominal thresholds." | "H3 results are alpha-matched." |
| "The ideal-null simulation validates the implementation." | "The simulation proves real-text calibration." |

## Evidence map

| Claim | File |
| --- | --- |
| KGW 20-key FPR, alpha matching, dedup ablation | `results/task1/fpr_20key_bootstrap.csv`, `alpha_match_oos.csv`, `dedup_ablation.csv` |
| KGW controlled quality and coverage | `results/attacks/controlled_kgw/quality_summary.json` |
| KGW adaptive quality and `L*` | `results/attacks/adaptive_proxy_kgw/quality_summary.json` |
| KGW raw-token power | `results/attacks/controlled_kgw/paired_raw_token_power.csv`, `results/attacks/adaptive_proxy_kgw/raw_token_power.csv` |
| H3 stopping and power | `results/h3/tables/stopping.csv`, `results/h3/tables/power_curve.csv` |
| H3 figure | `results/h3/figures/h3_power.png` |
| SynthID nominal FPR | `results/h3/tables/fpr_key_bootstrap.csv` |
| SynthID generation and determinism | `data/wm_synthid_n*.jsonl`, `logs/synthid_verification.log` |
| SynthID n5 controlled attack and H3 | `data/attack_final/flash/attacked_synthid_n5_flash_wm.jsonl`, `results/h3/attacks/synthid_n5_controlled/` |
| Deployment inputs | `results/h3/deployment/inputs/` |
| Blockers | `results/h3/audit/blockers.json` |

## Likely questions and short answers

**Why is only part of SynthID attacked?**
The n5 controlled run is complete. Adaptive proxy and n2 are still missing. We deliberately
do not substitute simulated scores or KGW attacks for those missing real inputs.

**Why does Betmix lose on SynthID?**
Generic methods consume the full 30-layer binomial null; bounded-mean betting consumes only
the bounded mean and its null mean. The latter is more conservative here. We have not run
the ablation that would establish causality.

**Why report KGW calibration but only nominal SynthID FPR?**
KGW has a held-out alpha-matched analysis on 1,000 calibration and 1,000 test documents.
SynthID has a measured nominal 20-key FPR but not a held-out alpha-matched comparison. They
are different estimands and are labeled separately.

**Is 198/200 after adaptive proxy a strong robustness result?**
It is a detection result at a nominal threshold within a 600-token horizon. It is not a
guarantee, and the required budget rises from 50 to 300 raw tokens on the tested grid.

**What is the single most valuable missing experiment?**
SynthID n5 adaptive proxy, followed by n2 controlled. The n5 controlled result already shows
that the family-dependent H3 ordering survives rewriting; adaptive proxy tests whether it
survives the stronger attack.

## One-day checklist

- [ ] Freeze the deck against `eb1ed53`; do not mix later numbers silently.
- [ ] Put the protocol slide before any result slide.
- [ ] Rebuild the 4–5 main figures at slide resolution.
- [ ] Add the safe/unsafe wording table to speaker notes.
- [ ] Rehearse the SynthID limitation answer.
- [ ] Decide whether to show nominal `L*` as a "practical implication" or only in backup.
- [ ] Export a backup slide with per-key FPR spread and the worst-key caveat.
