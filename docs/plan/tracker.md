# Final Report execution tracker

Live status board for [final_report_plan.md](final_report_plan.md). Update this file in the
same pull request that lands a deliverable; do not tick an item without a committed
artifact or a linked result file.

| Field | Value |
| --- | --- |
| Snapshot | H3 handoff merged; real SynthID clean panels/manifests and cross-hardware log verified; SynthID n5 controlled attack and H3 published under `results/h3/` |
| Report target | 8 pages main text (10 pt, single spacing), ≤ 15 pages including appendix and references |
| Frozen shared schema | [../contracts/data_schema.md](../contracts/data_schema.md) |
| Shared detector code | `detection/` |
| Attack code | `attacks/` |

**Status legend:** `Done` has a committed artifact and a verified number; `Partial` has
some committed evidence but not the plan's full acceptance; `Scaffolded` has a runnable
interface but no experimental output; `Not started` has nothing yet; `Blocked` waits on a
named handoff.

## Milestones already banked

| Milestone | State | Evidence |
| --- | --- | --- |
| KGW generation, nested paraphrase attack, e-process detection pipeline (midterm M1) | Done | `data/wm.jsonl`, `data/human.jsonl`, `data/attacked_*.jsonl`, `results/kgw_midterm/` |
| Cross-GPU/CPU identical KGW green lists | Done | `scripts/verify_kgw.py`; `flags_md5` `wm=5d98d773dd`, `human=6375f943cb` on four environments |
| 2,000 human / 300 prompt / 300 unwatermarked controls, held-out split | Done | `data/task1/`, `results/task1/` |
| 20-key scan, document-clustered bootstrap, held-out alpha matching, dedup ablation (KGW) | Done | `results/task1/fpr_20key_bootstrap.csv`, `alpha_match_oos.csv`, `dedup_ablation.csv`, `baseline_ci_comparison.csv` |
| Cloud paraphrasing pipeline (pinned snapshot, cache, best-of-N, numeric equivalence, bidirectional NLI) | Done | `attacks/attack.py`, `attacks/cloud_paraphrase.py`, `attacks/paraphrase_quality.py`, `data/attack_final/openai/` |
| Controlled KGW paraphrase run, 200 documents at three nested strengths | Done for KGW; human full run pending | [attack_results.md](../reports/attack_results.md) |
| Adaptive proxy attack on 200 KGW documents, raw-token grid | Done for KGW | [adaptive_attack_results.md](../reports/adaptive_attack_results.md) |
| Unified H3: bounded-score Bet/Betmix, decay weights, exact-binomial/peeking, raw-token curves, 20-key clustered FPR | Done for clean KGW/SynthID, KGW attacks, and SynthID n5 controlled attack; adaptive/n2 attacked sets pending | [h3_results.md](../reports/h3_results.md), `results/h3/` |

Headline numbers that may be quoted now (all conditional on the frozen design):

- Clean KGW calibration, α = 1 %, dedup on: Betmix mean FPR 0.63 % over 20 fixed keys,
  document-bootstrap 95 % CI 0.56 %–0.71 % on 2,000 humans; 0.58 % [0.40 %, 0.78 %]
  on 300 unwatermarked model controls. Key 0: 8/2,000 versus the midterm 4/500.
  Worst per-key point estimates are 1.4 % (human) and 1.33 % (model), so this is **not** a
  uniform guarantee over keys and does not calibrate an ANY-of-20 rule.
- Controlled paraphrasing, 100 % target on KGW: mean sentence coverage 95.5 %
  (4,265/4,492), 11,801/13,476 candidates accepted, mean `token_kept` 0.677. The midterm
  local 1.5B pipeline reached 68.6 % coverage on the same nominal target.
- Adaptive proxy, KGW, two rounds: 95.5 % sentence coverage, mean `token_kept` 0.586,
  new-unigram share 0.206, mean document cosine 0.960. At nominal α = 1 % the first grid
  budget reaching 90 % detection is 150 raw tokens for fixed-z and 300 for Betmix; by 600
  raw tokens 198/200 documents are detected by Betmix.
- Clean H3 at nominal α = 1 %, key 0, dedup on, 200 documents: Betmix median raw stopping
  time is 17 tokens on KGW, 33 on SynthID n5 and 32 on SynthID n2; `avg` is 32, 15 and 11.5.
  All three clean panels are detected 200/200 by 600 raw tokens. H3 does not hold uniformly
  across families: Betmix is earlier on KGW, while `avg` is earlier on clean SynthID.
  Prespecified decay weights improve SynthID Betmix but do not reverse that ordering.
- SynthID n5 controlled attack, 200 documents, three nested fractions, all 600 rows valid:
  mean sentence coverage 94.2 %, mean `token_kept` 0.577. At nominal α = 1 %, `avg` detects
  199/200 by 600 raw tokens (median 116) and Betmix 190/200 (median 188.5); `L*_raw` is 400
  for `avg` and 500 for Betmix. The family-dependent H3 ordering survives the attack; the
  paired detection difference is 4.5 percentage points (bootstrap 95% CI 2.0–7.5, exact
  McNemar p = 0.0039), and `avg` also has the lower n5 nominal FPR. This run used a different
  cloud model from the KGW attacks; cross-family attack-strength comparisons are not
  controlled. SynthID adaptive/n2 attacks are still missing.

## Member status

### Member 1: calibration and scale (M2a)

| Plan item | Status | Artifact / evidence | Remaining action |
| --- | --- | --- | --- |
| 2,000 human controls + 300 prompts, frozen 1,000/1,000 split | Done | `data/task1/manifest.json`, `docs/guides/task1_handoff.md` | — |
| 300 unwatermarked model controls with generation manifest | Done | `data/task1/nowm.jsonl`, `nowm_manifest.json` | — |
| `configs/keys_20.json` frozen keys 0–19 | Done | `configs/keys_20.json` | — |
| 20-key FPR scan + document-clustered bootstrap CI | Done (KGW clean; SynthID clean nominal in H3) | `results/task1/fpr_20key_bootstrap.csv`, `fpr_20key.png`, `results/h3/tables/fpr_key_bootstrap.csv` | Add SynthID alpha-matched comparison; keep nominal H3 separate |
| Held-out 1,000/1,000 threshold matching | Done (KGW clean) | `results/task1/alpha_match_oos.csv` | Re-run for every detector the team reports |
| Dedup on/off ablation | Done (KGW clean) | `results/task1/dedup_ablation.csv` | SynthID n-gram dedup counterpart |
| Joint Phase 2 calibration (SynthID + attacks + all detectors) | Partial (clean SynthID nominal FPR; KGW attacks; SynthID n5 controlled) | `results/h3/tables/{stopping,power_curve,fpr_key_bootstrap}.csv`, `results/h3/attacks/synthid_n5_controlled/` | Add SynthID adaptive/n2 attacks; held-out alpha matching for every detector |
| Integrate Experimental Setup + H1/H4 prose into the LaTeX report | Not started | `results/task1/report_draft.md` | Align H1–H4 wording with the team table first |

### Member 2: SynthID-Text generation and determinism (M2b, watermark side)

| Plan item | Status | Artifact / evidence | Remaining action |
| --- | --- | --- | --- |
| Main config `m = 30, ngram_len = 5` | Done | `configs/SynthID_m30_n5.json`; keys frozen in `configs/SynthID_keys_20.json` (20 sets x 30 layers, `scripts/make_synthid_keys.py --check`) | — |
| Ablation config `m = 30, ngram_len = 2` | Done | `configs/SynthID_m30_n2.json` | — |
| `generate_synthid.py` | Done | Upstream `SynthIDTextWatermarkLogitsProcessor` (transformers 4.46.3) with the CPU sampling table from `synthid_cpu.py`; manifest records keys, table md5, model/prompt hashes | — |
| 200 watermarked texts per configuration | Done | `data/wm_synthid_n{5,2}.jsonl` + `_manifest.json` (same 200 ids/prompts as `data/wm.jsonl`, all 600 tokens) | Members 4/5: attack these inputs |
| `verify_synthid.py` cross-hardware `g_values_md5` | Done (CPU / P100 / V100 / A40) | [../../logs/synthid_verification.log](../../logs/synthid_verification.log): n5 `f9741efc…`, n2 `d6b1b4ed…`, score files byte-identical | — |
| `run_generate_synthid.slurm` | Done | `scripts/run_generate_synthid.slurm` | — |
| Methodology subsection (SynthID integration + reproducibility) | Partial | Detector side in [h3_results.md](../reports/h3_results.md); generator/manifest provenance in `data/wm_synthid_n*_manifest.json` and `logs/synthid_verification.log` | Write the generation/reproducibility subsection |

### Member 3: unified e-process detector (M2b, detector side)

| Plan item | Status | Artifact / evidence | Remaining action |
| --- | --- | --- | --- |
| SynthID score extractor | Done (real clean and n5 controlled attacked panels) | Member 2 CPU extractor plus Member 3 counts/decay/provenance; local n5/n2 fingerprints match four-device log | Consume n2/adaptive attacked sets when handed off |
| Generic bounded-mean betting e-process for `null_mean = 0.5` | Done (code) | `detection/eprocess.py`; KGW defaults bit-identical in regression | Member 1/6 integrate score adapter into their calibration pipeline |
| Decaying layer weights (equal vs. weighted) | Done (clean real data + null tests) | Prespecified `0.9**layer_index`; n5/n2 each 200 x 600 compared | Extend to SynthID attacks |
| `FrequentistDetector` statistic and peeking baseline for SynthID | Done (code) | Exact unweighted Binomial upper tails in `eprocess.py`, H3 runner | Measure real-text FPR; do not claim fixed-key exactness |
| `selftest_sim.py` on `Binomial(30, 0.5)/30` null | Done (ideal simulation) | 2,000 x 600, seed 544; Betmix and decay each 7/2,000 at alpha .01 | Simulation is not real-text calibration |
| Hypothesis 3 full comparison (Betmix vs generic average e-process) | Partial (clean families, KGW attacks, SynthID n5 controlled) | [report](../reports/h3_results.md), [handoff](../guides/h3_handoff.md), `results/h3/attacks/synthid_n5_controlled/`; H3 does not hold uniformly across families | SynthID adaptive/n2 await Members **4/5**; nominal results are not alpha-matched |

### Member 4: controlled paraphrasing and semantic audit (M2b, conventional attack)

| Plan item | Status | Artifact / evidence | Remaining action |
| --- | --- | --- | --- |
| Cloud backend with pinned snapshot, cache, retries | Done | `attacks/cloud_paraphrase.py`, `data/paraphrase_cache.jsonl` | — |
| Best-of-N candidates + prompt variants | Done (N = 3) | `attacks/attack.py`, `attacks/paraphrase_quality.py` | — |
| Numeric equivalence instead of string equality | Done | `paraphrase_quality.py` (`1,000`/`1000`, `ten`/`10`, `first`/`1st`) | — |
| Bidirectional NLI gate + rejection attribution | Done | `candidate_outcomes` in `results/attacks/controlled_kgw/quality_summary.json` | — |
| ≥ 90 % coverage at the 100 % target | Done for KGW (95.5 %) and SynthID n5 (94.2 %) | [attack_results.md](../reports/attack_results.md), `results/h3/attacks/synthid_n5_controlled/` | Human controls, SynthID n2 and adaptive |
| Full cloud run on the 200 human controls | Not started | No committed human output; `data/attack_final/openai/` has only the KGW 600-record run | Run `bash attacks/run_attack.sh final` with fixed paths |
| Local 1.5B-retry1 vs. cloud-API rejection comparison | Not started | Midterm JSONL lacks per-candidate outcomes | Re-run the local backend to obtain attributable counts |
| Manual audit of 60–100 records | Partial: 5-document midterm spot check; 13 review decisions (12 reject, 1 approve) | `configs/attack_manual_review.json`, `manual_review` fields in `data/attacked_wm.jsonl`, [attack_results.md](../reports/attack_results.md) | Run the 60–100 sample by source and strength; record sample counts and outcomes |
| SynthID attacked sets | Partial: n5 controlled complete | `data/attack_final/flash/attacked_synthid_n5_flash_wm.jsonl`; `results/h3/attacks/synthid_n5_controlled/` | n2 controlled and SynthID adaptive |
| Update `attack_results.md` / handoff after each run | Partial | Docs merged from the `attacks` branch and corrected | Add human/SynthID results when complete |

### Member 5: adaptive / detector-aware adversary (M2b, strong attack)

| Plan item | Status | Artifact / evidence | Remaining action |
| --- | --- | --- | --- |
| `adaptive_proxy` two-round black-box search, KGW, 200 documents | Done | `attacks/adaptive_attack.py`, `data/attacked_adaptive_kgw.jsonl`, [adaptive_attack_results.md](../reports/adaptive_attack_results.md) | — |
| Attack-strength metrics (`token_kept`, `unigram_new`, similarity) | Done | `detection/attack_strength.py`, `results/attacks/adaptive_proxy_kgw/attack_strength.csv` | Keep the same columns for new attack families |
| Raw-token detection grid | Partial (reproducible nominal curves) | `results/h3/deployment/inputs/kgw_g025_*.csv`, generated by `detection/run_h3.py`; the older `results/attacks/*/raw_token_power.csv` remains ad hoc | Recompute with calibrated thresholds; merge with Member 6's raw-token curves |
| A1 detector-aware iterative search (white-box upper bound) | Not started; Betmix/decay callback ready | [Candidate scoring interface](../guides/detector_attack_interface.md) | Implement search with `attack_type = adaptive_oracle`; avg-targeted ranking needs an uncapped log scorer; existing proxy can run without the detector |
| A2 cross-model two-round paragraph rewrite | Not started | — | Implement `attack_type = cross_llm_2round` |
| SynthID stress tests | Partial: n5 controlled published; adaptive pending | `results/h3/attacks/synthid_n5_controlled/`; clean n5/n2 deployment inputs | Run SynthID adaptive proxy and n2 controlled |
| Distinguish "L* rises" from "fails within 600 tokens" | Partial | H3 stopping/no-stop tables in `results/h3/tables/stopping.csv` and `results/h3/attacks/synthid_n5_controlled/`; adaptive report states the boundary qualitatively | Add calibrated curves and SynthID adaptive/n2 rows |

### Member 6: raw-token alignment, Signal Retention, deployment table, writing

| Plan item | Status | Artifact / evidence | Remaining action |
| --- | --- | --- | --- |
| Raw-token stopping/power curves in `run_eval.py` | Partial (dedicated H3 runner implemented) | `detection/run_h3.py` emits `raw_token_budget`, mean scored positions, stopping and censoring for all available families; `run_eval.py` still uses dedup positions | Port the shared raw-token clock into `run_eval.py`; keep old columns for reproducibility |
| Signal Retention `R = (q_attack − μ0) / (q_clean − μ0)` | Not started | — | Implement alongside the paired raw-token evaluation; one row per document/attack/key |
| Deployment table `L*_raw` | Partial tooling + inputs | `detection/deployment_table.py`; clean inputs under `results/h3/deployment/inputs/`; SynthID n5 controlled nominal table under `results/h3/attacks/synthid_n5_controlled/`; final calibrated `results/deployment_table.csv` not yet written | Run the aggregator with calibrated curves; add SynthID adaptive/n2 rows |
| 2025–2026 related work update | Not started | Reading list in [final_report_plan.md](final_report_plan.md) §6 | Convert to citations; note SOLO, SynGuard, TSAPA, RLCracker |
| 8-page LaTeX report + appendix | Not started | — | Build the shared project; move hyperparameter/key/manual-audit detail to the appendix |

## Cross-cutting checks before submission

- [ ] Every hypothesis (H1–H4) has one experiment, one metric, and an explicit
      supported / not-supported verdict.
- [ ] All detector results are reported at the same raw-token reading budget, with
      deduplication stated separately; no mixed-position comparisons.
- [ ] SynthID rows use `null_mean = 0.5` and the n-gram first-occurrence mask; KGW rows use
      `null_mean = 0.25` and first-occurrence bigrams.
- [ ] Every attacked row used for detection has `valid = true`; invalid counts are reported.
- [ ] `scripts/verify_kgw.py` fingerprints and `scripts/verify_task1_handoff.py` both pass on the
      final checkout.
- [ ] The 68.6 % → ≥ 90 % paraphrasing fix is reported with rejection attribution and the
      manual audit sample size.
- [ ] Numbers in the abstract match the CSVs; no claim exceeds the frozen-key,
      conditional-on-design scope.
- [ ] H3 nominal-threshold results are labeled nominal; no claim that the mean over fixed
      keys is an ANY-of-20 guarantee or that the ideal-null simulation proves real-text validity.

## Presentation and attack planning

- [presentation_brief.md](presentation_brief.md): slide-ready scope, safe/unsafe claims,
  figures and Q&A for the current KGW + SynthID-clean + H3 story.
- [synthid_attack_plan.md](synthid_attack_plan.md): exact request counts, runtime ranges,
  prerequisites, commands and the small `run_h3_pipeline.py` change needed for SynthID
  attacked sets.

## Immediate next actions (blocking order)

1. Members 4/5 extend the delivered SynthID n5 controlled run to n5 adaptive proxy and n2
   controlled, with provenance and quality verdicts; see
   [synthid_attack_plan.md](synthid_attack_plan.md) for the current estimate.
2. Member 3 extends the H3 comparison to those remaining attacked sets; reviewed nominal
   controls and the n5 controlled result are under `results/h3/`; regenerated score caches
   stay under `artifacts/h3/`.
3. Member 4 runs the 200-document human comparison and the local rejection baseline;
   completes the 60–100 record audit.
4. Member 5 lands `adaptive_oracle` and `cross_llm_2round` for KGW, then SynthID.
5. Member 6 reuses `detection/run_h3.py` and `results/h3/deployment/inputs/` for
   the raw-token clock, adds Signal Retention and calibrated curves, then produces the
   deployment table and starts the LaTeX skeleton.
6. Member 1 integrates Member 3's SynthID nominal 20-key FPR into the calibration analysis
   and runs the held-out alpha-matched comparison (H1/H4 prose).
