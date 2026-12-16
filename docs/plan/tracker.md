# Final Report execution tracker

Live status board for [final_report_plan.md](final_report_plan.md). Update this file in the
same pull request that lands a deliverable; do not tick an item without a committed
artifact or a linked result file.

| Field | Value |
| --- | --- |
| Snapshot | Official DeepSeek SynthID rerun (n5 controlled, n5 adaptive, n2 controlled) merged as full H3 tables; Signal Retention, raw-token evaluation and the unified deployment table are implemented; report skeleton exists |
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
| Unified H3: bounded-score Bet/Betmix, decay weights, exact-binomial/peeking, raw-token curves, 20-key clustered FPR | Done for all clean and attacked KGW, SynthID n5, and SynthID n2 conditions (including n2 adaptive) | [h3_results.md](../reports/h3_results.md), `results/h3/`, `results/h3/attacks/synthid_deepseek_official/full/` |
| Signal Retention `R` for every available attack/condition | Done (descriptive; document-bootstrap CI) | `detection/signal_retention.py`, `results/signal_retention.csv`, `results/signal_retention_summary.csv` |
| Raw-token clock in the legacy evaluation runner | Done (additive `power_curve_raw.csv`, `stopping_raw.csv`, `stops_raw.csv`) | `detection/run_eval.py` |
| Unified deployment table | Done at nominal thresholds; labeled `nominal_unfitted` | `scripts/build_deployment_table.py`, `results/deployment_table.csv` |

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
- SynthID official DeepSeek rerun (one fixed attacker), nominal α = 1 %, key 0, dedup on,
  200 documents: n5 controlled 100 % gives `avg` 195/200 (median 124) and Betmix 192/200
  (median 189.5); n5 adaptive gives 184/200 (median 194.5) and 168/200 (median 274); n2
  controlled 100 % gives 200/200 for both (median 45.5 and 95). `avg` remains earlier on
  every SynthID condition, so the family-dependent H3 ordering is not a KGW artifact. n2
  adaptive is the only missing SynthID attack cell.
- Signal retention `R`: KGW 0.527 after controlled 100 % and 0.430 after adaptive proxy;
  SynthID n5 0.262 and 0.204; SynthID n2 0.442 after controlled 100 %. `R` is descriptive
  and does not by itself imply detection. Source: `results/signal_retention_summary.csv`.
- Deployment at nominal α = 1 %, target 90 %: KGW Betmix `L*_raw` 50 clean, 150 controlled
  100 %, 300 adaptive; SynthID n5 Betmix 50 clean, 600 controlled 100 %, >600 adaptive.
  Source: `results/deployment_table.csv`.

## Member status

### Member 1: calibration and scale (M2a)

| Plan item | Status | Artifact / evidence | Remaining action |
| --- | --- | --- | --- |
| 2,000 human controls + 300 prompts, frozen 1,000/1,000 split | Done | `data/task1/manifest.json`, `docs/guides/task1_handoff.md` | — |
| 300 unwatermarked model controls with generation manifest | Done | `data/task1/nowm.jsonl`, `nowm_manifest.json` | — |
| `configs/keys_20.json` frozen keys 0–19 | Done | `configs/keys_20.json` | — |
| 20-key FPR scan + document-clustered bootstrap CI | Done (KGW clean; SynthID clean nominal in H3) | `results/task1/fpr_20key_bootstrap.csv`, `fpr_20key.png`, `results/h3/tables/fpr_key_bootstrap.csv` | SynthID key-0 held-out matching is now in `results/h3/calibration/`; a 20-key SynthID analogue remains optional |
| Held-out 1,000/1,000 threshold matching | Done (KGW 20-key; SynthID key-0 generic runner) | `results/task1/alpha_match_oos.csv`, `detection/run_score_calibration.py`, `results/h3/calibration/` | Report SynthID as a single-key result, not a 20-key result |
| Dedup on/off ablation | Done (KGW 20-key clean; SynthID n2/n5 key-0 2,000 humans) | `results/task1/dedup_ablation.csv`, `results/h3/calibration/synthid_dedup_ablation.csv` | — |
| Joint Phase 2 calibration (SynthID + attacks + all detectors) | Done for KGW and SynthID key 0; nominal H3 plus held-out key-0 matches | `results/h3/tables/`, `results/h3/attacks/synthid_deepseek_official/full/`, `results/h3/calibration/` | Align H1/H4 wording and label nominal vs alpha-matched |
| Integrate Experimental Setup + H1/H4 prose into the LaTeX report | Partial | `report/sections/04_setup.tex`, `results/task1/report_draft.md` | Fill the section from the recovered midterm hypotheses |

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
| SynthID score extractor | Done (clean plus n5 controlled/adaptive and n2 controlled) | Member 2 CPU extractor plus Member 3 counts/decay/provenance; local n5/n2 fingerprints match four-device log | — |
| Generic bounded-mean betting e-process for `null_mean = 0.5` | Done (code) | `detection/eprocess.py`; KGW defaults bit-identical in regression | Member 1/6 integrate score adapter into their calibration pipeline |
| Decaying layer weights (equal vs. weighted) | Done (clean and attacked real data) | Prespecified `0.9**layer_index`; n5/n2 each 200 x 600 compared | — |
| `FrequentistDetector` statistic and peeking baseline for SynthID | Done (code) | Exact unweighted Binomial upper tails in `eprocess.py`, H3 runner | Measure real-text FPR; do not claim fixed-key exactness |
| `selftest_sim.py` on `Binomial(30, 0.5)/30` null | Done (ideal simulation) | 2,000 x 600, seed 544; Betmix and decay each 7/2,000 at alpha .01 | Simulation is not real-text calibration |
| Hypothesis 3 full comparison (Betmix vs generic average e-process) | Done for clean families, KGW attacks, and all delivered SynthID attacked sets | [report](../reports/h3_results.md), [handoff](../guides/h3_handoff.md), `results/h3/attacks/synthid_deepseek_official/full/`; H3 does not hold uniformly across families | n2 adaptive is the only missing cell; keep nominal and alpha-matched results separate |

### Member 4: controlled paraphrasing and semantic audit (M2b, conventional attack)

| Plan item | Status | Artifact / evidence | Remaining action |
| --- | --- | --- | --- |
| Cloud backend with pinned snapshot, cache, retries | Done | `attacks/cloud_paraphrase.py`, `data/paraphrase_cache.jsonl` | — |
| Best-of-N candidates + prompt variants | Done (N = 3) | `attacks/attack.py`, `attacks/paraphrase_quality.py` | — |
| Numeric equivalence instead of string equality | Done | `paraphrase_quality.py` (`1,000`/`1000`, `ten`/`10`, `first`/`1st`) | — |
| Bidirectional NLI gate + rejection attribution | Done | `candidate_outcomes` in `results/attacks/controlled_kgw/quality_summary.json` | — |
| ≥ 90 % coverage at the 100 % target | Done for KGW (95.5 %), SynthID n5 (93.5 %) and n2 (92.9 %) | [attack_results.md](../reports/attack_results.md), `results/h3/attacks/synthid_deepseek_official/rewrite_quality.csv` | Human controls only |
| Full cloud run on the 200 human controls | Not started | No committed human output; `data/attack_final/openai/` has only the KGW 600-record run | Run `bash attacks/run_attack.sh final` with fixed paths |
| Local 1.5B-retry1 vs. cloud-API rejection comparison | Done | `results/attacks/local_vs_cloud_attribution.csv` (68.2% vs 95.5% mean coverage; `low_sim` 39.6% vs 3.2%, `num_drift` 9.0% vs 2.8%) | — |
| Manual audit of 60–100 records | Partial: 5-document midterm spot check; 13 review decisions (12 reject, 1 approve) | `configs/attack_manual_review.json`, `manual_review` fields in `data/attacked_wm.jsonl`, [attack_results.md](../reports/attack_results.md) | Run the 60–100 sample by source and strength; record sample counts and outcomes |
| SynthID attacked sets | Done: n5 controlled, n5 adaptive, n2 controlled, and n2 adaptive | `data/attack_final/deepseek_official/`, `results/h3/attacks/synthid_deepseek_official/` | — |
| Update `attack_results.md` / handoff after each run | Partial | Docs merged from the `attacks` branch and corrected | Add human/SynthID results when complete |

### Member 5: adaptive / detector-aware adversary (M2b, strong attack)

| Plan item | Status | Artifact / evidence | Remaining action |
| --- | --- | --- | --- |
| `adaptive_proxy` two-round black-box search, KGW, 200 documents | Done | `attacks/adaptive_attack.py`, `data/attacked_adaptive_kgw.jsonl`, [adaptive_attack_results.md](../reports/adaptive_attack_results.md) | — |
| Attack-strength metrics (`token_kept`, `unigram_new`, similarity) | Done | `detection/attack_strength.py`, `results/attacks/adaptive_proxy_kgw/attack_strength.csv` | Keep the same columns for new attack families |
| Raw-token detection grid | Partial (reproducible nominal curves) | `results/h3/deployment/inputs/kgw_g025_*.csv`, generated by `detection/run_h3.py`; the older `results/attacks/*/raw_token_power.csv` remains ad hoc | Recompute with calibrated thresholds; merge with Member 6's raw-token curves |
| A1 detector-aware iterative search (white-box upper bound) | Not started; Betmix/decay callback ready | [Candidate scoring interface](../guides/detector_attack_interface.md) | Implement search with `attack_type = adaptive_oracle`; avg-targeted ranking needs an uncapped log scorer; existing proxy can run without the detector |
| A2 cross-model two-round paragraph rewrite | Not started | — | Implement `attack_type = cross_llm_2round` |
| SynthID stress tests | Done: n5 controlled/adaptive and n2 controlled/adaptive published | `results/h3/attacks/synthid_deepseek_official/full/` | — |
| Distinguish "L* rises" from "fails within 600 tokens" | Done (nominal; n5 adaptive Betmix is `>600`) | H3 stopping/no-stop tables, `results/deployment_table.csv` | Add alpha-matched curves if time permits |

### Member 6: raw-token alignment, Signal Retention, deployment table, writing

| Plan item | Status | Artifact / evidence | Remaining action |
| --- | --- | --- | --- |
| Raw-token stopping/power curves in `run_eval.py` | Done (additive raw tables; H3 remains the primary raw-token runner) | `detection/run_eval.py` emits `power_curve_raw.csv`, `stopping_raw.csv`, `stops_raw.csv`, `attack_raw.csv`; `detection/run_h3.py` remains the shared H3 clock | Use one clock consistently in the report |
| Signal Retention `R = (q_attack − μ0) / (q_clean − μ0)` | Done | `detection/signal_retention.py`, `results/signal_retention.csv`, `results/signal_retention_summary.csv` | Insert into Results and Appendix |
| Deployment table `L*_raw` | Done at nominal thresholds | `scripts/build_deployment_table.py`, `results/deployment_table.csv` | Alpha-matched rows remain future work; label nominal rows |
| 2025–2026 related work update | Partial | Reading list in [final_report_plan.md](final_report_plan.md) §6; skeleton in `report/references.bib` | Verify every bibliographic entry before submission |
| 8-page LaTeX report + appendix | Partial: skeleton only | `report/main.tex`, `report/sections/`, `report/references.bib` | Draft prose and freeze numbers |

## Cross-cutting checks before submission

- [ ] Every hypothesis (H1–H4) has one experiment, one metric, and an explicit
      supported / not-supported verdict.
- [x] All detector results are reported at the same raw-token reading budget, with
      deduplication stated separately; no mixed-position comparisons.
- [x] SynthID rows use `null_mean = 0.5` and the n-gram first-occurrence mask; KGW rows use
      `null_mean = 0.25` and first-occurrence bigrams.
- [x] Every attacked row used for detection has `valid = true`; invalid counts are reported.
- [x] Signal Retention is paired by document/family/experiment/key and labeled descriptive.
- [x] Every deployment row carries `threshold_policy=nominal_unfitted`.
- [x] `scripts/verify_kgw.py` fingerprints and `scripts/verify_task1_handoff.py` both pass on the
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

1. Freeze the result set: official DeepSeek SynthID rerun, Signal Retention, and the nominal
   deployment table. Do not add new experiments except the optional n2 adaptive cell.
2. Member 6 inserts the frozen numbers into `report/sections/05_results.tex` and writes the
   jargon-free Introduction; Member 1 writes Experimental Setup and the H1/H4 verdict table
   from the recovered midterm hypotheses.
3. Member 2 verifies every `report/references.bib` entry and writes Related Work; Member 3
   writes the e-process method and the H3 verdict.
4. Member 4 completes the 60--100 record manual audit and records the sample size; the
   200-document human cloud run is optional and must not delay the report.
5. Member 5 writes the adaptive-attack and Signal Retention results; `adaptive_oracle` and
   `cross_llm_2round` stay in Future Work unless the report has spare time.
6. Before submission: run `python -m unittest discover -s tests -v`, the two fingerprint
   scripts, and the number/SQL-free consistency check between the abstract and the CSVs.
   Confirm 10 pt, single spacing, 8 pages main text, and at most 15 pages total.
