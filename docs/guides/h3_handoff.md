# Unified H3 detector: handoff and reproduction

Based on upstream `main` at `b1ba032` (real SynthID panels/manifests and cross-hardware log).
The code, report and reviewed outputs are merged on `main`. Generation/attack datasets are
consumed without regeneration. The implementation lives in `detection/run_h3.py`, the
reproduction entry point is `scripts/run_h3_pipeline.py`, and the protocol is frozen in
`configs/h3_detector.json`.

Reviewed tables, figures and deployment inputs are published under `results/h3/`.
Regenerated score caches, per-document stops, pilots and simulations stay in the
git-ignored scratch tree `artifacts/h3/`; the report/deployment workstream can consume the
published CSVs without changing `run_eval.py`.

## Implemented interfaces

- `eprocess_bet(scores, null_mean=...)` and `eprocess_bet_mix(scores, null_mean=...)` accept
  finite bounded scores. KGW defaults and the existing `gamma` argument remain compatible.
  The mixture uses 200 positive lambdas in `(0, 1/null_mean)`.
- `extract_synthid_scores.py` reuses the SynthID generation handoff's CPU sampling table and frozen keys.
  Output retains the shared schema and `raw_offset`, and adds `tournament_layers`, exact
  `layer_counts`, `scores_decay` and `layer_weights`. The equal score remains in `scores`.
- `configs/h3_detector.json` freezes the comparison before real-text results: 600 raw tokens,
  nominal alpha 0.1/0.05/0.01, geometric weights proportional to `0.9**layer_index`, and
  per-document randomization seeded by the canonical `doc_id`. Weights are not selected on
  calibration/test data. KGW integer hash keys and SynthID layer keys stay separate.
- Generic p-value methods (`nonadapt`, `wadapt`, `wmix`, `avg`) use randomized upper-tail
  Bernoulli/Binomial p-values. SynthID uses unweighted counts, not a thresholded continuous
  score or a binomial approximation to a decay-weighted sum.
- SynthID `fixed_binomial` uses the same exact upper-tail statistic as the official
  [FrequentistDetector](https://github.com/google-deepmind/synthid-text/blob/main/src/synthid_text/detector_frequentist.py).
  It uses the project's continuation-only/context-repetition mask. `peeking_binomial` checks
  the same test at every prefix without multiplicity correction and is a negative control.

## Run on Windows (scratch tree)

From the repository root, using the existing local Python 3.12 environment:

```powershell
$env:PYTHONUTF8='1'
$env:PYTHONDONTWRITEBYTECODE='1'
New-Item -ItemType Directory -Path artifacts/h3/tmp -ErrorAction SilentlyContinue | Out-Null
$env:TEMP=(Resolve-Path artifacts/h3/tmp).Path
$env:TMP=$env:TEMP

# Unit/contract tests; temporary files stay in the project.
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v

# Ideal SynthID null, 2,000 x 600; no model or real-text validity claim.
.\.venv\Scripts\python.exe -B detection/selftest_sim.py --family synthid `
  --docs 2000 --tokens 600 --workers 8 --out artifacts/h3/simulation

# Minimum real integration smoke.
.\.venv\Scripts\python.exe -B scripts/run_h3_pipeline.py --limit 2 --workers 4 `
  --out artifacts/h3/pilot

# Full fixed 20-key panel and key-0 positive/attack comparisons. No API/model download.
.\.venv\Scripts\python.exe -B scripts/run_h3_pipeline.py --keys all --workers 8 --out artifacts/h3
```

For a fresh environment, install the project's requirements plus `requirements-dev.txt`.
SynthID exact binomial tails explicitly require SciPy. CUDA is unnecessary for statistics
and CPU-table score extraction. Generation remains the SynthID generation workstream's GPU job.

The runner sets one torch thread per extraction worker. KGW extraction disables the
generation green-list LRU because `flags_for` already groups all uses of each previous
token. This preserves the flags and avoids retaining thousands of full permutation tensors
in each worker. Score caches include input, config, key material, protocol and extractor
hashes; a changed source/config triggers extraction again.

Strong real SynthID evidence exposed floating-point overflow in exponentiating terminal
wealth. The core now saturates only its returned representation below the float64 limit,
retaining complete internal log wealth. It preserves the reported 10/20/100 threshold
crossings and correctly recovers when wealth later returns to floating-point range.
Already computed control stopping times remain applicable; the final manifest records
their earlier runtime separately from the new representation fix.

`.gitattributes` keeps byte-hashed data/config/Task 1 results as LF on Windows. The first
baseline run exposed `autocrlf=true` converting 15 manifest-pinned files to CRLF; the local
copies were restored from their exact Git blobs and all 20 handoff hashes were rechecked.

## Outputs and interpretation

Published, reviewed outputs (`results/h3/`):

| Path | Meaning |
| --- | --- |
| `tables/stopping.csv` | Per cohort/config/key/attack/method/alpha rate, Wilson CI, conditional p50/p90 and no-stop fraction |
| `tables/power_curve.csv` | Fixed raw budgets; includes mean scored positions and deployment-table-compatible columns; condition isolates family/config/key/cohort/attack |
| `tables/fpr_key_bootstrap.csv` | Document-clustered CI for the mean over the available frozen keys |
| `figures/h3_power.png` | Clean key-0 comparison at nominal alpha .01 |
| `deployment/inputs/*.csv` | Positive curves split by configuration/attack for `detection/deployment_table.py` |
| `deployment/audit.json` | Row and deployment-count audit for each split input |
| `audit/run_manifest.json` | Inputs, detector code hashes, protocol, exclusions and execution segments |
| `audit/score_audit.json`, `audit/output_audit.json` | Complete available matrix: 185 score files, 139,400 document/key records; CSV counts and cache hashes |
| `audit/verification.json`, `audit/review.md`, `audit/logs/` | Original runtime, review record, tests, fingerprints and overflow-equivalence evidence |
| `audit/blockers.json` | Missing upstream attack sets |
| `audit/combine_h3_historical.py` | Historical script that combined the controls/KGW and late SynthID segments; paths refer to the original run layout |

Regenerable scratch outputs (`artifacts/h3/`, git-ignored):

| Path | Meaning |
| --- | --- |
| `scores/*.jsonl` + `synthid_positive/scores/*.jsonl` and `*.meta.json` | Score caches with provenance; late SynthID handoff is a separate execution segment |
| `tables/stops.csv` | Every valid document's raw stopping time, `-1` for no detection |
| `figures/h3_power.png` | Local copy of the clean key-0 figure (when matplotlib is installed) |
| `simulation/synthid_null.csv` | Ideal independent 30-layer null only |
| `pilot/` | Two-document integration smoke |
| `blockers.json` | Missing input files discovered by the runner |

Every process uses the same document's first 600 raw continuation tokens. The warmup
`raw_offset` and masked positions consume reading budget but contribute no evidence.
Dedup is on by default. The fixed-z baseline is evaluated on that same selected sequence,
so it is explicitly a deduplicated baseline here. Each fixed-test curve point is a separate
predeclared single look, not an anytime detection curve. Only sequential methods get
stopping quantiles. Quantiles condition on detection; the no-stop denominator includes
every valid input document. Short texts carry their last evidence forward without creating
additional observations.

FPR uses the 1,000 calibration and 1,000 held-out human documents as distinct cohorts, plus
300 saved unwatermarked base-model controls. The runner fits no thresholds. Compare these
nominal results with measured FPR; do not describe them as out-of-sample alpha-matched.
The calibration/report workstreams (Members 1/6) retain ownership of the held-out
calibration integration.

For `deployment_table.py`, use a split file from `results/h3/deployment/inputs/` and pass its
correct `--watermark-family` and `--attack-type`. Those CLI arguments label one family
and attack per invocation; do not label the multi-family master CSV with one family.

The completed local matrix includes all three clean configurations, the existing KGW
nested/adaptive attacks, and 20 keys on each frozen control cohort. The main control/KGW
execution and the subsequently delivered real SynthID clean execution were combined
without recomputing unchanged controls. `results/h3/audit/run_manifest.json` names both execution
segments and the output-only floating-point fix; `audit/combine_h3_historical.py` records the combination.

The guarantee for bounded-score betting requires a conditional null-mean bound at every
step. A CPU table's marginal fraction of ones below .5, context deduplication, a successful
simulation or document bootstrap does not prove that condition for real fixed-key text.
The generic and binomial baselines likewise assume an ideal independent null. Report
their real-text FPR, the frozen key set and deviations. A mean over fixed keys is not an
ANY-of-20 decision and does not certify every key.

## Verified handoff and remaining dependencies

The detector is ready for the attack workstream. See
[detector_attack_interface.md](detector_attack_interface.md) for an in-process candidate
scoring callback and the dependency boundary between proxy generation, detector-aware
search and evaluation. Existing `adaptive_proxy` generation does not require a detector.

The SynthID generation handoff at `b1ba032` has been verified locally:

1. Both `data/wm_synthid_n{5,2}.jsonl` panels have 200 documents x 600 tokens, exactly the
   KGW ID/prompt panel, key 0 and the correct watermark family.
2. Both manifests match the frozen key-file/prompt hashes, model revision, generation
   parameters and 30-layer watermark config.
3. Local CPU recomputation matches `logs/synthid_verification.log` on all four reported
   devices: n5 `f9741efc4c2089d82cb1dfb8841757f4`, n2 `d6b1b4ed1d847061fa88af1dcc234524`.

The official DeepSeek rerun is complete for n5 controlled, n5 adaptive and n2 controlled,
and published under `results/h3/attacks/synthid_deepseek_official/` with full tables in
`full/`. The only remaining SynthID attack cell is n2 adaptive proxy. `adaptive_oracle` and
`cross_llm_2round` remain separate upstream attack deliverables. Existing SynthID controls
are real human and unwatermarked text scored under the frozen keys; they are not generated
positives.

The full pipeline uses the official DeepSeek paths by default: `controlled` maps to
`data/attack_final/deepseek_official/attacked_<family>_deepseek_official_wm.jsonl` and
`adaptive` to `data/attack_final/deepseek_official/attacked_adaptive_<family>.jsonl`. Pass
`--synthid-attacks flash` to reproduce the archived third-party handoff. Attack score files
can also be passed explicitly to `detection/run_h3.py --attacked`; extract using the
matching SynthID config and `--tokenizer` only when token IDs are absent.
