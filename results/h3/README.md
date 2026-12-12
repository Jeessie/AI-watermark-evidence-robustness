# Unified H3 results

Reviewed outputs for the shared H3 comparison: bounded-score Bet/Betmix, prespecified
decay weights, exact-binomial and peeking baselines, raw-token stopping curves, and
20-key document-clustered FPR intervals. The code lives in `detection/run_h3.py` and
`scripts/run_h3_pipeline.py`; the protocol is frozen in `configs/h3_detector.json`.

Methodology and interpretation: [docs/reports/h3_results.md](../../docs/reports/h3_results.md).
Reproduction and interfaces: [docs/guides/h3_handoff.md](../../docs/guides/h3_handoff.md).

## Layout

| Path | Contents |
| --- | --- |
| `tables/stopping.csv` | Per cohort/config/key/attack/method/alpha rate, Wilson CI, conditional p50/p90 raw stopping time and no-stop fraction |
| `tables/power_curve.csv` | Fixed raw-token budgets with mean scored positions, detection counts, rates and Wilson CIs |
| `tables/fpr_key_bootstrap.csv` | Document-clustered CI for the mean over the fixed 20 keys |
| `figures/h3_power.png` | Clean key-0 power comparison at nominal alpha .01 |
| `deployment/inputs/*.csv` | Positive curves split by family/config/attack for `detection/deployment_table.py` |
| `deployment/audit.json` | Row and deployment-count audit for each split input |
| `attacks/synthid_n5_controlled/` | Archived third-party `flash` n5 controlled H3 tables; superseded for main claims |
| `attacks/synthid_deepseek_official/full/` | Official DeepSeek rerun: n5 controlled/adaptive and n2 controlled, full 390-row stopping and power tables, key-0 FPR, manifest |
| `audit/run_manifest.json` | Inputs, code hashes, protocol, exclusions, execution segments |
| `audit/score_audit.json` | 185 score files, document/key count and cache hashes |
| `audit/output_audit.json` | Final CSV row counts and available-matrix flag |
| `audit/verification.json` | Original runtime, package versions, test count and fingerprints |
| `audit/blockers.json` | Named upstream dependencies still missing |
| `audit/review.md` | Independent review record and targeted rechecks |
| `audit/logs/` | Test, fingerprint and overflow-equivalence logs |
| `audit/combine_h3_historical.py` | Historical script that combined the controls/KGW and late SynthID segments; paths refer to the original run layout |

`tables/`, `figures/` and `deployment/` are the published result set. `audit/` is
provenance evidence, not a second result set.

## Reproduce

The runner writes regenerable score caches and intermediate tables under `artifacts/h3/`,
which is git-ignored. To regenerate from the committed inputs:

```bash
python scripts/run_h3_pipeline.py --keys all --workers 8 --out artifacts/h3

# SynthID n5 controlled attack only
python scripts/run_h3_pipeline.py --families synthid_n5 --cohorts controlled     --keys 0 --workers 8 --out artifacts/h3_synthid_n5
```

This expects the KGW MarkLLM checkout and writes `artifacts/h3/{scores,tables,figures}`.
The reviewed copies in `results/h3/` were produced by the original full run; copying a
regenerated table into `results/h3/tables/` is a deliberate review step, not automatic.

## Scope

The reviewed matrix covers clean KGW, clean SynthID n5/n2, existing KGW nested and
adaptive-proxy attacks, and the official DeepSeek SynthID n5 controlled/adaptive and n2
controlled attacks. It does **not** contain SynthID n2 adaptive-proxy or a 20-key
alpha-matched SynthID comparison. All H3 numbers use nominal thresholds; key-0 held-out
matching is published separately under `results/h3/calibration/`. The measured FPR and
cluster intervals are reported alongside the power numbers. A mean over fixed keys is not
an ANY-of-20 guarantee, and the ideal-null simulation is not real-text calibration.

The SynthID attacked runs use one fixed DeepSeek attacker, which differs from the KGW
attacker. Within-family detector comparisons are valid; cross-family attack-strength
comparisons are not controlled.

## Provenance note

The original run was executed on a Windows workspace. Absolute paths inside
`audit/run_manifest.json` and `audit/score_audit.json` were normalized to repo-relative
paths when the handoff was merged; hashes and result values were not altered. The audit
logs are unedited and still contain the original workspace paths and pre-rename test
module names. The large per-document `stops.csv` (3,900,000 rows) and the score caches
stayed in the original workspace and are regenerable, so they are not committed here.
