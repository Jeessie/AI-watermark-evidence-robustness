# Task 1 handoff: clean KGW calibration

This bundle supplies the expanded controls and completed clean-KGW calibration for
Member 1. Members 2–6 can use these saved inputs immediately. Later cross-family and
attack evaluations require their generated data and detector adapters, followed by a
joint evaluation with Member 1. Those experiments are not included in these numbers.

## After pulling

From the repository root, run:

```bash
python3 scripts/verify_task1_handoff.py
```

This standard-library check verifies the distributed data and result hashes, original baseline
preservation, control counts, frozen split, generation protocol, and 20-key manifest.
It requires Python 3.9 or newer and no model, GPU, environment download, or score cache.
CSV and PNG files can be used directly after this passes. A hash match establishes
that the reviewed files arrived intact; it is not an independent statistical proof.

## Files to consume

| File | Use |
| --- | --- |
| `data/task1/prompts.jsonl` | 300 frozen 50-token generation prompts; first 200 are the original prompts |
| `data/task1/human.jsonl` | 2,000 human controls, each with 600 continuation token IDs |
| `data/task1/human_calibration.jsonl` | 1,000 calibration documents, including the previously inspected 500 |
| `data/task1/human_test.jsonl` | 1,000 held-out documents; keep their assignments fixed |
| `data/task1/manifest.json` | Authoritative canonical document IDs, split membership, and data/source hashes |
| `data/task1/nowm.jsonl` | 300 saved unwatermarked Qwen2.5-1.5B base-model outputs, each 600 tokens |
| `data/task1/nowm_manifest.json` | Original generation revision, sampling settings, weights hash, and MPS/float16 provenance |
| `configs/keys_20.json` | Frozen KGW key IDs 0–19; key 0 generated the existing watermarked positives |
| `data/wm.jsonl` | Original 200 KGW-watermarked positives; use key 0 for their power results |
| `results/task1/fpr_20key_bootstrap.csv` | Per-key and equal-weight mean FPRs, dedup on/off, alpha .10/.05/.01 |
| `results/task1/alpha_match_oos.csv` | Calibration-fitted thresholds and held-out FPRs; clean positive power for key 0 |
| `results/task1/dedup_ablation.csv` | Deduplication sensitivity at the same 600-raw-token budget |
| `results/task1/baseline_ci_comparison.csv` | Original versus expanded controls, comparing pointwise Wilson intervals for the same key/method |
| `results/task1/fpr_20key.png` | Per-key Wilson intervals and document-bootstrap mean intervals |
| `results/task1/report_draft.md` | Experimental Setup and calibration findings for the assigned H1/H4 discussion |
| `results/task1/run_manifest.json` | Evaluation arguments and input/code hashes |
| `results/task1/handoff_manifest.json` | Integrity inventory for the distributed **data and results** only |

`pilot_nowm*` files and local logs are exploratory/history files, not extra controls.
The handoff does not depend on them. Model files, virtual environments, MarkLLM, and
`data/task1/flags/` caches are ignored by Git and are regenerated/downloaded as needed.

## Integration rules

- Preserve the canonical original `doc_id` through every rewrite. `c4hf_N` and `c4_N`
  denote the same C4 document. Every variant inherits that document's frozen split.
- Use calibration data for threshold selection. Reserve test outcomes for reporting;
  do not select keys, thresholds, or detector settings using those outcomes.
- Keep human and model-control results separate. Resample original document IDs for
  bootstrap intervals, retaining every key and variant of a document together.
- The common score schema is `doc_id`, `watermark_family`, `key_id`, `attack_type`,
  `null_mean`, `scores`, `dedup_mask`, and `raw_len`. KGW extraction additionally writes
  the legacy fields `id`, `flags`, and `first_occurrence`, plus provenance signatures.
- `run_calibration.py` currently reads KGW records with those legacy fields. SynthID
  score records are evaluated by `detection/run_h3.py`; the reviewed H3 outputs are under
  `results/h3/`. Generic held-out alpha matching for SynthID is implemented in
  `detection/run_score_calibration.py` and published for key 0 under
  `results/h3/calibration/`. KGW integer hash keys are not automatically SynthID key
  configurations.
- All reported Task 1 endpoint comparisons use the first 600 **raw** continuation
  tokens, with deduplication inside that prefix. `detection/run_h3.py` provides the shared
  raw-token clock; `detection/run_eval.py` also emits `power_curve_raw.csv`,
  `stopping_raw.csv`, `stops_raw.csv` and `attack_raw.csv`, each row carrying the raw budget
  and the deduplicated position count plus a `dedup` tag. Signal Retention and the nominal
  deployment table are in `results/signal_retention_summary.csv` and
  `results/deployment_table.csv`.
- Use a fresh cache/output path for a changed source or attack variant. Cache reuse
  checks tokens, detector configuration, document identity, source, and attack metadata.

## Results and claims for the report

At alpha = 1%, deduplicated Betmix mean FPR across the 20 frozen keys is
**0.6325%** on humans (document-bootstrap 95% CI **0.5575%–0.7100%**) and
**0.5833%** on model controls (**0.4000%–0.7833%**).

For the original key, Betmix reproduces **4/500** false positives. Expanding that same
comparison gives **8/2,000**; the pointwise Wilson interval narrows from approximately
**0.31%–2.04%** to **0.20%–0.79%**, about **66% narrower**. This compares the same
estimand; the 20-key mean bootstrap interval measures a different quantity.

These are empirical results conditional on the frozen keys. The worst per-key point
estimates are 1.4% (human) and 1.3333% (model), so the mean interval does not establish
control for every fixed key or an ANY-of-20 decision. The bootstrap keeps cross-key
document dependence; it does not prove the within-document conditional-null assumption.

Deduplication removes repeated token bigrams. For KGW keys 13, 17, and 18, modular seed
collisions can also map distinct previous tokens to the same greenlist seed. Bigram
deduplication therefore does not eliminate every repeated random event. Keep these
preselected keys in the analysis and retain the empirical qualification above.

Use the Task 1 draft's qualified calibration wording when integrating the report.
The older midterm [detector report](../reports/kgw_midterm_detector.md) and archived midterm notes contain stronger
independence/validity claims; they are not the statistical justification for this handoff.
The exact H1/H4 statements must be aligned with the team's original hypothesis table.

## Recompute from the saved tokens

No model weights or tokenizer are required for clean KGW score extraction. Use the
existing team environment, or a separate Python 3.12 environment with the versions used
here: torch 2.5.1, transformers 4.46.3, numpy 2.5.5, matplotlib 3.11.2, pytest 9.2.0.
Use MarkLLM revision `8ba5d096474e075a4940462e6ff20dd6b21aa2e6` in `MarkLLM/`.
The dependency checkout is ignored by this repository.

```bash
# Set TASK1_PYTHON if your environment's Python lives elsewhere.
TASK1_PYTHON=.venv/bin/python bash scripts/run_task1_local.sh
```

The script defaults to evaluating the **saved** controls: it extracts/verifies CPU
scores, reruns bootstrap and held-out comparisons, and regenerates the figure and draft.
Expect the first extraction to take longer because score caches are not distributed.
It writes `results/task1/`; use the explicit commands in
[kgw_calibration.md](kgw_calibration.md) with a
different `--flags_dir` and `--out` to preserve the distributed files during comparison.

The original generation manifest lacks tokenizer/config asset hashes, which new runs
now require for safe appending. Preserve the completed archived output and manifest.
For a new generation experiment, use a new output JSONL and manifest path; the workflow
guide gives the generation settings. Do not overwrite the published controls to recreate
them on different hardware: sampled outputs need not match across devices or resumes.

For code checks:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B -m pytest -q -p no:cacheprovider tests
```

The integrity manifest describes this reviewed snapshot and covers only the distributed
`data/`, `configs/`, and `results/task1/` files. Code, tests, and documentation are versioned by
Git instead, so ordinary documentation edits do not break the check. Deliberately editing a
covered data or result file can make the integrity check fail; review that change, rerun the
verifier, and regenerate the inventory with:

```bash
python3 scripts/make_handoff_manifest.py
python3 scripts/make_handoff_manifest.py --check   # CI-style staleness check
```
