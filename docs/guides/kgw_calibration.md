# Task 1: larger controls and held-out KGW calibration

Task 1 tests how reliable the reported false-positive rates are across documents and
secret keys. It supplies Experimental Setup and the assigned H1/H4 calibration results.
The KGW pipeline is implemented here; SynthID score extraction and detector adaptation
remain with Members 2/3. Raw-token curves in `run_eval.py`, Signal Retention and the
nominal deployment table are implemented; see `results/signal_retention_summary.csv` and
`results/deployment_table.csv`. No detector mathematics in `eprocess.py` is changed by this work.
Teammates pulling the completed results should start with
[task1_handoff.md](task1_handoff.md) and `python3 scripts/verify_task1_handoff.py`.

## Data and provenance

`data/task1/manifest.json` freezes 300 generation prompts and 2,000 human controls.
The 200 original prompts and 500 original human records are preserved, including token
IDs. Every baseline record was verified against the source C4 document using the Qwen
tokenizer. Prompt documents and human-control documents are disjoint.

The human split is 1,000 calibration / 1,000 test. The original 500 humans, which were
already inspected during the midterm, belong to calibration; all test humans are new.
Splitting happens before scoring. Every key evaluation or future rewrite of a document
must inherit its canonical `doc_id` split. `c4hf_N` and `c4_N` refer to the same source
document and are treated as the same identity.

Pinned resources used for this expansion:

- C4: MarkLLM revision `8ba5d096474e075a4940462e6ff20dd6b21aa2e6`,
  `dataset/c4/c4.json`, SHA-256
  `a9abf36154c08b614fa848749e2221672046805f51f416f87ff3d3151abdf5d8`.
- Qwen/Qwen2.5-1.5B revision `8faed761d45a263340a0528343f099c05c9a4323`.
  Tokenizer hashes are recorded in the manifest.
- 20 keys in `configs/keys_20.json`: six midterm keys and 14 additional integers
  selected with seed 123, before expanded evaluation. These are fixed experimental
  keys; this is not a random-key population confidence interval.

To reproduce the expansion, use a NEW output directory:

```bash
python prepare_data.py --extend_from data \
  --c4_path MarkLLM/dataset/c4/c4.json --model models/Qwen2.5-1.5B \
  --n_wm 300 --n_human 2000 --n_calibration 1000 \
  --out_dir data/task1_reproduction \
  --source_revision 8ba5d096474e075a4940462e6ff20dd6b21aa2e6 \
  --model_revision 8faed761d45a263340a0528343f099c05c9a4323
```

The extension refuses an output directory containing its existing outputs. It checks
baseline token IDs, counts, duplicate IDs, and source membership before writing. The
original preparation mode is retained for reproducing the midterm data. Do not use
that mode to resize the existing experiment: its shuffled document allocation changes
when requested sample counts change.

## Local setup and generation

CARC is optional. Extraction and statistics run on CPU. Unwatermarked generation can
use CUDA, CPU, or Apple's MPS GPU. MPS support here is restricted to unwatermarked
generation; its KGW sanity check runs on CPU because MarkLLM's random generator does
not support MPS. Model generation uses float16 on MPS, and the manifest records this
hardware/precision choice. Generated token sequences need not match CUDA outputs.

A minimal local environment is:

```bash
uv --no-cache venv --python 3.12 .venv
uv pip install --python .venv/bin/python --no-cache \
  torch==2.5.1 transformers==4.46.3 numpy matplotlib pytest
```

Use the project's MarkLLM dependency and pinned Qwen tokenizer/model snapshot. Large
model files, dependency environments, and per-key flag caches are ignored by Git.
The published outputs are complete. For a NEW experiment on this Mac, the command is:

```bash
HF_HOME=.cache/huggingface HF_HUB_OFFLINE=1 \
  .venv/bin/python generate.py --no_watermark --device mps \
  --model models/Qwen2.5-1.5B \
  --model_revision 8faed761d45a263340a0528343f099c05c9a4323 \
  --prompts data/task1/prompts.jsonl --out data/task1/nowm_reproduction.jsonl \
  --run_manifest data/task1/nowm_reproduction_manifest.json --batch_size 16 --limit 300
```

Use `--limit 16` for the initial batch pilot and the identical command with `--limit 300`
to continue. The generation manifest records model-weight hashes, prompt-file hash,
sampling settings, hardware, precision, and library versions. It refuses appending under
changed settings. Existing records are validated for unique IDs, matching prompts,
source, and continuation length. A requested limit larger than the available prompt
count fails explicitly. Generation uses the frozen base model, temperature 0.7,
repetition penalty 1.1, seed 123, and exactly 600 continuation tokens.
New manifests also fingerprint tokenizer/model/generation configuration assets. The
original completed `nowm_manifest.json` predates those asset hashes and is preserved
as historical provenance; it cannot be used to append under the stronger checks.

Resume preserves completed outputs. Because the existing generator restarts its random
stream on each invocation, interrupted/resumed sampling need not equal a single
uninterrupted run. Preserve the resulting JSONL and its provenance; rerunning statistical
evaluation on those saved token IDs is deterministic. Two-document exploratory pilot
outputs are named `pilot_nowm*` and are not an additional independent control dataset.

Measured on this 16 GB Apple Silicon Mac while the CPU calibration scan was also
running: batch 2 yielded 11 tokens/second; batch 16 yielded 23 tokens/second (16 documents
in approximately 7.1 minutes). The latter projects roughly two hours for 300 documents.
This is a workload-dependent estimate, not a runtime guarantee.

`bash scripts/run_task1_local.sh` uses the saved controls and automatically runs complete
human/model calibration, draws the figure, and writes `results/task1/report_draft.md`.
Generation is disabled by default so teammates can evaluate the archived tokens
without loading a model or selecting a GPU. `TASK1_GENERATE=1` enables generation for
an empty/new experiment directory. Use fresh paths as above for a reproduction
alongside the completed handoff.
The report generator refuses `--require_complete` if the 2,000-human / 300-model /
20-key panels are incomplete. The completed local run is recorded in
`logs/task1_local.log`. To monitor a run writing that log:

```bash
tail -f logs/task1_local.log
wc -l data/task1/nowm.jsonl
```

Avoid starting a second writer while that job is active. Saved batches survive a
stopped generation job; use the same explicit generation command to resume afterward.

For CARC, use the existing job wrapper with the prepared 300 prompts:

```bash
sbatch scripts/run_generate.slurm --no_watermark \
  --prompts data/task1/prompts.jsonl --out data/task1/nowm_carc.jsonl \
  --run_manifest data/task1/nowm_carc_manifest.json \
  --model_revision 8faed761d45a263340a0528343f099c05c9a4323 --limit 300
```

Use one completed model-control dataset for the reported results, and record which one.
Do not combine repeated generations with the same prompt as independent documents.

## Calibration evaluation

```bash
HF_HOME=.cache/huggingface OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python detection/run_calibration.py --extract \
  --human data/task1/human.jsonl --manifest data/task1/manifest.json \
  --nowm data/task1/nowm.jsonl --wm data/wm.jsonl \
  --keys configs/keys_20.json --methods betmix,bet \
  --n_boot 5000 --seed 123 --workers 4 --out results/task1
```

Omit `--nowm` while model generation is pending to obtain a human-only run. The default
methods are `betmix,bet`; use `--methods nonadapt,wadapt,og,avg,bet,betmix` for the full
detector suite when coordinating with Member 3. OG/avg are substantially more expensive.
Extraction defaults to 2,000 documents per batch; reduce `--extract_batch` to save RAM.
Statistical scoring uses independent CPU workers, without changing per-document seeds.
No synthetic records are mixed into experimental results.
For a different saved model-control dataset, pass its matching `--nowm_manifest`
and `--prompts`, plus fresh `--flags_dir` and `--out` paths. The runner validates the
frozen prompt panel and base-model revision/sampling protocol before using its scores.

The runner produces:

| File | Meaning |
| --- | --- |
| `fpr_20key_bootstrap.csv` | Per-key FPRs and their equal-weight mean, at alpha 0.10/0.05/0.01, with dedup on/off |
| `alpha_match_oos.csv` | Calibration-fitted z thresholds and both detectors' held-out FPRs, plus correct-key positive power |
| `dedup_ablation.csv` | Dedup on/off FPR, number of scored positions, and correct-key positive power |
| `baseline_ci_comparison.csv` | Same-key/method Wilson intervals on the original and expanded human sets |
| `run_manifest.json` | Arguments, code/input hashes, versions, and interval interpretation |

Render `fpr_20key.png` with:

```bash
MPLCONFIGDIR=.cache/matplotlib .venv/bin/python detection/plot_calibration.py --dir results/task1
```

Per-key error bars use Wilson intervals (including meaningful upper bounds for zero
events); the shaded mean interval uses document-clustered bootstrap. The caption and
legend distinguish the two.

Both tests observe the same first 600 **raw** tokens. The e-process deduplicates within
that prefix; the fixed z-test uses that raw prefix. Short documents fail with an explicit
document reference instead of being padded to 600 tokens. This does not change Member
6's separate task of mapping all stopping times and power curves to raw tokens.
For `fixed_z` and `peeking_z`, the CSV's dedup field identifies the comparison branch;
these raw-prefix baselines repeat across the two branches.

For each method and key, `alpha_match_oos.csv` estimates the e-process FPR on calibration
documents, chooses a z threshold with an empirical calibration tail no larger than
that rate, and freezes it before reading the test outcomes. Rejection is strictly
`z > threshold`, making ties conservative. Zero calibration rejections produce a
threshold at the calibration maximum; no artificial nonzero FPR is substituted.
Held-out FPRs may differ and are reported separately with Wilson intervals. Positive
power is reported only for key 0, the key used to generate the existing watermarked
texts. Other keys are null-calibration experiments, not correctly keyed power tests.

## Cluster interpretation and limitations

The bootstrap samples document IDs with replacement, keeping all 20 key outcomes of
each document together. It reports percentile 95% intervals from 5,000 seeded replicates,
conditional on the fixed key collection. An aggregate row has 2,000
document clusters and 40,000 evaluations, not 40,000 independent documents. Human
controls and unwatermarked model controls are reported separately.

When a cell has no rejections, a nonparametric percentile interval collapses to zero.
This is not evidence that its population rate is exactly zero: per-key Wilson intervals
and a `zero_events` flag are also reported. No binomial Wilson interval is applied to
the correlated 40,000-evaluation aggregate. Per-key intervals are pointwise, not a
simultaneous confidence statement about all 20 keys.

This scan measures variation across keys. It does not calibrate a deployed decision
that rejects whenever ANY of 20 keys rejects. Such a decision needs its own multiplicity
control or separately measured calibration. Deduplication addresses repeated bigrams;
it does not by itself establish all conditional-null assumptions of an e-process.

Larger samples reduce uncertainty; they cannot guarantee that a 95% upper bound is
below 1%. For example, 16/2,000 observed false positives yield a Wilson interval of
approximately 0.49%–1.30%. Report observed outcomes and limits rather than tuning keys,
splits, or thresholds after looking at the test set.

## Verification and handoff

The local KGW run is complete: 2,000 human controls, 300 unwatermarked model controls,
20 fixed keys and 5,000 bootstrap replicates. The complete results
are in `results/task1/`; `audit.json` records dataset/result hashes and final checks.
Final verification after the document-order cache fix produced byte-for-byte identical
FPR, held-out comparison, and deduplication CSVs. Its log is
`logs/task1_verification.log`. The combined figure was visually reviewed.

At alpha = 1%, deduplicated Betmix mean FPR is 0.6325% on human controls (cluster
bootstrap 95% CI 0.5575%–0.7100%) and 0.5833% on model controls (0.4000%–0.7833%).
The worst per-key point estimates are 1.4% and 1.3333%, respectively. These are not
uniform guarantees for every fixed key. Human-only key 0 reproduces the original
4/500 result exactly, and its expanded result is 8/2,000.

`report_draft.md` supplies Experimental Setup, nominal-alpha calibration baselines,
deduplication comparisons, and held-out threshold matching. Final hypothesis wording
and integration into the shared LaTeX report remain a team handoff. Clean SynthID panels,
the unified H3 detector and the n5 controlled attacked set are merged; SynthID adaptive/n2
sets remain with Members 4/5, and held-out alpha matching for the new families remains a
Member 1/6 handoff.
The same-key Wilson comparison reproduces 4/500 and 8/2,000 Betmix rejections, with
approximately 66% narrower intervals. The handoff documents modular seed collisions
and why bigram deduplication alone cannot prove conditional-null validity.

```bash
HF_HOME=.cache/huggingface .venv/bin/python -m pytest tests -q
HF_HOME=.cache/huggingface .venv/bin/python scripts/verify_kgw.py data/wm.jsonl data/human.jsonl
python3 scripts/verify_task1_handoff.py
python3 scripts/make_handoff_manifest.py --check
```

Baseline CPU fingerprints must remain `wm=5d98d773dd`, `human=6375f943cb`.
Tests cover preserved/disjoint assignments, source-ID aliases, duplicate records,
wrong-key cache reuse, changed token IDs, held-out threshold independence, zero/tied
calibration rates, perfect correlation across keys, raw-prefix alignment, generation
device/provenance validation, and the SynthID config/score/H3 and deployment-input checks.
Cached statistics include the ordered document IDs in their signature. A regression
fixture containing the actual `c4_3206` / `c4_6564` KGW flags verifies that reordering
the source records cannot reuse a per-document array in its previous order.

The extractor writes both legacy fields (`flags`, `first_occurrence`, `id`) and the
frozen common fields (`scores`, `dedup_mask`, `doc_id`, `watermark_family`, `key_id`,
`null_mean`, `raw_len`, `attack_type`). It also records the actual `hash_key`, scoring
configuration signature, and input-token signature. Explicit key overrides require
`--key_id`; their default filenames include the hash key. Legacy caches without
provenance are rejected. Use a fresh output path to rebuild them.

Coordinate changes to `run_eval.py` with Member 6. This runner reuses its curve functions
and writes separate Task 1 outputs, preserving existing midterm CSVs and plotting inputs.
Review the diff before committing; the Task 1 outputs are now committed under `results/task1/`
and are hash-pinned by `results/task1/handoff_manifest.json`.
