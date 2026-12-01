# When Does AI-Watermark Evidence Hold Up?

*How much text is needed to prove that an AI watermark survives rewriting?*

CSCI 544 (USC) group 4 final project. We treat a watermark decision as *evidence*, not a
score: a detector must control false positives under any stopping time, on real human text and
on unwatermarked model output, and it must keep working after an adversary rewrites the text.
We study KGW (Kirchenbauer et al., 2023) and SynthID-Text (Dathathri et al., 2024), calibrate
them on 2,000 human controls and 20 fixed secret keys, attack them with controlled, adaptive,
and detector-aware paraphrasing, and report the minimum raw text length that is actually
usable.

Live status: [docs/plan/tracker.md](docs/plan/tracker.md). Frozen six-member plan:
[docs/plan/final_report_plan.md](docs/plan/final_report_plan.md).

## Where the project stands

| Workstream | State | Entry point |
| --- | --- | --- |
| KGW generation, nested paraphrase attack, e-process evaluation | Done (midterm baseline) | `data/`, `detection/`, `results/kgw_midterm/` |
| Cross-GPU/CPU-identical KGW green lists | Done | `scripts/verify_kgw.py` |
| 2,000 human + 300 unwatermarked controls, 20 keys, clustered bootstrap, held-out α matching, dedup ablation | Done (KGW, clean) | `results/task1/`, [guide](docs/guides/kgw_calibration.md) |
| Cloud paraphrasing: pinned snapshot, response cache, Best-of-3, numeric equivalence, bidirectional NLI | Done (KGW) | `attacks/`, [results](docs/reports/attack_results.md) |
| Adaptive proxy attack, 200 KGW documents, raw-token grid | Done (KGW) | `attacks/adaptive_attack.py`, [results](docs/reports/adaptive_attack_results.md) |
| SynthID-Text generation, frozen keys and cross-hardware extraction | Done: n5/n2 each 200 x 600; CPU/P100/V100/A40 match | `data/wm_synthid_n*.jsonl`, `logs/synthid_verification.log` |
| Unified bounded-score betting, decay weights, exact-binomial/peeking and H3 runner | Implemented; clean KGW/SynthID, KGW attacks, and SynthID n5 controlled attack evaluated; SynthID adaptive/n2 pending | [H3 handoff](docs/guides/h3_handoff.md) |
| Detector-aware (`adaptive_oracle`) and cross-model attacks | Not started | — |
| Raw-token curves for every detector, Signal Retention, deployment table | Partial: H3 raw-token curves and deployment inputs exist; Signal Retention and final table pending | `detection/run_h3.py`, `results/h3/` |
| LaTeX report | Not started | — |

Headline evidence so far (scope and caveats in the tracker):

- Clean calibration, α = 1 %, dedup on: Betmix mean FPR over 20 fixed KGW keys is 0.63 %
  (document-bootstrap 95 % CI 0.56 %–0.71 %) on 2,000 human controls and 0.58 %
  [0.40 %, 0.78 %] on 300 unwatermarked model outputs. Key 0: 8/2,000 false positives,
  versus the midterm 4/500; the same-estimand Wilson interval is about 66 % narrower.
  Worst per-key point estimates are 1.4 % and 1.33 %, so this is **not** a guarantee for every
  key or for an ANY-of-20 rule.
- Peeking is the larger false-positive risk: with a nominal 1 % threshold at 600 raw tokens,
  a one-shot fixed-z test rejects about 3 % of human controls, while checking z after every
  token rejects about 21 %. The e-processes keep the mean near the nominal level (Betmix
  0.63 % at α = 1 %), but individual fixed keys can exceed it (worst 1.4 %).
- Controlled paraphrasing: the cloud pipeline lifts 100 %-target sentence coverage from the
  midterm 68.6 % to 95.5 % on 200 KGW documents (4,265/4,492 sentences), with 87.6 % of
  candidates passing sentence-level quality checks.
- Adaptive proxy attack: two rounds reach 95.5 % coverage and retain only 58.6 % of original
  token positions; at nominal α = 1 % Betmix still detects 198/200 documents within 600 raw
  tokens, and its first grid budget reaching 90 % detection moves from 50 to 300 raw tokens.
- Clean H3 at nominal α = 1 %, key 0, dedup on, 200 documents: Betmix's median raw stopping
  time is 17 tokens on KGW, 33 on SynthID n5 and 32 on SynthID n2; `avg` is 32, 15 and 11.5.
  All three clean panels are detected 200/200 by 600 raw tokens. H3 is family-dependent:
  Betmix is earlier on KGW, while `avg` is earlier on clean SynthID. Prespecified decay
  weights improve SynthID Betmix but do not reverse that ordering.
- SynthID n5 controlled attack (200 documents, three nested fractions, all valid): mean
  sentence coverage 94.2%, mean `token_kept` 57.7%. At nominal α = 1%, `avg` detects
  199/200 within 600 raw tokens (median 116) and Betmix detects 190/200 (median 188.5);
  `L*_raw` is 400 for `avg` and 500 for Betmix. The family-dependent H3 ordering persists
  after attack. The attack used a different cloud model from the KGW runs, so cross-family
  attack-strength comparisons are not controlled. SynthID adaptive/n2 attacks remain open.

## Repository map

```text
configs/                 KGW config + 20 frozen keys + SynthID configs
data/                    Inputs and generated text (JSONL)
  prompts.jsonl            200 prompts (frozen)
  human.jsonl              500 human continuations (frozen)
  wm.jsonl                 200 KGW-watermarked continuations (frozen, key 0)
  attacked_wm.jsonl        midterm local 1.5B attack arm (25/50/100 %)
  attacked_human.jsonl     same attack on human text (false-positive control)
  attacked_adaptive_kgw.jsonl  adaptive proxy attack output
  paraphrase_cache.jsonl   cached cloud paraphrase responses (replay, no cost)
  attack_final/openai/     controlled cloud run (KGW, all 200 documents)
  task1/                   Task 1 calibration bundle: 300 prompts, 2,000 humans, split,
                           300 unwatermarked controls, manifests (hash-pinned)

detection/               Detection and statistics (numpy only except extract_flags)
  extract_flags.py         KGW per-token green flags -> shared score schema
  extract_synthid_scores.py  SynthID layer means/counts/decay scores, context mask and schema
  eprocess.py              betting / mixture / online-Grenander e-processes, z baselines
  run_eval.py              FPR, power, stopping times, attack tables, figures input
  run_calibration.py       20-key scan, clustered bootstrap, held-out α matching
  calibration.py           bootstrap + held-out threshold helpers
  attack_strength.py       token_kept / unigram_new / len_ratio for attack arms
  deployment_table.py      raw-token L* aggregation (partial)
  make_plots.py            the four contract figures
  selftest_sim.py          synthetic-null self-test for detector code
  run_h3.py                shared-score H3, raw budgets, censoring and fixed-key FPR

attacks/                 Attack implementations
  attack.py                controlled nested paraphrase (local or cloud backend)
  cloud_paraphrase.py      pinned-snapshot API client, retries, JSONL cache
  paraphrase_quality.py    numeric equivalence, length checks, MiniLM + NLI gates
  adaptive_attack.py       adaptive proxy / detector-aware scaffolding
  check_attacks.py         attacked-JSONL contract, nesting, coverage, rejection rates
  manual_review.py         side-by-side human audit, writes decision JSON

scripts/                 Operational entry points
  setup_local.sh           uv venv + torch + MarkLLM + models
  setup_env.sh             shared CARC group environment
  run_generate.slurm       CARC KGW generation
  run_generate_synthid.slurm  CARC SynthID generation
  run_task1_local.sh       one-command Task 1 evaluation on saved controls
  verify_kgw.py            cross-machine KGW fingerprint (no model)
  verify_task1_handoff.py  standard-library integrity check for the Task 1 bundle
  make_handoff_manifest.py regenerate/check the data+results integrity inventory
  run_h3_pipeline.py        cached score extraction and H3; records missing inputs
  verify_synthid.py        SynthID score fingerprint (verified CPU/P100/V100/A40)

tests/                   unittest/pytest suite (provenance, caches, statistics, schema)
docs/
  plan/final_report_plan.md   the six-member plan (source of truth for scope)
  plan/tracker.md             live status board
  plan/presentation_brief.md  slide-ready scope, claims and limitations
  plan/synthid_attack_plan.md request counts, runtime and H3 integration for SynthID attacks
  contracts/data_schema.md    frozen JSONL schema, paths, statistical conventions
  guides/kgw_calibration.md   Task 1 workflow and interpretation
  guides/task1_handoff.md     what to consume from the Task 1 bundle
  guides/paraphrase_attacks.md  controlled-paraphrasing pipeline and audit
  reports/                    midterm detector report, attack and adaptive results
results/
  task1/                    published calibration CSVs, figure, draft (hash-pinned)
  kgw_midterm/              midterm figures/tables, with keys/ and null_nowm/ subdirectories
  attacks/controlled_kgw/   controlled cloud run quality + paired raw-token curves
  attacks/adaptive_proxy_kgw/  adaptive proxy metrics + raw-token curves
  h3/                       reviewed H3 tables, figures, deployment inputs, audit and
                            attacks/synthid_n5_controlled/
artifacts/                  git-ignored scratch tree for score caches, stops and pilots
```

`MarkLLM/`, `models/`, `.venv/`, `.conda/`, per-key score caches, and API credentials are
git-ignored.

## Quickstart

Requirements: Python 3.11–3.12 (3.12 tested), `uv`, and a MarkLLM checkout for green lists.
CUDA is optional: statistics and fingerprint checks do not need a GPU.

```bash
git clone git@github.com:Jeessie/AI-watermark-evidence-robustness.git
cd AI-watermark-evidence-robustness
bash scripts/setup_local.sh          # .venv + torch + MarkLLM + Qwen2.5-1.5B-Instruct
source .venv/bin/activate            # Windows: .venv\Scripts\activate

# 1. Integrity: green lists must match on every machine.
python scripts/verify_kgw.py data/wm.jsonl data/human.jsonl
# expect: flags_md5=5d98d773dd (wm) and 6375f943cb (human)

# 2. Task 1 bundle: hashes, split, controls, keys (no model, no GPU).
python3 scripts/verify_task1_handoff.py

# 3. Unit tests.
pip install -r requirements-dev.txt
python -m pytest tests -q
```

## Reproduce the KGW pipeline

```bash
# Generate (GPU). Resumable; appends throughput to logs/throughput.jsonl.
python generate.py --markllm_dir MarkLLM --limit 10       # pilot
python generate.py --markllm_dir MarkLLM                  # all 200 prompts

# Per-token green flags (torch + MarkLLM). Writes data/flags_*.jsonl (git-ignored).
python detection/extract_flags.py data/wm.jsonl data/human.jsonl
python detection/extract_flags.py data/attacked_wm.jsonl data/attacked_human.jsonl

# Detection, calibration, figures.
python detection/run_eval.py --null data/flags_human.jsonl --wm data/flags_wm.jsonl \
    --attacked data/flags_attacked_wm.jsonl data/flags_attacked_human.jsonl \
    --out results/kgw_midterm
python detection/make_plots.py --dir results/kgw_midterm
python detection/attack_strength.py data/attacked_wm.jsonl \
    --orig data/wm.jsonl --out results/kgw_midterm/attack_strength.csv
```

`run_eval.py` uses `--methods nonadapt,wadapt,og,avg,bet,betmix` by default; drop `og,avg`
for a ~5× faster run. The current `power_curve.csv` / `stopping.csv` budgets are counted in
deduplicated positions. Mapping every curve to raw tokens is Member 6's open item; do not
mix the two when writing the report.

### Task 1 calibration (2,000 humans, 20 keys)

```bash
bash scripts/run_task1_local.sh      # saved controls only; no model, no GPU
# or explicitly:
python detection/run_calibration.py --extract \
    --human data/task1/human.jsonl --manifest data/task1/manifest.json \
    --nowm data/task1/nowm.jsonl --wm data/wm.jsonl --keys configs/keys_20.json \
    --methods betmix,bet --n_boot 5000 --seed 123 --workers 4 --out results/task1
python detection/plot_calibration.py --dir results/task1
python detection/summarize_calibration.py --dir results/task1 --require_complete
```

Read [docs/guides/kgw_calibration.md](docs/guides/kgw_calibration.md) before interpreting the
intervals: per-key Wilson intervals are pointwise, the aggregate interval resamples document
clusters, and the 20 keys are fixed, not a random sample.

## Attacks

### Controlled nested paraphrasing (Member 4)

The cloud backend is the default for new runs. It pins `gpt-5.4-mini-2026-03-17`, requests
three candidates per sentence with three prompts, caches every raw response in
`data/paraphrase_cache.jsonl`, and keeps the passing candidate with the highest token edit
ratio. Quality gates: unchanged text, malformed output, word-count ratio, numeric
equivalence (`1,000`/`1000`, `ten`/`10`, `first`/`1st`), MiniLM cosine ≥ 0.75, and
bidirectional NLI entailment. API key: `OPENAI_API_KEY` or `attacks/.env`.

```bash
bash attacks/run_attack.sh pilot        # 2 KGW + 2 human documents, replayable
bash attacks/run_attack.sh final        # 200 KGW + 200 human, cloud and local arms
bash attacks/run_attack.sh check        # contract, nesting, coverage, rejection attribution
bash attacks/run_attack.sh review --original data/wm.jsonl \
    --attacked data/attack_final/openai/attacked_kgw_openai_wm.jsonl \
    --attack-frac 1.0 --count 10
bash attacks/run_attack.sh synthid      # blocked until data/wm_synthid_n{5,2}.jsonl exist
```

The committed controlled run is `data/attack_final/openai/attacked_kgw_openai_wm.jsonl`
(replay with `--cache-only`). Details and current coverage:
[docs/reports/attack_results.md](docs/reports/attack_results.md).

### Adaptive proxy (Member 5)

```bash
bash attacks/run_adaptive_attack.sh --device cuda --workers 32 --limit 200 \
    --out data/attacked_adaptive_kgw.jsonl --cache data/paraphrase_cache.jsonl
```

Outputs metric tables through `detection/attack_strength.py`; current results:
[docs/reports/adaptive_attack_results.md](docs/reports/adaptive_attack_results.md).
`adaptive_oracle` and `cross_llm_2round` are not implemented yet.

### Deployment table (Member 6, partial)

```bash
python detection/deployment_table.py \
    --power results/attacks/adaptive_proxy_kgw/raw_token_power.csv \
    --watermark-family kgw --attack-type adaptive_proxy \
    --out results/deployment_table.csv
```

The tool aggregates raw-token power curves into `L*_raw`; it refuses to interpolate and
marks curves that never reach the target as `>max`. Calibrated curves from `run_eval.py` are
still pending.

## SynthID-Text and unified H3 detection

```bash
python generate_synthid.py --config configs/SynthID_m30_n5.json --limit 2 --dry-run
python detection/extract_synthid_scores.py --config configs/SynthID_m30_n5.json --dry-run
python scripts/verify_synthid.py --help
```

The generator, 20 frozen key sets, CPU-drawn sampling table and real g-value extraction
are implemented. The H3 runner adds `null_mean = 0.5` bounded-score Bet/Betmix, fixed
geometric layer weights, exact-binomial and peeking baselines, and raw-token H3
comparisons that retain `avg`, `wmix`, `wadapt` and `nonadapt`. Existing KGW defaults
remain compatible.

Run `python scripts/run_h3_pipeline.py --keys all --workers 8 --out artifacts/h3` for
cached score extraction and H3 on available inputs. The reviewed tables, figures and
deployment inputs are published under `results/h3/`; the runner's scratch space and
missing-file list stay under git-ignored `artifacts/h3/`.
See [the handoff](docs/guides/h3_handoff.md) for Windows commands, schema additions,
validation and interpretation. The SynthID generation handoff's datasets/manifests and
cross-hardware logs are merged at `b1ba032`; local CPU fingerprints match them. Clean
SynthID H3 and the n5 controlled-attack H3 are now available. SynthID adaptive-proxy and
n2 attacks still require Members 4/5. The sampling table's marginal mean does not by itself
establish anytime validity on fixed-key text.

## CARC (USC Discovery)

The group has a shared environment, model cache, and checkout:

```bash
ssh <netid>@discovery.usc.edu
cd /project2/xiangren_1987/group4/AI-watermark-evidence-robustness
/project2/xiangren_1987/group4/envs/wm/bin/python scripts/verify_kgw.py data/wm.jsonl data/human.jsonl

sbatch scripts/run_generate.slurm --limit 10     # pilot from the repo root
sbatch scripts/run_generate.slurm                # all 200 prompts, resumable
sbatch scripts/run_generate.slurm --no_watermark # unwatermarked model controls
```

Do not request a specific GPU type: A100/A40 queues are long, while an unspecified request
usually starts immediately on a P100/V100. Use `torch == 2.5.1+cu121` (see
`scripts/setup_env.sh`); newer CUDA builds drop P100/V100 kernels.

## Conventions that prevent invalid numbers

The full contract is [docs/contracts/data_schema.md](docs/contracts/data_schema.md). The
short version:

- `doc_id` is the join key; `c4hf_N` and `c4_N` are the same C4 document.
- Score rows: `doc_id, watermark_family, key_id, attack_type, null_mean, scores,
  dedup_mask, raw_len`. KGW uses `null_mean = 0.25` and bigram dedup; SynthID-Text uses
  `null_mean = 0.5` and n-gram dedup.
- Detection uses only `valid = true` attacked rows; invalid counts stay in the summary.
- Report one-shot fixed-z, peeking-z, and e-processes on the same raw-token reading budget;
  state deduplication separately.
- Intervals: Wilson per key, document-clustered bootstrap for a mean over fixed keys. Never
  apply a binomial interval to the correlated aggregate, and never tune keys or thresholds
  after looking at the test split.
- Claims are conditional on the frozen keys, splits, and design. The 20 keys are fixed
  experimental keys; an ANY-of-20 decision needs its own multiplicity control.

## Verified invariants

| Check | Expected |
| --- | --- |
| `python scripts/verify_kgw.py data/wm.jsonl data/human.jsonl` | `flags_md5` `wm=5d98d773dd`, `human=6375f943cb`; 200/200 watermarked at z > 4; 0/500 humans at z > 4 |
| `python3 scripts/verify_task1_handoff.py` | Task 1 bundle hashes, 2,000/1,000+1,000 split, 300 model controls, 20 keys |
| `python -m pytest tests -q` | Contract, provenance, cache, calibration, SynthID and H3 tests pass |

KGW `data/wm.jsonl` was regenerated with CPU-drawn green lists on 2026-10-15; the fingerprint
above was reproduced on Mac CPU (torch 2.14) and CARC P100/V100/A100 (torch 2.5.1).

## Environment matrix

| Purpose | Environment | Notes |
| --- | --- | --- |
| KGW statistics, calibration, figures | `.venv` (Python 3.12, torch 2.5.1, numpy, matplotlib) | CPU; `extract_flags.py` additionally needs MarkLLM |
| Local generation | `.venv`, CUDA 12.4 or 12.8 | base `Qwen/Qwen2.5-1.5B` for reported data |
| Attack pipeline | `.conda/b-attack` or `.venv` (`sentence-transformers`, `nltk`, NLI model) | CPU pilot supported; GPU strongly preferred |
| CARC generation | `/project2/xiangren_1987/group4/envs/wm` (torch 2.5.1 + cu121) | P100/V100/A40 compatible |

## Team and documents

| Member | Workstream | Report section |
| --- | --- | --- |
| 1 | Calibration and scale (M2a) | Experimental setup; calibration and H1/H4 results |
| 2 | SynthID-Text generation and determinism | Methodology (SynthID-Text integration and reproducibility) |
| 3 | Unified e-process detector | Methodology (e-process adaptation); H3 results |
| 4 | Controlled paraphrasing and semantic audit | Controlled paraphrasing fix and quality audit |
| 5 | Adaptive / detector-aware adversary | Adaptive adversary results |
| 6 | Raw-token alignment, Signal Retention, deployment table, writing | Introduction, related work, H2, deployment guidelines, discussion |

Start here: [plan](docs/plan/final_report_plan.md) · [tracker](docs/plan/tracker.md) ·
[data contract](docs/contracts/data_schema.md) · [Task 1 handoff](docs/guides/task1_handoff.md) ·
[calibration guide](docs/guides/kgw_calibration.md) · [attack results](docs/reports/attack_results.md) ·
[adaptive results](docs/reports/adaptive_attack_results.md) · [midterm detector report](docs/reports/kgw_midterm_detector.md).
