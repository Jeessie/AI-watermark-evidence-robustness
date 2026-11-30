# SynthID-Text n5 controlled paraphrase under H3

Status: one controlled cloud run on all 200 SynthID n5 documents, three nested fractions,
key 0, nominal thresholds. This is the first SynthID attacked H3 result; it is not an
alpha-matched operating point and it does not cover adaptive proxy.

## Attack

- Input: `data/wm_synthid_n5.jsonl` (200 documents, 600 tokens).
- Output: `data/attack_final/flash/attacked_synthid_n5_flash_wm.jsonl` (600 rows, all valid).
- Backend: third-party OpenAI-compatible chat endpoint, URL withheld; model
  `deepseek-v4.1-flash`, `reasoning_effort = "none"`, three candidates per sentence,
  temperature 0.7, top-p 1.0.
- Quality gates: unchanged text, numeric equivalence, MiniLM cosine >= 0.75, and
  bidirectional NLI entailment.
- Cost: 10,965 requests, 1,034,240 prompt tokens, 363,536 completion tokens,
  0 reasoning tokens, about **$0.75** at $0.30/M input and $1.20/M output.

## Quality

| Target | Valid | Mean actual coverage | Mean `token_kept` | Mean document similarity |
| --- | ---: | ---: | ---: | ---: |
| 25% | 200/200 | 25.6% | 88.7% | 0.973 |
| 50% | 200/200 | 48.6% | 78.2% | 0.962 |
| 100% | 200/200 | 94.2% | 57.7% | 0.944 |

Candidate acceptance at 100% is 80.7%; the largest rejection reasons are low similarity
(7.8%), numeric drift (5.4%), word-ratio failure (3.2%), and NLI failure (1.7%).

## H3 at nominal alpha = 1%, key 0

| Attack | Detector | Detected by 600 | Median raw stop | p90 raw stop | `L*_raw` |
| --- | --- | ---: | ---: | ---: | ---: |
| Clean | Betmix | 200/200 | 33 | 41 | 50 |
| Clean | avg | 200/200 | 15 | 22 | 25 |
| Nested 25% | Betmix | 200/200 | 39 | 83 | 100 |
| Nested 25% | avg | 200/200 | 17 | 55.1 | 75 |
| Nested 50% | Betmix | 200/200 | 62 | 138.3 | 150 |
| Nested 50% | avg | 200/200 | 28 | 112.7 | 150 |
| Nested 100% | Betmix | 190/200 | 188.5 | 412.4 | 500 |
| Nested 100% | avg | 199/200 | 116 | 350.8 | 400 |

`L*_raw` is the first tested budget reaching 90% detection at nominal alpha = 1%. The
clean rows come from `results/h3/deployment/inputs/synthid_m30_n5_clean.csv`; the attacked
rows come from this directory.

The family-dependent H3 pattern survives the attack: `avg` remains earlier than Betmix on
SynthID n5 at every attacked fraction. Betmix detects 190/200 by 600 tokens after the 100%
attack, while `avg` detects 199/200. The decay-weighted Betmix variant improves on equal
weights but still needs 600 tokens to reach 90% (`190/200`).

Paired check at nested 100%: `avg` detects nine documents that Betmix misses, Betmix detects
none that `avg` misses (exact McNemar p = 0.0039). The paired detection-rate difference is
4.5 percentage points (document-bootstrap 95% CI 2.0–7.5). The median raw-stop difference is
82.5 tokens with censoring (bootstrap 95% CI 51–107). This is not a threshold artifact:
on the clean human test cohort, the nominal 1% FPR is also lower for `avg` (0.105%,
CI 0.065–0.150) than for Betmix (0.185%, CI 0.130–0.245). The same statement does **not**
hold for n2, where `avg` has the higher nominal FPR (0.145% versus 0.060%); do not generalize
the n5 result to n2 without alpha matching.

## Files

| File | Contents |
| --- | --- |
| `stopping.csv` | 90 rows: 3 attacks x 10 detectors x 3 alphas |
| `power_curve.csv` | 900 rows: same conditions on the fixed raw-token grid |
| `deployment_nominal.csv` | `L*_raw` aggregation, all detectors and alphas |
| `quality_summary.json` | Attack coverage, `token_kept`, and candidate rejection rates |
| `run_manifest.json` | Input hashes, protocol, exclusions and code hashes |

## Caveats

- Nominal thresholds; no held-out alpha matching for SynthID attacked rows.
- Key 0 only for power; the 20-key FPR panel is a separate clean-control analysis.
- The provider URL is redacted in the attacked JSONL; `config_hash` refers to the original
  unredacted run configuration, so it cannot be recomputed from the published metadata
  alone.
- This run covers controlled nested paraphrase only. Adaptive proxy and n2 remain open.
