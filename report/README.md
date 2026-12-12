# Final report source

This directory is the shared LaTeX project for the CSCI 544 final report. It is a skeleton:
section files contain the agreed structure and evidence pointers, not drafted prose.

## Build

Overleaf is the primary target. Locally, with a TeX installation:

```bash
latexmk -pdf main.tex
```

The main text uses 10 pt, single spacing. Keep the main body at 8 pages and the total,
including appendix and references, at 15 pages or fewer.

## Layout

| Path | Contents |
| --- | --- |
| `main.tex` | preamble, section order, page-limit guard |
| `sections/01_intro.tex` | jargon-free objective, who cares, contribution |
| `sections/02_related.tex` | current practice and its limits |
| `sections/03_method.tex` | KGW/SynthID scoring, e-processes, Signal Retention |
| `sections/04_setup.tex` | data, keys, splits, attacks, hypotheses |
| `sections/05_results.tex` | calibration, robustness, detector comparison |
| `sections/06_discussion.tex` | takeaways, limitations, future work |
| `appendix.tex` | full tables, provenance, reproduction commands |
| `references.bib` | verified bibliography entries |

## Rules for numbers

Every number inserted in a section must carry a LaTeX comment naming its source CSV, for
example:

```tex
% source: results/h3/attacks/synthid_deepseek_official/detection_summary.csv
```

The consolidated snapshot is [docs/reports/frozen_numbers.md](../docs/reports/frozen_numbers.md).
It is the only file numbers should be copied from; update it first if a result changes.

Do not mix nominal H3 thresholds with the alpha-matched Task 1 analysis. Label every
nominal table. Do not quote a fixed-key mean as an any-key guarantee.

## Status

- Skeleton only; no experimental claims have been drafted here.
- `references.bib` entries marked `note = {Verify metadata before submission}` require a
  final check against the publisher or arXiv page.
