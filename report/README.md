# Final report source

This directory is the shared LaTeX project for the CSCI 544 final report. It contains a full
draft: the prose of the Google Doc "CS544 Group4 Final Report" (Related Work and Approach) is
merged with the team's drafted Experimental Design and Results, plus the abstract, introduction,
discussion and appendix written for this draft.

## Build

Overleaf is the primary target. Locally, with a TeX installation:

```bash
latexmk -pdf main.tex
```

(or `pdflatex main && bibtex main && pdflatex main && pdflatex main`).

Layout: 10 pt, single spacing, two-column letterpaper with 0.75 in margins (ACL-like). The
main text is 8 pages; references start on page 9 and the appendix runs to page 14, inside the
15-page limit for appendix and references.

## Layout

| Path | Contents |
| --- | --- |
| `main.tex` | preamble, title, abstract, section order, one-column appendix switch |
| `sections/01_intro.tex` | jargon-free objective, who cares, contributions, midterm delta |
| `sections/02_related.tex` | current practice and its limits (from the Google Doc) |
| `sections/03_method.tex` | KGW/SynthID scoring, e-processes, Signal Retention, reading budget |
| `sections/04_setup.tex` | data, keys, splits, attacks, hypotheses H1--H4 |
| `sections/05_results.tex` | calibration, robustness, detector comparison, hypothesis verdicts |
| `sections/06_discussion.tex` | takeaways, limitations, future work, new questions, feedback response |
| `appendix.tex` | full tables, provenance, reproduction commands, supplementary figures |
| `references.bib` | bibliography entries (27 cited works) |
| `figures/` | `fig1`--`fig4`, rendered by `scripts/make_final_figures.py` |

Figures are numbered in order of first use: Figure 1 (calibration) and Figure 2 (detection-rate
curves) are in the main text; Figure 3 (deduplication ablation) and Figure 4 (signal retention
and deployment) are in the appendix. Table 1 (reading length `L*`) is in the main text; Tables
2--9 are the appendix tables.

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

- Full draft; main text is 8 pages, total 14 pages.
- The Google Doc's Introduction had only a heading and no prose, so Section 1, the abstract,
  Sections 6.1--6.5, and the appendix were drafted for this conversion.
- `references.bib` entries with a `% verify` comment above them were cited in the Google Doc
  draft without full metadata; check the author list and venue against the publisher or arXiv
  page before submission.
- `part3_approach*.docx` are the team's working copies of the Approach section; they are not
  used by the build.
