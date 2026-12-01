# Independent review evidence

Reviewer: independent `gpt-6.1-sol` agent, `xhigh`, read-only. One complete review followed
by scoped rechecks of fixes and a subsequently observed real-data overflow defect.
This is local code review, not GitHub approval or CI.

The first complete review found two important integration defects:

1. KGW runner output omitted legacy `flags`, `first_occurrence` and per-record key/input
   provenance, breaking existing `run_eval.curves`. Fixed with `kgw_score_record`, tested
   through the actual legacy consumer. Existing generated flags/masks were unchanged.
2. Power `condition` did not isolate family/config/key, allowing the deployment reader to
   merge unrelated curves. Fixed by including family/experiment/key/cohort/attack. A real
   multi-key CSV round trip also verifies that streaming stops keeps every group.

Both fixes passed the targeted recheck. No remaining important findings were reported.

New real SynthID positives subsequently reproduced `OverflowError` at `_mixture_e`'s
terminal `math.exp`. A further scoped review confirmed the output-only saturation fix:
full internal `L/S/logM` are retained, 10/20/100 threshold crossings are unchanged, and
wealth correctly returns from beyond floating-point range. The reviewer verified seven
methods below the cap against the prior implementation and checked real n5/n2 completion.
Ten targeted bounded-detection/handoff tests passed with warnings treated as errors.

Final reviewer conclusion: no important defects remain; review closed. Missing upstream
SynthID attack data and held-out alpha-matching integration remain explicit dependencies.

Local evidence:

- `logs/review_compat_red.log`, `review_compat_green.log`
- `logs/review_deploy_red.log`, `review_deploy_green.log`
- `logs/overflow_red.log`, `overflow_green.log`, `overflow_equivalence.json`
- `logs/real_handoff_tests.log`, `synthid_real_fingerprint.log`
- `logs/final_tests.log` (77 tests, warnings treated as errors)
