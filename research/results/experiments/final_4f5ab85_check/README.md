# Independent check of the final re-run (final_4f5ab85), 2026-11-16

A second research agent checked the final re-run of E1-E6 (commit 3ce5a06, `FINAL_4f5ab85.md`) from its raw files in a
separate detached worktree of 3ce5a06 (a separate checkout, unmodified; nothing in `posekiosk/` or `library/`
differs from 4f5ab85). This folder keeps its scripts and outputs so that the numbers `docs/INVENTION_DISCLOSURE.md`
section 5 quotes from it can be traced. **Synthetic visitors only**, as in E1-E6.

Every script imports `lowprio.py` (BelowNormal priority, set and checked; 2 BLAS threads). The scripts read the raw files
over 1 MB of the first run (main working tree) and of the final re-run (a separate checkout); those files
are not in git (`../.gitignore`) and are hashed in `../MANIFEST.sha256`. The absolute paths in the scripts are those of
this PC. The E1 regrades (`e1_covref*.py`, N = 200, the published seeds, visitors and draws) ran once and were not
bootstrapped. `e1_recleg.py`, `e2_check.py`, `e4_check.py`, `e5_check.py` and `e5_nogate_diff.py` were re-run on
2026-11-16 to keep their output (`*.out.txt`); `e1_pool.py` pools the three E1 JSON files (`e1_pool.out.txt`).

## What reproduced

Everything recomputed from the raw files matched the published values: E1 harness grading 0.9719 / 0.8692 / 0.9344 /
0.9378 / 0.9663 / 0.9635 / 0.9034 / 0.9434 (compiler, facing the kiosk, PCA, axis, per-leg planner, near-side, ETRI one
heading, ETRI per leg); plan counts 284 of 1 296 and 53 of 702; E2 engine-scale false rejects at 0.70 at the reference
11.82 % -> 1.36 %; E4 rest 0.0204, goal pass 99.09 %, AUC 0.9975, lowest exercise 0.9736; E5 28.56 / 9.63 / 36.71 %,
silent false fails 2 of 5 676; E6 wall 95.83 / 13.0 / 87.0 %, mirror false passes 3.11 %. Seeds and designs match the
2026-11-14 runs; every design difference is a compiled facing moved by the product.

## Findings

| # | Severity | Finding | Numbers (file) |
|---|---|---|---|
| 1 | major | **E1 grades every heading rule under the compiler's own plan.** The oracle path builds one runner at the compiler's facing and grades every condition through its cache. Since scoring v2 that cache depends on the plan (the gate judges the view share against the plan's `coverage_ref`; the selection weights use the planned facing). Re-graded with a runner planned at each rule's own heading, the leads over facing the kiosk and over the ETRI-style rules shrink; the lead over the plane rules does not. | own plan (harness): compiler 0.9719; facing the kiosk 0.9073 (0.8692), so +0.065 (+0.103); PCA 0.9339 (0.9344), +0.038; axis 0.9345 (0.9378), +0.037; near-side 0.9593 (0.9635), +0.013; ETRI one heading 0.9630 (0.9034), +0.009; ETRI per leg 0.9752 (0.9434), -0.003; per-leg planner 0.9712 (0.9663), -0.001 vs the compiler; level camera's plan 0.9737, claim 9 -0.002. Knee hug facing the kiosk 0.503 -> 0.994 (withheld at the goal 79.5 % -> 0.5 %); forward lunge facing the kiosk 0.727 -> 0.911; withheld at the goal facing the kiosk 15.5 % -> 9.6 % (`e1_pool.out.txt`, `e1_covref_200.json`, `e1_covref2_200.json`) |
| 2 | major | **E1's per-leg planner still uses the v1 objective** (`leg_opt`: Omega x preference), not the v2 planner's (fidelity x half-step-robust mean coverage gate, tie share, screen in view). At the main camera the two objectives pick different headings for 15 of 33 forward legs; forward lunge: v1 -45 / +45 deg (mean coverage gate 0.70), v2 +45 / -45 deg (gate 1.00). With the v2 objective the per-leg planner grades 0.9745, +0.003 over the compiler (both grading modes). | `e1_recleg.out.txt`, `e1_covref3_200.json` |
| 3 | major | **E5: 28.6 % -> 9.6 % is mostly bought by withholding more.** A withheld score is never counted as misleading. | useful scores (shown and not misleading): no gate 71.4 %, shipped switch 53.7 % (first run: band 58.1 %, coverage-only switch 66.6 %); coverage-only switch at matched withholding, first run -> final: at 24.9 % 8.4 -> 13.7 %, at 36.7 % 6.5 -> 9.8 %; of the 36.7 % withheld, 49.6 % had a fine ungated grade (18.2 % of all trials); at the goal 36.6 % withheld + 14.4 % shown as a fail: 49.0 % of correct performers see a pass (no gate 57.7 %) (`e5_check.out.txt`) |
| 4 | minor | E1 exercise-level significance overstated: only the two-stage bootstrap reaches 0.05 (lower bounds +0.0005 / +0.0007); t-intervals [-0.016, +0.091] (PCA) and [-0.019, +0.087] (axis), Wilcoxon p 0.21 / 0.054, sign p 0.45 / 0.07; two comparisons, no multiplicity correction. Against the near-side rule +0.008 (t [-0.008, +0.025], sign p 0.29). | `../E1/final_4f5ab85/verification/recompute/` |
| 5 | minor | E4: the left knee lift passes 92.8 % at the goal (15 of 208 withheld, 7.2 %), 4.8 points below the first run (97.6 %, none withheld); better than scoring-v2-final (67.3 %). All 15 stand +9.1 to +14.8 deg off the planned 60 deg, beyond the leg's acceptable range 52.5-67.5 deg. | `e4_check.out.txt` |
| 6 | minor | E5: the higher no-gate rate is not only single-frame drop-out bridging: S0 clean (no random drop-outs) also rose 6.8 -> 12.5 %; S0 goal trials failing without the gate 8.0 -> 18.2 %, mean goal score 0.899 -> 0.833; by perception model drop 3.8 -> 11.1 %, hallucination toward a neutral pose 8.3 -> 14.7 %, confident hallucination 10.3 -> 17.8 %; crossed-leg fold up to 29 %, its compiled facing changed. | check report |
| 7 | minor | E2: the v2 compiler moved the visitor facing for 2 legs at the reference camera but for 13 legs across the camera sweeps and the random design: 3 789 of 34 860 rows; the L0 / L3 / D6 / A0 columns differ in exactly those rows. | `e2_check.out.txt` |
| 8 | minor | E1's `scale_bodyest` variant now passes the true floor point (an oracle) to body scale v2; the tracker passes the locator's estimate. It grades like the main block (pass 0.799 vs 0.800, AUC 0.9695 vs 0.9719). | check report |
| 9 | minor | E1's claim-8 rewrite omits the most frequent v2 warning, `low_coverage`: 853 of 1 296 kiosk pairs and 71 of 108 level pairs; at all 72 mountings for cross-body shoulder, knee lift, neck extension, overhead reach and wide-squat twist (not discriminative across mountings). | `../E1/final_4f5ab85/viewplan/E1_viewplan_grid.csv` |

Added on 2026-11-16 while the disclosure was revised (`e5_nogate_diff.py`): E5's "no gate" reference also switches off
the reported-share requirement, so on 3 740 of the 10 777 shown trials it differs from the shown grade. It changes
little: graded with the "no gate" reference, the shown trials would be misleading in 10.0 % of all trials, against
9.6 % with the shown grade; withheld trials that were misleading without the gate make up 18.5 % of all trials. The
reduction from 28.6 % to 9.6 % is therefore almost entirely withholding.

## Files

The scripts (`*.py`), their outputs (`*.out.txt`, `e1_covref*_200.json`) and this README. Their SHA-256 hashes are
appended to `../MANIFEST.sha256` ("updated 2026-11-16 (independent check of the final re-run)").
