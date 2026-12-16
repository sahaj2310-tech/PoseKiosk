# E6 - final re-run on 4f5ab85 (2026-11-15)

Pose wall and quiz content (claims 15 and 16; claim 9). Same harness, seeds, visitors (1 800 wall visitors in 9
stature / proportion cells; 200 / 200 / 100 quiz visitors), cameras, poses, baselines and sizes as the first run
(2026-11-14, `../README.md`), including its sensitivity variants and the verification's skeleton baselines,
noise variants and quiz comparators. Only the product code is newer: the wall is judged by the product path
(`ExerciseRunner`, `PersonLocator`, `BodyEstimator`, `WallGame`), so scoring v2, body scale v2 and the matcher fix all
enter.

## Run

| | |
|---|---|
| Code | main at 4f5ab85. `git diff 4f5ab85 -- posekiosk library` is empty in this snapshot. |
| Commands (all with `POSEKIOSK_PATENT_RUN=final_4f5ab85`, `--workers 1`) | the record's (`../README.md` section 13) and the verification's (`../README.md` V.8) command lists, unchanged: `E6_wall.py --variant main --visitors 200` (2 787 s), the 7 sensitivity variants, `E6_quiz.py` for kiosk 200 / level 200 / steep 100, `E6_quiz_cross.py`, `E6_wall_posthoc.py`, the seed-matched `main_repro` + `E6_repro_check.py`, `E6_body_estimator_check.py`, `E6_verify_wall.py` (replica 80 PO; newseed, under2x, bias, halluc 50 P), `E6_verify_quiz.py` (analysis; replica 30; newseed, under2x, halluc 100), `E6_verify_quiz_ortho.py`, `E6_verify_inframe.py`, `E6_verify_collect.py`, `E6_verify_recompute.py`, `E6_collect.py`, `E6_figures.py`, provenance |
| Time | 2026-11-15 20:56-23:45 |
| Process | below-normal priority (set at process creation and checked), one worker per run, at most 3 experiment processes on the PC |
| Harness change | the body check (3 s of standing) calls the body estimator as the 4f5ab85 tracker does (`root_w`, `t_s`, locator reset on `person_changed`); result folders selected by `POSEKIOSK_PATENT_RUN`. No change of design. |
| Reproducibility | seed-matched re-run of 135 main-run trials: identical in every field (`repro_check.md`); the verification's replica reproduces all 3 600 wall trials it shares with the main run, and the quiz replica reproduces visitors 0-29 exactly |
| Data | `wall_main/trials.csv` stays on this PC (over 1 MB), hashed in `../../MANIFEST.sha256` |

## Headline numbers: original -> final

`headline.md` names the file of every value; `comparison/` has every generated table cell by cell.

**Pose wall, main run** (POSEKIOSK-P = the product path with the engine's body estimate; IoU baselines with oracle
placement, perfect segmentation and the best in-sample threshold; they do not depend on the product and are unchanged).

| | first run | **final 4f5ab85** |
|---|---|---|
| POSEKIOSK-P: correct pass / parity gap over the 9 cells / worst cell | 92.8 / 16.0 / 81.0 % | **95.8 / 13.0 / 87.0 %** |
| fixed opening (published game): correct pass / parity gap / worst cell | 62.2 / 95.5 / 4.5 % | 62.2 / 95.5 / 4.5 % |
| POSEKIOSK-P minus fixed opening, parity gap | -79.5 [-84.7, -72.7] | **-82.5 [-88.0, -77.2]** |
| correct players of 1.10-1.25 m pass: POSEKIOSK-P adult / child; fixed opening adult / child | 96.0 / 92.0; 4.5 / 5.5 % | **99.0 / 94.0**; 4.5 / 5.5 % |
| false passes standing still / mirror / other pose / partial: POSEKIOSK-P | 0.0 / 0.4 / 0.0 / 0.0 % | **0.0 / 3.1 / 0.1 / 0.0 %** |
| same, exact-body IoU opening (the examiner's combination) | 33.6 / 32.9 / 12.1 / 32.3 % | 33.6 / 32.9 / 12.1 / 32.3 % |
| AUC correct vs all wrong kinds: POSEKIOSK-P / exact-body IoU | 0.977 / 0.899 | **0.963** / 0.899 |
| personalisation: POSEKIOSK-P minus the default 1.70 m adult, correct pass | +50.0 points [46.4, 53.3] | **+58.0 [54.9, 61.0]** |
| the estimated limb lengths over stature only (POSEKIOSK-P minus posekiosk_S), correct pass | -2.2 [-3.4, -1.0] | **0.0 [0.0, 0.0]** |
| target fully in frame (82 % of trials): POSEKIOSK-P correct pass; false pass mirror | 96.3; 0.4 % | **100.0; 3.0 %** |
| mirror-image false passes by pose: overhead triceps / side lunge | 2 / 0 % | **15 / 3 %** |
| body estimate after the 3 s check (`body_estimator_check.md`): thigh / shin ratio, 1.70 m at 2 m | 0.857 / 0.833 | **1.000 / 1.000** |

**Pose wall, verification** (the 2D skeleton comparison uses only POSEKIOSK's own body estimate and floor point;
`@replica` = threshold tuned on the replica run and transferred):

| | first run | **final 4f5ab85** |
|---|---|---|
| replica: AUC all wrong kinds, POSEKIOSK-P vs 2D skeleton comparison (`kp_angle_est`); difference | 0.973 vs 0.999; -0.025 [-0.038, -0.015] | **0.960 vs 0.999; -0.035 [-0.048, -0.023]** |
| same difference in the other four variants (new seed, 2 x noise, bias, hallucination) | -0.020 to -0.028 | **-0.031 to -0.037** |
| target fully in frame (replica): AUC POSEKIOSK-P vs skeleton; correct pass | 0.998 vs 0.999; 96.6 vs 97.8 % | **1.000 vs 0.999; 100.0 vs 97.8 %** |
| replica, at equal sensitivity: false pass mirror, POSEKIOSK-P vs skeleton | 0.8 vs 0.0 % | **3.2 vs 0.3 %** |
| replica: POSEKIOSK-P minus skeleton (in-sample threshold), correct pass; mirror false passes | -5.6 [-7.6, -3.6]; -0.8 [-1.9, 0.3] | **-2.1 [-3.7, -0.4]; +1.7 [0.3, 3.2]** |
| POSEKIOSK-P minus exact-body IoU: false passes of any kind (replica; other variants) | -25.7 [-27.6, -23.9]; -25.5 to -26.6 | **-25.0 [-26.9, -23.1]; -24.7 to -26.6** |
| operating point, POSEKIOSK-P correct pass vs skeleton @replica: new seed | 94.2 vs 99.3 % | **96.0 vs 99.3 %** |
| ... 2 x noise, nominal sigma reported (`under2x`) | 62.7 vs 92.7 % (worst cell 40 %) | **90.9 vs 92.9 % (worst cell 80 %)** |
| ... landmark bias 1 % | 88.7 vs 95.8 % | **96.0 vs 95.8 %** |
| ... hallucinated hidden landmarks | 89.1 vs 95.1 % | **94.0 vs 95.3 %** |

**Pose quiz** (26 key poses, 325 pairs; kiosk camera 1.9 m / 20 deg):

| | first run | **final 4f5ab85** |
|---|---|---|
| `D_cam` (compiler's distinguishability at the quiz heading): Spearman with confusion; AUC for flagging confusable pairs | -0.384; 0.816 | **-0.421; 0.855** |
| view-independent 3D version: Spearman; AUC | +0.142; 0.391 | **+0.064; 0.390** |
| keep pairs with `D_cam` >= 3: precision (base rate) | 94.0 % (89.8 %) | **94.3 % (88.6 %)** |
| camera-free frontal 2D mean displacement (`n2d_mean`, `verify/quiz_analysis.md`): Spearman; AUC | -0.344; 0.799 | **-0.326; 0.720** |
| visible-landmark maximum displacement (`n2d_vis_max`): Spearman; AUC | -0.450; 0.870 | **-0.451; 0.872** |
| camera specificity (verification): confusion difference-in-differences (points) for pairs flagged by one mounting only: kiosk/level, steep/kiosk, steep/level, level/kiosk, level/steep | +0.68 [+0.18, +1.22], +0.83 [-0.16, +1.89], +1.39 [+0.78, +2.04], +0.57 [-0.28, +1.40], +0.14 [-0.00, +0.29] (2 of 5 include 0) | **+1.81 [+1.14, +2.52], +1.29 [+0.12, +2.50], +1.20 [+0.51, +1.93], +0.19 [-0.91, +1.27], +0.24 [+0.02, +0.46]** (1 of 5 includes 0) |

**Pose wall sensitivity variants** (`wall_sensitivity.md`; POSEKIOSK-P correct pass / parity gap / mirror false passes /
AUC all wrong kinds; the IoU baselines are unchanged):

| variant | first run | **final 4f5ab85** | exact-body IoU AUC |
|---|---|---|---|
| main (landscape, 1 800 visitors) | 92.8 / 16.0 / 0.4 % / 0.977 | **95.8 / 13.0 / 3.1 % / 0.963** | 0.899 |
| portrait camera | 97.3 / 5.0 / 0.4 % / 0.999 | **100.0 / 0.0 / 1.9 % / 1.000** | 0.892 |
| 2 x noise (sigma told) | 81.0 / 37.5 / 0.1 % / 0.967 | **97.1 / 18.8 / 6.2 % / 0.973** | 0.898 |
| heavy-tailed noise | 88.5 / 22.5 / 0.0 % / 0.983 | **97.2 / 8.8 / 0.6 % / 0.983** | 0.896 |
| execution SD 8 deg | 78.8 / 20.0 / 0.1 % / 0.983 | **88.6 / 15.0 / 1.2 % / 0.972** | 0.842 |
| body scale +-8 % | 91.0 / 27.5 / 0.3 % / 0.976 | **95.3 / 21.3 / 0.6 % / 0.962** | 0.897 |
| camera calibration error | 91.8 / 28.7 / 0.1 % / 0.981 | **96.0 / 12.5 / 1.5 % / 0.963** | 0.903 |
| stronger child proportions | 93.5 / 17.5 / 0.4 % / 0.979 | **96.4 / 10.0 / 3.1 % / 0.969** | 0.898 |

POSEKIOSK-P stays far ahead of the silhouette-overlap baselines in all 8 variants (AUC 0.962-1.000 vs 0.842-0.903), passes
more correct players than in the first run in every variant, and accepts more mirror images in every variant
(0.6-6.2 %; first run 0.0-0.4 %).

## What changed and why

* **The wall passes more correct players and its parity improves** (95.8 % correct; gap 13.0 points; worst cell
  87 %), because scoring v2 raises correct scores (mean live score of correct performers 0.65-0.80 -> 0.78-0.89 by cell) and
  body scale v2 removes the first estimator's bias (thigh and shin read 14-17 % short): the estimated limb lengths now
  add exactly what the true ones add (POSEKIOSK-P minus stature-only 0.0 instead of -2.2), and personalisation is worth
  +58 points of correct passes for small players (was +50).
* **The price is mirror-image false passes**: 0.4 -> 3.1 % (overhead triceps 15 %, side lunge 3 %), also with the
  target fully in frame (3.0 %), and the wall's AUC against all wrong kinds falls from 0.977 to 0.963. A likely
  reading (not traced in the code): the more lenient v2 grade accepts the mirror image of poses whose two sides
  differ in few, partly hidden elements. Against
  silhouette overlap this changes nothing (33 % mirror false passes for the exact-body opening).
* **Against the 2D skeleton comparison the verifier's verdict holds and hardens**: AUC 0.960 vs 0.999 (difference
  -0.035, first run -0.025); at equal sensitivity the skeleton comparison passes 0.3 % of mirror images, POSEKIOSK-P
  3.2 %. The whole gap comes from trials with part of the target out of frame: with the target fully in frame POSEKIOSK-P
  is level with the skeleton comparison (AUC 1.000 vs 0.999, all correct players pass).
* **The operating point is robust now**: with 2 x noise and the nominal sigma reported, POSEKIOSK-P passes 90.9 % of
  correct players (first run 62.7 %, worst cell 40 %), level with the transferred skeleton threshold (92.9 %); the
  same holds for landmark bias and hallucinated landmarks.
* **The quiz measure predicts confusion a little better** (Spearman -0.421, AUC 0.855). Its AUC is higher than that
  of the camera-free frontal mean displacement (0.720), but the two-way interval of the difference still includes 0,
  and the visible-landmark maximum displacement does as well or better (0.872), as in the first run. The base rate of
  non-confusable pairs fell from 89.8 to 88.6 %. Camera specificity is a little clearer than in the first run (4 of 5
  difference-in-differences intervals exclude 0, effects up to 1.8 points of confusion).

## For the disclosure (section 5.6)

Replace the recorded numbers with the final ones above (correct pass 95.8 %, gap 13.0 vs 95.5 points, false passes
0.0 / 3.1 / 0.1 / 0.0 % vs 33.6 / 32.9 / 12.1 / 32.3 %, AUC 0.963 vs 0.899; quiz -0.421 / 0.855; 94.3 % vs 88.6 %).
The verification's verdict stands and is sharper: no technical effect of claims 15-16 beyond a published 2D skeleton
comparison (AUC 0.960 vs 0.999; mirror false passes 3.2 vs 0.3 % at equal sensitivity). The operating-point caveat
(62.7 % under 2 x noise) no longer applies.

## Files

| file | content |
|---|---|
| `wall_main/`, `wall_<variant>/` | trials (main: local only), `summary.json`, `tables.md`, posthoc, figures |
| `quiz_kiosk/`, `quiz_level/`, `quiz_steep/`, `quiz_cross_camera.md` | quiz outcomes and analysis |
| `wall_sensitivity.md`, `body_estimator_check.md`, `repro_check.md`, `provenance.md` | as in the first run |
| `verify/` | verification: wall variants (`wall_variants.md`, `inframe.md`), quiz comparators (`quiz_analysis.md`, `quiz_ortho.md`), re-simulations, `recompute.md`, `provenance.md` |
| `headline.md` | the tables above with the file of every value (`final_summary.py`) |
| `comparison/` | every generated table, first run -> final, cell by cell (`final_collect.py`) |
| `logs/` | stdout of every job of this experiment |
