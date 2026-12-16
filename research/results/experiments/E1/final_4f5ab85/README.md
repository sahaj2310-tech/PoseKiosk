# E1 - final re-run on 4f5ab85 (2026-11-15)

View planning against the installed camera (claim 1 (a)-(d); claims 8, 9, 10; S1). Same harness, seeds, visitors,
cameras (72 kiosk mountings + 6 level configurations; main camera 2.0 m / 25 deg / 90 deg), heading rules, poses,
sensitivity variants and sizes as the first run (2026-11-14, `../README.md` and its verification section) - including
the verification's stronger baselines (near-side and ETRI-style rules), its 10 mismatched models and its exercise-level
inference. Only the product code is newer. The full E1 had not been re-run since scoring v2 (`../README.md` section 10).

## Run

| | |
|---|---|
| Code | main at 4f5ab85: compiler/planner v2 (ranges gated on view-only coverage, framing check, per-side facings when one facing cannot serve both sides), scoring v2 (runner, grade with the withhold/show switch), body scale v2, the knee-lift matcher fix. `git diff 4f5ab85 -- posekiosk library` is empty in this snapshot. |
| Commands (all with `POSEKIOSK_PATENT_RUN=final_4f5ab85`) | `E1_viewplan.py --no-wait` (695 s), `E1_grading.py --no-wait` (2 205 s), `E1_verify_runs.py --n-var 200` (2 600 s; the first verification ran with `--n-var 200`, which is not the script's default), `E1_verify_recompute.py`, `E1_report.py`, `E1_verify_report.py`, `E1_figures.py`, `E1_verify_repro.py` |
| Time | 2026-11-15 20:56-23:49 (grading and verification in parallel with other experiments) |
| Reproducibility | `E1_verify_repro.py`: a second run of parts 1-2 gives identical files (grid, plane rules, Omega curves, summaries), and a reduced part 3 reproduces 119 160 of 119 160 published rows exactly (`verification/repro/`) |
| Process | below-normal priority (set at process creation and checked), 2 BLAS threads, at most 3 experiment processes on the PC |
| Harness changes | (1) result folders selected by `POSEKIOSK_PATENT_RUN`; (2) `rec` is the leg's own planned facing when the compiler plans the sides apart (`LegPlan.facing`) - at E1's grading cameras no leg is planned per side (`per_side_legs_main: 0` in `grading/E1_grading_meta.json`), so `rec` is still one heading per exercise; (3) the `scale_bodyest` sensitivity variant passes the floor point (`root_w`) to body scale v2 as the tracker does. No change of design. |
| Data | `grading/E1_grading_raw.csv.gz` (944 000 scored observations), `verification/runs/E1v_raw.csv.gz`, `E1v_differences.csv`, `viewplan/E1_omega_curves.json` stay on this PC (over 1 MB), hashed in `../../MANIFEST.sha256`. |

## Headline numbers: original -> final

`headline.md` names the file of every value; `comparison/` has every generated table cell by cell.

**The plan (parts 1-2).**

| | first run | **final 4f5ab85** |
|---|---|---|
| kiosk (camera, exercise) pairs whose recommendation differs from the level camera | 246 of 1 296 | **284 of 1 296** |
| ... by more than one 15 deg step; level plan outside the kiosk plan's acceptable range | 34; 32 | **139; 158** |
| lens 70 vs 90 deg: pairs with the same recommendation | 702 of 702 | **649 of 702** (crossed-leg fold 19, side lunge 12, forward lunge 7, hands-behind-back 6, knee hug 5, quad stretch 3, triceps 1) |
| main camera vs level camera: exercises recommended differently | forward lunge 45 vs 60, knee hug 60 vs 45, wide fold 45 vs 30 | **crossed-leg fold 0 vs 60, knee lift 60 vs 45, side lunge 0 vs 45** |
| main camera: forward lunge recommendation | 45 deg | **60 deg** |
| exercises whose recommendation changes within the kiosk grid (height, pitch, distance) | 6 of 18 (forward lunge, goalpost, hands-behind-back, overhead reach, side lunge, star) | **6 of 18** (crossed-leg fold, forward lunge, hands-behind-back, overhead triceps, side lunge, quad stretch) |
| "cannot be told apart from the start" warning (claim 8): kiosk mountings / level configurations | neck side tilt 42/72 vs 6/6; neck extension 20/72 vs 6/6; wide fold 18/72 vs 6/6; hands-behind-back 4/72 vs 0/6 | **neck extension 0/72 vs 2/6; nothing else** |
| new warnings of the v2 compiler (kiosk / level) | - | sides indistinguishable: crossed-leg fold 72/72 / 6/6, quad stretch 0/72 / 3/6, side lunge 0/72 / 1/6; per-side facing: side lunge 10/72 / 0/6; out of frame: every exercise at some mountings |

**Grading (part 3), main camera, oracle heading, N = 200; pooled AUC(goal vs 50 %).**

| | first run | **final 4f5ab85** |
|---|---|---|
| compiler (rec) | 0.929 [0.923, 0.935] | **0.972 [0.968, 0.976]** |
| facing the kiosk | 0.840 | **0.869** |
| plane rule, PCA / rotation axis | 0.914 / 0.910 | **0.934 / 0.938** |
| best rule variant, chosen with hindsight | 0.936 | **0.976** |
| near-side rule / ETRI-style one heading / ETRI-style per leg (verification) | 0.898 / 0.877 / 0.903 | **0.964 / 0.903 / 0.943** |
| per-leg planner (not shipped; basis of S1) | 0.951 | **0.966** |
| level camera's plan used on the kiosk camera | 0.932 | **0.972** |
| compiler minus facing the kiosk | +0.089 [0.084, 0.093]; two-stage [+0.023, +0.165]; 6 / 0 | **+0.103 [0.098, 0.107]; two-stage [+0.028, +0.190]; 6 / 0, sign p 0.031** |
| compiler minus plane rule, PCA | +0.015 [0.010, 0.021]; two-stage [-0.038, +0.072], p 0.60; 6 / 4 | **+0.037 [0.034, 0.041]; two-stage [+0.001, +0.095], p 0.04; 5 / 2, sign p 0.45** |
| compiler minus plane rule, axis | +0.019 [0.012, 0.027]; two-stage [-0.029, +0.077] | **+0.034 [0.030, 0.038]; two-stage [+0.001, +0.091], p 0.04; 7 / 1, sign p 0.07** |
| compiler minus best rule (hindsight) | -0.007 [-0.014, -0.000] | **-0.004 [-0.008, +0.000]** (n.s.) |
| compiler minus near-side rule | +0.031 [0.024, 0.039] | **+0.008 [0.005, 0.012]** |
| compiler minus ETRI one heading / per leg | +0.052 / +0.026 | **+0.069 / +0.028** |
| per-leg planner minus compiler | +0.022 [0.017, 0.027] | **-0.006 [-0.009, -0.002]** |
| per-leg planner minus plane rule PCA / axis | +0.037 / +0.041 (axis: 9 / 0, sign p 0.004) | **+0.032 / +0.028** (axis: 7 / 1, sign p 0.07; two-stage n.s.) |
| per-leg planner minus near-side / ETRI per leg / best rule | +0.053 / +0.047 / +0.014 | **+0.003 (n.s.) / +0.023 / -0.009** |
| compiler minus level camera's plan (claim 9): main camera; 2.2 m / 28 deg; 1.8 m / 15 deg | -0.003; +0.008; +0.007 | **+0.000; +0.001; -0.001** (all n.s.) |
| coverage <= 0.35 at the goal: compiler / facing the kiosk / PCA / best rule | 1.6 / 16.2 / 8.5 / 6.4 % | **0.6 / 13.4 / 6.9 / 1.4 %** |
| withheld at the goal by the shipped switch: compiler / facing the kiosk / PCA / per-leg planner | (band then) | **0.9 / 15.5 / 7.1 / 1.6 %** |
| pass at the goal (0.70): compiler / per-leg planner / best rule | 0.658 / 0.741 / 0.716 | **0.800 / 0.796 / 0.871** |
| forward lunge, compiler, left / right side (AUC; gate closed) | 0.99 / 0.63 (14 %) at 45 deg | **1.00 / 0.99 (0 %) at 60 deg** |

**Robustness.**

| | first run | **final 4f5ab85** |
|---|---|---|
| product runner path (heading searched): compiler minus facing the kiosk / PCA / axis / better of the two (hindsight) | +0.082 / +0.017 / +0.034 / +0.009 (n.s.) | **+0.043 / +0.033 / +0.032 / +0.026** |
| 16 sensitivity variants: compiler better than facing the kiosk / PCA / axis | 16 / 14 / 16 | **16 / 15 / 14** (exceptions: both observation models without occlusion - `novis_world` -0.029 / -0.047; `novis_scorer` vs axis n.s.) |
| 10 mismatched models + new seed: rows with every difference positive | 77 of 77 | **74 of 77** (compiler vs near-side n.s. under t-noise, 20 % flipped depth, kitchen sink) |
| two further mountings: compiler minus facing the kiosk | +0.099 / +0.093 | **+0.100 / +0.103** |

## What changed and why

* **Every rule grades better; the compiler's lead over the plane rules grows, its lead over the near-side rule shrinks.**
  Scoring v2 (the grade measures the share of the observable range; the gate is a switch, not an attenuation band)
  raises goal scores and closes the gate less often under every heading. Views from the back or oblique-back
  ("other sign" variants, side-on -90) gain most (+0.07 to +0.08), because the first engine's band attenuated them.
  The near-side rule (side-on views for sagittal legs) gains +0.066 and is now within +0.008 of the compiler. Against
  the PCA and axis readings the compiler's lead roughly doubles (+0.037 / +0.034) and is now significant at the
  exercise level by the two-stage bootstrap (p = 0.04), not by the sign test (5 / 2, 7 / 1).
* **The forward-lunge loss is gone.** The v2 planner recommends 60 deg instead of 45, and at 60 deg both sides grade
  0.99-1.00 (first run at 45 deg: 0.99 / 0.63). Per exercise against the per-side PCA rule (`E1_tables.md` T4) the
  compiler now gains on knee lift +0.44, hands-behind-back +0.11, neck extension +0.10 and wide fold +0.06, and loses
  only small amounts on quad stretch -0.03 and side lunge -0.02 (forward lunge -0.01, n.s.; first run -0.26, -0.10,
  -0.07 for lunge, side lunge, quad stretch). The first record's first negative finding no longer applies in its
  strength.
* **The per-leg planner (S1) is no longer better than the shipped compiler** (-0.006). The v2 planner's own per-leg
  optimum moved for some legs (forward lunge: -45 / +45 instead of +60 / -60, grading 0.83), and the shipped
  compiler gained more from scoring v2. S1's support from E1 is gone; against the near-side rule it is level (+0.003).
* **Claim 9 in grading: null.** Compiling for the installed camera instead of a level camera makes no grading
  difference at any of the three mountings (+0.000, +0.001, -0.001; first run -0.003, +0.008, +0.007).
* **The plan depends on the installation more than before, and now also on the lens.** The v2 compiler checks framing
  (image bounds) and gates its ranges on what the view shows, so 53 of 702 pairs change with the lens (the first
  record's "the lens never changes the plan" no longer holds), and 158 kiosk pairs have the level-camera plan outside
  their acceptable range (first run 32).
* **Claim 8's evidence in its old form disappears.** The v2 compiler's "cannot be told apart from the start" warning
  fires only for the neck extension on 2 of 6 level configurations; the first engine's mounting-dependent warnings for
  the neck side tilt (42 of 72 kiosk mountings), neck extension and wide fold are gone. The new mounting-dependent
  warnings are "sides indistinguishable" (crossed-leg fold everywhere; quad stretch on 3 of 6 level configurations),
  "per-side facing" (side lunge on 10 of 72 kiosk mountings) and "out of frame".
* **Sensitivity:** the compiler's advantage needs the occlusion model. With neither planner nor scorer modelling
  occlusion (`novis_world`) the compiler is now worse than both plane rules (-0.029 / -0.047).
* **Unchanged:** the kinematic-inversion geometry (turning the visitor = orbiting the camera, 8.5e-05 px) and the
  framing of a 1.95 m visitor (36 of 78 cameras).

## For the disclosure (section 5.1)

* Grading: quote the final values (compiler 0.972; +0.103 vs facing the kiosk; +0.037 / +0.034 vs the plane rules,
  exercise-level two-stage p = 0.04; -0.004 vs the hindsight-best rule; +0.008 vs the near-side rule; +0.069 vs
  ETRI one heading).
* Replace the forward-lunge negative finding by the small remaining per-exercise losses (quad stretch -0.03, side
  lunge -0.02); drop S1's E1 support (per-leg planner -0.006 vs the shipped compiler) and
  the claim-9 grading figures (now null at every mounting); rewrite the claim-8 warning evidence with the v2 warning
  set (the neck-side-tilt numbers no longer exist); replace "the lens never changes the plan" by 649 of 702.
* Plan: 284 of 1 296 pairs differ from the level camera (139 by more than one step).

## Files

| file | content |
|---|---|
| `viewplan/` | part 1-2 grid, plane rules, summaries, meta (environment, posekiosk and library hashes, log) |
| `grading/` | part 3 per exercise, pooled, differences, by side, heading conditions, meta |
| `E1_tables.md`, `E1_fig*.png` | tables T1-T10 and figures (`E1_report.py`, `E1_figures.py`) |
| `verification/` | `runs/` (near-side and ETRI rules, 10 mismatched models, new seed), `recompute/` (exercise-level inference), `repro/` (seed-matched reproduction), `E1_verification_tables.md` |
| `headline.md` | the tables above with the file of every value (`final_summary.py`) |
| `comparison/` | every generated table, first run -> final, cell by cell (`final_collect.py`) |
| `logs/` | stdout of every job of this experiment |
