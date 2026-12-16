# E4 - final re-run on 4f5ab85 (2026-11-15)

Baseline-corrected achievement against plain similarity (claim 5). Same harness, seeds, visitors, cameras, poses and
sizes as the first run (2026-11-14, `../README.md`) and the scoring-v2-final re-run (`../rerun_scoring-v2-final/`,
`../README.md` section 10); only the product code is newer.

## Run

| | |
|---|---|
| Code | main at 4f5ab85: scoring v2 (both review rounds), body scale v2, the knee-lift matcher fix (heading selection on fixed weights at the planned facing; visibility interpolated between grid headings). `git diff 4f5ab85 -- posekiosk library` is empty in this snapshot. |
| Command | `E4_baseline_correction.py --no-wait --out final_4f5ab85`, then `E4_diagnostics.py final_4f5ab85` and `E4E5_verify.py --part e4 --run final_4f5ab85` |
| Time | 2026-11-15 21:42:50-22:06:44 (1 434 s); `run_info.json` logs no change to posekiosk/ or library/ during the run |
| Process | below-normal priority (set at process creation and checked), 2 BLAS threads, at most 3 experiment processes on the PC |
| Harness | unchanged since scoring-v2-final (its three interface adaptations, `../README.md` section 10). New: `E4_diagnostics.py` and `E4E5_verify.py` take the run folder as an argument. |
| Data | `trials_main.csv` (42 352 trials) and `trials_sensitivity.csv` stay on this PC (over 1 MB), hashed in `../../MANIFEST.sha256`. |

## Headline numbers: original -> final

All values from the generated files (`headline.md` names the file of every value; `comparison/` has every table cell
by cell).

| POSEKIOSK grade, forward legs | first run (2026-11-14) | scoring-v2-final | **final 4f5ab85** |
|---|---|---|---|
| mean rest score | 0.020 | 0.021 | **0.020** |
| exercises with rest score > 0.5 (of 18): POSEKIOSK / 2D cosine / OKS-17 / Move Mirror | 0 / 15 / 15 / 18 | 0 / 15 / 15 / 18 | **0** / 15 / 15 / 18 |
| rest trials passing 0.70: POSEKIOSK / 2D cosine / OKS-17 | 0.0 / 72.2 / 35.0 % | 0.0 / 72.2 / 35.0 % | **0.0** / 72.2 / 35.0 % |
| score at 25 / 50 / 75 / 100 % | 0.155 / 0.364 / 0.641 / 0.924 | 0.160 / 0.373 / 0.656 / 0.931 | **0.160 / 0.375 / 0.661 / 0.940** |
| mean abs. error vs progress; monotone configurations | 0.103; 98.8 % | 0.098; 98.8 % | **0.094; 99.3 %** |
| pass at 0.70: goal / rest / half-way | 97.6 / 0.0 / 1.3 % | 98.1 / 0.0 / 1.5 % | **99.1 / 0.0 / 1.4 %** |
| AUC goal vs rest, pooled; lowest exercise | 0.995; 0.925 | 0.989; 0.883 (knee lift) | **0.998; 0.974** |
| baseline term off (C3): rest score | 0.028 | 0.029 | **0.028** |
| range ramp off as well: score at 50 %; mean abs. error | 0.187; 0.199 | 0.203; 0.188 | **0.202; 0.186** |
| knee lift, left leg, at the goal: pass at 0.70 (withheld) | 97.6 % | 67.3 % (33 %) | **92.8 % (7.2 %)** |
| quad stretch, left leg, at the goal: pass at 0.70 | 82.2 % | 92.3 % | **98.6 %** |

The plain metrics' own values (2D cosine, OKS, Move Mirror and the rest) are the same as on scoring-v2-final: they do
not call the product's grade. Only the cells that pair them with POSEKIOSK move (`comparison/v2final__tables.md`).

## What changed and why

* **The knee-lift weakness is gone.** Scoring-v2-final withheld 33 % of correct left knee lifts at the goal: the heading
  fit chose candidates at which the worst-fitting element was predicted hidden, and the visibility tables snapped to
  15 deg steps (`../README.md` section 11). With the fix in 4f5ab85 the leg passes 92.8 % at the goal; the 7.2 % still
  withheld are visitors who stand beyond the end of the leg's acceptable heading range (E4 draws heading = planned
  facing +- 15 deg), where the product would show the turn cue that E4's per-frame measurement does not model. The
  lowest per-exercise AUC rises from 0.883 to 0.974 and the pooled AUC goal vs rest from 0.989 to 0.998.
* **The rest score and the calibration are unchanged in substance**: 0 of 18 exercises above 0.5 at rest, 0 % of rest
  trials pass, the scale along the movement stays convex (half-way 0.375) and slightly better calibrated (mean abs.
  error 0.094).
* **Attribution is unchanged**: removing the A_0 term alone (C3) moves the rest score from 0.020 to 0.028, as in the
  first run; the range ramp does most of the work.

## For the disclosure (section 5.4)

The narrow finding holds on the final code with the same numbers to the third decimal at rest (0.020, 0 of 18,
0 % of rest trials passing) and better goal behaviour (99.1 % pass at the goal, AUC 0.998). The verification's
conclusion that this is not, on its own, evidence of an inventive step for claim 5 is unaffected (the range-of-motion
progress check below re-runs it).

## Verification on the final code (`verification/verify_e4.md`)

`E4E5_verify.py --part e4 --run final_4f5ab85`: the first run's adversarial checks, re-run on this run's trials.

| | first run (`../verification/verify_e4.md`) | **final** |
|---|---|---|
| reproduction: re-simulated rows identical to the saved trials | 1 896 of 1 896 | **1 896 of 1 896** |
| range-of-motion progress (oracle start and goal, moving segments): rest; exercises > 0.5 | 0.043; 0 | **0.043; 0** |
| mean abs. error vs progress: POSEKIOSK / range progress | 0.104 / 0.083 | **0.093 / 0.079** |
| pass at 0.70 at the goal: POSEKIOSK / range progress / range progress at the planned facing | 96.6 / 94.7 / 86.5 % | **98.9 / 94.9 / 87.7 %** |
| AUC goal vs rest: POSEKIOSK / range progress / at the planned facing | 0.994 / 0.995 / 0.969 | **0.999 / 0.995 / 0.976** |
| legs moving along the line of sight (2 legs): mean abs. error; goal pass; AUC goal vs half - POSEKIOSK vs range progress | 0.074; 98.9 %; 0.998 vs 0.123; 88.6 %; 0.954 | **0.075; 100 %; 1.000** vs 0.123; 88.6 %; 0.954 |
| combined stress (t noise 1.4 %, 5 % outliers, 1 % bias, stature error): POSEKIOSK goal pass; mean goal score; AUC | 41.9 %; 0.627; 0.983 | **47.9 %; 0.655; 0.986** (range progress 81.2 %) |
| new master seed (3 other cameras): POSEKIOSK rest; exercises > 0.5; goal pass | 0.020; 0; 96.4 % | **0.021; 0; 99.1 %** |

Unchanged reading: the prior-art concept (range-of-motion progress with the same oracle start and goal) also gives a
common zero and one pass line, and is still the better calibrated score on most legs (0.079 vs 0.093). POSEKIOSK's
advantage stays where it was: the heading search and reprojection (range progress at the planned facing passes 87.7 %
of goals) and the two side-lunge legs whose motion runs along the line of sight. Under combined stress POSEKIOSK's goal
pass rate improves a little (41.9 -> 47.9 %) but remains far below range progress (81.2 %): the robustness weakness
of the first run stands.

## Files

| file | content |
|---|---|
| `tables.md`, `table1_rest_ci.md`, `table2_ci.md` | generated tables (as in the first run) |
| `summary.json`, `legs_info.json`, `run_info.json` | summary with CIs, per-leg info, provenance (posekiosk and library SHA-256 as executed) |
| `diagnostics.md` | per leg at the goal (`E4_diagnostics.py`) |
| `verification/` | `E4E5_verify.py --part e4` on this run (reproduction, new seed, range-of-motion progress, stress) |
| `headline.md` | the table above with the file of every value (`final_summary.py`) |
| `comparison/` | every generated table, first run -> final, and scoring-v2-final -> final, cell by cell (`final_collect.py`) |
| `logs/` | stdout of every job of this experiment |
| `trials_main.csv`, `trials_sensitivity.csv` | local only (over 1 MB), hashed in `../../MANIFEST.sha256` |
