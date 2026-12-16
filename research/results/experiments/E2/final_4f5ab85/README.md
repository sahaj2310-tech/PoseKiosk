# E2 - final re-run on 4f5ab85 (2026-11-15)

Personalisation and calibration (claim 1 (a), (e); claim 5 through the verification; D8). Same harness, seeds,
visitors (calibration group, body sweep, camera sweeps, random design, sensitivities), legs, classes and thresholds rule
as the first run (2026-11-14, `../README.md`), including the verification's stronger combinations (L0w, L3w, L3bc,
L3wbc, chain-correlated lifters), second seed set, asynchronous half-way poses and noise sensitivities. Only the product
code is newer - above all the engine's body-scale estimator (body scale v2), which E2's `posekiosk_est` method uses.

## Run

| | |
|---|---|
| Code | main at 4f5ab85: body scale v2 (per-landmark plane geometry, unbiased robust lengths, head personalisation, locator coupling), scoring v2, compiler v2, the knee-lift matcher fix. `git diff 4f5ab85 -- posekiosk library` is empty in this snapshot. |
| Commands (all with `POSEKIOSK_PATENT_RUN=final_4f5ab85`) | `E2_personalisation.py --no-wait` (1 166 s), `E2_verify_rerun.py` (790 s; reproduces this run's observations: 17 820 compared, max. relative difference 5e-06), `--base-seed 20261116`, `--async-half`, `--sens noise_hi,outlier`, `E2_verify_pairwise.py`, `E2_verify_lindera_geometry.py`, `E2E3_verify_recompute.py`, `E2_estimator_calls.py` (new, below) |
| Time | 2026-11-15 21:51-22:46 |
| Process | below-normal priority (set at process creation and checked; `process_priority_this_invocation` in `run_record.json`), 2 BLAS threads, at most 3 experiment processes on the PC |
| Harness change | `E2_harness.enrol` now calls the estimator as `posekiosk.engine.tracker.Tracker._apply` does in 4f5ab85: `observe(..., root_w=location.root_w, t_s=t)` and a locator reset when the estimator reports another person. The first run made the first estimator's bare call `observe(obs, camera, depth, stature)`. Same frames, same draws (the estimator consumes no random numbers). The join sequence is unchanged (3 s, 30 fps). `E2_estimator_calls.py` attributes the change (bare call vs tracker call). Result folders selected by `POSEKIOSK_PATENT_RUN`. |
| Design note | E2 places every visitor at the compiler's recommended facing. The v2 compiler changed it for 2 of the 22 legs at E2's camera (crossed-leg fold 0 -> 60 deg, forward lunge 45 -> 60 deg; `run_record.json`), so every method sees those two legs from a new heading. |
| Data | `observations.csv` and the verification's `observations_v.csv` files stay on this PC (over 1 MB), hashed in `../../MANIFEST.sha256`. |

## Headline numbers: original -> final

`headline.md` names the file of every value; `comparison/` has every generated table cell by cell. FR = goal false
rejects; op B = threshold at 5 % false accept of half-way poses (calibration group); 0.70 = the product's in-pose
threshold.

| | first run | **final 4f5ab85** |
|---|---|---|
| **The engine's body-scale estimate after the join gesture** (estimated / true; `tables.md` section 9) | | |
| adults (n = 120): stature error; upper arm / forearm / thigh / shin / ear line | +0.003 m; 1.13 / 1.16 / 0.94 / 0.86 / 1.00 | **+0.005 m; 1.00 / 1.00 / 1.00 / 1.00 / 1.01** |
| children (n = 70): stature error; upper arm / forearm / thigh / shin / ear line | -0.030 m; 1.11 / 1.17 / 0.94 / 0.88 / 0.76 | **+0.004 m; 1.00 / 1.01 / 1.01 / 1.00 / 1.00** |
| POSEKIOSK with the engine's scale at 0.70: FR at the reference | 11.8 % [8.2, 15.9] | **1.4 % [0.0, 2.7]** |
| ... at 1.5 m (adult) | 39.1 % | **2.3 %** |
| ... in the random design | 27.8 % | **5.8 %** |
| ... child minus adult gap, body sweep (two-level CI) | +7.1 points [+4.7, +9.4] | **-0.8 [-1.8, +0.1]** |
| **Reference condition** (adult 1.75 m, recommended facing, 2.5 m, pitch 20 deg) | | |
| POSEKIOSK, true scale: FR op B; half-way FA op B; AUC goal vs half-way | 0.9 %; 6.8 %; 0.996 | **0.5 %; 8.2 %; 0.996** |
| POSEKIOSK, engine scale: FR op B; AUC | 1.4 %; 0.997 | **0.9 %; 0.996** |
| Lindera as published (L0): FR op B; AUC | 9.1 %; 0.956 | **9.1 %; 0.956** |
| L3 (Lindera + calibrated camera + own proportions): FR op B; AUC | 7.3 %; 0.965 | **7.3 %; 0.965** |
| learned 3D lifting, i.i.d. depth error 6 / 10 cm: FR op B | 23.2 / 36.8 % | **23.2 / 36.8 %** |
| **Parity: child minus adult proportions, FR op B, body sweep (two-level CI)** | | |
| POSEKIOSK, true scale | -0.3 [-1.7, +0.5] (1.6 vs 1.9 %) | **-0.5 [-1.8, +0.1] (0.8 vs 1.3 %)** |
| POSEKIOSK, engine scale | +1.0 [+0.1, +3.8] | **-1.0 [-2.1, +0.0]** |
| Lindera as published (L0) | +6.2 [+4.4, +8.8] (16.6 vs 10.4 %) | **+5.6 [+4.0, +8.0] (15.8 vs 10.3 %)** |
| L3 | +0.4 [-0.7, +1.9] | **+0.4 [-0.7, +1.9]** |
| **Paired differences, FR op B over the body sweep (points, two-level CI)** | | |
| L3 minus POSEKIOSK (true scale) | +6.7 [+4.2, +8.5] | **+7.4 [+4.3, +9.2]** |
| L0 minus POSEKIOSK | +11.8 [+9.0, +14.6] | **+12.0 [+8.7, +14.3]** |
| L3wbc (+ movement weights + baseline correction) minus POSEKIOSK | +1.5 [-1.1, +2.6] | **+2.2 [-1.0, +3.2]** (n.s.) |
| L3wbc minus POSEKIOSK, both with the engine's scale, second seed set | +1.2 [-1.4, +2.3] | **+1.1 [-1.8, +3.2]** (n.s.) |
| chain-correlated 6 cm lifter minus POSEKIOSK | +10.8 [+7.3, +13.1] | **+11.6 [+7.6, +13.7]** |
| **Cameras and population** (FR op B / start FA op A / AUC) | | |
| pitch 0, adult: POSEKIOSK true; L0; L3 | 2.3 / 8.6 / 0.99; 28.6 / 31.8 / 0.92; 4.5 / 53.6 / 0.97 | **0.9 / 9.1 / 1.00; 27.3 / 38.6 / 0.92; 4.5 / 59.5 / 0.97** |
| 1.5 m, adult: L0 | 21.4 / 5.5 / 0.94 | **20.5 / 4.5 / 0.94** |
| random design: POSEKIOSK true; POSEKIOSK engine scale; L0; 3D lift 3 cm | 8.5 / 9.8; 12.5 / 14.2; 26.5 / 22.2; 10.5 / 11.2 | **5.8 / 9.8; 5.5 / 10.0; 24.8 / 24.2; 11.0 / 11.5** |
| **Off the recommended facing (adult, op B): FR / half-way FA** | | |
| +30 deg: POSEKIOSK; L0; 3 cm lifter; L3wbc | 10.9 / 18.2; 8.2 / 6.4; 9.1 / 6.8; 2.3 / 19.1 | **5.9 / 25.0; 8.2 / 6.4; 9.1 / 6.8; 2.3 / 17.7** |
| -60 deg: POSEKIOSK; 3 cm lifter; L3wbc | 24.1 / 19.5; 9.1 / 11.4; 5.0 / 28.2 | **12.3 / 20.5; 9.1 / 11.8; 5.0 / 23.6** |

**Attribution of the estimator change** (`estimator_calls.md`, `E2_estimator_calls.py`: the same 190 enrolments of
Table 9 replayed with three calls of body scale v2). The bare call of the first runs and the tracker's call give the
same result within 0.01 (adults: every length 1.00-1.01; children 1.00-1.01; stature +0.004 to +0.005 m); adding a
learned relative depth of 6 cm (which E2 does not give POSEKIOSK) changes nothing at this precision. The change in
`posekiosk_est` is therefore body scale v2 itself, not the harness's call.

## What changed and why

* **The as-built estimator is no longer the weak point.** The first record's main negative finding about POSEKIOSK itself
  was the engine's body scale: limbs read 11-17 % too long or 6-14 % too short (one pelvis-level depth for every
  segment on a pitched camera), the head never personalised (child ear line x0.76), so the product threshold rejected
  11.8 % of correct goals at the reference, 39.1 % at 1.5 m, and children 7.1 points more often than adults. Body
  scale v2 converts each landmark with its own geometry and personalises the head: the estimate after the 3 s join
  gesture is unbiased within 1 % for adults and children, and POSEKIOSK with the engine's scale now behaves like POSEKIOSK with
  the true scale (1.4 % FR at 0.70 at the reference, 2.3 % at 1.5 m, parity gap -0.8 points).
* **The comparisons with the prior art hold.** Lindera as published remains unfair to child proportions (+5.6
  points; first run +6.2) while POSEKIOSK is not; POSEKIOSK beats the obvious combination with a plain Euclidean score
  (L3, +7.4 points); the combination that borrows claim 5's baseline correction (L3wbc) is still level (+2.2, CI
  includes 0) - the advantage over that combination is the baseline correction, as the verification said.
* **Off the recommended facing POSEKIOSK is better than before but not uniformly.** False rejects at +30 deg halve
  (10.9 -> 5.9 %) and at -60 deg halve (24.1 -> 12.3 %), but half-way false accepts at +30 deg rise (18.2 -> 25.0 %);
  the 3 cm lifter still dominates POSEKIOSK at -60 deg (9.1 / 11.8 vs 12.3 / 20.5 %), and the heading-robustness claim is
  still not supported.
* **The random design** (realistic population and installations) now favours POSEKIOSK (5.8 % FR vs 11.0 % for the
  unrealistically good 3 cm lifter; first run 8.5 vs 10.5 %), consistent with POSEKIOSK's lower false rejects off the
  recommended facing (the random design draws heading offsets of 0-60 deg).
* **POSEKIOSK's own operating point still drifts** with the camera: half-way false accepts at op B rise from 8.2 % at the
  reference to 22.7 % at pitch 0 (first run 6.8 -> 14.5 %).
* The baselines that do not depend on the product (L0-L3, 2D angles, lifters) change only on the two legs whose
  recommended facing moved (see the design note), so most of their rows are identical.

## For the disclosure (section 5.2)

Replace the "as-built body-scale estimator" paragraph: with body scale v2 the estimator is unbiased (limbs 1.00-1.01,
child ear line 1.00, child stature +0.004 m) and POSEKIOSK with the engine's scale rejects 1.4 % of correct goals at 0.70
(was 11.8 %), with no child gap (-0.8 points; was +7.1). The Lindera and L3 comparisons stand with slightly larger
margins; the L3wbc result (level; the advantage is claim 5's baseline correction) stands; the off-facing caveats stand
in weakened form.

## Files

| file | content |
|---|---|
| `tables.md`, `summary_conditions.csv`, `random_design.csv`, `parity.json`, `per_leg_body_sweep.csv`, `visitors.csv`, `visitor_summary.json`, `thresholds.json`, `run_record.json`, `fig*.png` | generated as in the first run |
| `estimator_calls.md` / `.json` | attribution of the estimator change by call (new) |
| `verification/` | `rerun/`, `rerun_seed20261116/`, `rerun_async/`, `rerun_sens_noise_hi_outlier/` (`rerun.md`, `summary_v.json`), `pairwise.md`, `recompute.md`, `lindera_geometry.md` |
| `headline.md` | the table above with the file of every value (`final_summary.py`) |
| `comparison/` | every generated table, first run -> final, cell by cell (`final_collect.py`) |
| `logs/` | stdout of every job of this experiment |
| `observations.csv`, `verification/*/observations_v.csv` | local only (over 1 MB), hashed in `../../MANIFEST.sha256` |
