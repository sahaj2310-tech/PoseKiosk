# E5 - final re-run on 4f5ab85 (2026-11-15)

Coverage gate and instruction (claim 7; Option A). Same harness, seeds, scenarios (S0-S4, S1h), cameras, bodies and
perception models as the first run (2026-11-14, `../README.md`) and the scoring-v2-final re-run
(`../rerun_scoring-v2-final/`, `../README.md` section 10); only the product code is newer.

## Run

| | |
|---|---|
| Code | main at 4f5ab85: scoring v2 (the gate is a withhold/show switch: judged coverage >= 0.525 and the frame reporting at least 90 % of the moving parts' weight and 80 % of the constraints that the view shows clearly), body scale v2, the knee-lift matcher fix. `git diff 4f5ab85 -- posekiosk library` is empty in this snapshot. |
| Command | `E5_coverage_gate.py --no-wait --out final_4f5ab85`, then `E4E5_verify.py --part e5 / e5b / recompute --run final_4f5ab85` |
| Time | 2026-11-15 21:33:10-22:00:38 (1 648 s); `run_info.json` logs no change to posekiosk/ or library/ during the run |
| Process | below-normal priority (set at process creation and checked), 2 BLAS threads, at most 3 experiment processes on the PC |
| Harness | unchanged since scoring-v2-final (its interface adaptations; the "hard" column stays the first run's coverage-only switch at 0.35). New: `E4E5_verify.py --run` reads and writes inside this folder. |
| Data | `trials.csv` (19 404 trials) and `instructions.csv` stay on this PC (over 1 MB), hashed in `../../MANIFEST.sha256`. |

## Headline numbers: original -> final

All 17 028 main trials (S0-S4) unless stated; 95 % bootstrap CIs in `headline.md`, which names the file of every value;
`comparison/` has every table cell by cell.

| | first run (2026-11-14) | scoring-v2-final | **final 4f5ab85** |
|---|---|---|---|
| shipped gate | attenuation band 0.35-0.70 | withhold/show switch | withhold/show switch |
| misleading shown scores, no gate | 19.4 % | 28.7 % | **28.6 %** |
| misleading shown scores, shipped gate | 17.0 % | 9.2 % | **9.6 %** [9.2, 10.1] |
| withheld by the shipped gate | 24.9 % | 37.8 % | **36.7 %** [36.0, 37.4] |
| misleading, coverage-only switch at 0.35 (the first run's ablation) | 8.4 % at 24.9 % withheld | 14.2 % at 23.7 % | **14.7 % at 22.6 %** |
| silent false fails at the goal (gate open, no message, a pass turned into a fail) | 9.6 % (verified; 13.2 % as generated) | 0 | **0.04 %** (2 of 5 676 goal trials) |
| displayed false fails at the goal: no gate / shipped gate | 24.9 / 23.1 % | 41.7 / 13.2 % | **42.3 / 14.4 %** |
| withheld at the goal | 23.1 % | 37.3 % | **36.6 %** |
| false passes at rest: no gate / shipped gate | 0.1 / 0.0 % | 0.1 / 0.1 % | **0.1 / 0.1 %** |
| S0 clean: misleading no gate -> gate (withheld) | 6.8 -> 10.7 % (2.2 %) | 12.3 -> 9.3 % (5.1 %) | **12.5 -> 10.0 % (4.5 %)** |
| S1 turned | 19.6 -> 16.7 % (17.8 %) | 22.1 -> 12.0 % (18.8 %) | **21.8 -> 12.5 % (17.0 %)** |
| S2 detector dropout | 22.6 -> 14.9 % (45.9 %) | 46.7 -> 2.7 % (84.7 %) | **46.7 -> 2.6 % (84.4 %)** |
| S3 truncation | 24.0 -> 18.5 % (30.5 %) | 27.1 -> 9.3 % (37.9 %) | **26.7 -> 10.0 % (36.0 %)** |
| S4 low confidence | 19.3 -> 34.7 % (12.6 %) | 25.8 -> 18.1 % (19.6 %) | **26.4 -> 19.2 % (19.2 %)** |
| equal scenario weights: no gate -> gate (withheld) | 18.5 -> 19.1 % (21.8 %) | 26.8 -> 10.3 % (33.2 %) | **26.8 -> 10.9 % (32.2 %)** |
| AUC (fine vs misleading ungated grade): coverage / 17-keypoint count (conf 0.15 / 0.5) | 0.765 / 0.583 / 0.617 | 0.761 / 0.659 / 0.659 | **0.757 / 0.656 / 0.654** |
| S1 closures with all 17 keypoints detected; of them misleading ungated | 152 of 1 267; 44 | 177 of 1 337; 54 | **159 of 1 211; 52** |
| instruction, turned visitors: gate reopened after 1 / within 3 rounds (stay) | 89.8 / 94.3 % (6.9 / 12.8 %) | 80.0 / 86.0 % (6.6 / 11.5 %) | **79.4 / 85.5 % (5.3 / 9.7 %)** |
| instruction, too close: reopened after 1 / within 3 rounds (stay) | 62.7 / 89.7 % (5.1 / 8.8 %) | 57.6 / 86.7 % (4.3 / 7.7 %) | **57.4 / 86.7 % (3.5 / 7.3 %)** |

The first run's "shipped gate" column is the attenuation band of that engine; the disclosure quotes 19.4 -> 8.4 % for
the coverage-only switch (the ablation that led to the shipped switch) and 28.7 -> 9.2 % for the shipped switch on
scoring-v2-final.

## What changed and why

* **Against scoring-v2-final the gate's numbers move by about a point.** Misleading shown scores 9.2 -> 9.6 %, withheld
  37.8 -> 36.7 %. The matcher's selection fix (heading fit on fixed weights at the planned facing, interpolated
  visibility) closes the gate less often on turned visitors: S1 closures 1 337 -> 1 211, S1 withheld 18.8 -> 17.0 %.
  A few of the trials it now shows are misleading (S1 12.0 -> 12.5 %; S3 9.3 -> 10.0 %). Body scale v2 does not enter
  E5 (the runner is given the true scale).
* **Against the first run** the comparison is the one already recorded for scoring-v2-final: the ungated rate is higher
  because E5 measures single frames, so a random detector drop-out counts as a missing element (not moved), where the
  runner bridges drop-outs of up to 0.5 s; this is also why S2 is withheld so often. The shipped behaviour is now the
  claimed one (withhold rather than lower, and instruct), and the attenuation band's silent false fails are gone.
* **Silent false fails: 2 goal trials, not 0.** Both are borderline: a neck extension seen from 45 deg (shown 0.697,
  ungated reference 0.701) and a side bend in S3 (0.673 vs 0.732). The shipped gate has no attenuation; the difference
  comes from the "no gate" reference, which also switches off the reported-share requirement (`E4E5_common.NOGATE`),
  so the two scores are not computed under identical rules. Read as 0 for the claim.
* **Coverage against the keypoint count** (AUC 0.757 vs 0.656) and **the instruction effect** (79 % reopened at the first
  attempt vs 5 % when staying) are as on scoring-v2-final.

## For the disclosure (section 5.5)

Quote the shipped switch on the final code as **28.6 % -> 9.6 % misleading shown scores at 36.7 % withheld, no silent
false fails (2 borderline trials of 5 676)**; the first run's 19.4 -> 8.4 % remains the ablation that motivated the
switch.

## Verification on the final code (`verification/`)

`E4E5_verify.py --part e5 / e5b / recompute --run final_4f5ab85`: the first run's adversarial checks, re-run on this
run's trials (re-simulation of draw 0 of every scenario, 5 148 trials).

| | first run (`../verification/verify_e5.md`) | **final** |
|---|---|---|
| reproduction: re-simulated trials / instruction rows identical to the saved ones | 5 148 of 5 148 / 2 076 of 2 076 | **5 148 of 5 148 / 2 088 of 2 088** |
| misleading, re-simulated set (consistent label): no gate / shipped gate (withheld) | 19.5 % / 17.0 % (26.2 %) | **33.0 % / 9.9 % (37.6 %)** |
| AUC fine vs misleading, consistent label: coverage / strongest keypoint-count gate | 0.757 / 0.644 | **0.724 / 0.672** |
| misleading at a 25 % withholding budget (consistent label): coverage / strongest count / random | 8.7 / 11.5 / 14.6 % (about 24 % fewer) | **17.8 / 19.8 / 24.8 %** (about 10 % fewer) |
| same with the record's label: coverage / strongest count / random | 8.9 / 11.6 / 14.9 % | **14.3 / 16.6 / 22.1 %** |
| compiled facing, exercises compiled to 45-75 deg (S1 closures): reopened by turning to the compiled facing vs to the camera | 94 vs 32 %, +0.62 [0.53, 0.71] | **80 vs 42 %, +0.38 [0.29, 0.47]** |
| following the cues vs "face the camera and step back", within three rounds, same closures | +0.12 [0.05, 0.19] | **+0.05 [-0.03, 0.13]** |
| exercises compiled to 0 deg: turn to the compiled facing vs to the camera | -0.00 [-0.02, 0.01] | **-0.02 [-0.07, 0.04]** |

`verify_e5b.md` (S1 turned visitors, 2 376 / 1 188 trials):

| | first run (`../verification/verify_e5b.md`) | **final** |
|---|---|---|
| new master seed: turning to the compiled facing vs to the camera, exercises compiled to 45-75 deg | +0.56 [0.47, 0.65] | **+0.42 [0.33, 0.51]** |
| new master seed: gate reopened as cued, after 1 / within 3 rounds | 92 / 96 % | **86 / 91 %** |
| occlusion-model mismatch (body 1.3 x thicker than the compiler's capsules): misleading no gate -> shipped gate (withheld) | 25.5 -> 19.3 % band; coverage-only switch 11.4 % (28.5 %) | **29.6 -> 13.6 % (29.2 %)** |
| occlusion-model mismatch: AUC coverage vs strongest count (consistent label) | 0.764 vs 0.657 | **0.745 vs 0.672** |
| occlusion-model mismatch: reopened as cued after 1 / within 3 rounds; as cued minus "face the camera" | 77 / 83 %; +0.00 [-0.04, 0.04] | **65 / 72 %; -0.16 [-0.21, -0.11]** |

With a body the compiler does not model, following the cues now reopens the gate *less* often than "face the camera
and step back" (-0.16): the compiled facing's benefit depends on the occlusion model being right, more clearly than in
the first run.

**Reading.** Coverage remains the better withholding signal than any keypoint count, but by less: about 10 % fewer
misleading scores at the same withholding budget (first run: about 24 %), AUC 0.724 vs 0.672. The reason is in the
labels: on the final code a frame with randomly dropped landmarks is graded as "not moved" (hiding never pays), so S2
contributes many misleading ungated grades that any signal of missing landmarks - including a count - flags. The
compiled facing still makes the turn instruction work for the side-view exercises (+0.38), but less decisively, and
"follow the cues" is no longer separable from "face the camera and step back" within three rounds (+0.05, CI includes
0). Quote the compiled-facing effect as +0.38 [0.29, 0.47] on 6 of 18 exercises.

## Files

| file | content |
|---|---|
| `tables.md`, `summary.json`, `run_info.json` | generated tables, summary with CIs, provenance (posekiosk and library SHA-256 as executed) |
| `verification/` | `E4E5_verify.py` on this run: recomputation, stronger count gates (`verify_e5.md`), compiled facing and instruction (`verify_e5b.md`) |
| `headline.md` | the table above with the file of every value (`final_summary.py`) |
| `comparison/` | every generated table, first run -> final, and scoring-v2-final -> final, cell by cell (`final_collect.py`) |
| `logs/` | stdout of every job of this experiment |
| `trials.csv`, `instructions.csv` | local only (over 1 MB), hashed in `../../MANIFEST.sha256` |
