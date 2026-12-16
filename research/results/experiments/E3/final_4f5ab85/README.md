# E3 - final re-run on 4f5ab85 (2026-11-15)

Ablations of the matcher: the minimum over the unobservable depth sign (claim 3) and the per-component noise
attenuation (claim 4). Same harness, seeds, segment-level grid (part A) and runner grid (part B) as the first run
(2026-11-14, `../README.md`; corrected binning `../reanalysis/`); only the product code is newer.

## Run

| | |
|---|---|
| Code | main at 4f5ab85: scoring v2 (runner, grade, planner, compiler), body scale v2 (not used: E3 gives the runner the true scale), the knee-lift matcher fix. `git diff 4f5ab85 -- posekiosk library` is empty in this snapshot. |
| Commands | `E3_ablations.py --no-wait`, `E3_verify_gated.py`, `E2E3_verify_recompute.py`, all with `POSEKIOSK_PATENT_RUN=final_4f5ab85` |
| Time | `E3_ablations.py` 2026-11-15 22:00:40-22:12:15 (691 s); `E3_verify_gated.py` 22:18-22:26 (487 s) |
| Process | below-normal priority (set at process creation and checked), 2 BLAS threads, at most 3 experiment processes on the PC |
| Harness | no change of design. The result folders are selected by `POSEKIOSK_PATENT_RUN` (`E2_harness.exp_dir`). |
| Still meaningful after v2? | Yes, all of them. (a) is implemented with product parameters only (`MatchParams(depth_cue_gain=1, depth_cue_min_tilt=0)`), (b) wraps `posekiosk.scoring.matcher._compare_segments`, which v2 still calls for the observed comparison and for the baseline excursion (checked in the source); the literal identity check (a, literal) still gives the product's error. The Sword-like cascade replays both parts draw for draw (reproduction 5e-07). |
| Data | `segment_level_A.csv`, `runner_level_B.csv`, `runner_segments_B.csv`, `verification/gated_A.csv`, `gated_B.csv` stay on this PC (over 1 MB), hashed in `../../MANIFEST.sha256`. |

## Headline numbers: original -> final

`headline.md` names the file of every value; `comparison/` has every table cell by cell.

| | first run (corrected binning) | **final 4f5ab85** |
|---|---|---|
| **Part A (segment level, `match_grid` at the true heading)** | | |
| ungated hard sign from a learned depth, extra false penalties at tilt >= 20 deg: 3 / 6 / 10 cm | +0.1 / +1.9 / +5.7 points | **+0.1 / +1.9 / +5.7** (identical) |
| Sword-like gated cascade (cue 6 cm when abs(sin tilt) > 0.25): false penalties; twins accepted at 30-45 deg | +0.1 [+0.0, +0.2]; 15.3 % | **+0.1 [+0.0, +0.2]; 15.3 %** |
| depth twins accepted, minimum alone / shipped soft cue / exact sign, 30-45 and 45-60 deg | 93.0, 95.5 / 16.0, 5.6 / 2.6, 0.0 % | **identical** |
| no attenuation (b): extra false penalties at tilt >= 20 deg | +9.6 points | **+9.6** (identical) |
| **Part B (22 legs through the product runner)** | | |
| goal false rejects at 0.70, all cells: product / hard sign 6 cm (a) / no attenuation (b) | 29.6 / 41.9 / 49.6 % | **14.0 / 30.6 / 50.0 %** |
| withheld at the goal: product / (a) / (b) | 8.2 / 8.2 / 7.5 % | **5.8 / 6.0 / 3.6 %** |
| goal false rejects at 0.70, nominal cell: product / (a) / Sword-like cascade | 2.3 / 16.7 / 4.5 % | **3.0 / 19.7 / 7.6 %** |
| (a) minus product, nominal cell (points) | +14.4 [+9.1, +19.7] | **+16.7 [+10.6, +22.7]** |
| Sword-like cascade minus product: all cells; nominal cell (points) | +1.1 [+0.7, +1.4]; +2.3 [+0.0, +4.5] | **+2.7 [+2.2, +3.1]; +4.5 [+1.5, +8.3]** |
| AUC goal vs half-way, all cells: product / (a) / cascade / (b) | 0.875 / 0.870 / 0.876 / 0.876 | **0.937 / 0.917 / 0.934 / 0.888** |
| AUC goal vs half-way by noise 0.35 / 0.70 / 1.40 / 2.10 %: product | 0.928 / 0.927 / 0.895 / 0.847 | **0.956 / 0.962 / 0.938 / 0.900** |
| same, no attenuation (b) | 0.930 / 0.927 / 0.893 / 0.852 | **0.960 / 0.960 / 0.915 / 0.880** |
| goal false rejects at each variant's own matched threshold, by noise: product | 10.8 / 11.7 / 23.5 / 50.8 % | **5.2 / 4.6 / 8.3 / 16.5 %** |
| same, no attenuation (b) | 10.1 / 11.2 / 29.1 / 66.0 % | **4.6 / 5.9 / 30.6 / 70.5 %** |
| within-cell SD of the goal score, product vs (a), at 0.35 / 0.70 / 1.40 / 2.10 % noise | 0.036 vs 0.134; 0.052 vs 0.131; 0.092 vs 0.129; 0.106 vs 0.120 (x3.7 / 2.5 / 1.4 / 1.1) | **0.043 vs 0.157; 0.072 vs 0.170; 0.102 vs 0.147; 0.129 vs 0.145 (x3.7 / 2.4 / 1.4 / 1.1)** |
| between-heading SD of the mean goal score, product, 0.70 % noise | 0.139 | **0.074** |

From the independent recomputation (`verification/recompute.json`, `E2E3_verify_recompute.py`; nominal cell = recommended
facing, 0.7 % noise, n = 132 goals):

| | first run | **final 4f5ab85** |
|---|---|---|
| goal false rejects at 0.70, nominal cell: product / no attenuation (b) / hard sign 6 cm (a) | 2.3 / 8.3 / 16.7 % | **3.0 / 10.6 / 19.7 %** |
| same at 1.4 % noise, recommended facing: product / no attenuation (b) | 15.9 / 68.2 % (+52.3 points) | **12.9 / 78.8 %** (+65.9 points) |
| active segments of correct goals with closeness < 0.5, all tilts: product / no attenuation (b) | 8.4 / 18.7 % | **7.3 / 17.5 %** |

## What changed and why

* **Part A is identical** (every value and CI of its tables; checked line by line against `../reanalysis/tables.md`;
  only the exercise-level figure of the identity check, a part-B quantity, moves from 0.857 to 0.996): it calls
  `match_grid` at the true heading, and the segment
  comparison itself (`_compare_segments`, the minimum over the sign, the soft depth cue) did not change between the
  first engine and 4f5ab85. Claim 3's position is therefore unchanged at the segment level: no technical effect over a
  Sword-faithful gated cascade (+0.1 points).
* **Part B moved with scoring v2.** The runner v2 grade (the gate a switch instead of a band; achievement read as the
  share of the observable range) roughly halves the product's false rejects at 0.70 (29.6 -> 14.0 %) and makes the
  scores far less heading-dependent (between-heading SD 0.139 -> 0.074).
* **Claim 3 at the exercise level:** the cascade's cost against the minimum grows a little (+1.1 -> +2.7 points of
  false rejects overall; +4.5 at the nominal cell), and its AUC stays level (0.934 vs 0.937). Still a small effect;
  the verifier's verdict (no technical effect worth arguing over a Sword-like cascade) stands.
* **Claim 4 now also improves ranking, mainly when noise is high.** In the first run the attenuation kept the operating
  point but did not change AUC (0.875 vs 0.876). On the final code AUC goal vs half-way is 0.937 with it and 0.888
  without it (0.938 vs 0.915 at 1.4 % noise, 0.900 vs 0.880 at 2.1 %; level at 0.35-0.70 %). At each variant's own
  re-tuned threshold the two are level at low noise (4.6 vs 5.9 % at 0.70 %) and far apart when noise changes (8.3 vs
  30.6 % at 1.4 %; 16.5 vs 70.5 % at 2.1 %). The examiner's "re-tune the threshold" answer therefore holds only at one
  noise level, as before, and the ranking argument is new.

## For the disclosure (section 5.3)

Replace the part-B figures with the final ones (product 14.0 % false rejects at 0.70; hard sign 6 cm +16.7 points at
the nominal cell; cascade +2.7 / +4.5 points; claim 4: penalised active segments of correct goals 7.3 vs 17.5 %,
false rejects at 0.70 at 1.4 % noise 12.9 vs 78.8 %, AUC 0.937 vs 0.888 overall, false rejects at a re-tuned
threshold 8.3 vs 30.6 % at 1.4 % noise). Part-A figures are unchanged.

## Files

| file | content |
|---|---|
| `tables.md`, `summary_A.csv`, `summary_B.json`, `risk_differences_A.json`, `run_record.json` | generated tables, summaries with CIs, provenance (posekiosk and library SHA-256 as executed, priority status) |
| `fig1_sign_ablation.png`, `fig2_runner_ablation.png` | figures |
| `verification/gated.md`, `gated_summary.json`, `recompute.json` | Sword-like cascade on this run; independent recomputation (`E2E3_verify_recompute.py`) |
| `headline.md` | the table above with the file of every value (`final_summary.py`) |
| `comparison/` | every generated table, first run -> final, cell by cell (`final_collect.py`) |
| `logs/` | stdout of every job of this experiment |
| `segment_level_A.csv`, `runner_level_B.csv`, `runner_segments_B.csv`, `verification/gated_A.csv`, `gated_B.csv` | local only (over 1 MB), hashed in `../../MANIFEST.sha256` |
