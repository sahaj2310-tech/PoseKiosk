Camera `kiosk` (1.90 m, 20 deg): 26 key poses, 325 pairs, 200 synthetic visitors per pair (each performs both poses), 1000 bootstrap replicates over visitors.

**Rank correlation between the compile-time measure (pair minimum) and measured confusion (pair, worse direction)**

| predictor | Spearman vs confusion (accepted as rival) | vs rank error | vs margin | Kendall vs confusion | Spearman, directed pairs vs rank error |
|---|---|---|---|---|---|
| D_cam (compiler, observable, this camera) | -0.421 [-0.440, -0.385] | -0.426 [-0.453, -0.390] | 0.515 [0.509, 0.523] | -0.338 | -0.290 |
| D_3d (same, view-independent excursion) | 0.064 [0.045, 0.103] | 0.004 [-0.017, 0.055] | 0.118 [0.112, 0.125] | 0.052 | 0.043 |
| max joint-angle difference | 0.085 [0.061, 0.116] | 0.022 [0.006, 0.074] | 0.050 [0.045, 0.056] | 0.068 | 0.025 |

**Pair selection: precision = share of selected pairs with confusion <=0.01 in both directions** (base rate 88.6 %)

| rule | pairs selected | precision % (95 % CI) | recall % | confusable pairs selected |
|---|---|---|---|---|
| cam>=2 | 301 | 92.4 [89.7, 93.0] | 96.5 | 23 |
| cam>=3 | 283 | 94.3 [91.5, 95.1] | 92.7 | 16 |
| cam>=4 | 255 | 96.5 [93.3, 96.9] | 85.4 | 9 |
| cam>=5 | 218 | 96.3 [93.1, 97.2] | 72.9 | 8 |
| 3d>=2 | 324 | 88.6 [85.8, 89.5] | 99.7 | 37 |
| 3d>=3 | 323 | 88.5 [85.8, 89.5] | 99.3 | 37 |
| 3d>=4 | 318 | 88.4 [85.5, 89.3] | 97.6 | 37 |
| 3d>=5 | 306 | 88.2 [85.6, 89.2] | 93.8 | 36 |
| joint>=20 | 324 | 88.6 [85.8, 89.5] | 99.7 | 37 |
| joint>=30 | 322 | 88.5 [86.0, 89.4] | 99.0 | 37 |
| joint>=45 | 317 | 88.6 [86.1, 89.6] | 97.6 | 36 |
| joint>=60 | 312 | 88.5 [85.9, 89.4] | 95.8 | 36 |

Equal selection size: cam_top283 precision 94.3 [91.5, 95.1] %; 3d_top283 precision 88.3 [85.5, 89.4] %; joint_top283 precision 88.0 [85.2, 89.0] %. AUC of each measure for separating good from confusable pairs: cam_auc 0.855 [0.808, 0.876]; 3d_auc 0.390 [0.378, 0.447]; joint_auc 0.388 [0.380, 0.449]

**Pair selection: precision = share of selected pairs with confusion <=0.02 in both directions** (base rate 90.5 %)

| rule | pairs selected | precision % (95 % CI) | recall % | confusable pairs selected |
|---|---|---|---|---|
| cam>=2 | 301 | 94.0 [92.4, 95.0] | 96.3 | 18 |
| cam>=3 | 283 | 95.8 [94.0, 96.8] | 92.2 | 12 |
| cam>=4 | 255 | 97.3 [95.7, 98.0] | 84.4 | 7 |
| cam>=5 | 218 | 97.2 [95.9, 97.7] | 72.1 | 6 |
| 3d>=2 | 324 | 90.4 [88.9, 91.4] | 99.7 | 31 |
| 3d>=3 | 323 | 90.4 [88.9, 91.3] | 99.3 | 31 |
| 3d>=4 | 318 | 90.3 [88.7, 91.2] | 97.6 | 31 |
| 3d>=5 | 306 | 89.9 [88.6, 90.8] | 93.5 | 31 |
| joint>=20 | 324 | 90.4 [88.9, 91.4] | 99.7 | 31 |
| joint>=30 | 322 | 90.4 [88.8, 91.3] | 99.0 | 31 |
| joint>=45 | 317 | 90.2 [89.0, 91.2] | 97.3 | 31 |
| joint>=60 | 312 | 90.1 [88.8, 91.0] | 95.6 | 31 |

Equal selection size: cam_top283 precision 95.8 [94.0, 96.8] %; 3d_top283 precision 90.1 [88.7, 91.2] %; joint_top283 precision 89.8 [88.3, 90.8] %. AUC of each measure for separating good from confusable pairs: cam_auc 0.865 [0.830, 0.888]; 3d_auc 0.381 [0.364, 0.422]; joint_auc 0.407 [0.383, 0.441]

**Pair selection: precision = share of selected pairs with confusion <=0.05 in both directions** (base rate 93.2 %)

| rule | pairs selected | precision % (95 % CI) | recall % | confusable pairs selected |
|---|---|---|---|---|
| cam>=2 | 301 | 96.7 [95.7, 97.3] | 96.0 | 10 |
| cam>=3 | 283 | 97.5 [97.2, 98.6] | 91.1 | 7 |
| cam>=4 | 255 | 98.4 [98.0, 99.2] | 82.8 | 4 |
| cam>=5 | 218 | 98.2 [97.7, 99.1] | 70.6 | 4 |
| 3d>=2 | 324 | 93.2 [92.3, 94.1] | 99.7 | 22 |
| 3d>=3 | 323 | 93.2 [92.3, 94.1] | 99.3 | 22 |
| 3d>=4 | 318 | 93.1 [92.1, 94.0] | 97.7 | 22 |
| 3d>=5 | 306 | 92.8 [91.8, 93.8] | 93.7 | 22 |
| joint>=20 | 324 | 93.2 [92.3, 94.1] | 99.7 | 22 |
| joint>=30 | 322 | 93.2 [92.2, 94.1] | 99.0 | 22 |
| joint>=45 | 317 | 93.1 [92.1, 94.0] | 97.4 | 22 |
| joint>=60 | 312 | 92.9 [92.0, 93.9] | 95.7 | 22 |

Equal selection size: cam_top283 precision 97.5 [97.2, 98.6] %; 3d_top283 precision 93.3 [92.2, 94.3] %; joint_top283 precision 92.6 [91.5, 93.6] %. AUC of each measure for separating good from confusable pairs: cam_auc 0.871 [0.851, 0.918]; 3d_auc 0.376 [0.358, 0.409]; joint_auc 0.404 [0.395, 0.445]

**Quiz-bank pairs (posekiosk/app/games/data/quiz_bank.json)**

| pair | D_cam | D_3d | confusion A->B / B->A | correct A / B | reject A / B |
|---|---|---|---|---|---|
| cross_body_shoulder#left vs overhead_reach#up | 11.00 | 10.84 | 0.0 / 0.0 % | 100 / 80 % | 0 / 20 % |
| cross_body_shoulder#left vs overhead_triceps#left | 10.62 | 12.52 | 0.0 / 0.0 % | 100 / 100 % | 0 / 0 % |
| goalpost_chest_opener#open vs neck_side_tilt#left | 14.17 | 18.00 | 0.0 / 0.0 % | 100 / 97 % | 0 / 3 % |
| goalpost_chest_opener#open vs standing_side_bend#left | 11.80 | 13.21 | 0.0 / 0.0 % | 100 / 100 % | 0 / 0 % |
| goalpost_chest_opener#open vs wide_squat_shoulder_twist#press_left | 15.34 | 17.77 | 0.0 / 0.0 % | 100 / 71 % | 0 / 29 % |
| neck_side_tilt#left vs side_lunge#left | 4.65 | 5.03 | 0.0 / 0.0 % | 96 / 95 % | 4 / 5 % |
| neck_side_tilt#left vs star_stretch#star | 12.49 | 13.50 | 0.0 / 0.0 % | 98 / 100 % | 2 / 0 % |
| overhead_reach#up vs star_stretch#star | 5.61 | 5.93 | 0.0 / 0.0 % | 80 / 100 % | 20 / 0 % |

**The 15 most confused pairs**

| pair | D_cam | D_3d | joint deg | confusion A->B / B->A | rank error A->B / B->A |
|---|---|---|---|---|---|
| star_stretch#star vs wide_fold_clasp#clasp | 0.00 | 13.99 | 151 | 0.0 / 77.0 % | 0.0 / 81.0 % |
| side_lunge#wide vs wide_fold_clasp#clasp | 0.00 | 5.95 | 94 | 0.0 / 44.0 % | 0.0 / 73.5 % |
| standing_side_bend#hips vs wide_fold_clasp#clasp | 0.00 | 5.95 | 94 | 0.0 / 43.5 % | 0.0 / 73.0 % |
| neck_extension_flexion#hands vs standing_quad_stretch#left | 0.00 | 15.83 | 164 | 0.0 / 38.0 % | 0.0 / 48.5 % |
| goalpost_chest_opener#open vs standing_quad_stretch#left | 0.00 | 15.64 | 148 | 0.0 / 29.5 % | 0.0 / 46.5 % |
| goalpost_chest_opener#open vs hands_behind_back_opener#open | 2.50 | 14.54 | 147 | 0.0 / 28.0 % | 0.0 / 68.0 % |
| neck_extension_flexion#hands vs wide_fold_clasp#clasp | 1.90 | 15.84 | 165 | 0.0 / 25.5 % | 1.5 / 58.5 % |
| standing_quad_stretch#left vs standing_side_bend#hips | 0.00 | 14.26 | 140 | 24.5 / 0.0 % | 45.0 / 0.0 % |
| neck_extension_flexion#hands vs overhead_reach#up | 10.58 | 13.42 | 148 | 2.0 / 16.0 % | 9.0 / 20.5 % |
| clasp_push_forward#push vs standing_quad_stretch#left | 1.98 | 14.50 | 143 | 0.0 / 15.5 % | 0.0 / 23.5 % |
| hands_behind_back_opener#open vs neck_extension_flexion#up | 0.97 | 15.78 | 157 | 14.5 / 1.5 % | 24.0 / 5.0 % |
| standing_quad_stretch#left vs standing_side_bend#left | 3.14 | 14.26 | 165 | 13.5 / 0.0 % | 42.0 / 0.0 % |
| clasp_push_forward#push vs hands_behind_back_opener#open | 3.15 | 11.70 | 146 | 0.0 / 13.0 % | 0.0 / 19.5 % |
| side_lunge#wide vs standing_quad_stretch#left | 2.19 | 13.89 | 140 | 0.0 / 12.0 % | 0.0 / 32.0 % |
| hands_behind_back_opener#open vs standing_side_bend#hips | 2.54 | 6.17 | 94 | 11.0 / 0.0 % | 39.5 / 0.0 % |

Rejection reasons over all performances: ok 88.2 %, cannot_see 1.1 %, no_match 3.8 %, ambiguous 7.0 %
Correct identification by visitor stature: 1.10-1.40 m 87.5 %, 1.40-1.70 m 88.5 %, 1.70-1.96 m 86.0 % (Spearman stature vs per-visitor correct share -0.114); confusion 1.10-1.40 m 0.77 %, 1.40-1.70 m 0.73 %, 1.70-1.96 m 0.93 %