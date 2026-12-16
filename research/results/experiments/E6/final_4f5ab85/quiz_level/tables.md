Camera `level` (1.00 m, 0 deg): 26 key poses, 325 pairs, 200 synthetic visitors per pair (each performs both poses), 1000 bootstrap replicates over visitors.

**Rank correlation between the compile-time measure (pair minimum) and measured confusion (pair, worse direction)**

| predictor | Spearman vs confusion (accepted as rival) | vs rank error | vs margin | Kendall vs confusion | Spearman, directed pairs vs rank error |
|---|---|---|---|---|---|
| D_cam (compiler, observable, this camera) | -0.346 [-0.363, -0.310] | -0.430 [-0.436, -0.373] | 0.520 [0.513, 0.525] | -0.281 | -0.266 |
| D_3d (same, view-independent excursion) | 0.044 [0.020, 0.090] | -0.038 [-0.056, 0.029] | 0.126 [0.119, 0.132] | 0.036 | -0.010 |
| max joint-angle difference | 0.078 [0.057, 0.108] | 0.011 [-0.007, 0.068] | 0.048 [0.042, 0.053] | 0.062 | -0.001 |

**Pair selection: precision = share of selected pairs with confusion <=0.01 in both directions** (base rate 90.2 %)

| rule | pairs selected | precision % (95 % CI) | recall % | confusable pairs selected |
|---|---|---|---|---|
| cam>=2 | 307 | 92.5 [90.6, 93.5] | 96.9 | 23 |
| cam>=3 | 288 | 95.1 [92.7, 95.8] | 93.5 | 14 |
| cam>=4 | 267 | 96.3 [94.7, 97.0] | 87.7 | 10 |
| cam>=5 | 228 | 96.1 [94.3, 96.9] | 74.7 | 9 |
| 3d>=2 | 324 | 90.1 [88.3, 91.0] | 99.7 | 32 |
| 3d>=3 | 323 | 90.1 [88.2, 91.0] | 99.3 | 32 |
| 3d>=4 | 318 | 89.9 [88.1, 90.9] | 97.6 | 32 |
| 3d>=5 | 306 | 89.5 [88.2, 90.5] | 93.5 | 32 |
| joint>=20 | 324 | 90.1 [88.3, 91.0] | 99.7 | 32 |
| joint>=30 | 322 | 90.1 [88.2, 91.0] | 99.0 | 32 |
| joint>=45 | 317 | 89.9 [88.6, 90.9] | 97.3 | 32 |
| joint>=60 | 312 | 89.7 [88.5, 91.0] | 95.6 | 32 |

Equal selection size: cam_top288 precision 95.1 [92.7, 95.8] %; 3d_top288 precision 90.3 [88.9, 91.3] %; joint_top288 precision 88.9 [87.5, 90.3] %. AUC of each measure for separating good from confusable pairs: cam_auc 0.800 [0.761, 0.824]; 3d_auc 0.398 [0.370, 0.459]; joint_auc 0.381 [0.363, 0.444]

**Pair selection: precision = share of selected pairs with confusion <=0.02 in both directions** (base rate 91.7 %)

| rule | pairs selected | precision % (95 % CI) | recall % | confusable pairs selected |
|---|---|---|---|---|
| cam>=2 | 307 | 94.1 [93.2, 95.1] | 97.0 | 18 |
| cam>=3 | 288 | 96.2 [95.1, 97.2] | 93.0 | 11 |
| cam>=4 | 267 | 97.0 [96.2, 98.1] | 86.9 | 8 |
| cam>=5 | 228 | 96.9 [96.0, 97.8] | 74.2 | 7 |
| 3d>=2 | 324 | 91.7 [90.7, 92.6] | 99.7 | 27 |
| 3d>=3 | 323 | 91.6 [90.7, 92.6] | 99.3 | 27 |
| 3d>=4 | 318 | 91.5 [90.6, 92.5] | 97.7 | 27 |
| 3d>=5 | 306 | 91.2 [90.2, 92.2] | 93.6 | 27 |
| joint>=20 | 324 | 91.7 [90.7, 92.6] | 99.7 | 27 |
| joint>=30 | 322 | 91.6 [90.7, 92.5] | 99.0 | 27 |
| joint>=45 | 317 | 91.5 [90.5, 92.4] | 97.3 | 27 |
| joint>=60 | 312 | 91.3 [90.4, 92.3] | 95.6 | 27 |

Equal selection size: cam_top288 precision 96.2 [95.1, 97.2] %; 3d_top288 precision 91.7 [90.6, 93.1] %; joint_top288 precision 90.6 [89.6, 91.7] %. AUC of each measure for separating good from confusable pairs: cam_auc 0.807 [0.769, 0.839]; 3d_auc 0.373 [0.351, 0.415]; joint_auc 0.366 [0.347, 0.407]

**Pair selection: precision = share of selected pairs with confusion <=0.05 in both directions** (base rate 95.1 %)

| rule | pairs selected | precision % (95 % CI) | recall % | confusable pairs selected |
|---|---|---|---|---|
| cam>=2 | 307 | 97.1 [95.8, 97.7] | 96.4 | 9 |
| cam>=3 | 288 | 98.6 [97.2, 99.0] | 91.9 | 4 |
| cam>=4 | 267 | 98.9 [97.8, 99.3] | 85.4 | 3 |
| cam>=5 | 228 | 98.7 [97.8, 99.1] | 72.8 | 3 |
| 3d>=2 | 324 | 95.1 [93.5, 95.4] | 99.7 | 16 |
| 3d>=3 | 323 | 95.0 [93.5, 95.4] | 99.4 | 16 |
| 3d>=4 | 318 | 95.0 [93.4, 95.3] | 97.7 | 16 |
| 3d>=5 | 306 | 94.8 [93.1, 95.1] | 93.9 | 16 |
| joint>=20 | 324 | 95.1 [93.5, 95.4] | 99.7 | 16 |
| joint>=30 | 322 | 95.0 [93.5, 95.3] | 99.0 | 16 |
| joint>=45 | 317 | 95.0 [93.4, 95.3] | 97.4 | 16 |
| joint>=60 | 312 | 94.9 [93.3, 95.2] | 95.8 | 16 |

Equal selection size: cam_top288 precision 98.6 [97.2, 99.0] %; 3d_top288 precision 95.5 [93.8, 95.8] %; joint_top288 precision 94.4 [92.7, 94.8] %. AUC of each measure for separating good from confusable pairs: cam_auc 0.832 [0.790, 0.883]; 3d_auc 0.374 [0.330, 0.390]; joint_auc 0.386 [0.343, 0.399]

**Quiz-bank pairs (posekiosk/app/games/data/quiz_bank.json)**

| pair | D_cam | D_3d | confusion A->B / B->A | correct A / B | reject A / B |
|---|---|---|---|---|---|
| cross_body_shoulder#left vs overhead_reach#up | 6.35 | 10.84 | 0.0 / 0.0 % | 100 / 94 % | 0 / 6 % |
| cross_body_shoulder#left vs overhead_triceps#left | 6.63 | 12.52 | 0.0 / 0.0 % | 100 / 100 % | 0 / 0 % |
| goalpost_chest_opener#open vs neck_side_tilt#left | 15.06 | 18.00 | 0.0 / 0.0 % | 100 / 99 % | 0 / 1 % |
| goalpost_chest_opener#open vs standing_side_bend#left | 12.33 | 13.21 | 0.0 / 0.0 % | 100 / 100 % | 0 / 0 % |
| goalpost_chest_opener#open vs wide_squat_shoulder_twist#press_left | 13.74 | 17.77 | 0.0 / 0.0 % | 100 / 68 % | 0 / 32 % |
| neck_side_tilt#left vs side_lunge#left | 4.03 | 5.03 | 0.0 / 0.0 % | 98 / 92 % | 2 / 8 % |
| neck_side_tilt#left vs star_stretch#star | 12.91 | 13.50 | 0.0 / 0.0 % | 99 / 100 % | 1 / 0 % |
| overhead_reach#up vs star_stretch#star | 5.58 | 5.93 | 0.0 / 0.0 % | 94 / 100 % | 6 / 0 % |

**The 15 most confused pairs**

| pair | D_cam | D_3d | joint deg | confusion A->B / B->A | rank error A->B / B->A |
|---|---|---|---|---|---|
| star_stretch#star vs wide_fold_clasp#clasp | 0.00 | 13.99 | 151 | 0.0 / 73.5 % | 0.0 / 79.0 % |
| neck_extension_flexion#hands vs standing_quad_stretch#left | 0.00 | 15.83 | 164 | 0.0 / 47.5 % | 0.0 / 61.0 % |
| goalpost_chest_opener#open vs standing_quad_stretch#left | 0.00 | 15.64 | 148 | 0.0 / 37.5 % | 0.0 / 57.5 % |
| side_lunge#wide vs wide_fold_clasp#clasp | 0.00 | 5.95 | 94 | 0.0 / 36.5 % | 0.0 / 64.5 % |
| standing_side_bend#hips vs wide_fold_clasp#clasp | 0.00 | 5.95 | 94 | 0.0 / 35.5 % | 0.0 / 63.5 % |
| hands_behind_back_opener#open vs neck_extension_flexion#up | 2.14 | 15.78 | 157 | 25.0 / 3.0 % | 36.0 / 9.0 % |
| standing_quad_stretch#left vs standing_side_bend#hips | 0.00 | 14.26 | 140 | 23.5 / 0.0 % | 48.0 / 0.0 % |
| neck_extension_flexion#hands vs wide_fold_clasp#clasp | 1.95 | 15.84 | 165 | 1.0 / 20.0 % | 8.5 / 51.0 % |
| side_lunge#wide vs standing_quad_stretch#left | 2.32 | 13.89 | 140 | 0.0 / 13.0 % | 0.0 / 34.5 % |
| standing_quad_stretch#left vs standing_side_bend#left | 3.10 | 14.26 | 165 | 13.0 / 0.0 % | 45.5 / 0.0 % |
| goalpost_chest_opener#open vs hands_behind_back_opener#open | 2.05 | 14.54 | 147 | 0.0 / 11.5 % | 0.0 / 49.0 % |
| neck_extension_flexion#hands vs overhead_reach#up | 12.67 | 13.42 | 148 | 11.5 / 6.5 % | 26.0 / 7.5 % |
| hands_behind_back_opener#bow vs neck_extension_flexion#down | 11.92 | 14.58 | 146 | 8.5 / 0.5 % | 24.0 / 3.5 % |
| hands_behind_back_opener#open vs neck_extension_flexion#hands | 2.05 | 15.78 | 157 | 7.0 / 1.5 % | 10.0 / 8.0 % |
| neck_extension_flexion#up vs overhead_reach#up | 12.67 | 13.42 | 148 | 7.0 / 0.0 % | 16.5 / 0.5 % |

Rejection reasons over all performances: ok 87.0 %, cannot_see 0.7 %, no_match 4.3 %, ambiguous 8.0 %
Correct identification by visitor stature: 1.10-1.40 m 87.0 %, 1.40-1.70 m 86.3 %, 1.70-1.96 m 85.6 % (Spearman stature vs per-visitor correct share -0.134); confusion 1.10-1.40 m 0.66 %, 1.40-1.70 m 0.67 %, 1.70-1.96 m 0.77 %