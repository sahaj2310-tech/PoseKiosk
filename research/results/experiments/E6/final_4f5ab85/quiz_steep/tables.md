Camera `steep` (2.20 m, 28 deg): 26 key poses, 325 pairs, 100 synthetic visitors per pair (each performs both poses), 1000 bootstrap replicates over visitors.

**Rank correlation between the compile-time measure (pair minimum) and measured confusion (pair, worse direction)**

| predictor | Spearman vs confusion (accepted as rival) | vs rank error | vs margin | Kendall vs confusion | Spearman, directed pairs vs rank error |
|---|---|---|---|---|---|
| D_cam (compiler, observable, this camera) | -0.457 [-0.465, -0.392] | -0.419 [-0.455, -0.369] | 0.494 [0.481, 0.503] | -0.368 | -0.299 |
| D_3d (same, view-independent excursion) | 0.127 [0.096, 0.150] | 0.067 [0.038, 0.109] | 0.111 [0.099, 0.122] | 0.101 | 0.073 |
| max joint-angle difference | 0.106 [0.064, 0.124] | 0.075 [0.046, 0.102] | 0.050 [0.042, 0.059] | 0.084 | 0.055 |

**Pair selection: precision = share of selected pairs with confusion <=0.01 in both directions** (base rate 87.7 %)

| rule | pairs selected | precision % (95 % CI) | recall % | confusable pairs selected |
|---|---|---|---|---|
| cam>=2 | 302 | 91.7 [89.7, 93.4] | 97.2 | 25 |
| cam>=3 | 275 | 95.3 [93.5, 96.4] | 91.9 | 13 |
| cam>=4 | 243 | 95.5 [94.2, 96.7] | 81.4 | 11 |
| cam>=5 | 210 | 96.7 [95.2, 97.6] | 71.2 | 7 |
| 3d>=2 | 324 | 87.7 [85.8, 89.8] | 99.6 | 40 |
| 3d>=3 | 323 | 87.6 [85.8, 89.8] | 99.3 | 40 |
| 3d>=4 | 318 | 87.4 [85.5, 89.6] | 97.5 | 40 |
| 3d>=5 | 306 | 87.3 [85.3, 89.5] | 93.7 | 39 |
| joint>=20 | 324 | 87.7 [85.8, 89.8] | 99.6 | 40 |
| joint>=30 | 322 | 87.6 [85.7, 89.8] | 98.9 | 40 |
| joint>=45 | 317 | 87.7 [85.8, 89.9] | 97.5 | 39 |
| joint>=60 | 312 | 87.5 [85.6, 89.7] | 95.8 | 39 |

Equal selection size: cam_top275 precision 95.3 [93.5, 96.4] %; 3d_top275 precision 86.9 [84.7, 89.5] %; joint_top275 precision 86.9 [84.7, 89.5] %. AUC of each measure for separating good from confusable pairs: cam_auc 0.859 [0.817, 0.881]; 3d_auc 0.383 [0.361, 0.430]; joint_auc 0.428 [0.387, 0.464]

**Pair selection: precision = share of selected pairs with confusion <=0.02 in both directions** (base rate 89.5 %)

| rule | pairs selected | precision % (95 % CI) | recall % | confusable pairs selected |
|---|---|---|---|---|
| cam>=2 | 302 | 93.0 [91.7, 94.7] | 96.6 | 21 |
| cam>=3 | 275 | 96.0 [94.9, 97.1] | 90.7 | 11 |
| cam>=4 | 243 | 96.3 [95.5, 97.5] | 80.4 | 9 |
| cam>=5 | 210 | 96.7 [96.2, 98.1] | 69.8 | 7 |
| 3d>=2 | 324 | 89.5 [88.0, 91.7] | 99.7 | 34 |
| 3d>=3 | 323 | 89.5 [87.9, 91.6] | 99.3 | 34 |
| 3d>=4 | 318 | 89.3 [87.7, 91.5] | 97.6 | 34 |
| 3d>=5 | 306 | 89.2 [87.3, 91.2] | 93.8 | 33 |
| joint>=20 | 324 | 89.5 [88.0, 91.7] | 99.7 | 34 |
| joint>=30 | 322 | 89.4 [87.9, 91.6] | 99.0 | 34 |
| joint>=45 | 317 | 89.6 [87.7, 91.5] | 97.6 | 33 |
| joint>=60 | 312 | 89.4 [87.5, 91.3] | 95.9 | 33 |

Equal selection size: cam_top275 precision 96.0 [94.9, 97.1] %; 3d_top275 precision 89.1 [87.3, 91.3] %; joint_top275 precision 89.1 [86.9, 91.3] %. AUC of each measure for separating good from confusable pairs: cam_auc 0.844 [0.817, 0.887]; 3d_auc 0.392 [0.348, 0.432]; joint_auc 0.435 [0.380, 0.464]

**Pair selection: precision = share of selected pairs with confusion <=0.05 in both directions** (base rate 93.8 %)

| rule | pairs selected | precision % (95 % CI) | recall % | confusable pairs selected |
|---|---|---|---|---|
| cam>=2 | 302 | 96.7 [95.0, 97.7] | 95.7 | 10 |
| cam>=3 | 275 | 97.8 [96.7, 98.2] | 88.2 | 6 |
| cam>=4 | 243 | 98.4 [97.1, 98.8] | 78.4 | 4 |
| cam>=5 | 210 | 98.6 [97.6, 99.0] | 67.9 | 3 |
| 3d>=2 | 324 | 93.8 [92.0, 94.8] | 99.7 | 20 |
| 3d>=3 | 323 | 93.8 [92.0, 94.7] | 99.3 | 20 |
| 3d>=4 | 318 | 93.7 [91.8, 94.7] | 97.7 | 20 |
| 3d>=5 | 306 | 93.5 [91.5, 94.4] | 93.8 | 20 |
| joint>=20 | 324 | 93.8 [92.0, 94.8] | 99.7 | 20 |
| joint>=30 | 322 | 93.8 [91.9, 94.7] | 99.0 | 20 |
| joint>=45 | 317 | 93.7 [91.8, 94.6] | 97.4 | 20 |
| joint>=60 | 312 | 93.6 [91.7, 94.6] | 95.7 | 20 |

Equal selection size: cam_top275 precision 97.8 [96.7, 98.2] %; 3d_top275 precision 93.5 [91.6, 94.5] %; joint_top275 precision 93.1 [90.9, 93.8] %. AUC of each measure for separating good from confusable pairs: cam_auc 0.867 [0.816, 0.904]; 3d_auc 0.357 [0.335, 0.429]; joint_auc 0.382 [0.349, 0.447]

**Quiz-bank pairs (posekiosk/app/games/data/quiz_bank.json)**

| pair | D_cam | D_3d | confusion A->B / B->A | correct A / B | reject A / B |
|---|---|---|---|---|---|
| cross_body_shoulder#left vs overhead_reach#up | 10.95 | 10.84 | 0.0 / 0.0 % | 100 / 70 % | 0 / 30 % |
| cross_body_shoulder#left vs overhead_triceps#left | 10.54 | 12.52 | 0.0 / 0.0 % | 100 / 100 % | 0 / 0 % |
| goalpost_chest_opener#open vs neck_side_tilt#left | 13.04 | 18.00 | 0.0 / 0.0 % | 100 / 100 % | 0 / 0 % |
| goalpost_chest_opener#open vs standing_side_bend#left | 11.69 | 13.21 | 0.0 / 0.0 % | 100 / 100 % | 0 / 0 % |
| goalpost_chest_opener#open vs wide_squat_shoulder_twist#press_left | 14.11 | 17.77 | 0.0 / 0.0 % | 100 / 91 % | 0 / 9 % |
| neck_side_tilt#left vs side_lunge#left | 4.71 | 5.03 | 0.0 / 0.0 % | 99 / 98 % | 1 / 2 % |
| neck_side_tilt#left vs star_stretch#star | 12.15 | 13.50 | 0.0 / 0.0 % | 100 / 100 % | 0 / 0 % |
| overhead_reach#up vs star_stretch#star | 5.69 | 5.93 | 0.0 / 0.0 % | 71 / 100 % | 29 / 0 % |

**The 15 most confused pairs**

| pair | D_cam | D_3d | joint deg | confusion A->B / B->A | rank error A->B / B->A |
|---|---|---|---|---|---|
| star_stretch#star vs wide_fold_clasp#clasp | 0.00 | 13.99 | 151 | 0.0 / 77.0 % | 0.0 / 81.0 % |
| neck_extension_flexion#hands vs standing_quad_stretch#left | 0.00 | 15.83 | 164 | 0.0 / 41.0 % | 0.0 / 47.0 % |
| side_lunge#wide vs wide_fold_clasp#clasp | 0.00 | 5.95 | 94 | 0.0 / 37.0 % | 0.0 / 74.0 % |
| standing_side_bend#hips vs wide_fold_clasp#clasp | 0.00 | 5.95 | 94 | 0.0 / 36.0 % | 0.0 / 74.0 % |
| goalpost_chest_opener#open vs standing_quad_stretch#left | 0.00 | 15.64 | 148 | 0.0 / 30.0 % | 0.0 / 44.0 % |
| neck_extension_flexion#hands vs wide_fold_clasp#clasp | 1.88 | 15.84 | 165 | 0.0 / 28.0 % | 1.0 / 61.0 % |
| neck_extension_flexion#hands vs overhead_reach#up | 9.88 | 13.42 | 148 | 6.0 / 27.0 % | 18.0 / 31.0 % |
| clasp_push_forward#push vs hands_behind_back_opener#open | 4.04 | 11.70 | 146 | 0.0 / 26.0 % | 0.0 / 30.0 % |
| clasp_push_forward#push vs standing_quad_stretch#left | 1.91 | 14.50 | 143 | 0.0 / 25.0 % | 0.0 / 32.0 % |
| goalpost_chest_opener#open vs hands_behind_back_opener#open | 2.28 | 14.54 | 147 | 0.0 / 25.0 % | 0.0 / 70.0 % |
| hands_behind_back_opener#open vs neck_extension_flexion#up | 0.42 | 15.78 | 157 | 20.0 / 1.0 % | 28.0 / 2.0 % |
| standing_quad_stretch#left vs standing_side_bend#hips | 0.00 | 14.26 | 140 | 16.0 / 0.0 % | 36.0 / 0.0 % |
| hands_behind_back_opener#bow vs neck_extension_flexion#down | 6.62 | 14.58 | 146 | 14.0 / 0.0 % | 36.0 / 0.0 % |
| cross_body_shoulder#left vs standing_quad_stretch#left | 3.60 | 14.50 | 140 | 0.0 / 10.0 % | 0.0 / 38.0 % |
| standing_quad_stretch#left vs standing_side_bend#left | 3.12 | 14.26 | 165 | 9.0 / 0.0 % | 37.0 / 0.0 % |

Rejection reasons over all performances: ok 88.4 %, cannot_see 1.5 %, no_match 3.6 %, ambiguous 6.6 %
Correct identification by visitor stature: 1.10-1.40 m 88.8 %, 1.40-1.70 m 88.8 %, 1.70-1.96 m 85.2 % (Spearman stature vs per-visitor correct share -0.370); confusion 1.10-1.40 m 0.61 %, 1.40-1.70 m 0.72 %, 1.70-1.96 m 1.16 %