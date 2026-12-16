# E4/E5 verification - recomputation from the saved CSVs

## Independent recomputation from the saved raw CSVs

| claim in the record | claimed | recomputed | agrees |
|---|---|---|---|
| E4 POSEKIOSK mean rest 0.020 | 0.02 | 0.0204 | yes |
| E4 2D cosine rest 0.779 / 15 ex | 0.779 / 15 | 0.7784 / 15 | yes |
| E4 OKS-17 rest 0.593 / 15 ex / pass 35.0 % | 0.593 / 15 / 0.350 | 0.5951 / 15 / 0.3498 | **no** |
| E4 Move Mirror 18 ex, pass 99.5 % | 18 / 0.995 | 18 / 0.9766 | **no** |
| E4 moving-only counts 6 / 6 / 1 | 6 / 6 / 1 | 6 / 6 / 1 | yes |
| E4 POSEKIOSK 25/50/75 % = 0.155/0.364/0.641, MAE 0.103 | 0.155/0.364/0.641/0.103 | 0.160/0.375/0.661/0.094 | **no** |
| E4 POSEKIOSK goal pass 97.6 %, half 1.3 % | 0.976 / 0.013 | 0.9909 / 0.0143 | **no** |
| E4 nobc rest 0.028, kernel half 0.187 / MAE 0.199 | 0.028 / 0.187 / 0.199 | 0.0285 / 0.202 / 0.186 | **no** |
| E4 neck side tilt 2D cos 0.977 / POSEKIOSK 0.041 | 0.977 / 0.041 | 0.977 / 0.041 | yes |
| E5 misleading no gate / shipped / hard / withheld = 19.4 / 17.0 / 8.4 / 24.9 % | 0.194/0.170/0.084/0.249 | 0.2856/0.0963/0.1471/0.3671 | **no** |
| E5 report: 'scenarios are weighted equally in pooled figures' | equal weights | trial weights S0..S4 = [0.116, 0.419, 0.279, 0.116, 0.07]; equal-weight pooled no gate 0.268, shipped 0.109, hard 0.151 | **no** |
| E5 Table 4: '57 of those 152 ungated numbers were misleading; the other 95 were fine' | 57 of 152 | 52 of 159 (57 is of the 224) | **no** |
| E5 AUC coverage 0.765 / kp15 0.583 / kp50 0.617 | 0.765/0.583/0.617 | 0.757/0.656/0.654 | **no** |

## E5 pooled figures: trial-weighted (as in the README) vs one weight per scenario

| pooling | misleading, no gate | shipped soft gate | hard gate | withheld |
|---|---|---|---|---|
| trial-weighted (S1 = 42 %, S2 = 28 %, S0 = S3 = 12 %, S4 = 7 %) | 0.286 | 0.096 | 0.147 | 0.367 |
| equal weight per scenario | 0.268 | 0.109 | 0.151 | 0.322 |

## E5 CIs with the configuration as the resampling unit (3 progress levels share one visitor and noise)

| quantity | cluster bootstrap | trial bootstrap (record) |
|---|---|---|
| hard-gate reduction | 0.139 [0.132, 0.146] | 0.139 [0.134, 0.144] |
| misleading, no gate | 0.286 [0.278, 0.293] | [0.188, 0.200] |
| misleading, hard gate | 0.147 [0.141, 0.153] | [0.080, 0.088] |
| shipped reduction | 0.189 [0.182, 0.197] | [0.018, 0.031] |

## E5 misleading rate at a withholding budget, with two more comparators

heading check = withhold when the visitor's true heading is more than H deg from the planned facing (oracle heading; Laina / Sword-style orientation check); combined = count gate and heading check together, both thresholds swept; random = withhold a random share b of trials.

| budget b | coverage | count >= 0.15 | count >= 0.5 | heading check | count + heading | random |
|---|---|---|---|---|---|---|
| 0.1 | 0.220 (W 0.10) | 0.248 (W 0.07) | 0.238 (W 0.09) | 0.268 (W 0.09) | 0.238 (W 0.09) | 0.257 |
| 0.2 | 0.165 (W 0.19) | 0.192 (W 0.18) | 0.215 (W 0.14) | 0.247 (W 0.17) | 0.192 (W 0.18) | 0.229 |
| 0.367 | 0.100 (W 0.36) | 0.151 (W 0.29) | 0.158 (W 0.29) | 0.201 (W 0.36) | 0.147 (W 0.36) | 0.181 |
| 0.3 | 0.119 (W 0.30) | 0.151 (W 0.29) | 0.158 (W 0.29) | 0.219 (W 0.27) | 0.151 (W 0.29) | 0.200 |

## E5 AUC (ungated grade fine vs misleading), including the ideal-detector `drop` model

| trials | coverage | count >= 0.15 | count >= 0.5 | -|heading offset| |
|---|---|---|---|---|
| all S0-S4 | 0.757 [0.748, 0.764] | 0.656 [0.647, 0.665] | 0.654 [0.646, 0.662] | 0.462 [0.452, 0.471] |
| S1 | 0.695 [0.683, 0.710] | 0.538 [0.523, 0.553] | 0.548 [0.531, 0.564] | 0.534 [0.518, 0.549] |
| all, drop model only | 0.830 [0.818, 0.842] | 0.685 [0.668, 0.700] | 0.687 [0.668, 0.702] | 0.463 [0.445, 0.480] |
| S1, drop model only | 0.832 [0.809, 0.856] | 0.644 [0.616, 0.669] | 0.644 [0.616, 0.669] | 0.547 [0.520, 0.575] |

## E5 Table 4 corrected

S1 closures 1211; no landmark of a moving segment hidden 224; of these, all 17 keypoints detected 159. Misleading ungated grades: 74 of the 224, but only **52 of the 159** (the record says 57 of 152).

## E5 instruction success by compiled facing (1 round / within 3 rounds)

| closures | as cued | turn only | step only | stay |
|---|---|---|---|---|
| S1_turned|frontal facing | 0.80 / 0.86 (n 620) | 0.85 / 0.85 (n 620) | 0.10 / 0.17 (n 620) | 0.06 / 0.09 (n 620) |
| S1_turned|non-frontal facing | 0.78 / 0.84 (n 591) | 0.83 / 0.83 (n 591) | 0.10 / 0.23 (n 591) | 0.05 / 0.11 (n 591) |
| S3_truncation|frontal facing | 0.54 / 0.90 (n 420) | 0.13 / 0.13 (n 420) | 0.55 / 0.90 (n 420) | 0.02 / 0.05 (n 420) |
| S3_truncation|non-frontal facing | 0.62 / 0.82 (n 292) | 0.13 / 0.13 (n 292) | 0.58 / 0.80 (n 292) | 0.05 / 0.11 (n 292) |

