# E6 verification: target fully in frame (oof_target == 0)

## `replica`: 2900 in-frame trials, 625 visitors

| score | AUC all wrong (95 % CI) | correct pass | FP any wrong | partial pass |
|---|---|---|---|---|
| posekiosk_P | 1.000 [1.000, 1.000] | 100.0 [100.0, 100.0] | 1.0 [0.6, 1.5] | 0.0 [0.0, 0.0] |
| kp_angle_est | 0.999 [0.997, 1.000] (POSEKIOSK-P minus this: [+0.000, +0.003]) | 97.8 [96.4, 99.0] | 0.7 [0.3, 1.1] | 0.0 [0.0, 0.0] |
| kp_angle_ortho | 0.996 [0.994, 0.998] (POSEKIOSK-P minus this: [+0.002, +0.006]) | 96.9 [95.4, 98.3] | 2.6 [1.8, 3.3] | 6.5 [4.7, 8.6] |
| kp_mean | 0.989 [0.987, 0.992] (POSEKIOSK-P minus this: [+0.008, +0.013]) | 96.2 [94.6, 97.7] | 7.6 [6.5, 8.8] | 0.0 [0.0, 0.0] |
| iou_body | 0.884 [0.872, 0.896] (POSEKIOSK-P minus this: [+0.104, +0.128]) | 90.5 [88.1, 92.9] | 26.8 [24.9, 28.7] | 34.3 [30.3, 38.1] |

## `newseed`: 1843 in-frame trials, 393 visitors

| score | AUC all wrong (95 % CI) | correct pass | FP any wrong | partial pass |
|---|---|---|---|---|
| posekiosk_P | 1.000 [1.000, 1.000] | 100.0 [100.0, 100.0] | 1.0 [0.5, 1.6] | 0.0 [0.0, 0.0] |
| kp_angle_est | 1.000 [1.000, 1.000] (POSEKIOSK-P minus this: [+0.000, +0.000]) | 99.5 [98.6, 100.0] | 0.5 [0.1, 0.9] | 0.0 [0.0, 0.0] |
| kp_angle_ortho | 0.999 [0.998, 1.000] (POSEKIOSK-P minus this: [+0.000, +0.002]) | 98.9 [97.8, 99.7] | 3.2 [2.2, 4.1] | 6.4 [4.3, 9.0] |
| kp_mean | 0.993 [0.990, 0.996] (POSEKIOSK-P minus this: [+0.004, +0.010]) | 97.0 [95.1, 98.6] | 6.1 [4.8, 7.5] | 0.0 [0.0, 0.0] |
| iou_body | 0.898 [0.882, 0.914] (POSEKIOSK-P minus this: [+0.086, +0.118]) | 90.2 [87.2, 93.2] | 26.2 [23.8, 28.7] | 29.5 [25.3, 34.2] |

## `under2x`: 1864 in-frame trials, 403 visitors

| score | AUC all wrong (95 % CI) | correct pass | FP any wrong | partial pass |
|---|---|---|---|---|
| posekiosk_P | 1.000 [1.000, 1.000] | 94.1 [91.5, 96.2] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| kp_angle_est | 0.997 [0.995, 0.999] (POSEKIOSK-P minus this: [+0.001, +0.005]) | 92.2 [89.4, 94.7] | 0.2 [0.0, 0.4] | 0.0 [0.0, 0.0] |
| kp_angle_ortho | 0.994 [0.990, 0.997] (POSEKIOSK-P minus this: [+0.003, +0.010]) | 94.9 [92.5, 97.1] | 2.2 [1.4, 3.1] | 4.4 [2.4, 6.6] |
| kp_mean | 0.990 [0.986, 0.993] (POSEKIOSK-P minus this: [+0.007, +0.014]) | 93.9 [91.2, 96.2] | 5.9 [4.6, 7.2] | 0.0 [0.0, 0.0] |
| iou_body | 0.882 [0.868, 0.897] (POSEKIOSK-P minus this: [+0.103, +0.132]) | 89.8 [86.5, 92.7] | 27.6 [25.3, 30.1] | 35.8 [31.3, 41.0] |

## `bias`: 1864 in-frame trials, 403 visitors

| score | AUC all wrong (95 % CI) | correct pass | FP any wrong | partial pass |
|---|---|---|---|---|
| posekiosk_P | 1.000 [1.000, 1.000] | 100.0 [100.0, 100.0] | 0.3 [0.0, 0.6] | 0.0 [0.0, 0.0] |
| kp_angle_est | 0.997 [0.996, 0.999] (POSEKIOSK-P minus this: [+0.001, +0.004]) | 95.7 [93.6, 97.6] | 0.4 [0.1, 0.9] | 0.0 [0.0, 0.0] |
| kp_angle_ortho | 0.994 [0.990, 0.997] (POSEKIOSK-P minus this: [+0.003, +0.010]) | 95.7 [93.5, 97.6] | 2.6 [1.7, 3.6] | 5.0 [2.8, 7.4] |
| kp_mean | 0.989 [0.985, 0.993] (POSEKIOSK-P minus this: [+0.007, +0.015]) | 94.9 [92.6, 96.9] | 6.7 [5.4, 8.1] | 0.0 [0.0, 0.0] |
| iou_body | 0.882 [0.868, 0.897] (POSEKIOSK-P minus this: [+0.103, +0.132]) | 89.8 [86.5, 92.7] | 27.6 [25.3, 30.1] | 35.8 [31.3, 41.0] |

## `halluc`: 1864 in-frame trials, 403 visitors

| score | AUC all wrong (95 % CI) | correct pass | FP any wrong | partial pass |
|---|---|---|---|---|
| posekiosk_P | 1.000 [1.000, 1.000] | 97.3 [95.7, 98.7] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| kp_angle_est | 0.996 [0.993, 0.998] (POSEKIOSK-P minus this: [+0.002, +0.007]) | 95.2 [93.0, 97.1] | 0.7 [0.3, 1.3] | 0.0 [0.0, 0.0] |
| kp_angle_ortho | 0.994 [0.991, 0.997] (POSEKIOSK-P minus this: [+0.003, +0.009]) | 95.7 [93.6, 97.6] | 2.8 [1.8, 3.7] | 5.8 [3.4, 8.2] |
| kp_mean | 0.988 [0.984, 0.992] (POSEKIOSK-P minus this: [+0.008, +0.015]) | 92.0 [89.2, 94.6] | 4.8 [3.6, 5.9] | 0.0 [0.0, 0.0] |
| iou_body | 0.882 [0.868, 0.897] (POSEKIOSK-P minus this: [+0.103, +0.132]) | 89.8 [86.5, 92.7] | 27.6 [25.3, 30.1] | 35.8 [31.3, 41.0] |

Baseline decisions use the pooled thresholds tuned on the replica run (all trials); POSEKIOSK uses its product pass mark.