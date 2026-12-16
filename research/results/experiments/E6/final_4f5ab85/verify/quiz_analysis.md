# E6 verification: quiz comparators and discordant pairs (2026-11-15 22:35:02)

## kiosk: 325 pairs, 37 confusable at 1 %, base rate 88.6 %; equal-size selection n = 283

| measure | Spearman vs confusion | vs rank error | vs margin | AUC good vs confusable | precision of top-n | without quad stretch: Spearman / AUC | two-way 95 % Spearman | two-way 95 % AUC | D_cam minus this (two-way 95 %): Spearman / AUC | Spearman with D_cam |
|---|---|---|---|---|---|---|---|---|---|---|
| D_cam | -0.421 | -0.426 | +0.515 | 0.855 | 94.3 % | -0.312 / 0.800 | [-0.621, -0.117] | [0.609, 0.964] | - | +1.000 |
| D_3d | +0.064 | +0.004 | +0.118 | 0.390 | 88.3 % | -0.030 / 0.453 | [-0.172, +0.274] | [0.253, 0.633] | [-0.840, -0.063] / [+0.098, +0.672] | +0.498 |
| joint | +0.085 | +0.022 | +0.050 | 0.388 | 88.0 % | +0.029 / 0.414 | - | - | - | +0.326 |
| n2d_mean | -0.326 | -0.365 | +0.407 | 0.720 | 90.5 % | -0.300 / 0.733 | [-0.466, -0.143] | [0.609, 0.897] | [-0.331, +0.187] / [-0.220, +0.275] | +0.452 |
| n2d_max | -0.151 | -0.221 | +0.282 | 0.555 | 89.0 % | -0.218 / 0.628 | [-0.336, +0.062] | [0.416, 0.805] | [-0.624, +0.108] / [-0.129, +0.494] | +0.623 |
| n2d_vis_max | -0.451 | -0.458 | +0.522 | 0.872 | 94.7 % | -0.355 / 0.834 | [-0.623, -0.203] | [0.708, 0.964] | [-0.060, +0.139] / [-0.145, +0.044] | +0.855 |
| a2d_max | +0.013 | -0.063 | +0.062 | 0.457 | 88.0 % | -0.091 / 0.558 | [-0.221, +0.260] | [0.271, 0.723] | [-0.800, -0.061] / [+0.049, +0.636] | +0.467 |
| pose_omega0 | -0.302 | -0.303 | +0.392 | 0.795 | 94.0 % | -0.179 / 0.725 | [-0.550, +0.029] | [0.453, 0.925] | [-0.327, +0.052] / [-0.055, +0.287] | +0.429 |
| pose_dist0 | -0.238 | -0.270 | +0.317 | 0.738 | 91.5 % | -0.093 / 0.634 | [-0.508, +0.198] | [0.254, 0.918] | [-0.468, +0.033] / [-0.005, +0.399] | +0.419 |

Per-pose filter (both poses distinguishable from neutral from the front, pose_dist0 >= 3): keeps 231 pairs (8 confusable, base rate 96.5 %), removes 94 pairs (29 confusable). Within the kept pairs, D_cam >= 3 precision 96.5 %; D_cam: Spearman -0.171, AUC 0.610; D_3d: Spearman -0.075, AUC 0.451; n2d_max: Spearman -0.245, AUC 0.733; n2d_vis_max: Spearman -0.241, AUC 0.737; a2d_max: Spearman -0.040, AUC 0.511

## steep: 325 pairs, 40 confusable at 1 %, base rate 87.7 %; equal-size selection n = 275

| measure | Spearman vs confusion | vs rank error | vs margin | AUC good vs confusable | precision of top-n | without quad stretch: Spearman / AUC | two-way 95 % Spearman | two-way 95 % AUC | D_cam minus this (two-way 95 %): Spearman / AUC | Spearman with D_cam |
|---|---|---|---|---|---|---|---|---|---|---|
| D_cam | -0.457 | -0.419 | +0.494 | 0.859 | 95.3 % | -0.343 / 0.802 | [-0.638, -0.115] | [0.611, 0.955] | - | +1.000 |
| D_3d | +0.127 | +0.067 | +0.111 | 0.383 | 86.9 % | +0.034 / 0.456 | [-0.113, +0.325] | [0.237, 0.623] | [-0.886, -0.122] / [+0.135, +0.650] | +0.454 |
| joint | +0.106 | +0.075 | +0.050 | 0.428 | 86.9 % | +0.050 / 0.476 | - | - | - | +0.297 |
| n2d_mean | -0.311 | -0.266 | +0.425 | 0.758 | 90.9 % | -0.264 / 0.766 | [-0.447, -0.075] | [0.553, 0.896] | [-0.347, +0.109] / [-0.142, +0.270] | +0.477 |
| n2d_max | -0.130 | -0.104 | +0.285 | 0.599 | 88.7 % | -0.192 / 0.689 | [-0.311, +0.074] | [0.422, 0.835] | [-0.624, +0.050] / [-0.077, +0.482] | +0.663 |
| n2d_vis_max | -0.473 | -0.402 | +0.509 | 0.881 | 95.3 % | -0.364 / 0.842 | [-0.640, -0.114] | [0.635, 0.968] | [-0.076, +0.112] / [-0.106, +0.059] | +0.864 |
| a2d_max | +0.030 | +0.058 | +0.062 | 0.471 | 86.9 % | -0.093 / 0.594 | [-0.230, +0.287] | [0.264, 0.716] | [-0.857, -0.050] / [+0.040, +0.636] | +0.485 |
| pose_omega0 | -0.315 | -0.305 | +0.294 | 0.770 | 91.3 % | -0.171 / 0.667 | [-0.546, +0.077] | [0.397, 0.910] | [-0.336, +0.026] / [-0.039, +0.355] | +0.429 |
| pose_dist0 | -0.277 | -0.292 | +0.354 | 0.742 | 91.3 % | -0.118 / 0.620 | [-0.525, +0.158] | [0.283, 0.907] | [-0.395, -0.010] / [-0.011, +0.407] | +0.424 |

Per-pose filter (both poses distinguishable from neutral from the front, pose_dist0 >= 3): keeps 210 pairs (10 confusable, base rate 95.2 %), removes 115 pairs (30 confusable). Within the kept pairs, D_cam >= 3 precision 96.1 %; D_cam: Spearman -0.160, AUC 0.707; D_3d: Spearman +0.033, AUC 0.476; n2d_max: Spearman -0.187, AUC 0.796; n2d_vis_max: Spearman -0.186, AUC 0.785; a2d_max: Spearman -0.018, AUC 0.633

## level: 325 pairs, 32 confusable at 1 %, base rate 90.2 %; equal-size selection n = 288

| measure | Spearman vs confusion | vs rank error | vs margin | AUC good vs confusable | precision of top-n | without quad stretch: Spearman / AUC | two-way 95 % Spearman | two-way 95 % AUC | D_cam minus this (two-way 95 %): Spearman / AUC | Spearman with D_cam |
|---|---|---|---|---|---|---|---|---|---|---|
| D_cam | -0.346 | -0.430 | +0.520 | 0.800 | 95.1 % | -0.267 / 0.738 | [-0.550, -0.062] | [0.482, 0.961] | - | +1.000 |
| D_3d | +0.044 | -0.038 | +0.126 | 0.398 | 90.3 % | -0.012 / 0.454 | [-0.166, +0.241] | [0.249, 0.633] | [-0.727, -0.027] / [+0.015, +0.647] | +0.561 |
| joint | +0.078 | +0.011 | +0.048 | 0.381 | 88.9 % | +0.034 / 0.415 | - | - | - | +0.393 |
| n2d_mean | -0.280 | -0.274 | +0.392 | 0.743 | 91.7 % | -0.288 / 0.792 | [-0.432, -0.098] | [0.575, 0.904] | [-0.371, +0.248] / [-0.336, +0.322] | +0.389 |
| n2d_max | -0.127 | -0.166 | +0.254 | 0.560 | 91.0 % | -0.199 / 0.660 | [-0.343, +0.125] | [0.355, 0.838] | [-0.621, +0.208] / [-0.271, +0.570] | +0.499 |
| n2d_vis_max | -0.428 | -0.486 | +0.555 | 0.884 | 94.4 % | -0.372 / 0.872 | [-0.582, -0.222] | [0.715, 0.964] | [-0.037, +0.218] / [-0.270, +0.032] | +0.806 |
| a2d_max | +0.048 | -0.032 | +0.107 | 0.369 | 88.9 % | -0.058 / 0.461 | [-0.193, +0.286] | [0.179, 0.656] | [-0.779, -0.038] / [+0.034, +0.692] | +0.438 |
| pose_omega0 | -0.272 | -0.320 | +0.432 | 0.769 | 93.8 % | -0.189 / 0.713 | [-0.475, +0.020] | [0.457, 0.918] | [-0.317, +0.104] / [-0.166, +0.249] | +0.473 |
| pose_dist0 | -0.192 | -0.295 | +0.371 | 0.746 | 93.8 % | -0.085 / 0.677 | [-0.444, +0.195] | [0.289, 0.924] | [-0.448, +0.050] / [-0.108, +0.344] | +0.493 |

Per-pose filter (both poses distinguishable from neutral from the front, pose_dist0 >= 3): keeps 231 pairs (9 confusable, base rate 96.1 %), removes 94 pairs (23 confusable). Within the kept pairs, D_cam >= 3 precision 96.1 %; D_cam: Spearman -0.156, AUC 0.459; D_3d: Spearman -0.108, AUC 0.436; n2d_max: Spearman -0.315, AUC 0.832; n2d_vis_max: Spearman -0.310, AUC 0.809; a2d_max: Spearman -0.113, AUC 0.390

## Discordant pairs (D_cam < 3 for one camera only)

- flagged only for **kiosk**, not for level: 8 pairs; confusion 2.06 % vs 0.06 %; confusion difference-in-differences +1.81 pp [+1.14, +2.52]; poses involved: knee_lift_march#left x4, hands_behind_back_opener#bow x3, standing_knee_hug#left x2, standing_quad_stretch#left x2, clasp_push_forward#pull x1, clasp_push_forward#push x1, forward_lunge_hold#left x1, hands_behind_back_opener#open x1, wide_fold_clasp#clasp x1
  - clasp_push_forward#pull vs hands_behind_back_opener#bow (D 2.75/4.35; conf 0.0/0.0 %)
  - clasp_push_forward#push vs hands_behind_back_opener#bow (D 1.89/4.54; conf 0.0/0.0 %)
  - forward_lunge_hold#left vs standing_knee_hug#left (D 2.57/4.65; conf 0.5/0.0 %)
  - hands_behind_back_opener#open vs knee_lift_march#left (D 2.50/4.76; conf 5.0/0.0 %)
  - hands_behind_back_opener#bow vs standing_quad_stretch#left (D 2.72/3.15; conf 0.0/0.5 %)
  - knee_lift_march#left vs standing_knee_hug#left (D 2.73/3.24; conf 0.0/0.0 %)
  - knee_lift_march#left vs standing_quad_stretch#left (D 1.89/6.14; conf 10.0/0.0 %)
  - knee_lift_march#left vs wide_fold_clasp#clasp (D 2.63/4.76; conf 1.0/0.0 %)
- flagged only for **steep**, not for kiosk: 8 pairs; confusion 2.25 % vs 0.94 %; confusion difference-in-differences +1.29 pp [+0.12, +2.50]; poses involved: neck_extension_flexion#down x3, forward_lunge_hold#left x2, hands_behind_back_opener#open x2, wide_fold_clasp#clasp x2, neck_side_tilt#left x2, standing_quad_stretch#left x2, standing_side_bend#left x1, knee_lift_march#left x1, neck_extension_flexion#hands x1
  - forward_lunge_hold#left vs hands_behind_back_opener#open (D 2.93/5.69; conf 0.0/0.0 %)
  - forward_lunge_hold#left vs wide_fold_clasp#clasp (D 2.78/5.78; conf 0.0/0.0 %)
  - hands_behind_back_opener#open vs standing_side_bend#left (D 2.96/3.00; conf 7.0/1.5 %)
  - knee_lift_march#left vs neck_side_tilt#left (D 2.96/3.00; conf 1.0/0.5 %)
  - neck_extension_flexion#hands vs neck_extension_flexion#down (D 2.98/3.19; conf 4.0/2.0 %)
  - neck_extension_flexion#down vs standing_quad_stretch#left (D 2.98/3.19; conf 2.0/0.5 %)
  - neck_extension_flexion#down vs wide_fold_clasp#clasp (D 2.98/3.14; conf 0.0/0.0 %)
  - neck_side_tilt#left vs standing_quad_stretch#left (D 2.96/3.00; conf 4.0/3.0 %)
- flagged only for **steep**, not for level: 15 pairs; confusion 1.80 % vs 0.37 %; confusion difference-in-differences +1.20 pp [+0.51, +1.93]; poses involved: knee_lift_march#left x5, hands_behind_back_opener#bow x3, forward_lunge_hold#left x3, hands_behind_back_opener#open x3, wide_fold_clasp#clasp x3, standing_quad_stretch#left x3, neck_extension_flexion#down x3, standing_knee_hug#left x2, clasp_push_forward#pull x1, clasp_push_forward#push x1, standing_side_bend#left x1, neck_side_tilt#left x1, neck_extension_flexion#hands x1
  - clasp_push_forward#pull vs hands_behind_back_opener#bow (D 2.90/4.35; conf 0.0/0.0 %)
  - clasp_push_forward#push vs hands_behind_back_opener#bow (D 1.84/4.54; conf 2.0/0.0 %)
  - forward_lunge_hold#left vs hands_behind_back_opener#open (D 2.93/4.65; conf 0.0/0.0 %)
  - forward_lunge_hold#left vs standing_knee_hug#left (D 0.64/4.65; conf 0.0/0.0 %)
  - forward_lunge_hold#left vs wide_fold_clasp#clasp (D 2.78/4.95; conf 0.0/0.0 %)
  - hands_behind_back_opener#open vs knee_lift_march#left (D 2.28/4.76; conf 4.0/0.0 %)
  - hands_behind_back_opener#open vs standing_side_bend#left (D 2.96/3.00; conf 7.0/4.0 %)
  - hands_behind_back_opener#bow vs standing_quad_stretch#left (D 2.56/3.15; conf 1.0/0.5 %)
  - knee_lift_march#left vs neck_side_tilt#left (D 2.96/4.76; conf 1.0/0.0 %)
  - knee_lift_march#left vs standing_knee_hug#left (D 3.00/3.24; conf 0.0/0.0 %)
  - knee_lift_march#left vs standing_quad_stretch#left (D 0.79/6.14; conf 6.0/0.0 %)
  - knee_lift_march#left vs wide_fold_clasp#clasp (D 2.08/4.76; conf 0.0/0.0 %)
  - neck_extension_flexion#hands vs neck_extension_flexion#down (D 2.98/3.20; conf 4.0/1.0 %)
  - neck_extension_flexion#down vs standing_quad_stretch#left (D 2.98/3.73; conf 2.0/0.0 %)
  - neck_extension_flexion#down vs wide_fold_clasp#clasp (D 2.98/3.42; conf 0.0/0.0 %)
- flagged only for **level**, not for kiosk: 3 pairs; confusion 1.00 % vs 1.00 %; confusion difference-in-differences +0.19 pp [-0.91, +1.27]; poses involved: side_lunge#left x2, neck_side_tilt#left x1, standing_quad_stretch#left x1, side_lunge#wide x1, standing_side_bend#hips x1
  - neck_side_tilt#left vs standing_quad_stretch#left (D 2.94/3.00; conf 3.0/3.0 %)
  - side_lunge#wide vs side_lunge#left (D 2.97/3.32; conf 0.0/0.0 %)
  - side_lunge#left vs standing_side_bend#hips (D 2.87/3.33; conf 0.0/0.0 %)
- flagged only for **level**, not for steep: 2 pairs; confusion 0.00 % vs 0.00 %; confusion difference-in-differences +0.24 pp [+0.02, +0.46]; poses involved: side_lunge#left x2, side_lunge#wide x1, standing_side_bend#hips x1
  - side_lunge#wide vs side_lunge#left (D 2.97/3.36; conf 0.0/0.0 %)
  - side_lunge#left vs standing_side_bend#hips (D 2.87/3.37; conf 0.0/0.0 %)