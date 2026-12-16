### T1. Pooled grading metrics, main camera kiosk_h2.0_p25_f90_d2.5, oracle-heading path, N = 200 visitors

Mean over the 18 exercises (equal weight; legs averaged within an exercise); 95 % percentile bootstrap CI over visitors in brackets. 'gate closed' = coverage <= 0.35 at the goal pose; 'pass' = live score >= 0.70.

| heading rule | AUC goal vs baseline | AUC goal vs 50 % | Spearman rho (5 levels) | gate closed at goal | pass at goal | pass at 50 % | AUC goal vs wrong side | AUC goal vs other exercise |
|---|---|---|---|---|---|---|---|---|
| compiler (rec) (18 ex.) | 0.992 [0.990, 0.995] | 0.972 [0.968, 0.976] | 0.931 [0.926, 0.935] | 0.006 [0.004, 0.009] | 0.800 [0.784, 0.815] | 0.013 [0.009, 0.016] | 0.949 [0.943, 0.954] | 0.992 [0.990, 0.994] |
| planner per leg (18 ex.) | 0.986 [0.982, 0.989] | 0.966 [0.961, 0.971] | 0.920 [0.914, 0.927] | 0.009 [0.005, 0.013] | 0.796 [0.780, 0.812] | 0.009 [0.006, 0.013] | 0.958 [0.950, 0.965] | 0.986 [0.983, 0.990] |
| frontal 0 (18 ex.) | 0.904 [0.901, 0.908] | 0.869 [0.864, 0.874] | 0.808 [0.802, 0.813] | 0.134 [0.130, 0.139] | 0.661 [0.647, 0.673] | 0.021 [0.018, 0.026] | 0.816 [0.809, 0.824] | 0.910 [0.907, 0.914] |
| plane rule PCA (18 ex.) | 0.956 [0.953, 0.958] | 0.934 [0.931, 0.938] | 0.856 [0.852, 0.860] | 0.069 [0.066, 0.072] | 0.761 [0.747, 0.776] | 0.017 [0.014, 0.021] | 0.943 [0.939, 0.946] | 0.953 [0.950, 0.956] |
| PCA, other sign (18 ex.) | 0.951 [0.947, 0.955] | 0.932 [0.927, 0.937] | 0.830 [0.824, 0.836] | 0.032 [0.028, 0.036] | 0.832 [0.821, 0.843] | 0.025 [0.021, 0.029] | 0.957 [0.951, 0.963] | 0.953 [0.949, 0.957] |
| plane rule axis (18 ex.) | 0.960 [0.957, 0.962] | 0.938 [0.934, 0.942] | 0.859 [0.854, 0.862] | 0.069 [0.066, 0.072] | 0.772 [0.758, 0.785] | 0.017 [0.013, 0.021] | 0.946 [0.942, 0.949] | 0.956 [0.953, 0.958] |
| axis, other sign (18 ex.) | 0.971 [0.966, 0.975] | 0.949 [0.943, 0.954] | 0.851 [0.845, 0.857] | 0.038 [0.033, 0.043] | 0.819 [0.807, 0.831] | 0.022 [0.018, 0.026] | 0.961 [0.955, 0.967] | 0.968 [0.964, 0.972] |
| side-on +90 (11 ex.) | 0.935 [0.932, 0.939] | 0.911 [0.905, 0.916] | 0.804 [0.798, 0.809] | 0.110 [0.105, 0.115] | 0.768 [0.754, 0.781] | 0.017 [0.012, 0.021] | 0.917 [0.910, 0.923] | 0.929 [0.924, 0.933] |
| side-on -90 (11 ex.) | 0.978 [0.974, 0.982] | 0.963 [0.959, 0.968] | 0.891 [0.886, 0.896] | 0.023 [0.019, 0.027] | 0.852 [0.838, 0.864] | 0.006 [0.004, 0.008] | 0.982 [0.976, 0.987] | 0.972 [0.968, 0.976] |
| plane rule, best (hindsight) (18 ex.) | 0.988 [0.985, 0.990] | 0.976 [0.973, 0.979] | 0.910 [0.907, 0.914] | 0.014 [0.012, 0.017] | 0.871 [0.858, 0.882] | 0.011 [0.008, 0.015] | 0.987 [0.984, 0.990] | 0.984 [0.982, 0.987] |
| rec of level cam (18 ex.) | 0.993 [0.990, 0.995] | 0.972 [0.968, 0.976] | 0.930 [0.925, 0.935] | 0.006 [0.003, 0.008] | 0.802 [0.786, 0.818] | 0.011 [0.008, 0.014] | 0.977 [0.972, 0.982] | 0.992 [0.990, 0.994] |

### T2. Pooled differences, compiler recommendation minus each other rule (main camera, oracle path)

Positive = the compiler's heading grades better (for 'gate closed', negative = better). * = 95 % CI excludes 0. d_z = paired effect size of the per-visitor separation (goal score minus 50 % score).

| comparison | exercises | d AUC goal vs 50 % | d AUC goal vs baseline | d Spearman | d gate closed at goal | d pass at goal | d AUC goal vs wrong side | d_z separation |
|---|---|---|---|---|---|---|---|---|
| rec - planner per leg | 18 | 0.006 [0.002, 0.009] * | 0.007 [0.004, 0.010] * | 0.010 [0.005, 0.015] * | -0.003 [-0.006, -0.000] * | 0.004 [-0.006, 0.013] | - | 0.319 |
| rec - frontal 0 | 18 | 0.103 [0.098, 0.107] * | 0.088 [0.084, 0.092] * | 0.123 [0.117, 0.128] * | -0.128 [-0.133, -0.123] * | 0.139 [0.131, 0.148] * | - | 2.767 |
| rec - plane rule PCA | 18 | 0.037 [0.034, 0.041] * | 0.036 [0.033, 0.040] * | 0.075 [0.069, 0.081] * | -0.062 [-0.067, -0.059] * | 0.038 [0.028, 0.049] * | - | 0.380 |
| rec - PCA, other sign | 18 | 0.040 [0.035, 0.046] * | 0.041 [0.037, 0.045] * | 0.101 [0.095, 0.107] * | -0.026 [-0.030, -0.022] * | -0.033 [-0.048, -0.017] * | - | 0.500 |
| rec - plane rule axis | 18 | 0.034 [0.030, 0.038] * | 0.033 [0.030, 0.036] * | 0.072 [0.067, 0.078] * | -0.062 [-0.066, -0.059] * | 0.028 [0.017, 0.039] * | - | -0.144 |
| rec - axis, other sign | 18 | 0.023 [0.018, 0.029] * | 0.022 [0.018, 0.026] * | 0.080 [0.073, 0.086] * | -0.032 [-0.037, -0.026] * | -0.019 [-0.034, -0.005] * | - | -0.004 |
| rec - side-on +90 | 11 | 0.062 [0.055, 0.068] * | 0.056 [0.051, 0.061] * | 0.120 [0.111, 0.130] * | -0.103 [-0.110, -0.097] * | 0.053 [0.036, 0.071] * | - | 0.016 |
| rec - side-on -90 | 11 | 0.009 [0.003, 0.016] * | 0.013 [0.009, 0.018] * | 0.033 [0.026, 0.041] * | -0.017 [-0.022, -0.012] * | -0.030 [-0.048, -0.013] * | - | -0.554 |
| rec - plane rule, best (hindsight) | 18 | -0.004 [-0.008, 0.000] | 0.005 [0.003, 0.007] * | 0.020 [0.016, 0.024] * | -0.008 [-0.011, -0.005] * | -0.071 [-0.084, -0.058] * | - | -0.859 |
| rec - rec of level cam | 18 | 0.000 [-0.002, 0.003] | -0.000 [-0.002, 0.001] | 0.000 [-0.003, 0.003] | 0.001 [-0.002, 0.003] | -0.002 [-0.007, 0.003] | - | -0.364 |

### T3. Per exercise: AUC(goal vs 50 %) by heading rule, main camera, oracle path (95 % CI)

| exercise | compiler (rec) | planner per leg | frontal 0 | plane rule PCA | plane rule axis | plane rule, best (hindsight) | rec of level cam |
|---|---|---|---|---|---|---|---|
| clasp_push_forward | 0.99 [0.98, 1.00] | 0.99 [0.98, 1.00] | 0.99 [0.98, 1.00] | 0.99 [0.98, 1.00] | 0.99 [0.98, 1.00] | 0.99 [0.98, 1.00] | 0.99 [0.98, 1.00] |
| cross_body_shoulder | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| crossed_leg_fold | 1.00 [1.00, 1.00] | 0.99 [0.99, 1.00] | 1.00 [1.00, 1.00] | 1.00 [0.99, 1.00] | 0.99 [0.99, 1.00] | 1.00 [0.99, 1.00] | 0.99 [0.99, 1.00] |
| forward_lunge_hold | 0.99 [0.98, 1.00] | 0.83 [0.79, 0.88] | 0.73 [0.67, 0.78] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.99 [0.98, 1.00] |
| goalpost_chest_opener | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| hands_behind_back_opener | 0.94 [0.93, 0.96] | 0.96 [0.95, 0.97] | 0.84 [0.81, 0.87] | 0.84 [0.81, 0.86] | 0.94 [0.93, 0.96] | 0.94 [0.93, 0.96] | 0.94 [0.93, 0.96] |
| knee_lift_march | 0.95 [0.92, 0.98] | 0.96 [0.93, 0.98] | 0.50 [0.50, 0.50] | 0.50 [0.50, 0.51] | 0.50 [0.50, 0.51] | 1.00 [1.00, 1.00] | 0.94 [0.91, 0.97] |
| neck_extension_flexion | 0.89 [0.87, 0.92] | 0.89 [0.87, 0.92] | 0.89 [0.87, 0.92] | 0.79 [0.77, 0.82] | 0.79 [0.77, 0.82] | 0.80 [0.77, 0.83] | 0.89 [0.87, 0.92] |
| neck_side_tilt | 0.85 [0.82, 0.89] | 0.86 [0.82, 0.89] | 0.85 [0.82, 0.89] | 0.85 [0.82, 0.89] | 0.85 [0.82, 0.89] | 0.91 [0.89, 0.94] | 0.85 [0.82, 0.89] |
| overhead_reach | 0.96 [0.93, 0.98] | 0.96 [0.93, 0.98] | 0.96 [0.93, 0.98] | 0.96 [0.93, 0.98] | 0.96 [0.93, 0.98] | 0.97 [0.95, 0.99] | 0.96 [0.93, 0.98] |
| overhead_triceps | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.98 [0.96, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| side_lunge | 0.97 [0.95, 0.98] | 0.98 [0.96, 0.99] | 0.97 [0.95, 0.98] | 0.99 [0.97, 1.00] | 0.92 [0.89, 0.95] | 0.99 [0.97, 1.00] | 0.98 [0.96, 0.99] |
| standing_knee_hug | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.50 [0.49, 0.52] | 0.99 [0.98, 1.00] | 0.98 [0.96, 0.99] | 1.00 [0.99, 1.00] | 1.00 [1.00, 1.00] |
| standing_quad_stretch | 0.97 [0.94, 0.99] | 1.00 [1.00, 1.00] | 0.49 [0.46, 0.52] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.97 [0.94, 0.99] |
| standing_side_bend | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| star_stretch | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| wide_fold_clasp | 0.98 [0.97, 0.99] | 0.98 [0.97, 0.99] | 0.93 [0.91, 0.94] | 0.93 [0.91, 0.94] | 0.97 [0.96, 0.98] | 0.97 [0.96, 0.98] | 0.98 [0.97, 0.99] |
| wide_squat_shoulder_twist | 0.99 [0.98, 1.00] | 0.99 [0.98, 1.00] | 0.99 [0.98, 1.00] | 0.99 [0.98, 1.00] | 0.99 [0.98, 1.00] | 0.99 [0.98, 1.00] | 0.99 [0.98, 1.00] |

### T4. Per exercise: differences rec minus frontal / plane rule (PCA) / plane rule (axis) / best plane variant / level-camera rec (main camera, oracle path)

d AUC(goal vs 50 %) [95 % CI], * = CI excludes 0; 'gate' = d gate-closed rate at the goal (negative = rec closes the gate less often).

| exercise | rec - frontal 0 | rec - plane rule PCA | rec - plane rule axis | rec - plane rule, best (hindsight) | rec - rec of level cam | rec - planner per leg |
|---|---|---|---|---|---|---|
| clasp_push_forward | 0.00 [0.00, 0.00]; gate +0.00 | 0.00 [0.00, 0.00]; gate +0.00 | 0.00 [0.00, 0.00]; gate +0.00 | 0.00 [0.00, 0.00]; gate +0.00 | 0.00 [0.00, 0.00]; gate +0.00 | 0.00 [0.00, 0.00]; gate +0.00 |
| cross_body_shoulder | 0.00 [0.00, 0.00]; gate +0.00 | 0.00 [0.00, 0.00]; gate +0.00 | 0.00 [0.00, 0.00]; gate +0.00 | 0.00 [0.00, 0.00]; gate +0.00 | 0.00 [0.00, 0.00]; gate +0.00 | 0.00 [0.00, 0.00]; gate +0.00 |
| crossed_leg_fold | 0.00 [0.00, 0.00]; gate +0.00 | 0.00 [0.00, 0.01] *; gate +0.00 | 0.01 [0.00, 0.01] *; gate +0.00 | 0.00 [0.00, 0.01] *; gate +0.00 | 0.01 [0.00, 0.01] *; gate +0.00 | 0.01 [0.00, 0.01] *; gate +0.00 |
| forward_lunge_hold | 0.27 [0.21, 0.32] *; gate -0.09 | -0.01 [-0.02, 0.00]; gate +0.00 | -0.01 [-0.02, 0.00]; gate +0.00 | -0.01 [-0.02, 0.00]; gate +0.00 | 0.00 [0.00, 0.00]; gate +0.00 | 0.16 [0.12, 0.21] *; gate -0.06 |
| goalpost_chest_opener | 0.00 [0.00, 0.00]; gate +0.00 | 0.00 [0.00, 0.00]; gate +0.00 | 0.00 [0.00, 0.00]; gate +0.00 | 0.00 [0.00, 0.00]; gate +0.00 | 0.00 [0.00, 0.00]; gate +0.00 | 0.00 [0.00, 0.00]; gate +0.00 |
| hands_behind_back_opener | 0.11 [0.08, 0.13] *; gate +0.00 | 0.11 [0.08, 0.14] *; gate +0.00 | 0.00 [-0.01, 0.02]; gate +0.00 | 0.00 [-0.01, 0.02]; gate +0.00 | 0.00 [0.00, 0.00]; gate +0.00 | -0.02 [-0.03, -0.01] *; gate +0.00 |
| knee_lift_march | 0.45 [0.41, 0.48] *; gate -0.95 | 0.44 [0.41, 0.47] *; gate -0.89 | 0.44 [0.41, 0.47] *; gate -0.89 | -0.05 [-0.08, -0.02] *; gate +0.04 | 0.01 [-0.03, 0.05]; gate +0.01 | -0.01 [-0.04, 0.02]; gate +0.00 |
| neck_extension_flexion | 0.00 [0.00, 0.00]; gate +0.00 | 0.10 [0.07, 0.14] *; gate -0.23 | 0.10 [0.07, 0.14] *; gate -0.23 | 0.09 [0.06, 0.13] *; gate -0.21 | 0.00 [0.00, 0.00]; gate +0.00 | 0.00 [0.00, 0.00]; gate +0.00 |
| neck_side_tilt | 0.00 [0.00, 0.00]; gate +0.00 | 0.00 [0.00, 0.00]; gate +0.00 | 0.00 [0.00, 0.00]; gate +0.00 | -0.06 [-0.10, -0.02] *; gate +0.00 | 0.00 [0.00, 0.00]; gate +0.00 | -0.00 [-0.02, 0.02]; gate +0.00 |
| overhead_reach | 0.00 [0.00, 0.00]; gate +0.00 | 0.00 [0.00, 0.00]; gate +0.00 | 0.00 [0.00, 0.00]; gate +0.00 | -0.01 [-0.03, -0.00] *; gate +0.01 | 0.00 [0.00, 0.00]; gate +0.00 | 0.00 [0.00, 0.00]; gate +0.00 |
| overhead_triceps | 0.00 [0.00, 0.00]; gate +0.00 | -0.00 [-0.00, -0.00] *; gate +0.00 | 0.01 [-0.00, 0.03]; gate -0.01 | -0.00 [-0.00, -0.00] *; gate +0.00 | 0.00 [0.00, 0.00]; gate +0.00 | -0.00 [-0.00, -0.00] *; gate +0.00 |
| side_lunge | 0.00 [0.00, 0.00]; gate +0.00 | -0.02 [-0.03, -0.01] *; gate +0.01 | 0.05 [0.02, 0.08] *; gate +0.01 | -0.02 [-0.03, -0.01] *; gate +0.01 | -0.01 [-0.03, 0.01]; gate +0.01 | -0.01 [-0.03, 0.00]; gate +0.01 |
| standing_knee_hug | 0.50 [0.48, 0.51] *; gate -0.63 | 0.01 [0.00, 0.02] *; gate +0.00 | 0.02 [0.01, 0.04] *; gate +0.00 | 0.00 [-0.00, 0.01]; gate +0.00 | 0.00 [0.00, 0.00]; gate +0.00 | 0.00 [0.00, 0.00]; gate +0.00 |
| standing_quad_stretch | 0.48 [0.44, 0.51] *; gate -0.62 | -0.03 [-0.06, -0.01] *; gate +0.01 | -0.03 [-0.06, -0.01] *; gate +0.01 | -0.03 [-0.06, -0.01] *; gate +0.01 | 0.00 [0.00, 0.00]; gate +0.00 | -0.03 [-0.05, -0.01] *; gate +0.01 |
| standing_side_bend | 0.00 [0.00, 0.00]; gate +0.00 | 0.00 [0.00, 0.00]; gate +0.00 | 0.00 [0.00, 0.00]; gate +0.00 | 0.00 [0.00, 0.00]; gate +0.00 | 0.00 [0.00, 0.00]; gate +0.00 | 0.00 [0.00, 0.00]; gate +0.00 |
| star_stretch | 0.00 [0.00, 0.00]; gate +0.00 | 0.00 [0.00, 0.00]; gate +0.00 | 0.00 [0.00, 0.00]; gate +0.00 | 0.00 [0.00, 0.00]; gate +0.00 | 0.00 [0.00, 0.00]; gate +0.00 | 0.00 [0.00, 0.00]; gate +0.00 |
| wide_fold_clasp | 0.06 [0.04, 0.07] *; gate -0.01 | 0.06 [0.04, 0.07] *; gate -0.01 | 0.01 [0.00, 0.02] *; gate +0.00 | 0.01 [-0.00, 0.02]; gate +0.00 | 0.00 [0.00, 0.00]; gate +0.00 | 0.00 [0.00, 0.00]; gate +0.00 |
| wide_squat_shoulder_twist | 0.00 [0.00, 0.00]; gate +0.00 | 0.00 [-0.00, 0.01]; gate +0.00 | 0.00 [-0.00, 0.00]; gate +0.00 | 0.00 [-0.00, 0.00]; gate +0.00 | 0.00 [0.00, 0.00]; gate +0.00 | 0.00 [-0.00, 0.01]; gate +0.00 |

### T5. Per exercise: gate closed at the goal pose (share of visitors) and mean goal score, main camera

| exercise | compiler (rec): gate closed / mean goal | frontal 0: gate closed / mean goal | plane rule PCA: gate closed / mean goal | plane rule axis: gate closed / mean goal | side-on +90: gate closed / mean goal | side-on -90: gate closed / mean goal |
|---|---|---|---|---|---|---|
| clasp_push_forward | 0.00 / 0.75 | 0.00 / 0.75 | 0.00 / 0.75 | 0.00 / 0.75 | - | - |
| cross_body_shoulder | 0.00 / 0.84 | 0.00 / 0.84 | 0.00 / 0.85 | 0.00 / 0.85 | - | - |
| crossed_leg_fold | 0.00 / 0.85 | 0.00 / 0.85 | 0.00 / 0.85 | 0.00 / 0.83 | 0.00 / 0.84 | 0.00 / 0.83 |
| forward_lunge_hold | 0.00 / 0.86 | 0.09 / 0.60 | 0.00 / 0.85 | 0.00 / 0.85 | 0.00 / 0.85 | 0.00 / 0.88 |
| goalpost_chest_opener | 0.00 / 0.83 | 0.00 / 0.83 | 0.00 / 0.83 | 0.00 / 0.83 | - | - |
| hands_behind_back_opener | 0.00 / 0.74 | 0.00 / 0.71 | 0.00 / 0.70 | 0.00 / 0.77 | 0.00 / 0.77 | 0.00 / 0.76 |
| knee_lift_march | 0.04 / 0.82 | 1.00 / 0.00 | 0.94 / 0.06 | 0.94 / 0.06 | 0.94 / 0.06 | 0.00 / 0.89 |
| neck_extension_flexion | 0.01 / 0.68 | 0.01 / 0.68 | 0.25 / 0.53 | 0.25 / 0.53 | 0.25 / 0.53 | 0.22 / 0.55 |
| neck_side_tilt | 0.00 / 0.74 | 0.00 / 0.74 | 0.00 / 0.74 | 0.00 / 0.74 | - | - |
| overhead_reach | 0.04 / 0.79 | 0.04 / 0.79 | 0.04 / 0.79 | 0.04 / 0.79 | - | - |
| overhead_triceps | 0.00 / 0.84 | 0.00 / 0.84 | 0.00 / 0.83 | 0.01 / 0.89 | 0.00 / 0.89 | 0.03 / 0.86 |
| side_lunge | 0.01 / 0.84 | 0.01 / 0.84 | 0.00 / 0.87 | 0.00 / 0.80 | 0.00 / 0.80 | 0.00 / 0.84 |
| standing_knee_hug | 0.00 / 0.87 | 0.63 / 0.16 | 0.00 / 0.85 | 0.00 / 0.83 | 0.00 / 0.82 | 0.00 / 0.88 |
| standing_quad_stretch | 0.01 / 0.84 | 0.63 / 0.26 | 0.00 / 0.86 | 0.00 / 0.87 | 0.03 / 0.84 | 0.00 / 0.87 |
| standing_side_bend | 0.00 / 0.80 | 0.00 / 0.80 | 0.00 / 0.81 | 0.00 / 0.88 | 0.00 / 0.88 | 0.01 / 0.76 |
| star_stretch | 0.00 / 0.86 | 0.00 / 0.86 | 0.00 / 0.86 | 0.00 / 0.86 | - | - |
| wide_fold_clasp | 0.00 / 0.85 | 0.01 / 0.82 | 0.01 / 0.83 | 0.00 / 0.85 | 0.00 / 0.85 | 0.00 / 0.86 |
| wide_squat_shoulder_twist | 0.00 / 0.79 | 0.00 / 0.79 | 0.00 / 0.82 | 0.00 / 0.80 | - | - |

### T6. Product runner path (ExerciseRunner, heading searched, 3 frames), main camera, N = 100

| heading rule | AUC goal vs baseline | AUC goal vs 50 % | Spearman rho (3 levels) | gate closed at goal |
|---|---|---|---|---|
| compiler (rec) | 0.990 [0.986, 0.993] | 0.974 [0.969, 0.979] | 0.917 [0.911, 0.922] | 0.009 [0.005, 0.013] |
| frontal 0 | 0.948 [0.943, 0.953] | 0.931 [0.924, 0.937] | 0.843 [0.834, 0.851] | 0.122 [0.115, 0.129] |
| plane rule PCA | 0.957 [0.953, 0.961] | 0.941 [0.935, 0.946] | 0.855 [0.848, 0.862] | 0.066 [0.061, 0.071] |
| plane rule axis | 0.958 [0.953, 0.962] | 0.942 [0.935, 0.947] | 0.857 [0.849, 0.864] | 0.066 [0.061, 0.071] |
| plane rule, best (hindsight) | 0.961 [0.957, 0.964] | 0.948 [0.943, 0.952] | 0.864 [0.858, 0.871] | 0.065 [0.060, 0.070] |

| comparison (runner path) | d AUC goal vs 50 % | d AUC goal vs baseline | d gate closed at goal |
|---|---|---|---|
| rec - frontal 0 | 0.043 [0.037, 0.050] * | 0.042 [0.036, 0.047] * | -0.113 [-0.120, -0.106] * |
| rec - plane rule PCA | 0.033 [0.028, 0.038] * | 0.033 [0.029, 0.036] * | -0.057 [-0.062, -0.051] * |
| rec - plane rule axis | 0.032 [0.026, 0.039] * | 0.032 [0.027, 0.037] * | -0.057 [-0.062, -0.051] * |
| rec - plane rule, best (hindsight) | 0.026 [0.021, 0.031] * | 0.029 [0.025, 0.032] * | -0.056 [-0.061, -0.051] * |

### T7. Sensitivity of the pooled result (main camera, oracle path, N = 100, poses baseline / 50 % / goal)

d AUC(goal vs 50 %) [95 % CI], * = CI excludes 0. The first row is the full main run (N = 200, 7 poses, 10 heading rules; its 'best plane' picks among 6 rule variants). Every other row is the reduced design (N = 100, the first 100 of the same visitors, rules rec / frontal / PCA / axis; 'best plane' picks between PCA and axis only), so compare rows on the first four columns.

| variant | note | AUC rec | rec - frontal | rec - plane PCA | rec - plane axis | rec - best plane (hindsight) | gate closed at goal: rec / frontal / PCA / axis |
|---|---|---|---|---|---|---|---|
| main | main keypoint model, oracle body scale and floor point | 0.972 [0.968, 0.976] | 0.103 [0.098, 0.107] * | 0.037 [0.034, 0.041] * | 0.034 [0.030, 0.038] * | -0.004 [-0.008, 0.000] | 0.01 / 0.13 / 0.07 / 0.07 |
| noise2x | landmark SD doubled (1.4 % of image height) | 0.945 [0.936, 0.952] | 0.113 [0.107, 0.119] * | 0.032 [0.025, 0.038] * | 0.038 [0.030, 0.046] * | 0.019 [0.013, 0.024] * | 0.02 / 0.17 / 0.08 / 0.11 |
| t3 | Student-t (3 d.o.f.) landmark noise, same SD | 0.971 [0.965, 0.976] | 0.103 [0.096, 0.109] * | 0.033 [0.028, 0.037] * | 0.030 [0.025, 0.035] * | 0.026 [0.022, 0.030] * | 0.01 / 0.13 / 0.07 / 0.07 |
| outliers5 | 5 % of landmarks displaced by 5-10 % of image height | 0.947 [0.939, 0.953] | 0.104 [0.098, 0.111] * | 0.031 [0.027, 0.036] * | 0.028 [0.022, 0.033] * | 0.022 [0.018, 0.027] * | 0.01 / 0.13 / 0.07 / 0.07 |
| occl_none | no occlusion effect in the keypoint model (i.i.d. noise) | 0.977 [0.972, 0.982] | 0.092 [0.087, 0.097] * | 0.034 [0.030, 0.037] * | 0.026 [0.022, 0.029] * | 0.024 [0.021, 0.026] * | 0.00 / 0.12 / 0.06 / 0.06 |
| occl_harsh | hidden landmarks conf 0.1, SD x6 | 0.907 [0.897, 0.917] | 0.087 [0.077, 0.096] * | 0.050 [0.040, 0.060] * | 0.067 [0.056, 0.078] * | 0.040 [0.029, 0.050] * | 0.02 / 0.15 / 0.14 / 0.18 |
| no_zrel | no relative-depth cue from the pose network | 0.982 [0.976, 0.986] | 0.099 [0.092, 0.104] * | 0.035 [0.031, 0.039] * | 0.032 [0.028, 0.036] * | 0.029 [0.025, 0.033] * | 0.01 / 0.13 / 0.07 / 0.07 |
| scale_default | matcher uses default proportions at the true stature | 0.969 [0.963, 0.975] | 0.106 [0.100, 0.112] * | 0.037 [0.032, 0.043] * | 0.033 [0.027, 0.037] * | 0.028 [0.023, 0.032] * | 0.01 / 0.14 / 0.07 / 0.07 |
| scale_err5 | matcher's body scale 5 % too large or too small (alternating) | 0.968 [0.962, 0.974] | 0.105 [0.099, 0.111] * | 0.038 [0.033, 0.043] * | 0.033 [0.027, 0.038] * | 0.027 [0.022, 0.031] * | 0.01 / 0.13 / 0.07 / 0.07 |
| scale_bodyest | matcher's scale from posekiosk.engine.body.BodyEstimator, 40 calibration frames | 0.970 [0.963, 0.975] | 0.105 [0.099, 0.112] * | 0.037 [0.033, 0.042] * | 0.033 [0.028, 0.038] * | 0.028 [0.024, 0.032] * | 0.01 / 0.13 / 0.07 / 0.07 |
| root_err10 | matcher's floor point off in depth, SD 0.10 m | 0.969 [0.963, 0.975] | 0.104 [0.098, 0.110] * | 0.037 [0.032, 0.042] * | 0.033 [0.027, 0.037] * | 0.027 [0.023, 0.031] * | 0.01 / 0.14 / 0.07 / 0.07 |
| heading_sd0 | visitor stands exactly at the instructed heading | 0.972 [0.966, 0.977] | 0.112 [0.104, 0.119] * | 0.039 [0.034, 0.044] * | 0.036 [0.031, 0.041] * | 0.029 [0.024, 0.032] * | 0.01 / 0.15 / 0.07 / 0.07 |
| heading_sd15 | instructed heading followed with SD 15 deg | 0.955 [0.947, 0.964] | 0.087 [0.077, 0.096] * | 0.021 [0.013, 0.029] * | 0.018 [0.010, 0.026] * | 0.013 [0.005, 0.020] * | 0.02 / 0.12 / 0.05 / 0.05 |
| pose_sd0 | poses reproduced exactly | 0.978 [0.973, 0.983] | 0.103 [0.098, 0.110] * | 0.042 [0.038, 0.046] * | 0.036 [0.032, 0.040] * | 0.032 [0.029, 0.035] * | 0.00 / 0.12 / 0.07 / 0.07 |
| pose_sd3 | performance variability doubled (3 deg per joint axis) | 0.948 [0.940, 0.955] | 0.100 [0.094, 0.107] * | 0.029 [0.023, 0.035] * | 0.027 [0.021, 0.034] * | 0.021 [0.015, 0.026] * | 0.01 / 0.14 / 0.07 / 0.07 |
| novis_scorer | scorer ignores the compiled visibility tables (rec unchanged) | 0.965 [0.958, 0.971] | 0.137 [0.131, 0.144] * | 0.024 [0.019, 0.029] * | 0.005 [-0.001, 0.012] | -0.003 [-0.008, 0.002] | 0.01 / 0.17 / 0.03 / 0.02 |
| novis_world | scorer and planner both without the occlusion model | 0.912 [0.906, 0.918] | 0.085 [0.078, 0.092] * | -0.029 [-0.033, -0.023] * | -0.047 [-0.053, -0.041] * | -0.055 [-0.060, -0.050] * | 0.06 / 0.17 / 0.03 / 0.02 |

### T8. Other kiosk installations (oracle path, N = 200, poses baseline / 50 % / goal / wrong side)

| camera | heading rule | AUC goal vs 50 % | gate closed at goal | d AUC(goal vs 50 %) rec - rule | d gate closed |
|---|---|---|---|---|---|
| kiosk_h2.2_p28_f90_d2.5 | compiler (rec) | 0.974 [0.970, 0.978] | 0.004 [0.002, 0.006] | - | - |
| kiosk_h2.2_p28_f90_d2.5 | planner per leg | 0.978 [0.974, 0.981] | 0.003 [0.001, 0.005] | -0.004 [-0.006, -0.001] * | 0.001 [-0.001, 0.003] |
| kiosk_h2.2_p28_f90_d2.5 | frontal 0 | 0.875 [0.870, 0.879] | 0.119 [0.114, 0.124] | 0.100 [0.095, 0.105] * | -0.116 [-0.121, -0.110] * |
| kiosk_h2.2_p28_f90_d2.5 | plane rule PCA | 0.936 [0.932, 0.939] | 0.067 [0.065, 0.070] | 0.038 [0.034, 0.042] * | -0.063 [-0.067, -0.060] * |
| kiosk_h2.2_p28_f90_d2.5 | plane rule axis | 0.939 [0.935, 0.942] | 0.068 [0.065, 0.071] | 0.035 [0.031, 0.039] * | -0.064 [-0.067, -0.060] * |
| kiosk_h2.2_p28_f90_d2.5 | plane rule, best (hindsight) | 0.973 [0.971, 0.976] | 0.015 [0.013, 0.017] | 0.001 [-0.003, 0.004] | -0.011 [-0.013, -0.008] * |
| kiosk_h2.2_p28_f90_d2.5 | rec of level cam | 0.973 [0.968, 0.977] | 0.004 [0.002, 0.005] | 0.001 [-0.001, 0.004] | 0.001 [-0.002, 0.003] |
| kiosk_h1.8_p15_f90_d2.5 | compiler (rec) | 0.974 [0.970, 0.978] | 0.005 [0.003, 0.007] | - | - |
| kiosk_h1.8_p15_f90_d2.5 | planner per leg | 0.977 [0.973, 0.980] | 0.004 [0.003, 0.006] | -0.003 [-0.006, -0.001] * | 0.001 [-0.001, 0.002] |
| kiosk_h1.8_p15_f90_d2.5 | frontal 0 | 0.871 [0.866, 0.875] | 0.123 [0.119, 0.128] | 0.103 [0.099, 0.108] * | -0.118 [-0.123, -0.113] * |
| kiosk_h1.8_p15_f90_d2.5 | plane rule PCA | 0.937 [0.934, 0.940] | 0.066 [0.063, 0.068] | 0.037 [0.033, 0.041] * | -0.061 [-0.064, -0.057] * |
| kiosk_h1.8_p15_f90_d2.5 | plane rule axis | 0.941 [0.938, 0.945] | 0.065 [0.062, 0.067] | 0.033 [0.029, 0.036] * | -0.060 [-0.064, -0.056] * |
| kiosk_h1.8_p15_f90_d2.5 | plane rule, best (hindsight) | 0.975 [0.971, 0.978] | 0.013 [0.011, 0.015] | -0.001 [-0.004, 0.003] | -0.008 [-0.010, -0.005] * |
| kiosk_h1.8_p15_f90_d2.5 | rec of level cam | 0.975 [0.971, 0.979] | 0.004 [0.002, 0.005] | -0.001 [-0.003, 0.001] | 0.001 [-0.000, 0.003] |

### T9. Alternating exercises, each side separately (main camera, oracle path; even visitors = first side, odd = second; N = 100 per side)

| exercise | side | rec: psi / AUC g-50 / gate | planner per leg: psi / AUC / gate | plane PCA: psi / AUC / gate | plane axis: psi / AUC / gate |
|---|---|---|---|---|---|
| cross_body_shoulder | left | 0 / 1.00 / 0.00 | -45 / 1.00 / 0.00 | -30 / 1.00 / 0.00 | -9 / 1.00 / 0.00 |
| cross_body_shoulder | right | 0 / 1.00 / 0.00 | 45 / 1.00 / 0.00 | 30 / 1.00 / 0.00 | 9 / 1.00 / 0.00 |
| crossed_leg_fold | left | 0 / 1.00 / 0.00 | -30 / 0.99 / 0.00 | -58 / 1.00 / 0.00 | -90 / 0.99 / 0.00 |
| crossed_leg_fold | right | 0 / 1.00 / 0.00 | 30 / 0.99 / 0.00 | 58 / 1.00 / 0.00 | 90 / 0.99 / 0.00 |
| forward_lunge_hold | left | 60 / 1.00 / 0.00 | -45 / 0.83 / 0.07 | 88 / 1.00 / 0.00 | 85 / 1.00 / 0.00 |
| forward_lunge_hold | right | 60 / 0.99 / 0.00 | 45 / 0.84 / 0.05 | -88 / 1.00 / 0.00 | -85 / 1.00 / 0.00 |
| knee_lift_march | left | 60 / 0.94 / 0.06 | 60 / 0.94 / 0.06 | 90 / 0.50 / 0.93 | 90 / 0.50 / 0.93 |
| knee_lift_march | right | 60 / 0.95 / 0.03 | -60 / 0.97 / 0.03 | -90 / 0.50 / 0.94 | -90 / 0.50 / 0.94 |
| neck_side_tilt | left | 0 / 0.85 / 0.00 | -15 / 0.87 / 0.00 | 0 / 0.85 / 0.00 | 0 / 0.85 / 0.00 |
| neck_side_tilt | right | 0 / 0.87 / 0.00 | 15 / 0.85 / 0.00 | 0 / 0.87 / 0.00 | 0 / 0.87 / 0.00 |
| overhead_triceps | left | 0 / 1.00 / 0.00 | 15 / 1.00 / 0.00 | -46 / 1.00 / 0.00 | -79 / 0.98 / 0.02 |
| overhead_triceps | right | 0 / 1.00 / 0.00 | -15 / 1.00 / 0.00 | 46 / 1.00 / 0.00 | 79 / 0.99 / 0.00 |
| side_lunge | left | 0 / 0.97 / 0.01 | 60 / 0.98 / 0.00 | -20 / 0.99 / 0.00 | 90 / 0.93 / 0.00 |
| side_lunge | right | 0 / 0.96 / 0.00 | -60 / 0.98 / 0.00 | 20 / 0.98 / 0.00 | -90 / 0.91 / 0.00 |
| standing_knee_hug | left | 60 / 1.00 / 0.00 | 45 / 1.00 / 0.00 | 77 / 0.98 / 0.00 | 84 / 0.98 / 0.00 |
| standing_knee_hug | right | 60 / 1.00 / 0.00 | -45 / 1.00 / 0.00 | -77 / 1.00 / 0.00 | -84 / 0.99 / 0.00 |
| standing_quad_stretch | left | 60 / 0.94 / 0.01 | -45 / 1.00 / 0.00 | -86 / 1.00 / 0.00 | -90 / 1.00 / 0.00 |
| standing_quad_stretch | right | 60 / 1.00 / 0.00 | 45 / 1.00 / 0.00 | 86 / 1.00 / 0.00 | 90 / 1.00 / 0.00 |
| standing_side_bend | left | 0 / 1.00 / 0.00 | -15 / 1.00 / 0.00 | -9 / 1.00 / 0.00 | 73 / 1.00 / 0.00 |
| standing_side_bend | right | 0 / 1.00 / 0.00 | 15 / 1.00 / 0.00 | 9 / 1.00 / 0.00 | -73 / 1.00 / 0.00 |
| wide_squat_shoulder_twist | left | 0 / 0.99 / 0.00 | 45 / 0.99 / 0.00 | 39 / 0.99 / 0.00 | 10 / 0.99 / 0.00 |
| wide_squat_shoulder_twist | right | 0 / 0.99 / 0.00 | -45 / 0.99 / 0.00 | -39 / 0.99 / 0.00 | -10 / 0.99 / 0.00 |

### T10. Planner per leg (rec_leg) minus each rule, main camera, oracle path (both are per side)

| comparison | d AUC goal vs 50 % | d AUC goal vs baseline | d Spearman | d gate closed at goal | d pass at goal | d_z |
|---|---|---|---|---|---|---|
| rec_leg - compiler (rec) | -0.006 [-0.009, -0.002] * | -0.007 [-0.010, -0.004] * | -0.010 [-0.015, -0.005] * | 0.003 [0.000, 0.006] * | -0.004 [-0.013, 0.006] | -0.319 |
| rec_leg - frontal 0 | 0.097 [0.091, 0.103] * | 0.081 [0.076, 0.086] * | 0.113 [0.105, 0.121] * | -0.126 [-0.131, -0.119] * | 0.136 [0.125, 0.147] * | 1.988 |
| rec_leg - plane rule PCA | 0.032 [0.027, 0.036] * | 0.030 [0.026, 0.034] * | 0.064 [0.057, 0.072] * | -0.060 [-0.065, -0.055] * | 0.035 [0.024, 0.045] * | 0.106 |
| rec_leg - PCA, other sign | 0.034 [0.028, 0.041] * | 0.034 [0.030, 0.039] * | 0.091 [0.084, 0.098] * | -0.023 [-0.028, -0.018] * | -0.036 [-0.051, -0.021] * | 0.320 |
| rec_leg - plane rule axis | 0.028 [0.024, 0.033] * | 0.026 [0.022, 0.030] * | 0.062 [0.054, 0.069] * | -0.060 [-0.065, -0.054] * | 0.024 [0.013, 0.035] * | -0.354 |
| rec_leg - axis, other sign | 0.018 [0.011, 0.025] * | 0.015 [0.010, 0.021] * | 0.069 [0.061, 0.077] * | -0.029 [-0.035, -0.023] * | -0.023 [-0.038, -0.008] * | -0.177 |
| rec_leg - side-on +90 | 0.052 [0.045, 0.061] * | 0.045 [0.038, 0.052] * | 0.105 [0.093, 0.116] * | -0.099 [-0.107, -0.091] * | 0.048 [0.030, 0.066] * | -0.192 |
| rec_leg - side-on -90 | 0.000 [-0.007, 0.008] | 0.003 [-0.004, 0.009] | 0.018 [0.006, 0.028] * | -0.012 [-0.018, -0.005] * | -0.036 [-0.054, -0.018] * | -0.716 |
| rec_leg - plane rule, best (hindsight) | -0.009 [-0.015, -0.005] * | -0.002 [-0.005, 0.002] | 0.010 [0.004, 0.016] * | -0.005 [-0.009, -0.001] * | -0.074 [-0.086, -0.062] * | -0.990 |
| rec_leg - rec of level cam | -0.005 [-0.009, -0.001] * | -0.007 [-0.010, -0.004] * | -0.010 [-0.015, -0.004] * | 0.003 [0.001, 0.006] * | -0.005 [-0.015, 0.004] | -0.508 |

Per exercise, rec_leg minus plane rule (PCA) and minus plane rule (axis), d AUC(goal vs 50 %):

| exercise | rec_leg - PCA | rec_leg - axis | rec_leg - best rule (hindsight) |
|---|---|---|---|
| clasp_push_forward | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| cross_body_shoulder | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| crossed_leg_fold | -0.00 [-0.01, 0.00] | -0.00 [-0.00, 0.00] | -0.00 [-0.01, 0.00] |
| forward_lunge_hold | -0.17 [-0.21, -0.12] * | -0.17 [-0.21, -0.12] * | -0.17 [-0.21, -0.12] * |
| goalpost_chest_opener | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| hands_behind_back_opener | 0.13 [0.10, 0.15] * | 0.02 [0.01, 0.03] * | 0.02 [0.01, 0.03] * |
| knee_lift_march | 0.45 [0.42, 0.48] * | 0.45 [0.42, 0.48] * | -0.04 [-0.07, -0.02] * |
| neck_extension_flexion | 0.10 [0.07, 0.14] * | 0.10 [0.07, 0.14] * | 0.09 [0.06, 0.13] * |
| neck_side_tilt | 0.00 [-0.02, 0.02] | 0.00 [-0.02, 0.02] | -0.06 [-0.10, -0.02] * |
| overhead_reach | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | -0.01 [-0.03, -0.00] * |
| overhead_triceps | 0.00 [0.00, 0.00] | 0.01 [0.00, 0.04] | 0.00 [0.00, 0.00] |
| side_lunge | -0.01 [-0.02, 0.01] | 0.06 [0.04, 0.09] * | -0.01 [-0.02, 0.01] |
| standing_knee_hug | 0.01 [0.00, 0.02] * | 0.02 [0.01, 0.04] * | 0.00 [-0.00, 0.01] |
| standing_quad_stretch | -0.00 [-0.00, -0.00] | -0.00 [-0.00, -0.00] * | -0.00 [-0.00, -0.00] * |
| standing_side_bend | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| star_stretch | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| wide_fold_clasp | 0.06 [0.04, 0.07] * | 0.01 [0.00, 0.02] * | 0.01 [-0.00, 0.02] |
| wide_squat_shoulder_twist | 0.00 [-0.00, 0.00] | -0.00 [-0.01, 0.00] | -0.00 [-0.01, 0.00] |

### P1. Exercise files used (library/, SHA-256 at run time)

| exercise id | deck | file | SHA-256 | authored facing | same file in both runs |
|---|---|---|---|---|---|
| clasp_push_forward | E03 | clasp_push_forward.exercise.json | `778b3438e94282971d4ef257e037b64ffedcb4f5e771572fe6b0187bdb4eb014` | auto | yes |
| cross_body_shoulder | E06 | cross_body_shoulder.exercise.json | `b311773f654fd5bc3f3ddc4878123d75eb2341f706f3cf9bd4a1f7b2c160ba59` | auto | yes |
| crossed_leg_fold | E08 | crossed_leg_fold.exercise.json | `f56ca6ac226f4f7e32209e59f67c6ef32edc524e06bd479ec29fa42111df46cb` | auto | yes |
| forward_lunge_hold | E13 | forward_lunge_hold.exercise.json | `7f083af14cee85f2b75e04fb54aadd37f15cf4eef07ad26543a15692c36b883b` | auto | yes |
| goalpost_chest_opener | - | goalpost_chest_opener.exercise.json | `643039ab573d68f228eca44d13378ba8529765445bf5d904fd89f004d922af1d` | front | yes |
| hands_behind_back_opener | E04 | hands_behind_back_opener.exercise.json | `b55cd233a84a6426559aff899b9a9312d31f8f6da91e4939638753abeabe4983` | auto | yes |
| knee_lift_march | - | knee_lift_march.exercise.json | `8971a66cd1c5987fc927b6d22ea9e9c9853852ca4674e778da3ba78ce912b2b8` | auto | yes |
| neck_extension_flexion | E02 | neck_extension_flexion.exercise.json | `d66390ea6f9cfe58f15e7ea5001ae46e3472ebddb3b79ecfd3a73d4c88c46a1b` | auto | yes |
| neck_side_tilt | E01 | neck_side_tilt.exercise.json | `45fbad315ca4760525c109d66b4619f04cd40a5259fd9871a01a7b1b7151afff` | auto | yes |
| overhead_reach | - | overhead_reach.exercise.json | `bfddf958ebb7e04de66e87422defe54e036d03f98d5b951d248521a82cced11e` | auto | yes |
| overhead_triceps | E05 | overhead_triceps.exercise.json | `a154dbfcf746a4c812bd75765ef2c7adb2d6e3d8226700ed9ae8684019f1e953` | auto | yes |
| side_lunge | - | side_lunge.exercise.json | `960d914e3f234d968b6aa223ab47fc7d16e4aa0fd1c219b4614e6c06c9e6bf13` | auto | yes |
| standing_knee_hug | E10 | standing_knee_hug.exercise.json | `0c241a18eace406a880e6bd9b3bbf8addfa26bb99ca3023d513ae24a6dd6117c` | auto | yes |
| standing_quad_stretch | E11 | standing_quad_stretch.exercise.json | `2d1c8d39427ef5d7344a176422bb35b379cccd343ec8c32f34e178cb4c7c5cc2` | auto | yes |
| standing_side_bend | E07 | standing_side_bend.exercise.json | `02c021bae5bad225a009cc91f836ac659034ac56052078f841e77039c4c975f5` | auto | yes |
| star_stretch | - | star_stretch.exercise.json | `966ab72a564d8c0633d9a021e2e73e88055e6b827eb15d42bc3721b25170bdc3` | front | yes |
| wide_fold_clasp | E09 | wide_fold_clasp.exercise.json | `1d947e8df62cab0924507d204d2318d0517a333d4bb917b2117a344b63498068` | auto | yes |
| wide_squat_shoulder_twist | E12 | wide_squat_shoulder_twist.exercise.json | `a381ff3b9f2c91e6854aa4610ee2a53aa62e6adb894f1a7ea0f6d9d4789b0d70` | auto | yes |
| (not used) | - | courses.json | `dba977374ed660685831be2181887fde597547ac6fff88d70df68b7a0c144dbf` | - | - |
| (not used) | - | README.md | `bca5f336aea0e104956201e6674f947e3a91909b179fb5551c379780a9f3f08e` | - | - |

### P2. posekiosk/ source files loaded by the runs (SHA-256; no git history exists)

Run starts: viewplan 2026-11-15 22:06:46, grading 2026-11-15 20:56:22 (local). Last column: file modification time and whether it predates the start of every run that loaded it.

| file | SHA-256 | loaded by | modified |
|---|---|---|---|
| posekiosk/__init__.py | `fdc7acd0bada49266fb30c0f187cce67521f4ab359436899244e8ec67ca3136b` | both | 20:42:25 ok |
| posekiosk/core/__init__.py | `84f6b1ad9fc39d463cb477a3c60b74eea3b43fef39a43f66923d38e3992ae565` | both | 20:42:25 ok |
| posekiosk/core/camera.py | `a29f17a771f938c0a34783adf3461361a388d77f05810b278019bffd1d1d7197` | both | 20:42:25 ok |
| posekiosk/core/paths.py | `ca71fccbd1a7aac21ff931effd302b0d9158a16ed281e9c573d7e59209f60efc` | both | 20:42:25 ok |
| posekiosk/core/rot.py | `7fcdafa10948460a4f66746721bc907cea819ff1276418c822171515dcf81a2e` | both | 20:42:25 ok |
| posekiosk/core/skeleton_def.py | `33a1d35333b5b33751a77aa5dea9a53eea411a45b2cdd5830754fa3c064f5d2b` | both | 20:42:25 ok |
| posekiosk/core/types.py | `7619a0243e1549c3fdc9ea62eb9798bdd95e93d1e6fa76db7127db577d9e9679` | both | 20:42:25 ok |
| posekiosk/engine/__init__.py | `c6e5344711bc23ce82a2668f2a18a04c25d26b501a821c4455634b2ac6f08d98` | grading | 20:42:25 ok |
| posekiosk/engine/body.py | `cb2d7c8fbc0ddab5509413096caa8f911725374a586c8cff7195b47e78e0023e` | grading | 20:42:25 ok |
| posekiosk/kinematics/__init__.py | `a29f4f77619b68dc430174e2396e708a576b97ba69e10915aa3b8d434f637b4e` | both | 20:42:25 ok |
| posekiosk/kinematics/anatomy.py | `479eebbca4daa1268f2af9348685354836598e54a51527d0095cff649deba5e9` | both | 20:42:25 ok |
| posekiosk/kinematics/body_volume.py | `5dea7318bccd8e58e0918efbfe8ca5f43b0f8482f96c349a1eefe99cbabe4537` | both | 20:42:25 ok |
| posekiosk/kinematics/fk.py | `fe94449d140fd5980ed08a2b06aee7564e1750864188990ab80d7f4d8494cbd4` | both | 20:42:25 ok |
| posekiosk/kinematics/limits.py | `8a1a09e3aaf943461b3eed5e3d30cefb2152c355bbcf15d9c1614664f56474fd` | both | 20:42:25 ok |
| posekiosk/kinematics/poseops.py | `92fd7c2ce5b52dcd23b65b50cf9950b9f1b2bb7d5435966841e113cfcebee8d2` | both | 20:42:25 ok |
| posekiosk/perception/__init__.py | `b76ef423abd5e04d6af0e78add5aee711439956cb95e48aa73b7d5352c125662` | both | 20:42:25 ok |
| posekiosk/perception/blazepose.py | `1eb6f7a91e1cdc0e60db5a2493f67887928e608a5075cdc31155db790ebddc23` | both | 20:42:25 ok |
| posekiosk/perception/imaging.py | `9e5025c6b2c43657a79c766e0fcf4e51a5daeafc78fdeaac547e833c2e3fa971` | both | 20:42:25 ok |
| posekiosk/perception/layouts.py | `fc9bd088f6bc1d47833cc509f76d01efb69d314d7b64b599becde5aa0202bbd8` | both | 20:42:25 ok |
| posekiosk/posekit/__init__.py | `24ee98ff2bb0949fca9655ef94dade9cfd2e55d766e24464b0ab699695f5c62c` | both | 20:42:25 ok |
| posekiosk/posekit/compiler.py | `13a15ceec52e61e463669bff989e6a8d9e0036560bfb1625fb18d9fcfbdce4dd` | both | 20:42:25 ok |
| posekiosk/posekit/io.py | `40897b7f3666d8d874e7e751942f3001286544962e9771b9fde0017cce9e77f7` | both | 20:42:25 ok |
| posekiosk/posekit/schema.py | `04ae788a6a1385b88c0f03146f4b384d2e367321db21e67c2956e1d2dc0e382c` | both | 20:42:25 ok |
| posekiosk/posekit/viewplan.py | `3c0c8bd7b64b3770de4d0d768b3d88e9215259f05586dea921c133dd5d205aa8` | both | 20:42:25 ok |
| posekiosk/scoring/__init__.py | `b25832e1a143c298cdf0ba75450c8026693ec34c705f03b934f5570462389189` | both | 20:42:25 ok |
| posekiosk/scoring/adapt.py | `6a39b56307cf24491996671104252a713db03bafc3b48e1c350cb244d0972d40` | grading | 20:42:25 ok |
| posekiosk/scoring/cues.py | `832b6968c38662898cda79e174cb74ef2f552b469ce48c8f73dba5e5cdaa9207` | grading | 20:42:25 ok |
| posekiosk/scoring/grade.py | `92f541f22cb0de7b937275ccf1b1782967909b2a3608b3c571df969ad7fa7e76` | both | 20:42:25 ok |
| posekiosk/scoring/matcher.py | `22b9c6a04dbf7c1115a5edd5b5cfc6094d785ab2b655c62d7500e88d4055ea54` | both | 20:42:25 ok |
| posekiosk/scoring/runner.py | `7496181ab687b6d659b568daef9ee4ad40461a54861009084772011fc033e757` | grading | 20:42:25 ok |
| posekiosk/scoring/synth.py | `9f7774d967d40808cbff9d5a5a7ed65952f1bf7b0c840748111998798032181c` | both | 20:42:25 ok |

### P3. Harness files (SHA-256 recorded by the runs; modification time)

* `research/bench/experiments/E1_common.py`: `04c45bb0d34c1ad519ad5e5ab37fd3292f325fdeaf546fd4568801f9bf2e21d5` (20:53:44 ok)
* `research/bench/experiments/E1_grading.py`: `2d57d6e314cffa2f229987550182ff4426103e25c9115068cff6888df6452cfe` (20:51:24 ok)
* `research/bench/experiments/E1_viewplan.py`: `097917b434b856543e6ebd823bce63c3bbf60eceaf205041111c4aaefad29c87` (20:42:25 ok)

Environment: {"date": "2026-11-14", "python": "3.13.17", "implementation": "CPython", "platform": "Windows-11-10.0.26300-SP0", "processor": "Intel64 Family 6 Model 189 Stepping 1, GenuineIntel", "cpu_count": 8, "numpy": "2.4.6", "scipy": "1.18.1", "openvino": "2026.4.1", "matplotlib": "3.11.2", "threads": {"OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}, "priority": "BELOW_NORMAL_PRIORITY_CLASS (0x4000)"}

Run times: viewplan 695.1 s, grading 2205.4 s.
