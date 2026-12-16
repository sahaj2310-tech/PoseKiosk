# E6 verification quiz run `replica` (kiosk camera, visitors 0-29)

Seed-matched reproduction of `quiz_kiosk/outcomes.npz` visitors 0-29: identical {'outcome': True, 'rank_err': True, 'margin': True}; largest margin difference 0.

**this run**: 28 confusable pairs at 1 %, base rate 91.4 %, D_cam >= 3 precision 96.8 % (283 pairs); per performance: correct 88.1 %, confused 0.75 %, rejected 11.2 %

| measure | Spearman vs confusion | vs rank error | vs margin | AUC | precision top-n | two-way 95 % Spearman | two-way 95 % AUC |
|---|---|---|---|---|---|---|---|
| D_cam | -0.395 | -0.436 | +0.509 | 0.904 | 96.8 % | [-0.540, -0.117] | [0.679, 0.988] |
| D_3d | +0.074 | +0.076 | +0.113 | 0.425 | 91.9 % | [-0.139, +0.247] | [0.247, 0.685] |
| joint | +0.074 | +0.079 | +0.050 | 0.424 | 91.5 % | - | - |
| n2d_mean | -0.234 | -0.284 | +0.397 | 0.741 | 92.9 % | - | - |
| n2d_max | -0.086 | -0.127 | +0.271 | 0.589 | 92.2 % | [-0.259, +0.094] | [0.400, 0.817] |
| n2d_vis_max | -0.402 | -0.435 | +0.516 | 0.913 | 96.8 % | [-0.527, -0.176] | [0.794, 0.987] |
| a2d_max | +0.021 | +0.006 | +0.046 | 0.479 | 91.2 % | - | - |
| pose_omega0 | -0.300 | -0.295 | +0.396 | 0.808 | 95.8 % | - | - |
| pose_dist0 | -0.269 | -0.246 | +0.321 | 0.774 | 94.0 % | [-0.433, +0.073] | [0.337, 0.936] |

**E6 run, same visitors**: 28 confusable pairs at 1 %, base rate 91.4 %, D_cam >= 3 precision 96.8 % (283 pairs); per performance: correct 88.1 %, confused 0.75 %, rejected 11.2 %

| measure | Spearman vs confusion | vs rank error | vs margin | AUC | precision top-n | two-way 95 % Spearman | two-way 95 % AUC |
|---|---|---|---|---|---|---|---|
| D_cam | -0.395 | -0.436 | +0.509 | 0.904 | 96.8 % | [-0.540, -0.117] | [0.679, 0.988] |
| D_3d | +0.074 | +0.076 | +0.113 | 0.425 | 91.9 % | [-0.139, +0.247] | [0.247, 0.685] |
| joint | +0.074 | +0.079 | +0.050 | 0.424 | 91.5 % | - | - |
| n2d_mean | -0.234 | -0.284 | +0.397 | 0.741 | 92.9 % | - | - |
| n2d_max | -0.086 | -0.127 | +0.271 | 0.589 | 92.2 % | [-0.259, +0.094] | [0.400, 0.817] |
| n2d_vis_max | -0.402 | -0.435 | +0.516 | 0.913 | 96.8 % | [-0.527, -0.176] | [0.794, 0.987] |
| a2d_max | +0.021 | +0.006 | +0.046 | 0.479 | 91.2 % | - | - |
| pose_omega0 | -0.300 | -0.295 | +0.396 | 0.808 | 95.8 % | - | - |
| pose_dist0 | -0.269 | -0.246 | +0.321 | 0.774 | 94.0 % | [-0.433, +0.073] | [0.337, 0.936] |
