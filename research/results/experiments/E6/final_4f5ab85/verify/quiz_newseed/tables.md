# E6 verification quiz run `newseed` (kiosk camera, visitors 200-299)

**this run**: 42 confusable pairs at 1 %, base rate 87.1 %, D_cam >= 3 precision 94.0 % (283 pairs); per performance: correct 88.2 %, confused 0.79 %, rejected 11.0 %

| measure | Spearman vs confusion | vs rank error | vs margin | AUC | precision top-n | two-way 95 % Spearman | two-way 95 % AUC |
|---|---|---|---|---|---|---|---|
| D_cam | -0.458 | -0.475 | +0.524 | 0.858 | 94.0 % | [-0.638, -0.122] | [0.631, 0.967] |
| D_3d | +0.111 | +0.034 | +0.122 | 0.376 | 86.2 % | [-0.126, +0.321] | [0.239, 0.611] |
| joint | +0.075 | +0.050 | +0.054 | 0.396 | 86.2 % | - | - |
| n2d_mean | -0.316 | -0.302 | +0.422 | 0.744 | 89.8 % | - | - |
| n2d_max | -0.133 | -0.163 | +0.297 | 0.579 | 88.3 % | [-0.336, +0.081] | [0.419, 0.820] |
| n2d_vis_max | -0.472 | -0.467 | +0.536 | 0.877 | 93.3 % | [-0.636, -0.138] | [0.646, 0.962] |
| a2d_max | +0.014 | -0.007 | +0.076 | 0.478 | 86.6 % | - | - |
| pose_omega0 | -0.361 | -0.278 | +0.391 | 0.792 | 92.9 % | - | - |
| pose_dist0 | -0.273 | -0.236 | +0.319 | 0.734 | 90.5 % | [-0.521, +0.145] | [0.331, 0.906] |
