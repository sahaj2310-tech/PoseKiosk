# E6 verification: naive quiz comparators through other cameras and without any camera

Confusion measured with the kiosk camera (E6 run, 200 visitors). Two-way = bootstrap over poses and visitors.

| measure | Spearman vs confusion | vs rank error | vs margin | AUC | precision top-n | two-way 95 % AUC | D_cam minus this (two-way 95 %): Spearman / AUC |
|---|---|---|---|---|---|---|---|
| D_cam (kiosk) | -0.421 | -0.426 | +0.515 | 0.855 | 94.3 % | [0.621, 0.969] | - |
| n2d_mean (kiosk camera) | -0.326 | -0.365 | +0.407 | 0.720 | 90.5 % | [0.594, 0.886] | [-0.346, +0.171] / [-0.206, +0.286] |
| n2d_vis_max (kiosk camera) | -0.451 | -0.458 | +0.522 | 0.872 | 94.7 % | [0.697, 0.968] | [-0.071, +0.128] / [-0.142, +0.056] |
| n2d_mean (level camera) | -0.324 | -0.363 | +0.419 | 0.709 | 90.5 % | [0.581, 0.899] | [-0.372, +0.181] / [-0.246, +0.310] |
| n2d_vis_max (level camera) | -0.448 | -0.470 | +0.551 | 0.887 | 94.7 % | [0.715, 0.970] | [-0.090, +0.163] / [-0.186, +0.062] |
| n2d_mean (steep camera) | -0.325 | -0.364 | +0.403 | 0.723 | 90.8 % | [0.595, 0.881] | [-0.332, +0.161] / [-0.199, +0.276] |
| n2d_vis_max (steep camera) | -0.452 | -0.454 | +0.509 | 0.871 | 95.4 % | [0.683, 0.968] | [-0.073, +0.134] / [-0.141, +0.060] |
| ortho_mean (no camera) | -0.322 | -0.363 | +0.424 | 0.710 | 90.5 % | [0.584, 0.894] | [-0.368, +0.174] / [-0.244, +0.306] |
| ortho_max (no camera) | -0.077 | -0.159 | +0.248 | 0.495 | 89.0 % | [0.326, 0.814] | [-0.746, +0.101] / [-0.156, +0.601] |