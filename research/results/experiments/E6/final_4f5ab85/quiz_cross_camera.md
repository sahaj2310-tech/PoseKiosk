| measured with | predictor computed for | Spearman vs rank error | vs confusion | vs margin |
|---|---|---|---|---|
| kiosk | kiosk | -0.426 [-0.453, -0.388] | -0.421 [-0.441, -0.387] | 0.515 [0.508, 0.523] |
| kiosk | steep | -0.426 [-0.448, -0.388] | -0.419 [-0.440, -0.384] | 0.503 [0.497, 0.512] |
| kiosk | level | -0.384 [-0.419, -0.348] | -0.383 [-0.406, -0.351] | 0.516 [0.509, 0.524] |
| kiosk | (view-independent D_3d) | 0.004 [-0.015, 0.057] | 0.064 [0.046, 0.103] | 0.118 [0.112, 0.125] |
| steep | kiosk | -0.428 [-0.453, -0.382] | -0.458 [-0.465, -0.399] | 0.505 [0.492, 0.514] |
| steep | steep | -0.419 [-0.452, -0.371] | -0.457 [-0.462, -0.396] | 0.494 [0.482, 0.503] |
| steep | level | -0.397 [-0.418, -0.350] | -0.412 [-0.428, -0.359] | 0.499 [0.485, 0.507] |
| steep | (view-independent D_3d) | 0.067 [0.042, 0.107] | 0.127 [0.099, 0.152] | 0.111 [0.099, 0.123] |
| level | kiosk | -0.436 [-0.443, -0.383] | -0.363 [-0.383, -0.334] | 0.501 [0.495, 0.507] |
| level | steep | -0.434 [-0.439, -0.382] | -0.365 [-0.386, -0.337] | 0.494 [0.487, 0.499] |
| level | level | -0.430 [-0.435, -0.373] | -0.346 [-0.365, -0.310] | 0.520 [0.513, 0.525] |
| level | (view-independent D_3d) | -0.038 [-0.056, 0.029] | 0.044 [0.019, 0.091] | 0.126 [0.120, 0.132] |

Agreement of D_cam between cameras: kiosk vs steep: Spearman 0.983, pairs below 3 only for kiosk: 0, only for steep: 8; kiosk vs level: Spearman 0.907, pairs below 3 only for kiosk: 8, only for level: 3; steep vs level: Spearman 0.857, pairs below 3 only for steep: 15, only for level: 2

Pairs flagged (D_cam < 3) for one camera only - mean worse-direction rank error measured with the flagging camera vs with the other camera:

| flagged only for | not for | pairs | rank error, flagging camera | rank error, other camera | difference (pp, 95 % CI) | same difference over concordant pairs | difference-in-differences | confusion, flagging / other | pairs worse with flagging camera / better |
|---|---|---|---|---|---|---|---|---|---|
| kiosk | level | 8 | 9.4 % | 0.1 % | 9.2 [7.7, 10.8] | 0.3 [-0.0, 0.6] | 9.0 [7.5, 10.4] | 2.1 / 0.1 % | 7 / 0 |
| steep | kiosk | 8 | 7.1 % | 5.8 % | 1.3 [-0.9, 3.6] | 0.2 [-0.3, 0.7] | 1.1 [-0.9, 3.1] | 2.2 / 0.9 % | 5 / 1 |
| steep | level | 15 | 12.1 % | 2.0 % | 10.1 [8.6, 11.7] | 0.3 [-0.2, 0.8] | 9.8 [8.5, 11.1] | 1.8 / 0.4 % | 9 / 2 |
| level | kiosk | 3 | 2.5 % | 2.0 % | 0.5 [-1.2, 2.0] | -0.3 [-0.6, 0.0] | 0.8 [-1.0, 2.4] | 1.0 / 1.0 % | 1 / 0 |
| level | steep | 2 | 0.0 % | 0.0 % | 0.0 [0.0, 0.0] | -0.3 [-0.7, 0.2] | 0.3 [-0.2, 0.7] | 0.0 / 0.0 % | 0 / 0 |