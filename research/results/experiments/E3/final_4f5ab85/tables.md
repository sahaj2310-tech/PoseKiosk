# E3 generated tables

## Identity check of the literal ablation (a): an oracle 'learned depth' equal to the target's own depths

Max |score difference| product vs 'observed sign := target sign': segment level 0, exercise level 0.996 over 43056 observations.

## E3-A: straight arm raised forward, upper-arm segment, all four cameras pooled (60 trials per cell)

False penalty = kernel score < 0.5 on a correct performance; twin accepted = kernel >= 0.5 on the depth twin.

### false penalty % on correct performances, by out-of-plane tilt of the target segment (deg)

| variant | 0-10 | 10-20 | 20-30 | 30-45 | 45-60 | 60-90 |
|---|---|---|---|---|---|---|
| product (min over sign, attenuation) | 1.3 [1.0, 1.6] | 1.0 [0.6, 1.5] | 1.2 [0.9, 1.6] | 1.4 [0.8, 2.0] | 1.3 [0.6, 1.9] | 0.9 [0.3, 1.6] |
| product + learned depth cue 6 cm (soft, shipped) | 1.3 [1.0, 1.6] | 1.0 [0.6, 1.4] | 1.3 [1.0, 1.7] | 1.4 [0.8, 1.9] | 1.3 [0.6, 2.0] | 0.9 [0.3, 1.6] |
| (a) sign decided by depth cue 3 cm | 1.9 [1.5, 2.2] | 1.9 [1.4, 2.5] | 1.4 [1.0, 1.8] | 1.4 [0.8, 2.1] | 1.3 [0.6, 1.9] | 0.9 [0.3, 1.6] |
| (a) sign decided by depth cue 6 cm | 2.7 [2.3, 3.2] | 5.7 [4.9, 6.7] | 4.4 [3.7, 5.0] | 2.8 [2.1, 3.7] | 1.3 [0.6, 1.9] | 0.9 [0.3, 1.6] |
| (a) sign decided by depth cue 10 cm | 3.2 [2.8, 3.6] | 9.9 [8.7, 11.2] | 7.7 [6.9, 8.5] | 9.0 [7.6, 10.6] | 5.4 [4.0, 6.8] | 2.4 [1.4, 3.6] |
| (a) sign decided by exact depth (oracle) | 1.3 [1.0, 1.6] | 1.0 [0.6, 1.4] | 1.2 [0.9, 1.6] | 1.4 [0.8, 2.0] | 1.3 [0.6, 1.9] | 0.9 [0.3, 1.6] |
| (a, literal) observed sign := goal target's sign | 1.3 [1.0, 1.6] | 1.0 [0.6, 1.5] | 1.2 [0.9, 1.6] | 1.4 [0.8, 2.0] | 1.3 [0.6, 1.9] | 0.9 [0.3, 1.6] |
| (b) no noise attenuation | 19.4 [18.4, 20.4] | 14.9 [13.5, 16.5] | 15.6 [14.5, 16.7] | 8.8 [7.5, 10.3] | 4.5 [3.3, 5.7] | 2.7 [1.7, 3.7] |
| (c) = (a) cue 6 cm + (b) | 22.4 [21.3, 23.5] | 21.5 [19.9, 23.3] | 19.1 [17.8, 20.4] | 10.1 [8.5, 11.8] | 4.6 [3.4, 5.9] | 2.7 [1.7, 3.7] |

### depth twin accepted %, by out-of-plane tilt of the target segment (deg)

| variant | 0-10 | 10-20 | 20-30 | 30-45 | 45-60 | 60-90 |
|---|---|---|---|---|---|---|
| product (min over sign, attenuation) | 97.6 [97.2, 98.0] | 97.1 [96.4, 97.7] | 96.6 [96.0, 97.2] | 93.0 [91.7, 94.3] | 95.5 [94.2, 96.7] | 98.9 [98.1, 99.4] |
| product + learned depth cue 6 cm (soft, shipped) | 97.6 [97.1, 98.0] | 91.2 [90.2, 92.3] | 72.2 [71.2, 73.2] | 16.0 [14.7, 17.5] | 5.6 [4.4, 7.0] | 1.6 [0.8, 2.4] |
| (a) sign decided by depth cue 3 cm | 90.4 [89.9, 91.0] | 62.4 [61.4, 63.3] | 57.4 [56.8, 58.1] | 3.3 [2.5, 4.2] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| (a) sign decided by depth cue 6 cm | 90.7 [90.2, 91.2] | 64.0 [63.0, 65.1] | 59.3 [58.6, 60.0] | 6.0 [4.9, 7.2] | 0.8 [0.4, 1.4] | 0.1 [0.0, 0.3] |
| (a) sign decided by depth cue 10 cm | 91.3 [90.8, 92.0] | 67.6 [66.4, 69.0] | 63.2 [62.3, 64.2] | 10.9 [9.4, 12.4] | 5.1 [3.7, 6.4] | 3.3 [2.2, 4.4] |
| (a) sign decided by exact depth (oracle) | 90.3 [89.8, 90.9] | 62.2 [61.2, 63.2] | 57.1 [56.5, 57.8] | 2.6 [1.9, 3.4] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| (a, literal) observed sign := goal target's sign | 97.6 [97.1, 98.0] | 97.1 [96.4, 97.8] | 96.6 [96.0, 97.1] | 93.0 [91.6, 94.2] | 95.5 [94.3, 96.6] | 98.9 [98.2, 99.6] |
| (b) no noise attenuation | 76.5 [75.5, 77.6] | 79.4 [77.9, 81.0] | 83.8 [82.6, 85.0] | 80.4 [78.6, 82.3] | 89.6 [87.9, 91.3] | 96.2 [95.0, 97.4] |
| (c) = (a) cue 6 cm + (b) | 68.9 [67.7, 70.0] | 48.4 [47.0, 49.8] | 50.2 [49.2, 51.2] | 2.8 [2.0, 3.7] | 1.2 [0.6, 1.9] | 0.3 [0.0, 0.8] |

### median effective error on correct performances (deg) / AUC correct vs twin

| variant | 0-10 | 10-20 | 20-30 | 30-45 | 45-60 | 60-90 |
|---|---|---|---|---|---|---|
| product (min over sign, attenuation) | 5.8 / 0.53 | 5.6 / 0.60 | 5.8 / 0.59 | 5.7 / 0.74 | 5.4 / 0.72 | 5.7 / 0.58 |
| product + learned depth cue 6 cm (soft, shipped) | 5.8 / 0.53 | 5.7 / 0.64 | 5.8 / 0.67 | 5.7 / 0.97 | 5.4 / 0.98 | 5.7 / 1.00 |
| (a) sign decided by depth cue 3 cm | 6.0 / 0.56 | 5.7 / 0.72 | 5.8 / 0.72 | 5.7 / 0.99 | 5.4 / 1.00 | 5.7 / 1.00 |
| (a) sign decided by depth cue 6 cm | 6.1 / 0.55 | 6.0 / 0.70 | 6.1 / 0.70 | 5.8 / 0.98 | 5.4 / 1.00 | 5.7 / 1.00 |
| (a) sign decided by depth cue 10 cm | 6.2 / 0.54 | 6.4 / 0.66 | 6.4 / 0.66 | 6.2 / 0.95 | 5.7 / 0.97 | 5.8 / 0.98 |
| (a) sign decided by exact depth (oracle) | 5.9 / 0.57 | 5.6 / 0.73 | 5.8 / 0.72 | 5.7 / 1.00 | 5.4 / 1.00 | 5.7 / 1.00 |
| (a, literal) observed sign := goal target's sign | 5.8 / 0.53 | 5.6 / 0.60 | 5.8 / 0.59 | 5.7 / 0.74 | 5.4 / 0.72 | 5.7 / 0.58 |
| (b) no noise attenuation | 8.1 / 0.52 | 7.8 / 0.59 | 8.1 / 0.56 | 6.8 / 0.71 | 6.0 / 0.70 | 6.1 / 0.58 |
| (c) = (a) cue 6 cm + (b) | 8.4 / 0.54 | 8.8 / 0.70 | 8.6 / 0.70 | 6.9 / 0.99 | 6.0 / 1.00 | 6.1 / 1.00 |

### paired risk differences against the product (E3-A, correct performances with tilt >= 20 deg)

| comparison | false-penalty difference (pp) [95% CI] |
|---|---|
| (a) sign decided by depth cue 3 cm minus product | +0.1 [+0.0, +0.1] |
| (a) sign decided by depth cue 6 cm minus product | +1.9 [+1.6, +2.2] |
| (a) sign decided by depth cue 10 cm minus product | +5.7 [+5.2, +6.2] |
| (a) sign decided by exact depth (oracle) minus product | +0.0 [+0.0, +0.0] |
| (b) no noise attenuation minus product | +9.6 [+8.9, +10.2] |
| (c) = (a) cue 6 cm + (b) minus product | +11.7 [+11.0, +12.4] |
| product + learned depth cue 6 cm (soft, shipped) minus product | +0.0 [+0.0, +0.1] |
| twin accepted: (a) sign decided by depth cue 6 cm minus product | -64.2 [-64.8, -63.6] |
| twin accepted: (a) sign decided by exact depth (oracle) minus product | -66.1 [-66.7, -65.6] |
| twin accepted: product + learned depth cue 6 cm (soft, shipped) minus product | -54.6 [-55.3, -53.9] |

## E3-B: library legs through the product runner (adult 1.75 m, kiosk camera, true scale)

| variant | mean goal score [95% CI] | false reject of goals @0.70 % [95% CI] | false accept of start @0.70 % | mean start score | AUC goal vs start | withheld at goal % |
|---|---|---|---|---|---|---|
| product (min over sign, attenuation) | 0.822 [0.817, 0.828] | 14.0 [13.1, 14.9] | 0.1 | 0.030 | 0.958 | 5.8 |
| product + learned depth cue 6 cm (soft, shipped) | 0.813 [0.808, 0.819] | 15.1 [14.2, 16.0] | 0.0 | 0.028 | 0.959 | 5.7 |
| (a) sign decided by depth cue 6 cm | 0.734 [0.727, 0.740] | 30.6 [29.3, 31.9] | 0.1 | 0.023 | 0.957 | 6.0 |
| (a, literal) observed sign := goal target's sign | 0.822 [0.816, 0.828] | 14.0 [13.2, 14.9] | 0.0 | 0.030 | 0.958 | 5.7 |
| (b) no noise attenuation | 0.655 [0.648, 0.663] | 50.0 [48.5, 51.3] | 0.0 | 0.025 | 0.967 | 3.6 |
| (c) = (a) cue 6 cm + (b) | 0.543 [0.536, 0.549] | 70.4 [69.1, 71.6] | 0.0 | 0.016 | 0.965 | 3.7 |

### matched operating point: one threshold per variant at 5 % false accept of half-way poses (recommended facing, 0.7 % noise); AUC goal vs half-way is threshold-free

| variant | threshold | AUC goal vs half (all cells) | AUC goal vs half by noise 0.35% / 0.70% / 1.40% / 2.10% | FR goals % at matched threshold, all cells [95% CI] | FR by noise 0.35% / 0.70% / 1.40% / 2.10% | FA half-way %, all cells |
|---|---|---|---|---|---|---|
| product (min over sign, attenuation) | 0.544 | 0.937 | 0.956 / 0.962 / 0.938 / 0.900 | 8.7 [8.0, 9.3] | 5.2 / 4.6 / 8.3 / 16.5 | 7.9 |
| product + learned depth cue 6 cm (soft, shipped) | 0.543 | 0.937 | 0.954 / 0.962 / 0.938 / 0.901 | 8.8 [8.1, 9.5] | 5.9 / 4.9 / 8.1 / 16.4 | 7.5 |
| (a) sign decided by depth cue 6 cm | 0.523 | 0.917 | 0.929 / 0.932 / 0.921 / 0.893 | 15.7 [14.7, 16.7] | 14.7 / 14.1 / 14.6 / 19.4 | 7.6 |
| (a, literal) observed sign := goal target's sign | 0.542 | 0.936 | 0.958 / 0.961 / 0.938 / 0.900 | 8.5 [7.9, 9.3] | 5.1 / 4.5 / 8.2 / 16.4 | 7.5 |
| (b) no noise attenuation | 0.505 | 0.888 | 0.960 / 0.960 / 0.915 / 0.880 | 27.9 [26.7, 29.0] | 4.6 / 5.9 / 30.6 / 70.5 | 6.1 |
| (c) = (a) cue 6 cm + (b) | 0.476 | 0.872 | 0.912 / 0.920 / 0.891 / 0.883 | 41.5 [40.0, 42.8] | 19.8 / 23.3 / 47.1 / 75.7 | 4.6 |

### matched operating point by heading offset (deg): AUC goal vs half / FR goals % at the matched threshold

| variant | -60 | -45 | -30 | -15 | +0 | +15 | +30 | +45 | +60 |
|---|---|---|---|---|---|---|---|---|---|
| product (min over sign, attenuation) | 0.901 / 15.9 | 0.929 / 12.9 | 0.952 / 8.5 | 0.974 / 3.4 | 0.974 / 3.8 | 0.956 / 5.7 | 0.948 / 8.5 | 0.934 / 10.6 | 0.945 / 8.7 |
| product + learned depth cue 6 cm (soft, shipped) | 0.899 / 16.5 | 0.928 / 12.5 | 0.952 / 8.5 | 0.973 / 4.7 | 0.974 / 4.0 | 0.956 / 5.9 | 0.947 / 8.5 | 0.935 / 10.4 | 0.947 / 8.3 |
| (a) sign decided by depth cue 6 cm | 0.884 / 20.8 | 0.904 / 24.1 | 0.930 / 18.2 | 0.953 / 10.4 | 0.957 / 8.7 | 0.930 / 13.6 | 0.931 / 14.2 | 0.921 / 16.1 | 0.934 / 15.2 |
| (a, literal) observed sign := goal target's sign | 0.900 / 15.9 | 0.926 / 12.5 | 0.952 / 8.5 | 0.974 / 3.2 | 0.975 / 3.6 | 0.958 / 5.3 | 0.946 / 8.5 | 0.933 / 10.8 | 0.946 / 8.5 |
| (b) no noise attenuation | 0.872 / 29.5 | 0.887 / 32.6 | 0.911 / 29.2 | 0.939 / 20.6 | 0.913 / 23.7 | 0.910 / 25.8 | 0.877 / 29.7 | 0.870 / 31.8 | 0.886 / 28.0 |
| (c) = (a) cue 6 cm + (b) | 0.844 / 43.2 | 0.872 / 48.7 | 0.890 / 45.1 | 0.924 / 36.4 | 0.896 / 36.2 | 0.888 / 37.7 | 0.862 / 40.7 | 0.866 / 44.7 | 0.880 / 40.5 |

### by noise level (sigma as % of body height in pixels): mean goal score / FR@0.70 % / within-cell SD / FA@0.70 %

| variant | 0.35 % | 0.70 % | 1.40 % | 2.10 % |
|---|---|---|---|---|
| product (min over sign, attenuation) | 0.911 / 5.5 / 0.043 / 0.0 | 0.878 / 6.6 / 0.072 / 0.0 | 0.795 / 15.6 / 0.102 / 0.1 | 0.705 / 28.3 / 0.129 / 0.2 |
| product + learned depth cue 6 cm (soft, shipped) | 0.893 / 8.2 / 0.068 / 0.0 | 0.867 / 8.1 / 0.082 / 0.0 | 0.791 / 16.1 / 0.104 / 0.0 | 0.704 / 28.2 / 0.129 / 0.2 |
| (a) sign decided by depth cue 6 cm | 0.780 / 26.0 / 0.157 / 0.0 | 0.761 / 28.6 / 0.170 / 0.0 | 0.725 / 30.6 / 0.147 / 0.1 | 0.669 / 37.1 / 0.145 / 0.3 |
| (a, literal) observed sign := goal target's sign | 0.912 / 5.3 / 0.044 / 0.0 | 0.878 / 6.8 / 0.071 / 0.0 | 0.794 / 15.6 / 0.100 / 0.1 | 0.705 / 28.5 / 0.128 / 0.1 |
| (b) no noise attenuation | 0.879 / 6.2 / 0.067 / 0.0 | 0.779 / 18.1 / 0.105 / 0.0 | 0.558 / 77.3 / 0.139 / 0.0 | 0.406 / 98.2 / 0.123 / 0.0 |
| (c) = (a) cue 6 cm + (b) | 0.700 / 41.0 / 0.189 / 0.0 | 0.638 / 52.4 / 0.188 / 0.0 | 0.474 / 89.1 / 0.155 / 0.0 | 0.361 / 99.0 / 0.124 / 0.0 |

### between-heading SD of the mean goal score (per leg over -60..+60 deg, averaged over legs) by noise level

| variant | 0.35 % | 0.70 % | 1.40 % | 2.10 % |
|---|---|---|---|---|
| product (min over sign, attenuation) | 0.081 (max leg 0.505) | 0.074 (max leg 0.423) | 0.081 (max leg 0.395) | 0.113 (max leg 0.383) |
| product + learned depth cue 6 cm (soft, shipped) | 0.091 (max leg 0.493) | 0.078 (max leg 0.422) | 0.082 (max leg 0.392) | 0.113 (max leg 0.386) |
| (a) sign decided by depth cue 6 cm | 0.127 (max leg 0.430) | 0.106 (max leg 0.419) | 0.094 (max leg 0.407) | 0.112 (max leg 0.367) |
| (a, literal) observed sign := goal target's sign | 0.081 (max leg 0.494) | 0.075 (max leg 0.423) | 0.082 (max leg 0.411) | 0.112 (max leg 0.386) |
| (b) no noise attenuation | 0.083 (max leg 0.473) | 0.080 (max leg 0.366) | 0.072 (max leg 0.289) | 0.074 (max leg 0.202) |
| (c) = (a) cue 6 cm + (b) | 0.122 (max leg 0.403) | 0.098 (max leg 0.282) | 0.078 (max leg 0.246) | 0.070 (max leg 0.180) |

### by heading offset from the recommended facing (deg): mean goal score / FR@0.70 %

| variant | -60 | -45 | -30 | -15 | +0 | +15 | +30 | +45 | +60 |
|---|---|---|---|---|---|---|---|---|---|
| product (min over sign, attenuation) | 0.759 / 21.8 | 0.778 / 19.3 | 0.830 / 13.1 | 0.870 / 7.6 | 0.870 / 10.0 | 0.850 / 9.5 | 0.823 / 13.8 | 0.808 / 15.2 | 0.813 / 15.7 |
| product + learned depth cue 6 cm (soft, shipped) | 0.751 / 23.3 | 0.773 / 19.7 | 0.821 / 14.2 | 0.853 / 10.2 | 0.861 / 11.2 | 0.842 / 10.8 | 0.812 / 15.2 | 0.801 / 15.5 | 0.807 / 16.1 |
| (a) sign decided by depth cue 6 cm | 0.681 / 36.2 | 0.680 / 36.7 | 0.726 / 32.2 | 0.776 / 25.6 | 0.792 / 25.0 | 0.757 / 26.7 | 0.740 / 30.3 | 0.725 / 29.9 | 0.727 / 32.8 |
| (a, literal) observed sign := goal target's sign | 0.759 / 21.6 | 0.779 / 18.9 | 0.831 / 13.1 | 0.869 / 8.0 | 0.870 / 10.0 | 0.853 / 9.5 | 0.821 / 14.0 | 0.806 / 15.5 | 0.813 / 15.7 |
| (b) no noise attenuation | 0.623 / 51.3 | 0.623 / 52.1 | 0.665 / 49.6 | 0.699 / 47.3 | 0.690 / 47.7 | 0.673 / 47.3 | 0.641 / 50.8 | 0.627 / 53.0 | 0.657 / 50.4 |
| (c) = (a) cue 6 cm + (b) | 0.510 / 73.1 | 0.508 / 72.5 | 0.532 / 71.8 | 0.572 / 72.0 | 0.582 / 67.6 | 0.570 / 65.7 | 0.544 / 69.5 | 0.523 / 72.7 | 0.548 / 68.6 |

### active segments of correct goal performances: share with closeness < 0.5 (%), by out-of-plane tilt (deg)

| variant | 0-10 | 10-20 | 20-30 | 30-45 | 45-60 | 60-90 |
|---|---|---|---|---|---|---|
| product (min over sign, attenuation) | 6.4 [5.7, 7.1] (n=4548) | 6.3 [5.7, 6.9] (n=5728) | 6.2 [5.5, 6.8] (n=5748) | 7.8 [7.1, 8.6] (n=5600) | 9.5 [8.6, 10.4] (n=4608) | 8.6 [7.4, 9.8] (n=2136) |
| product + learned depth cue 6 cm (soft, shipped) | 6.5 [5.8, 7.2] (n=4548) | 6.7 [6.0, 7.3] (n=5728) | 7.3 [6.7, 8.0] (n=5748) | 9.6 [8.9, 10.4] (n=5600) | 11.7 [10.8, 12.6] (n=4608) | 10.3 [9.1, 11.6] (n=2136) |
| (a) sign decided by depth cue 6 cm | 8.4 [7.7, 9.2] (n=4548) | 11.6 [10.8, 12.4] (n=5728) | 11.3 [10.5, 12.1] (n=5748) | 11.9 [11.0, 12.7] (n=5600) | 13.5 [12.5, 14.4] (n=4608) | 11.9 [10.6, 13.2] (n=2136) |
| (a, literal) observed sign := goal target's sign | 6.5 [5.7, 7.2] (n=4548) | 6.3 [5.7, 6.9] (n=5728) | 6.2 [5.6, 6.9] (n=5748) | 7.9 [7.2, 8.5] (n=5600) | 9.5 [8.7, 10.3] (n=4608) | 8.5 [7.3, 9.6] (n=2136) |
| (b) no noise attenuation | 17.9 [16.9, 19.0] (n=4548) | 17.5 [16.6, 18.4] (n=5728) | 18.2 [17.3, 19.2] (n=5748) | 18.5 [17.6, 19.5] (n=5600) | 16.2 [15.2, 17.3] (n=4608) | 14.6 [13.2, 16.1] (n=2136) |
| (c) = (a) cue 6 cm + (b) | 22.4 [21.2, 23.7] (n=4548) | 24.7 [23.6, 25.7] (n=5728) | 23.4 [22.4, 24.4] (n=5748) | 23.1 [22.1, 24.2] (n=5600) | 19.8 [18.7, 20.9] (n=4608) | 16.8 [15.3, 18.4] (n=2136) |
