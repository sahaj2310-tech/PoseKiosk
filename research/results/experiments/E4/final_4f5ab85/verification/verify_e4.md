# E4 verification - re-simulation (reviewer, 2026-11-15)

## Reproduction of the saved main grid

1896 of 1896 re-simulated rows (camera P20_20, draws 0-1, all exercises, statures, forward and return legs) are identical, cell for cell at the CSV's 6 significant digits, to `trials_main.csv`; mismatches: 0.

## Range-of-motion progress (rom2d, Sword / USC style) against POSEKIOSK on the same observations (reproduction set + new seed, forward legs)

n rest trials = 1432, exercises = 18

| metric | rest [95% CI] | ex. > 0.5 | mean at u = 0 / .25 / .5 / .75 / 1 | MAE vs u | monotone | pass@0.70 rest / half / goal | AUC goal/rest |
|---|---|---|---|---|---|---|---|
| posekiosk | 0.021 [0.019, 0.023] | 0 | 0.021 / 0.162 / 0.378 / 0.664 / 0.940 | 0.093 [0.091, 0.095] | 0.994 | 0.000 / 0.011 / 0.989 | 0.999 |
| rom2d_act | 0.043 [0.041, 0.046] | 0 | 0.043 / 0.213 / 0.438 / 0.718 / 0.933 | 0.079 [0.076, 0.081] | 0.973 | 0.000 / 0.038 / 0.949 | 0.995 |
| rom2d_sel | 0.046 [0.044, 0.049] | 0 | 0.046 / 0.217 / 0.443 / 0.719 / 0.930 | 0.077 [0.075, 0.079] | 0.974 | 0.000 / 0.035 / 0.950 | 0.995 |
| rom2d_act_plan | 0.047 [0.044, 0.050] | 0 | 0.047 / 0.210 / 0.427 / 0.689 / 0.879 | 0.099 [0.096, 0.102] | 0.959 | 0.000 / 0.033 / 0.877 | 0.976 |
| cos2d_all_kc | 0.011 [0.009, 0.013] | 0 | 0.011 / 0.205 / 0.445 / 0.731 / 0.884 | 0.130 [0.126, 0.134] | 0.900 | 0.000 / 0.129 / 0.892 | 0.989 |
| oks17_kc | 0.004 [0.003, 0.005] | 0 | 0.004 / 0.057 / 0.195 / 0.465 / 0.917 | 0.178 [0.174, 0.182] | 0.988 | 0.000 / 0.004 / 0.985 | 1.000 |
| cos2d_all | 0.779 [0.770, 0.789] | 15 | 0.779 / 0.824 / 0.876 / 0.954 / 0.993 | 0.388 [0.382, 0.395] | 0.885 | 0.723 / 0.900 / 1.000 | 0.991 |
| cos2d_act | 0.397 [0.379, 0.415] | 6 | 0.397 / 0.490 / 0.631 / 0.866 / 0.991 | 0.254 [0.248, 0.259] | 0.856 | 0.235 / 0.508 / 1.000 | 0.994 |
| oks17 | 0.596 [0.586, 0.605] | 15 | 0.596 / 0.615 / 0.678 / 0.783 / 0.975 | 0.272 [0.267, 0.278] | 0.933 | 0.349 / 0.610 / 1.000 | 1.000 |
| oks_mov | 0.201 [0.192, 0.210] | 1 | 0.201 / 0.262 / 0.375 / 0.593 / 0.970 | 0.157 [0.153, 0.161] | 0.967 | 0.001 / 0.061 / 1.000 | 1.000 |

## New master seed 20261115 (cameras P18_15, P22_28, L19_20)

n rest trials = 1168, exercises = 18

| metric | rest [95% CI] | ex. > 0.5 | mean at u = 0 / .25 / .5 / .75 / 1 | MAE vs u | monotone | pass@0.70 rest / half / goal | AUC goal/rest |
|---|---|---|---|---|---|---|---|
| posekiosk | 0.021 [0.019, 0.023] | 0 | 0.021 / 0.164 / 0.380 / 0.666 / 0.941 | 0.093 [0.091, 0.095] | 0.995 | 0.000 / 0.010 / 0.991 | 0.999 |
| rom2d_act | 0.043 [0.040, 0.046] | 0 | 0.043 / 0.215 / 0.441 / 0.720 / 0.933 | 0.078 [0.075, 0.080] | 0.977 | 0.000 / 0.036 / 0.951 | 0.994 |
| rom2d_sel | 0.047 [0.044, 0.050] | 0 | 0.047 / 0.219 / 0.447 / 0.722 / 0.931 | 0.076 [0.074, 0.079] | 0.978 | 0.000 / 0.033 / 0.953 | 0.993 |
| rom2d_act_plan | 0.047 [0.044, 0.050] | 0 | 0.047 / 0.211 / 0.430 / 0.689 / 0.880 | 0.098 [0.094, 0.101] | 0.963 | 0.000 / 0.033 / 0.880 | 0.975 |
| cos2d_all_kc | 0.011 [0.009, 0.013] | 0 | 0.011 / 0.208 / 0.449 / 0.733 / 0.883 | 0.129 [0.125, 0.134] | 0.902 | 0.000 / 0.131 / 0.890 | 0.988 |
| oks17_kc | 0.004 [0.003, 0.005] | 0 | 0.004 / 0.057 / 0.196 / 0.466 / 0.917 | 0.177 [0.173, 0.182] | 0.988 | 0.000 / 0.003 / 0.985 | 1.000 |
| cos2d_all | 0.780 [0.769, 0.790] | 15 | 0.780 / 0.825 / 0.877 / 0.954 / 0.993 | 0.389 [0.381, 0.396] | 0.886 | 0.723 / 0.902 / 1.000 | 0.991 |
| cos2d_act | 0.398 [0.377, 0.417] | 6 | 0.398 / 0.491 / 0.635 / 0.868 / 0.991 | 0.254 [0.247, 0.260] | 0.857 | 0.237 / 0.509 / 1.000 | 0.994 |
| oks17 | 0.596 [0.586, 0.608] | 15 | 0.596 / 0.616 / 0.678 / 0.784 / 0.975 | 0.272 [0.266, 0.279] | 0.932 | 0.352 / 0.611 / 1.000 | 1.000 |
| oks_mov | 0.202 [0.192, 0.212] | 1 | 0.202 / 0.263 / 0.376 / 0.594 / 0.970 | 0.157 [0.153, 0.161] | 0.967 | 0.002 / 0.061 / 1.000 | 1.000 |

## Where the motion runs along the line of sight

Legs grouped by the share of their moving segments' 3D excursion that shows as image-angle excursion at the visitor's heading (sum of image angles / sum of 3D angles, median over the leg's trials).

| legs | n legs | metric | rest | half | goal | MAE vs u | pass@0.70 rest / half / goal | AUC goal/half |
|---|---|---|---|---|---|---|---|---|
| image share < 0.6 (much motion along the line of sight) | 2 | posekiosk | 0.040 | 0.554 | 0.966 | 0.075 | 0.000 / 0.057 / 1.000 | 1.000 |
| image share < 0.6 (much motion along the line of sight) | 2 | rom2d_act | 0.094 | 0.439 | 0.873 | 0.123 | 0.000 / 0.057 / 0.886 | 0.954 |
| image share < 0.6 (much motion along the line of sight) | 2 | rom2d_sel | 0.072 | 0.452 | 0.904 | 0.083 | 0.000 / 0.000 / 0.943 | 0.998 |
| image share < 0.6 (much motion along the line of sight) | 2 | rom2d_act_plan | 0.103 | 0.446 | 0.687 | 0.203 | 0.000 / 0.114 / 0.557 | 0.748 |
| image share < 0.6 (much motion along the line of sight) | 2 | cos2d_all_kc | 0.002 | 0.196 | 0.445 | 0.295 | 0.000 / 0.000 / 0.193 | 0.764 |
| image share 0.6-0.9 | 10 | posekiosk | 0.019 | 0.368 | 0.949 | 0.091 | 0.000 / 0.002 / 0.995 | 0.995 |
| image share 0.6-0.9 | 10 | rom2d_act | 0.046 | 0.431 | 0.939 | 0.067 | 0.000 / 0.000 / 0.950 | 1.000 |
| image share 0.6-0.9 | 10 | rom2d_sel | 0.045 | 0.430 | 0.941 | 0.067 | 0.000 / 0.000 / 0.950 | 1.000 |
| image share 0.6-0.9 | 10 | rom2d_act_plan | 0.047 | 0.435 | 0.910 | 0.073 | 0.000 / 0.002 / 0.920 | 0.999 |
| image share 0.6-0.9 | 10 | cos2d_all_kc | 0.011 | 0.420 | 0.897 | 0.119 | 0.000 / 0.082 / 0.941 | 0.977 |
| image share >= 0.9 | 21 | posekiosk | 0.020 | 0.366 | 0.932 | 0.096 | 0.000 / 0.011 / 0.985 | 0.999 |
| image share >= 0.9 | 21 | rom2d_act | 0.036 | 0.441 | 0.935 | 0.080 | 0.000 / 0.054 / 0.955 | 0.971 |
| image share >= 0.9 | 21 | rom2d_sel | 0.044 | 0.449 | 0.927 | 0.081 | 0.000 / 0.055 / 0.951 | 0.967 |
| image share >= 0.9 | 21 | rom2d_act_plan | 0.041 | 0.422 | 0.882 | 0.101 | 0.000 / 0.040 / 0.887 | 0.936 |
| image share >= 0.9 | 21 | cos2d_all_kc | 0.011 | 0.481 | 0.920 | 0.119 | 0.000 / 0.165 / 0.937 | 0.951 |

## Harder mismatch variants (camera P20_20, statures 1.60 / 1.75, forward legs)

stature_p8 / _m8: runner told default proportions at a stature 8 % too large / small; depth_far20 / _near20: runner's floor point 0.20 m too far / near; combo: Student-t noise at 1.4 % of height + 5 % outliers at 8 SD + fixed 1 % landmark bias + stature N(0, 5 %) with default proportions.

| variant | metric | rest | ex. > 0.5 | half | goal | pass@0.70 goal | pass@0.70 rest | AUC goal/rest |
|---|---|---|---|---|---|---|---|---|
| stature_p8 | posekiosk | 0.054 | 0 | 0.369 | 0.823 | 0.917 | 0.000 | 0.998 |
| stature_p8 | rom2d_act | 0.048 | 0 | 0.428 | 0.930 | 0.939 | 0.000 | 0.996 |
| stature_p8 | rom2d_act_plan | 0.057 | 0 | 0.427 | 0.878 | 0.883 | 0.000 | 0.969 |
| stature_p8 | cos2d_all | 0.776 | 15 | 0.870 | 0.993 | 1.000 | 0.710 | 0.990 |
| stature_p8 | oks17 | 0.594 | 15 | 0.676 | 0.975 | 1.000 | 0.343 | 1.000 |
| stature_m8 | posekiosk | 0.008 | 0 | 0.307 | 0.860 | 0.955 | 0.000 | 0.997 |
| stature_m8 | rom2d_act | 0.040 | 0 | 0.418 | 0.928 | 0.941 | 0.000 | 0.995 |
| stature_m8 | rom2d_act_plan | 0.049 | 0 | 0.421 | 0.874 | 0.883 | 0.000 | 0.968 |
| stature_m8 | cos2d_all | 0.776 | 15 | 0.870 | 0.994 | 1.000 | 0.729 | 0.994 |
| stature_m8 | oks17 | 0.594 | 15 | 0.677 | 0.975 | 1.000 | 0.348 | 1.000 |
| depth_far20 | posekiosk | 0.010 | 0 | 0.345 | 0.910 | 0.989 | 0.000 | 0.997 |
| depth_far20 | rom2d_act | 0.040 | 0 | 0.417 | 0.924 | 0.938 | 0.000 | 0.990 |
| depth_far20 | rom2d_act_plan | 0.047 | 0 | 0.423 | 0.874 | 0.871 | 0.000 | 0.974 |
| depth_far20 | cos2d_all | 0.776 | 15 | 0.870 | 0.993 | 1.000 | 0.718 | 0.993 |
| depth_far20 | oks17 | 0.595 | 15 | 0.677 | 0.975 | 1.000 | 0.360 | 1.000 |
| depth_near20 | posekiosk | 0.039 | 0 | 0.370 | 0.870 | 0.956 | 0.000 | 0.996 |
| depth_near20 | rom2d_act | 0.041 | 0 | 0.421 | 0.922 | 0.936 | 0.000 | 0.992 |
| depth_near20 | rom2d_act_plan | 0.046 | 0 | 0.406 | 0.863 | 0.860 | 0.000 | 0.969 |
| depth_near20 | cos2d_all | 0.777 | 15 | 0.870 | 0.993 | 1.000 | 0.712 | 0.991 |
| depth_near20 | oks17 | 0.595 | 15 | 0.677 | 0.975 | 1.000 | 0.339 | 1.000 |
| combo | posekiosk | 0.036 | 0 | 0.271 | 0.655 | 0.479 | 0.002 | 0.986 |
| combo | rom2d_act | 0.098 | 0 | 0.411 | 0.825 | 0.812 | 0.008 | 0.974 |
| combo | rom2d_act_plan | 0.105 | 0 | 0.409 | 0.791 | 0.761 | 0.008 | 0.955 |
| combo | cos2d_all | 0.733 | 15 | 0.821 | 0.932 | 0.998 | 0.631 | 0.894 |
| combo | oks17 | 0.544 | 14 | 0.618 | 0.866 | 0.994 | 0.146 | 0.991 |

