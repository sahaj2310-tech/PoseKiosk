# E6 verification: recomputation from raw outputs (2026-11-15 23:44:53)

wall_main: 9000 trials, 1800 visitors; pooled Youden thresholds iou_fixed 0.3879, iou_height 0.5677, iou_body 0.5853

| method | correct | partial | other | mirror | still | gap | worst | gap in frame |
|---|---|---|---|---|---|---|---|---|
| iou_fixed | 62.2 | 47.3 | 15.9 | 37.1 | 39.9 | 95.5 | 4.5 | 95.3 |
| iou_fixed@pose | 53.9 | 34.7 | 10.2 | 24.9 | 22.7 | 100.0 | 0.0 | 100.0 |
| iou_height | 92.6 | 34.1 | 12.9 | 33.7 | 35.4 | 6.5 | 89.5 | 6.3 |
| iou_height@pose | 87.2 | 16.2 | 4.2 | 21.1 | 4.3 | 6.0 | 84.0 | 7.7 |
| iou_body | 91.2 | 32.3 | 12.1 | 32.9 | 33.6 | 6.5 | 88.0 | 8.5 |
| iou_body@pose | 85.9 | 16.6 | 3.5 | 21.3 | 2.6 | 6.0 | 83.0 | 6.1 |
| posekiosk_P | 95.8 | 0.0 | 0.1 | 3.1 | 0.0 | 13.0 | 87.0 | 0.0 |
| posekiosk_O | 97.7 | 0.0 | 0.1 | 4.3 | 0.0 | 17.0 | 83.0 | 0.0 |
| posekiosk_S | 96.0 | 0.0 | 0.0 | 3.0 | 0.0 | 17.0 | 83.0 | 0.0 |
| posekiosk_N | 38.0 | 0.0 | 0.0 | 1.0 | 0.0 | 100.0 | 0.0 | 100.0 |
| iou_fixed@matched | 95.9 | 95.1 | 92.3 | 91.1 | 98.1 | 21.0 | 79.0 | 21.1 |
| iou_height@matched | 95.9 | 43.5 | 15.5 | 40.1 | 41.2 | 4.5 | 93.5 | 5.7 |
| iou_body@matched | 95.9 | 44.2 | 15.8 | 41.1 | 41.7 | 6.0 | 91.5 | 7.6 |

| score | other | mirror | still | partial | all wrong |
|---|---|---|---|---|---|
| iou_fixed | 0.743 | 0.645 | 0.624 | 0.608 | 0.671 |
| iou_height | 0.964 | 0.817 | 0.911 | 0.887 | 0.897 |
| iou_body | 0.965 | 0.821 | 0.911 | 0.885 | 0.899 |
| posekiosk_P | 0.964 | 0.965 | 0.959 | 0.959 | 0.963 |
| posekiosk_O | 0.979 | 0.980 | 0.977 | 0.977 | 0.979 |
| posekiosk_S | 0.965 | 0.966 | 0.960 | 0.960 | 0.964 |
| posekiosk_N | 0.914 | 0.850 | 0.936 | 0.840 | 0.900 |

Sensitivity variants (POSEKIOSK-P correct / gap / worst; FP still/mirror/other/partial; AUC; iou_body correct/gap/worst; FP; AUC):

- main: P 95.8/13.0/87.0; FP 0.0/3.1/0.1/0.0; AUC 0.963 | iou_body 91.2/6.5/88.0; FP 33.6/32.9/12.1/32.3; AUC 0.899
- portrait: P 100.0/0.0/100.0; FP 0.0/1.9/0.1/0.0; AUC 1.000 | iou_body 93.0/6.0/90.0; FP 36.3/35.1/12.1/31.7; AUC 0.892
- noise2x: P 97.1/18.8/81.2; FP 0.0/6.2/0.6/0.0; AUC 0.973 | iou_body 89.3/11.2/83.8; FP 28.6/32.6/11.0/33.1; AUC 0.898
- heavy_tails: P 97.2/8.8/91.2; FP 0.0/0.6/0.0/0.0; AUC 0.983 | iou_body 87.2/11.3/81.2; FP 24.6/31.8/9.7/26.8; AUC 0.896
- exec8: P 88.6/15.0/80.0; FP 0.0/1.2/0.0/0.0; AUC 0.972 | iou_body 86.1/12.5/80.0; FP 36.4/36.4/14.7/41.2; AUC 0.842
- calib_err: P 96.0/12.5/87.5; FP 0.0/1.5/0.1/0.0; AUC 0.963 | iou_body 92.2/10.0/86.2; FP 36.1/32.8/12.5/34.0; AUC 0.903
- strong_child: P 96.4/10.0/90.0; FP 0.0/3.1/0.0/0.0; AUC 0.969 | iou_body 91.0/10.0/86.2; FP 30.4/31.4/11.7/31.8; AUC 0.898
- scale_err8: P 95.3/21.3/78.8; FP 0.0/0.6/0.0/0.0; AUC 0.962 | iou_body 90.1/11.2/83.8; FP 33.9/30.4/10.4/30.7; AUC 0.897

quiz kiosk: 325 pairs, 37 confusable at 1 %, base rate 88.6 %; D_cam: Spearman conf -0.421, rank -0.426, margin 0.515, AUC 0.855, >=3 keeps 283 precision 94.3 % (confusable removed 21, good removed 21); D_3d Spearman 0.064, AUC 0.390; joint 0.085, AUC 0.388
  without standing_quad_stretch#left: 300 pairs, 24 confusable, base 92.0 %; D_cam Spearman -0.312 AUC 0.800 precision 95.2 % (keeps 271); D_3d Spearman -0.030 AUC 0.453
  without poses in >= 3 confusable pairs (clasp_push_forward#push, hands_behind_back_opener#open, neck_extension_flexion#hands, neck_extension_flexion#up, neck_extension_flexion#down, overhead_reach#up, standing_quad_stretch#left, standing_side_bend#hips, standing_side_bend#left, star_stretch#star, wide_fold_clasp#clasp): 105 pairs, 0 confusable; D_cam Spearman -0.224 AUC nan; D_3d -0.108 AUC nan
  leave-one-pose-out: D_cam Spearman -0.456..-0.312, AUC 0.800..0.896; D_3d Spearman -0.030..0.100
  two-way (poses x visitors) bootstrap 95 %: spearman_conf_cam [-0.623, -0.133] (n=997); spearman_conf_3d [-0.177, 0.291] (n=997); auc_cam [0.644, 0.967] (n=997); auc_3d [0.239, 0.660] (n=997); prec_gain_cam3 [-0.000, 0.137] (n=997)

quiz steep: 325 pairs, 40 confusable at 1 %, base rate 87.7 %; D_cam: Spearman conf -0.457, rank -0.419, margin 0.494, AUC 0.859, >=3 keeps 275 precision 95.3 % (confusable removed 27, good removed 23); D_3d Spearman 0.127, AUC 0.383; joint 0.106, AUC 0.428
  without standing_quad_stretch#left: 300 pairs, 25 confusable, base 91.7 %; D_cam Spearman -0.343 AUC 0.802 precision 95.8 % (keeps 265); D_3d Spearman 0.034 AUC 0.456
  without poses in >= 3 confusable pairs (clasp_push_forward#push, hands_behind_back_opener#open, neck_extension_flexion#hands, neck_extension_flexion#up, neck_extension_flexion#down, overhead_reach#up, overhead_triceps#left, standing_quad_stretch#left, standing_side_bend#hips, star_stretch#star, wide_fold_clasp#clasp): 105 pairs, 0 confusable; D_cam Spearman -0.115 AUC nan; D_3d -0.100 AUC nan
  leave-one-pose-out: D_cam Spearman -0.498..-0.343, AUC 0.802..0.898; D_3d Spearman 0.034..0.161
  two-way (poses x visitors) bootstrap 95 %: spearman_conf_cam [-0.633, -0.132] (n=300); spearman_conf_3d [-0.100, 0.320] (n=300); auc_cam [0.608, 0.966] (n=300); auc_3d [0.256, 0.632] (n=300); prec_gain_cam3 [0.008, 0.170] (n=300)

quiz level: 325 pairs, 32 confusable at 1 %, base rate 90.2 %; D_cam: Spearman conf -0.346, rank -0.430, margin 0.520, AUC 0.800, >=3 keeps 288 precision 95.1 % (confusable removed 18, good removed 19); D_3d Spearman 0.044, AUC 0.398; joint 0.078, AUC 0.381
  without standing_quad_stretch#left: 300 pairs, 22 confusable, base 92.7 %; D_cam Spearman -0.267 AUC 0.738 precision 95.6 % (keeps 275); D_3d Spearman -0.012 AUC 0.454
  without poses in >= 3 confusable pairs (hands_behind_back_opener#open, hands_behind_back_opener#bow, neck_extension_flexion#hands, neck_extension_flexion#up, overhead_reach#up, overhead_triceps#left, side_lunge#wide, standing_quad_stretch#left, standing_side_bend#hips, standing_side_bend#left, wide_fold_clasp#clasp): 105 pairs, 0 confusable; D_cam Spearman -0.253 AUC nan; D_3d -0.144 AUC nan
  leave-one-pose-out: D_cam Spearman -0.395..-0.267, AUC 0.738..0.861; D_3d Spearman -0.012..0.078
  two-way (poses x visitors) bootstrap 95 %: spearman_conf_cam [-0.568, -0.080] (n=299); spearman_conf_3d [-0.178, 0.246] (n=299); auc_cam [0.503, 0.972] (n=299); auc_3d [0.247, 0.685] (n=299); prec_gain_cam3 [-0.000, 0.112] (n=299)
