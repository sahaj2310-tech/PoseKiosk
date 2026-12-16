## Part 1: recommended heading against the installed camera

Main camera kiosk_h2.0_p25_f90_d2.5; level camera level_h1.3_p0_f90_d2.5. Headings in degrees, + = turned toward the visitor's own left. 'kiosk recs' lists every distinct recommendation over the kiosk grid with its count.

| exercise | deck | rec main | range main | Omega max | Omega front | rec level (same d, fov) | kiosk configs != level | kiosk recs (count) |
|---|---|---|---|---|---|---|---|---|
| cross_body_shoulder | E06 | 0 | -8..8 | 0.537 | 0.537 | 0 | 0/2 | 0 (2) |
| crossed_leg_fold | E08 | 0 | -13..13 | 0.569 | 0.569 | 60 | 2/2 | 0 (2) |
| forward_lunge_hold | E13 | 60 | 52..70 | 0.482 | 0.185 | 60 | 0/2 | 60 (2) |
| neck_side_tilt | E01 | 0 | -10..10 | 0.850 | 0.850 | 0 | 0/2 | 0 (2) |
| standing_knee_hug | E10 | 60 | 52..72 | 0.398 | 0.241 | 60 | 0/2 | 60 (2) |

Kiosk (camera, exercise) pairs whose recommendation differs from the level camera at the same distance and field of view: 2 of 10.

Recommended heading by pitch (rows: exercise; columns: height/pitch), nominal visitor 2.5 m, hfov 90:

| exercise | level 1.3/0 | 2/15 | 2/25 |
|---|---|---|---|
| cross_body_shoulder | 0 | 0 | 0 |
| crossed_leg_fold | 60 | 0 | 0 |
| forward_lunge_hold | 60 | 60 | 60 |
| neck_side_tilt | 0 | 0 | 0 |
| standing_knee_hug | 60 | 60 | 60 |

Framing (the planner ignores image bounds): kiosk cameras where a neutral visitor at the nominal distance is fully in frame, by stature:

* 1.10 m: 3/3 in frame; not in frame: none
* 1.70 m: 2/3 in frame; not in frame: level_h1.3_p0_f90_d2.5
* 1.95 m: 2/3 in frame; not in frame: level_h1.3_p0_f90_d2.5

## Part 2: plane-of-motion rule versus the compiler (main camera)

Rule 1 (task definition): PCA of the landmark displacement field, normal = least-variance axis. Rule 2 (Sword reading): plane perpendicular to the dominant segment-rotation axis; its nearest anatomical plane is given. 'Sword angle' = angle between motion plane and image plane (EP4383194A1 [0053]: <= 45, preferably <= 20).

| exercise | primary leg | PCA normal (x,y,z) | l3/l2 | PCA psi (screen / other) | axis normal | axis l2/l1 | anat. plane | axis psi | rec | |rec-PCA| | |rec-axis| | Sword at rec (PCA / axis) | best Sword (PCA / axis) | Omega(PCA)/Omega(rec) | Omega(axis)/Omega(rec) | rec, screen off | rec, occl off | rec, both off | rec, level cam | level, both off | primary leg alone |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cross_body_shoulder | neutral>left | (0.40, -0.59, 0.70) | 0.28 | -30 / 150 | (0.16, 0.01, 0.99) | 0.22 | frontal | -9 / 171 | 0 | 30 | 9 | 68 / 26 | 61 / 25 | 0.43 | 0.90 | 0 | 60 | 135 | 0 | 0 | -45 |
| crossed_leg_fold | neutral>fold | (0.73, 0.52, 0.45) | 0.81 | -58 / 122 | (1.00, -0.00, 0.00) | 0.05 | sagittal | -90 / 90 | 0 | 58 | 90 | 51 / 90 | 6 / 25 | 0.96 | 0.89 | 0 | 15 | 15 | 60 | 135 | -30 |
| forward_lunge_hold | neutral>left | (-1.00, -0.03, 0.03) | 0.15 | 88 / -92 | (-1.00, -0.01, 0.09) | 0.08 | sagittal | 85 / -95 | 60 | 28 | 25 | 38 / 35 | 27 / 25 | 0.37 | 0.37 | 60 | 90 | 90 | 60 | 120 | -45 |
| neck_side_tilt | neutral>left | (0.00, 0.00, 1.00) | 0.00 | 0 / 180 | (0.00, 0.00, 1.00) | 0.00 | frontal | 0 / 180 | 0 | 0 | 0 | 25 / 25 | 25 / 25 | 1.00 | 1.00 | 0 | 0 | 0 | 0 | 0 | -15 |
| standing_knee_hug | neutral>left | (-0.96, -0.18, 0.22) | 0.28 | 77 / -103 | (-0.99, 0.00, 0.10) | 0.05 | sagittal | 84 / -96 | 60 | 17 | 24 | 39 / 34 | 35 / 25 | 0.74 | 0.73 | 60 | 75 | 90 | 60 | 75 | 45 |

All forward legs over the kiosk grid: share of kiosk cameras where the compiler's heading is more than 15 deg (axially) from the plane rule (PCA / axis), where it satisfies Sword's <=45 / <=20 deg (PCA / axis), and where *any* heading can satisfy <=20 deg (PCA / axis):

| exercise | leg | differs >15 | rec Sword <=45 | rec Sword <=20 | any heading <=20 |
|---|---|---|---|---|---|
| cross_body_shoulder | neutral>left | 2 / 0 of 2 | 0 / 2 of 2 | 0 / 1 of 2 | 0 / 1 of 2 |
| cross_body_shoulder | neutral>left~m | 2 / 0 of 2 | 0 / 2 of 2 | 0 / 1 of 2 | 0 / 1 of 2 |
| crossed_leg_fold | neutral>fold | 2 / 2 of 2 | 0 / 0 of 2 | 0 / 0 of 2 | 2 / 1 of 2 |
| crossed_leg_fold | neutral>fold~m | 2 / 2 of 2 | 0 / 0 of 2 | 0 / 0 of 2 | 2 / 1 of 2 |
| forward_lunge_hold | neutral>left | 2 / 2 of 2 | 2 / 2 of 2 | 0 / 0 of 2 | 1 / 1 of 2 |
| forward_lunge_hold | neutral>left~m | 2 / 2 of 2 | 2 / 2 of 2 | 0 / 0 of 2 | 1 / 1 of 2 |
| neck_side_tilt | neutral>left | 0 / 0 of 2 | 2 / 2 of 2 | 1 / 1 of 2 | 1 / 1 of 2 |
| neck_side_tilt | neutral>left~m | 0 / 0 of 2 | 2 / 2 of 2 | 1 / 1 of 2 | 1 / 1 of 2 |
| standing_knee_hug | neutral>left | 2 / 2 of 2 | 2 / 2 of 2 | 0 / 0 of 2 | 0 / 1 of 2 |
| standing_knee_hug | neutral>left~m | 2 / 2 of 2 | 2 / 2 of 2 | 0 / 0 of 2 | 0 / 1 of 2 |
