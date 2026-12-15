# Built-in exercise library

`library/` is the kiosk's built-in content:

* 18 exercise files (`*.exercise.json`, schema `posekiosk.exercise/1`), read and compiled by `posekiosk.posekit`;
* `courses.json` (schema `posekiosk.courses/1`): the courses, the duel pool and the pose-wall pool, read by
  `posekiosk.app.session.library` (visitor flow) and `posekiosk.app.admin.courses` (admin area).

They were checked with the research tools in `research/library_check/` and are covered by
`tests/posekit/test_library.py`. Exercises the administrator writes go to `<data>/library/`. A user file with the same
id replaces the built-in one.

## The exercises

The first 13 rows are the 13 exercises of the company deck (E01-E13). The deck has 25 slides; slide 19 repeats
slide 18, and slide 22 shows E12's pictures under E11's caption. The last five rows are added safe classics for
walk-up use, the duel and the pose wall.

"Plan" is the facing the compiler recommends for the nominal kiosk camera (1.9 m high, 20 deg down, 75 deg wide). An
angle is degrees turned toward the visitor's own left. "front" means the file asks for it; every other file says `auto`.
The planner (v2, `posekiosk/posekit/viewplan.py`) plans with the runtime coverage of a visitor population (2.0-3.2 m away,
1.10-1.95 m tall); `research/library_check/plan_report.py` prints the plans for four installations, the old (v1) plans
beside them, and the predicted coverage. Two plans changed on the nominal camera: E08 0 -> 30 (see "R9's preferred
views" below) and E13 45 -> 60, because at 45 deg the arms resting on the front knee are seen poorly and the worst
visitor's coverage is 0.51 (the simulated score rose from 0.894 to 0.977). With scoring v2 fix 1 E08 moved again,
30 -> 60: the population is now held to what is inside the picture, and a visitor standing half a grid step nearer
the screen than 30 deg is covered poorly (worst-off visitor 0.52 at 15 deg), so the planner's robust objective
prefers 60 (worst-off visitor 0.66). Acceptable ranges now stop half-way to
the first heading where the worst-off visitor of the population, or the visitors on average, would lose more than a
fifth of the coverage gate. On the nominal camera every exercise has one facing for both sides. Where one facing
cannot serve both sides the plan gives each side its own (mirror-image) facing: today only the side lunge on a level,
chest-high camera (+60 deg for the left side, -60 deg for the right). The runner follows it: at the side change it
tells the visitor to turn and waits for them (`docs/ARCHITECTURE.md` 9.4).

| id | deck | name (en / ko) | category | diff. | plan | sides x reps | s | used in |
|---|---|---|---|---|---|---|---|---|
| neck_side_tilt | E01 | Neck side tilt / 목 옆으로 기울이기 | neck | 1 | 0 | alternate x1 | 29 | 90 s, 3 min, full, duel |
| neck_extension_flexion | E02 | Supported neck look-up and nod / 손 받치고 목 젖히기·숙이기 | neck | 2 | 0 | none x2 | 30 | full |
| clasp_push_forward | E03 | Clasped push forward / 깍지 끼고 앞으로 밀기 | shoulder | 1 | 0 | none x4 | 36 | full |
| hands_behind_back_opener | E04 | Hands-behind-back chest opener / 뒤로 깍지 끼고 가슴 펴기 | shoulder | 2 | 60 | none x2 | 46 | full |
| overhead_triceps | E05 | Overhead elbow pull / 머리 뒤 팔꿈치 당기기 | shoulder | 2 | 0 | alternate x1 | 41 | full, duel, wall |
| cross_body_shoulder | E06 | Cross-body shoulder stretch / 팔 가슴 앞으로 당기기 | shoulder | 1 | 0 | alternate x1 | 41 | 90 s, 3 min, full, duel, wall |
| standing_side_bend | E07 | Standing side bend / 옆구리 늘리기 | trunk | 1 | 0 | alternate x2 | 30 | 90 s, 3 min, full, duel, wall |
| crossed_leg_fold | E08 | Crossed-leg forward fold / 다리 교차하고 상체 숙이기 | leg | 3 | 60 | alternate x1 | 48 | full (gated) |
| wide_fold_clasp | E09 | Wide-leg fold with arms lifted / 다리 벌려 숙이고 깍지 낀 팔 들기 | full | 4 | 45 | none x1 | 28 | full (gated) |
| standing_knee_hug | E10 | Standing knee hug / 한 발로 서서 무릎 당기기 | balance | 3 | 60 | alternate x1 | 35 | 3 min, full |
| standing_quad_stretch | E11 | Standing quad stretch / 서서 허벅지 앞쪽 늘리기 | balance | 3 | 60 | alternate x1 | 35 | full |
| wide_squat_shoulder_twist | E12 | Wide squat shoulder-in twist / 다리 벌려 앉아 어깨 넣기 | hip | 3 | 0 | alternate x2 | 38 | 3 min, full, duel, wall |
| forward_lunge_hold | E13 | Forward lunge hold / 런지 자세 | leg | 3 | 60 | alternate x1 | 42 | full |
| overhead_reach | - | Overhead reach / 두 팔 위로 뻗기 | shoulder | 1 | 0 | none x2 | 32 | full (closing reset), duel, wall |
| goalpost_chest_opener | - | Goalpost chest opener / 팔 벌려 가슴 열기 | shoulder | 1 | front | none x2 | 32 | duel, wall |
| side_lunge | - | Side lunge / 옆으로 런지 | hip | 2 | 0 | alternate x1 | 31 | duel, wall |
| star_stretch | - | Star stretch / 별 자세로 쭉 펴기 | full | 1 | front | none x2 | 28 | duel, wall |
| knee_lift_march | - | Standing knee lift / 제자리 무릎 들기 | hip | 1 | 60 | alternate x3 | 30 | library only |

"s" is the nominal length: the authored seconds of one cycle times the repetitions. An `alternate` cycle contains
both sides. Every file has an `_source` note with the deck slide and stills, the R9 criteria it follows, and the reason
for every number that differs from the deck or from R9.

Stick-figure sheets of every keyframe are in `research/library_check/out/<id>.png`. Each sheet has three views per
keyframe: front, side seen from the person's right, and the kiosk camera at the planned facing. Left limbs are blue,
right limbs orange, intended relations are green dotted lines. Compare them with the deck stills; the stills are not
shipped (PROJECT_CONTEXT 7.7).

## How a file is written

* **Frames and angles.** The body frame has +X toward the person's left, +Y up and +Z forward. Keyframes are sparse
  anatomical angles in degrees in the charts of `posekiosk.kinematics.anatomy`:
  * trunk joints (pelvis, spine, chest, neck, head) take `flexion` (forward +), `lateral` (toward the left +) and
    `twist` (toward the left +);
  * shoulders and hips take `flexion`, `abduction` and `rotation`, mirrored on the right side;
  * elbows and knees take `flexion`; ankles take `dorsiflexion` and `inversion`; clavicles take `elevation` and
    `protraction`.

  A joint that is not listed is neutral, or comes from the keyframe named in `inherit`. A listed joint replaces the
  inherited one completely.
* **Neutral standing** is the keyframe `{}` (`neutral`). Exercises that start from another pose (`hips`, `wide`,
  `squat`, `pull`, `hands`) begin their cycle there.
* **Timeline.** It is a list of `move` and `hold` steps.
  * Holds follow R9: 10-15 s per side for static stretches. Dynamic items (E03, E07, E12, knee lift) use short end
    pauses with 2-4 repetitions.
  * With `sides: alternate` the compiler appends the mirrored timeline, using generated keys `<key>~m`.
  * Moves back to the start pose are return legs and count half (weight 0.5).
* **Scoring overrides only where the defaults are wrong.** Every file except E01 sets `"relations": "none"` at
  exercise level and lists the intended relations on its keyframes. The reason was that relation inference also
  proposed incidental placements (a passive hand near the hip, a raised wrist passing the ear), which would score and
  cue things the exercise does not ask for. Inference now proposes only contacts and placements between two limbs the
  pose moves (`posekiosk.posekit.compiler.infer_relations`): with `"auto"` the keyframes of E03, E04, E05, E06, E09, E10, E11
  and the overhead reach get exactly their listed relations (`tests/posekit/test_compiler.py`). The files keep their
  explicit lists anyway: hands on hips or knees (E07, E12, E13, side lunge) and E02's head pitch are not inferred, and
  E08's fold would also get four hand-knee contacts. A listed relation has `weight` 1 unless it says otherwise (it
  was `clip(d_rest / 0.3, 0.3, 1)`, 0.3 for a hand on the hip). The overrides:
  * `hands_clasped`: E03, E04, E09, overhead reach.
  * `hand_on_elbow`: E05. `forearm_hooks_arm`: E06, where the forearm holds the upper arm above the elbow (AAOS:
    no pressure on the joint).
  * `hand_on_hip`, radius 0.04 and tolerance 0.06: E07 and the side lunge.
  * `hands_together` and `legs_crossed`: E08. `hands_on_shin`: E10. `hand_on_foot`: E11.
  * `hand_on_knee`: E12. `hands_on_knee` and `hands_together`: E13.
  * `head_pitch` (nose to each ear, radius 0, tolerance 0.015, weight 1): E02.
  * `critical`: `trunk` for E01, E02, E05, E10, E11, E13 and the knee lift, so no leaning to fake the movement;
    `shoulder_line` for E06.
  * Importance: neck 0.3 in E02. E11's right arm is 0, so the free hand may hold a rail.
  * `safe_overshoot` 0.08 in E02 (see "Safety corrections").
* **Cues.** Every file has bilingual cues.
  * `start` is the setup instruction, `safety` the caution, and `switch` the change of side where there is one.
  * The others are matched to the runner's generated cues by the convention of `posekiosk/scoring/cues.py`. Examples:
    `trunk`, `upper_arm.raise`, `thigh`, `hand_on_hip`, `head_pitch.raise`. A side-neutral id (no `l_` / `r_`)
    serves both sides.
* **About** text says what the exercise stretches and gives one caution.
* **Canonical text.** Every file is exactly `posekiosk.posekit.io.dumps_exercise(load_exercise(path))`. Run
  `research/library_check/canonical.py --fix` after editing by hand.
* **Pose provenance.** Contact poses come from `posekiosk.kinematics.ik`: hands on hips, knees or shin, a hand on the
  other elbow, clasped hands, feet pinned flat for squats, lunges and folds. They were rounded to whole degrees and
  then checked against the joint limits, the validator and the balance model. The recipes are in
  `research/library_check/pose_design.py`, which logs the support, balance, limits, contacts and spec of each keyframe.

## Safety corrections (R9, research/notes/R9_exercise_specs.md)

* **Sub-maximal neck (E01, E02).**
  * E01 tilts the head 35 deg. R9 gives F 30 and a ceiling of 45.
  * E02 looks up 45 deg, not "face to the sky" (about 90). R9 gives F 35 and a ceiling of 55. The chin-down phase is
    42 deg (ceiling 50).
  * The runner still counts a pose as on target up to `safe_overshoot` x the move's excursion past the goal. E02's
    chin-down move starts from the look-up (87 deg), so the default 0.15 would accept 55 deg. E02 uses 0.08, which
    stops the reward near 49 deg.
* **Ceilings on reach.** For every R9 criterion with a ceiling,
  `test_targets_reach_r9_full_credit_and_stay_under_its_ceilings` measures R9's formula on the stick figure:
  * E01 head roll, E02 head pitch, E04 arm lift and head, E06 head yaw;
  * E07 trunk chord, E09 arms off the back, E10 hip flexion, E11 thigh behind vertical, E12 trunk twist.

  The goal must reach R9's full-credit value. The farthest pose that still counts as on target (the move continued
  by `safe_overshoot`, joint by joint) must stay under R9's ceiling.
  * E07 bends the trunk chord about 19 deg, not "as far as possible".
  * E10 lifts the knee to 110 deg of hip flexion, not the instructor's 125-135.
  * E11 keeps the thigh 5 deg behind vertical (R9 ceiling 25: do not pull the knee back).
  * E11's knee target, 140 deg, is R9's "no extra credit above 140". The score cannot grow past the target, and the
    overshoot window only reaches into the knee's anatomical end range (heel at the buttock), so the test does not
    check it as a ceiling.
* **Balance items (E10, E11, E13) with supported variants.**
  * E10: the visitor may touch down or hold a rail. Hold credit drains while out of the pose; it does not reset.
  * E11: the free arm is not scored. `test_supported_quad_stretch_scores_like_the_deck_version` checks that holding a
    rail scores like the deck's two-hand version (0.980 against 0.980 on the full timeline).
  * E13 is a runner's lunge, with the rear knee off the floor as in the stills, not the kneeling "low lunge" of the
    caption.
* **Head-down folds (E08, E09).** The public target is shallower than the instructor's palms on the floor: E08 folds
  about 84 deg with the hands near knee height (R9: about 90), E09 about 79 deg (R9: 80-90). Both carry the
  `head_down` gate, are never in a walk-up course, come last in the full course, and are never followed by a balance
  item.

## courses.json

The file is shaped so that both application readers and APP_CONTRACT 7.1 accept it.

| key | read by | content |
|---|---|---|
| `courses` | both | `[{id, name{ko,en}, about{ko,en}, audience, budget_seconds, items: [{exercise, repetitions?, hold_scale?, gate?}]}]` |
| `default` | both | id of the course the visitor's "stretching course" plays (`walkup_90s`) |
| `course` | old readers | the default course's exercise ids, as `CoursesDoc` derives it |
| `duel`, `wall` | both | pool ids, flat lists |
| `wall_poses` | (games) | the wall poses as `start_identify` candidates, `exercise#key` (`~m` = mirror) |
| `pool_info` | - | bilingual names and descriptions of the pools |
| `timing` | tests | `transition_seconds` 11 (flow: intro 5 + ready 2 + result 4) and `turn_extra_seconds` 1.5 (6.5 s intro of an item planned more than 30 deg from the screen) |
| `gates` | - | `head_down`: bilingual title and notice; `walkup: skip`, `class: ask` |

`CoursesDoc` keeps unknown top-level keys when the administrator saves. It drops course-level keys other than `id` /
`name` / `items`, and item keys other than `exercise` / `rest_s`.

**Courses.** Course time = exercise time after the item overrides + 11 s per item + 1.5 s per non-frontal item.

| course | audience | items | time | if the overrides are ignored |
|---|---|---|---|---|
| `walkup_90s` | walk-up | E07 (1 rep) -> E01 (holds x0.5) -> E06 (holds x0.4) | 90.0 s (budget 90) | 133.0 s |
| `stretch_3min` | walk-up | E07 (1 rep) -> E01 (x0.7) -> E06 (x0.7) -> E12 (1 rep) -> E10 (x0.6) | 170.9 s (budget 180) | 229.5 s |
| `full_course` | class | E03, E07, E01, E02, E04, E05, E06, E12, E10, E11, E13, E08*, E09*, overhead reach (1 rep) | 656.5 s | 672.5 s |

(*) gated `head_down`.

The order is R9 section 10's:
1. upright dynamic upper body;
2. neck;
3. shoulder holds;
4. wide squat;
5. balance;
6. lunge;
7. the folds last;
8. an upright reset.

Front-observable items come first. Walk-up courses have no fold.

R9 proposes 6-7 items for three minutes. That leaves no time for holds once the flow's 11 s per item is counted, so
the 3-minute course has 5 items with 5-10.5 s holds. It leaves out E03 and E05.

**Duel pool (9).** standing_side_bend, overhead_reach, neck_side_tilt, goalpost_chest_opener, cross_body_shoulder,
star_stretch, overhead_triceps, side_lunge, wide_squat_shoulder_twist.
* Every exercise is planned facing the screen (facing 0).
* None needs a one-leg balance or a head-down position.
* Every one stays in place: the side lunge and the squat keep both feet planted.
* E10 and the knee lift are left out because the compiler plans them at 60 deg (seen from the front the lifted thigh
  points at the camera).

**Wall pool (8 exercises, 9 poses).** The poses are overhead_reach#up, goalpost_chest_opener#open, star_stretch#star,
standing_side_bend#left and #left~m, overhead_triceps#left, cross_body_shoulder#left, side_lunge#left and
wide_squat_shoulder_twist#press_left.
* Each pose is the goal of its exercise's first forward move, which is what the session's built-in wall judges.
* Performed facing the screen with 3 px noise, every pose is identified as itself and standing still is rejected:
  * with `PoseIdentifier(candidates, scale)`, as the engine's `start_identify` builds it, the narrowest margin is
    0.32 (overhead_triceps);
  * with the visibility tables the narrowest margin is 0.14.
* Adding the mirrors of the other one-sided poses makes press_left and press_left~m ambiguous when visibility is used.
* The pool has 8 entries on purpose (see "Open items").

## Verification

Run these with the project interpreter `.venv\Scripts\python.exe`. Each takes seconds to a few minutes on one core.

| step | command | output |
|---|---|---|
| canonical text | `research\library_check\canonical.py [--fix]` | "0 file(s) not canonical" |
| stick figures | `research\library_check\render.py [--only ids] [--mirror]` | `research\library_check\out\<id>.png` |
| compile report | `research\library_check\simulate.py --compile-only` | per keyframe: support, relations; per exercise: facing, legs, warnings |
| plans | `research\library_check\plan_report.py [--old research\library_check\out\plan_v1_before.json]` | `out\plan_report.json`; per installation: facings (old and new), ranges, predicted coverage and its worst visitor, side verdict, warnings, compile time |
| simulation | `research\library_check\simulate.py [--only ids] [--quick] [--fps 12] [--camera totem\|level\|bar_top\|low]` | `out\simulate_results.json` (`_quick.json`, `_<camera>.json`); a partial run updates only its rows |
| courses and pools | `research\library_check\simulate.py --pools` | durations, fold rules, duel and wall checks, both app readers |
| versions compared | `research\library_check\compare_versions.py --root <code tree> --out <json> [--mode first-hold]`, `--markdown A.json B.json` | the library measured with any version of the code on the same visitors (an old commit extracted with `git archive`): `out\versions_*.json` |
| tests | `-m pytest tests\posekit\test_library.py -p no:cacheprovider` | 56 tests (2 skip without the app packages), 25-40 s |

The simulation feeds `posekiosk.scoring.runner.ExerciseRunner` with synthetic observations (`posekiosk.scoring.synth`). The
person is 1.70 m tall, stands 2.6 m from the camera, and is seen with 3 px noise at the planned facing (where the plan
turns the visitor between the sides, the visitor turns when the runner says so, `common.Turner`). Four visitors are
simulated:

* **correct:** follows the coach at the authored tempo;
* **still:** neutral standing;
* **half:** stops half-way on every forward move;
* **mirror:** does the other side.

The criteria:

* correct > 0.85, completes every repetition;
* still < 0.10, completes no leg;
* still + 0.02 < half < correct - 0.30;
* the half run's peak live score on forward legs lies in [0.15, 0.90].

Results, full timelines, 12 fps (the integration branch, 2026-11-15: scoring v2 fix 2, body scale v2 and the
matcher's heading-selection fix, `docs/ARCHITECTURE.md` 9.2; every exercise meets the criteria; every correct, still
and half score within 0.003 of fix 2; the wrong side of the knee hug 0.070 -> 0.032 and of the forward lunge
0.038 -> 0.006):

| exercise | plan | correct | reps | coverage | still | half (peak) | mirror |
|---|---|---|---|---|---|---|---|
| clasp_push_forward | 0 | 0.962 | 4/4 | 0.75 | 0.001 | 0.296 (0.41) | 0.961 |
| cross_body_shoulder | 0 | 0.978 | 1/1 | 0.64 | 0.004 | 0.240 (0.37) | 0.018 |
| crossed_leg_fold | 60 | 0.983 | 1/1 | 0.83 | 0.004 | 0.541 (0.58) | 0.984 |
| forward_lunge_hold | 60 | 0.978 | 1/1 | 0.72 | 0.004 | 0.472 (0.54) | 0.006 |
| goalpost_chest_opener | 0 | 0.981 | 2/2 | 0.84 | 0.004 | 0.415 (0.43) | 0.979 |
| hands_behind_back_opener | 60 | 0.978 | 2/2 | 0.83 | 0.010 | 0.460 (0.59) | 0.976 |
| knee_lift_march | 60 | 0.983 | 3/3 | 0.76 | 0.004 | 0.463 (0.56) | 0.004 |
| neck_extension_flexion | 0 | 0.925 | 2/2 | 0.73 | 0.006 | 0.509 (0.65) | 0.933 |
| neck_side_tilt | 0 | 0.965 | 1/1 | 0.91 | 0.015 | 0.502 (0.65) | 0.005 |
| overhead_reach | 0 | 0.982 | 2/2 | 0.79 | 0.004 | 0.105 (0.27) | 0.982 |
| overhead_triceps | 0 | 0.982 | 1/1 | 0.80 | 0.003 | 0.531 (0.56) | 0.019 |
| side_lunge | 0 | 0.982 | 1/1 | 0.66 | 0.000 | 0.504 (0.62) | 0.028 |
| standing_knee_hug | 60 | 0.978 | 1/1 | 0.76 | 0.005 | 0.366 (0.44) | 0.032 |
| standing_quad_stretch | 60 | 0.982 | 1/1 | 0.80 | 0.008 | 0.448 (0.51) | 0.014 |
| standing_side_bend | 0 | 0.977 | 2/2 | 0.89 | 0.000 | 0.118 (0.31) | 0.000 |
| star_stretch | 0 | 0.981 | 2/2 | 0.87 | 0.002 | 0.477 (0.49) | 0.979 |
| wide_fold_clasp | 45 | 0.978 | 1/1 | 0.90 | 0.008 | 0.444 (0.58) | 0.978 |
| wide_squat_shoulder_twist | 0 | 0.980 | 2/2 | 0.68 | 0.001 | 0.470 (0.56) | 0.002 |

How to read the table:

* **Mirror.** The wrong side scores high on the symmetric exercises, as it should, and low on every one-sided
  exercise but one:
  * E08: the compiler declares the sides indistinguishable (`sides_distinguishable = False`, warning
    `sides_indistinguishable`). The fold is the same on both sides, and from the headings the plan could use the
    camera sees too little of which leg crosses in front, so a visitor doing the other side scores like a correct one
    (predicted live score 0.87 at 60 deg, 0.96 at 30). The runner then matches every sided leg against its own path
    and its mirror image and reports no per-side result. The plan, 60, is the most robust view: from the front the
    face disappears in the fold and the worst-off visitor's coverage is 0.64; at 30 it is 0.71, but half a grid step
    nearer the screen it falls to 0.52; at 60 it is 0.66.
  * E10 (0.032): the wrong side never enters the pose, so it earns no hold and no repetition. Seen at 60 deg the arms
    hugging a knee look alike on both sides. Until the integration the fitted heading drifted toward 70 deg, where the
    lifted thigh of the goal is predicted hidden behind the arms (measured in `tests/verify`), so the arms carried the
    achievement (about 0.5) while the other leg rose (compliance at its floor, 0.4). The drift came from the heading
    search: each candidate heading weighted the elements by its own predicted visibility, so the heading at which the
    misfitting thigh is predicted hidden fitted best. The search now judges every candidate on the same elements
    (`docs/ARCHITECTURE.md` 9.2). A move leg is credited at most the sustained peak of its live score, a return leg the
    share of the pose that was held (the hold's quality) or, after a move, shown, and before three quarters of the path
    a leg's achievement is capped by its progress. The wrong side scored 0.255 with the old rule (reach x form), 0.122
    with scoring v2, 0.070 with fix 1 and now 0.032. On a level camera the same visitor scores 0.034 (0.166 with fix 1
    and fix 2, 0.258 with scoring v2): see "Findings" 6.
* **Half range.** A half-range performance earns about its share of the range: the move legs through the progress
  credit, the holds at the partial rate (hold credit accrues at a rate that grows with the share of the range held
  below theta_in 0.7), the return legs for the share of the pose they return from. It never holds the pose, so it
  stays clearly below a correct one (the criterion above), and it never passes: a pass needs a counted repetition.
  Before scoring v2 holds were all-or-nothing at theta_in and half range scored 0.07-0.37. The peak live score of a
  half-range move is now at most 0.65 (0.81 with scoring v2): until the visitor is three quarters of the way along
  the path, the live score is capped by the share of the path covered, so a small movement whose half lies inside
  the goal's tolerance no longer shows as the goal.
* **Compile warnings.**
  * `hidden`: the predicted self-occlusion of a salient part. Examples: the hand behind the head in E05, the clasp
    behind the back in E04, the far arm of a side-on pose. It is information, not a defect.
  * `low_coverage` on ten exercises (E02, E06, E08, E10, E11, E12, E13, overhead reach, side lunge, knee lift; E08 and
    E11 since fix 2, for 2.0 m visitors whose feet are outside the picture - fix 1 counted them as framing cases, and
    on E11 said nothing at all): on its worst leg some visitor of the population is predicted to show less than 70 % of
    the movement. For E02, E10, the overhead
    reach and the knee lift it is the 1.10 m child at 2.0 m (0.56, 0.68, 0.32, 0.67). E06, E12, E13 and the side lunge
    miss 0.70 more widely (worst visitor 0.57, 0.62, 0.61, 0.50). Since scoring v2 fix 1 the population is held to
    what is inside the picture, and no facing covers every visitor for any of these four (before, the warning offered
    120 deg for E13 and 60 deg for the side lunge). The planner weighs every visitor's expected loss instead of
    turning everybody for the worst one, and the side lunge must face the screen for the duel and the pose wall, so
    these plans stay. They are installation findings about evidence: for such a visitor the camera checks less of the
    movement, so an error in the part it cannot see goes unnoticed. They do not cost the visitor score: the runner
    judges the view against what the plan expects (`docs/ARCHITECTURE.md` 9.3), and the planner's absolute coverage is
    the conservative model. Measured end to end with the runner (fix 1, `tests/verify` harness, 12 fps, one
    repetition): a correct 1.90 m or 1.95 m visitor at 3.2 m scores 0.98 on the side lunge (0.42 and no repetition
    with the runner before v2); a 1.10 m visitor 2.0 m from the camera scores 0.98 on the overhead reach and 0.88 on
    E02; a 1.70 m visitor at 2.6 m scores E06 0.978, E12 0.976, E13 0.979. Each warning says who is affected and what
    to change.
  * `out_of_frame` (fix 1; predicting the runtime since fix 2): on the nominal camera only the overhead reach - the
    raised forearms of 1.95 m visitors leave the top of the picture at every distance, too much of the reach to grade
    it ("mount the camera in portrait"). Fix 1 warned on six exercises; seven of its twelve warnings over four cameras
    named visitors who pass (E08 and the side lunge "need 2.2-2.3 m", the star "4.4 m", the overhead reach "1.70 m at
    2.5 m"): its check asked for a 2 % margin around the goal pose of the forward legs, while the runtime drops only
    what is outside the image, and it named the population's first visitor. Since fix 2 the check takes the image
    itself, every leg (returns included), where the leg is completed (the goal or 90 % of the way, where the pose is
    entered), and warns only when what remains inside is below the runtime gate; checked against the runtime on 504
    on-axis visitors of four cameras: every visitor it names fails, every other one passes unless their coverage is
    short. A part outside the picture that leaves enough to grade is graded on the rest (the step cue asks the visitor
    to step meanwhile) - it is a `low_coverage` finding for those visitors, not `out_of_frame`. On the level camera the
    check names the 1.10 m child at 2.0 m on the quad stretch (the foot set down at the end of the right side's return
    leaves the bottom: "a standing zone from 2.1 m").
  * `sides_indistinguishable`: E08, see "Mirror".

**The level camera** (`simulate.py --camera level`, a camera at chest height, 1.2 m, level, 90 deg lens;
`out\simulate_results_level.json`): all 18 exercises pass (17 with scoring v2). The side lunge is planned +60 deg for
the left side and -60 deg for the right side; the simulated visitor turns once at the side change, as the runner tells
them, and scores 0.974 (half 0.497, mirror 0.076; fix 2: 0.972, 0.492, 0.080). Two exercises deserve a note:

* E02 now meets the half-range criterion: its half-range peak live score is 0.65 (half score 0.482, correct 0.890).
  With scoring v2 it was 0.91, above the 0.90 limit: the look-up is seen almost end-on from a camera at head height
  (coverage 0.65), so with 3 px noise half the range sometimes looked like the goal and the live score crossed
  theta_in in isolated frames. Now the live score is capped by the share of the path covered until the visitor is
  three quarters of the way along it. This was the small-excursion case of "Findings" 5.
* E10's wrong side scores 0.034 since the integration's heading-selection fix (0.166 with fix 1 and fix 2, 0.258 with
  scoring v2), see "Findings" 6.

**Scoring v2, before and after** (`compare_versions.py`, the same visitors for both versions: 1.70 m at 2.6 m, 3 px
noise, 12 fps, full timelines, whole-exercise scores; `out\versions_table_21e2d9e.json` and
`out\versions_table_scoring_v2.json`). "Before" is commit 21e2d9e (the library as verified, before planner, compiler and
runner v2); "after" is the merge of both. The two cameras are those of `tests/verify`: `high` the nominal totem camera,
`low` a level camera 1.2 m high with a 90 deg lens. "half" and "70 %" go that share of the way on every forward move.

On the nominal (`high`) camera:

| exercise | plan | correct | still | half | 70 % | mirror |
|---|---|---|---|---|---|---|
| clasp_push_forward | 0 -> 0 | 0.965 -> 0.965 | 0.003 -> 0.001 | 0.106 -> 0.206 | 0.604 -> 0.733 | 0.967 -> 0.964 |
| cross_body_shoulder | 0 -> 0 | 0.956 -> 0.977 | 0.003 -> 0.004 | 0.086 -> 0.262 | 0.189 -> 0.626 | 0.086 -> 0.021 |
| crossed_leg_fold | 0 -> 30 (sides alike) | 0.982 -> 0.982 | 0.005 -> 0.006 | 0.165 -> 0.454 | 0.421 -> 0.654 | 0.984 -> 0.982 |
| forward_lunge_hold | 45 -> 60 | 0.894 -> 0.979 | 0.005 -> 0.007 | 0.142 -> 0.382 | 0.494 -> 0.714 | 0.114 -> 0.043 |
| goalpost_chest_opener | 0 -> 0 | 0.986 -> 0.979 | 0.003 -> 0.004 | 0.114 -> 0.332 | 0.383 -> 0.648 | 0.984 -> 0.980 |
| hands_behind_back_opener | 60 -> 60 | 0.990 -> 0.979 | 0.011 -> 0.011 | 0.229 -> 0.490 | 0.803 -> 0.773 | 0.986 -> 0.978 |
| knee_lift_march | 60 -> 60 | 0.996 -> 0.982 | 0.001 -> 0.002 | 0.203 -> 0.399 | 0.426 -> 0.646 | 0.001 -> 0.005 |
| neck_extension_flexion | 0 -> 0 | 0.927 -> 0.933 | 0.019 -> 0.006 | 0.189 -> 0.452 | 0.470 -> 0.633 | 0.932 -> 0.939 |
| neck_side_tilt | 0 -> 0 | 0.973 -> 0.969 | 0.006 -> 0.017 | 0.248 -> 0.451 | 0.846 -> 0.838 | 0.186 -> 0.006 |
| overhead_reach | 0 -> 0 | 0.986 -> 0.982 | 0.004 -> 0.005 | 0.077 -> 0.105 | 0.336 -> 0.465 | 0.986 -> 0.982 |
| overhead_triceps | 0 -> 0 | 0.988 -> 0.982 | 0.002 -> 0.003 | 0.363 -> 0.538 | 0.430 -> 0.649 | 0.022 -> 0.021 |
| side_lunge | 0 -> 0 | 0.964 -> 0.983 | 0.000 -> 0.000 | 0.226 -> 0.447 | 0.829 -> 0.846 | 0.029 -> 0.034 |
| standing_knee_hug | 60 -> 60 | 0.977 -> 0.980 | 0.004 -> 0.005 | 0.135 -> 0.291 | 0.455 -> 0.635 | 0.169 -> 0.122 |
| standing_quad_stretch | 60 -> 60 | 0.975 -> 0.982 | 0.003 -> 0.007 | 0.132 -> 0.398 | 0.413 -> 0.647 | 0.002 -> 0.004 |
| standing_side_bend | 0 -> 0 | 0.979 -> 0.975 | 0.001 -> 0.000 | 0.309 -> 0.131 | 0.417 -> 0.564 | 0.070 -> 0.001 |
| star_stretch | 0 -> 0 | 0.986 -> 0.983 | 0.002 -> 0.002 | 0.131 -> 0.383 | 0.388 -> 0.649 | 0.981 -> 0.980 |
| wide_fold_clasp | 45 -> 45 | 0.984 -> 0.978 | 0.013 -> 0.013 | 0.333 -> 0.364 | 0.555 -> 0.706 | 0.982 -> 0.978 |
| wide_squat_shoulder_twist | 0 -> 0 | 0.976 -> 0.980 | 0.006 -> 0.000 | 0.157 -> 0.401 | 0.458 -> 0.734 | 0.000 -> 0.003 |

On the level (`low`) camera:

| exercise | plan | correct | still | half | 70 % | mirror |
|---|---|---|---|---|---|---|
| clasp_push_forward | 0 -> 0 | 0.956 -> 0.956 | 0.000 -> 0.000 | 0.432 -> 0.239 | 0.601 -> 0.743 | 0.953 -> 0.957 |
| cross_body_shoulder | 15 -> 0 | 0.979 -> 0.976 | 0.003 -> 0.005 | 0.131 -> 0.357 | 0.426 -> 0.646 | 0.165 -> 0.038 |
| crossed_leg_fold | 0 -> 60 (sides alike) | 0.959 -> 0.978 | 0.004 -> 0.007 | 0.144 -> 0.391 | 0.417 -> 0.646 | 0.879 -> 0.978 |
| forward_lunge_hold | 60 -> 60 | 0.979 -> 0.974 | 0.006 -> 0.008 | 0.183 -> 0.386 | 0.589 -> 0.716 | 0.095 -> 0.009 |
| goalpost_chest_opener | 0 -> 0 | 0.979 -> 0.973 | 0.004 -> 0.006 | 0.240 -> 0.515 | 0.404 -> 0.646 | 0.977 -> 0.971 |
| hands_behind_back_opener | 60 -> 60 | 0.950 -> 0.968 | 0.015 -> 0.015 | 0.192 -> 0.494 | 0.570 -> 0.775 | 0.949 -> 0.967 |
| knee_lift_march | 60 -> 45 | 0.972 -> 0.979 | 0.001 -> 0.008 | 0.125 -> 0.308 | 0.408 -> 0.609 | 0.002 -> 0.006 |
| neck_extension_flexion | 0 -> 0 | 0.836 -> 0.896 | 0.018 -> 0.006 | 0.168 -> 0.460 | 0.354 -> 0.629 | 0.845 -> 0.892 |
| neck_side_tilt | 0 -> 0 | 0.933 -> 0.960 | 0.010 -> 0.024 | 0.265 -> 0.469 | 0.840 -> 0.841 | 0.180 -> 0.004 |
| overhead_reach | 0 -> 0 | 0.979 -> 0.970 | 0.005 -> 0.006 | 0.106 -> 0.282 | 0.350 -> 0.510 | 0.981 -> 0.976 |
| overhead_triceps | 0 -> 0 | 0.975 -> 0.975 | 0.003 -> 0.005 | 0.363 -> 0.568 | 0.441 -> 0.644 | 0.029 -> 0.031 |
| side_lunge | 15 -> 60/-60 | 0.380 (0/1) -> 0.973 | 0.000 -> 0.000 | 0.056 -> 0.420 | 0.300 -> 0.834 | 0.013 -> 0.083 |
| standing_knee_hug | 45 -> 60 | 0.978 -> 0.975 | 0.004 -> 0.005 | 0.141 -> 0.318 | 0.449 -> 0.645 | 0.202 -> 0.258 |
| standing_quad_stretch | 60 -> 60 | 0.619 (0/1) -> 0.973 | 0.000 -> 0.006 | 0.129 -> 0.352 | 0.402 -> 0.644 | 0.000 -> 0.004 |
| standing_side_bend | 0 -> 0 | 0.965 -> 0.969 | 0.001 -> 0.000 | 0.322 -> 0.220 | 0.426 -> 0.583 | 0.069 -> 0.001 |
| star_stretch | 0 -> 0 | 0.979 -> 0.976 | 0.003 -> 0.004 | 0.136 -> 0.394 | 0.388 -> 0.645 | 0.977 -> 0.975 |
| wide_fold_clasp | 30 -> 45 | 0.978 -> 0.971 | 0.010 -> 0.012 | 0.303 -> 0.344 | 0.545 -> 0.691 | 0.977 -> 0.973 |
| wide_squat_shoulder_twist | 0 -> 0 | 0.965 -> 0.975 | 0.008 -> 0.009 | 0.138 -> 0.337 | 0.442 -> 0.724 | 0.083 -> 0.003 |

What changed:

* **Correct** stays at 0.90-0.98 on both cameras. The two level-camera failures are fixed: the side lunge (0.380 with
  no repetition at its old one-facing plan of 15 deg; now planned per side and the visitor turns) and the quad
  stretch (0.619: its left lift was predicted hidden; contact landmarks are now visible).
* **Still** stays at or below 0.024 everywhere.
* **Partial range is credited fairly.** 70 % of the range went from 0.19-0.85 to 0.47-0.85; the spread comes mostly
  from the bottom end (large movements) catching up. Half range rose from 0.06-0.43 to 0.11-0.57, and every one stays
  more than 0.3 below its correct score. Two half-range scores fell: E07 (0.31 -> 0.13 / 0.32 -> 0.22) and E03 on the
  level camera (0.43 -> 0.24). Their return legs used to earn their full weight from a visitor who never reached the
  pose (0.97 each). Now a return leg arms only after the leg it returns from reached 0.3, near the start of its own path
  (phase <= 0.5). E07's half-range visitor reaches only about 0.3; E03's comes back from the middle of the return path,
  and the hold that follows the return inherits it. The same drop shows with the runner v2 alone (E07 0.12, E03 0.24).
* **Mirror.** The wrong side of a one-sided exercise scores at most 0.083 on the nominal camera (E01 0.186 -> 0.006,
  E06 0.086 -> 0.021) except E10 (0.122, "Findings" 6). The crossed-leg fold is declared side-indistinguishable on both
  cameras, so its mirror equals its correct score by design.

**Scoring v2 fix 1, before and after** (the same protocol; `out\versions_table_scoring_v2.json` and
`out\versions_table_fix1.json`). Fix 1 answers the first review of scoring v2: holds must be held (sagging, bouncing
and touching the pose earn a partial score, never a repetition), a pass needs a counted repetition, the live score is
capped by the share of the path covered until three quarters of it, hold time runs on the wall clock from arrival,
hiding a limb never pays (the score is withheld instead), the view is judged from where the visitor stands relative
to the camera, and the planner keeps the population inside the picture (`docs/ARCHITECTURE.md` 9.1-9.4).

On the nominal (`high`) camera:

| exercise | plan | correct | still | half | 70 % | mirror |
|---|---|---|---|---|---|---|
| clasp_push_forward | 0 -> 0 | 0.965 -> 0.957 | 0.001 -> 0.001 | 0.206 -> 0.294 | 0.733 -> 0.593 | 0.964 -> 0.958 |
| cross_body_shoulder | 0 -> 0 | 0.977 -> 0.977 | 0.004 -> 0.003 | 0.262 -> 0.241 | 0.626 -> 0.623 | 0.021 -> 0.020 |
| crossed_leg_fold | 30 -> 60 (sides alike) | 0.982 -> 0.981 | 0.006 -> 0.004 | 0.454 -> 0.543 | 0.654 -> 0.648 | 0.982 -> 0.983 |
| forward_lunge_hold | 60 -> 60 | 0.979 -> 0.978 | 0.007 -> 0.004 | 0.382 -> 0.472 | 0.714 -> 0.643 | 0.043 -> 0.038 |
| goalpost_chest_opener | 0 -> 0 | 0.979 -> 0.978 | 0.004 -> 0.004 | 0.332 -> 0.415 | 0.648 -> 0.648 | 0.980 -> 0.978 |
| hands_behind_back_opener | 60 -> 60 | 0.979 -> 0.977 | 0.011 -> 0.010 | 0.490 -> 0.460 | 0.773 -> 0.635 | 0.978 -> 0.978 |
| knee_lift_march | 60 -> 60 | 0.982 -> 0.983 | 0.002 -> 0.002 | 0.399 -> 0.460 | 0.646 -> 0.643 | 0.005 -> 0.005 |
| neck_extension_flexion | 0 -> 0 | 0.933 -> 0.922 | 0.006 -> 0.007 | 0.452 -> 0.510 | 0.633 -> 0.681 | 0.939 -> 0.924 |
| neck_side_tilt | 0 -> 0 | 0.969 -> 0.965 | 0.017 -> 0.015 | 0.451 -> 0.502 | 0.838 -> 0.685 | 0.006 -> 0.005 |
| overhead_reach | 0 -> 0 | 0.982 -> 0.983 | 0.005 -> 0.004 | 0.105 -> 0.105 | 0.465 -> 0.464 | 0.982 -> 0.983 |
| overhead_triceps | 0 -> 0 | 0.982 -> 0.981 | 0.003 -> 0.003 | 0.538 -> 0.536 | 0.649 -> 0.648 | 0.021 -> 0.021 |
| side_lunge | 0 -> 0 | 0.983 -> 0.982 | 0.000 -> 0.000 | 0.447 -> 0.504 | 0.846 -> 0.645 | 0.034 -> 0.028 |
| standing_knee_hug | 60 -> 60 | 0.980 -> 0.979 | 0.005 -> 0.004 | 0.291 -> 0.363 | 0.635 -> 0.625 | 0.122 -> 0.070 |
| standing_quad_stretch | 60 -> 60 | 0.982 -> 0.981 | 0.007 -> 0.010 | 0.398 -> 0.446 | 0.647 -> 0.646 | 0.004 -> 0.015 |
| standing_side_bend | 0 -> 0 | 0.975 -> 0.975 | 0.000 -> 0.000 | 0.131 -> 0.121 | 0.564 -> 0.551 | 0.001 -> 0.001 |
| star_stretch | 0 -> 0 | 0.983 -> 0.980 | 0.002 -> 0.002 | 0.383 -> 0.477 | 0.649 -> 0.649 | 0.980 -> 0.982 |
| wide_fold_clasp | 45 -> 45 | 0.978 -> 0.978 | 0.013 -> 0.009 | 0.364 -> 0.444 | 0.706 -> 0.602 | 0.978 -> 0.979 |
| wide_squat_shoulder_twist | 0 -> 0 | 0.980 -> 0.979 | 0.000 -> 0.000 | 0.401 -> 0.470 | 0.734 -> 0.642 | 0.003 -> 0.002 |

On the level (`low`) camera:

| exercise | plan | correct | still | half | 70 % | mirror |
|---|---|---|---|---|---|---|
| clasp_push_forward | 0 -> 0 | 0.956 -> 0.947 | 0.000 -> 0.000 | 0.239 -> 0.203 | 0.743 -> 0.573 | 0.957 -> 0.953 |
| cross_body_shoulder | 0 -> 0 | 0.976 -> 0.974 | 0.005 -> 0.005 | 0.357 -> 0.445 | 0.646 -> 0.645 | 0.038 -> 0.038 |
| crossed_leg_fold | 60 -> 60 (sides alike) | 0.978 -> 0.975 | 0.007 -> 0.005 | 0.391 -> 0.473 | 0.646 -> 0.645 | 0.978 -> 0.977 |
| forward_lunge_hold | 60 -> 60 | 0.974 -> 0.975 | 0.008 -> 0.004 | 0.386 -> 0.474 | 0.716 -> 0.642 | 0.009 -> 0.004 |
| goalpost_chest_opener | 0 -> 0 | 0.973 -> 0.974 | 0.006 -> 0.006 | 0.515 -> 0.513 | 0.646 -> 0.645 | 0.971 -> 0.974 |
| hands_behind_back_opener | 60 -> 60 | 0.968 -> 0.965 | 0.015 -> 0.007 | 0.494 -> 0.435 | 0.775 -> 0.632 | 0.967 -> 0.966 |
| knee_lift_march | 45 -> 45 | 0.979 -> 0.979 | 0.008 -> 0.008 | 0.308 -> 0.376 | 0.609 -> 0.607 | 0.006 -> 0.006 |
| neck_extension_flexion | 0 -> 0 | 0.896 -> 0.890 | 0.006 -> 0.006 | 0.460 -> 0.482 | 0.629 -> 0.656 | 0.892 -> 0.889 |
| neck_side_tilt | 0 -> 0 | 0.960 -> 0.946 | 0.024 -> 0.019 | 0.469 -> 0.502 | 0.841 -> 0.710 | 0.004 -> 0.005 |
| overhead_reach | 0 -> 0 | 0.970 -> 0.975 | 0.006 -> 0.006 | 0.282 -> 0.352 | 0.510 -> 0.510 | 0.976 -> 0.976 |
| overhead_triceps | 0 -> 0 | 0.975 -> 0.975 | 0.005 -> 0.005 | 0.568 -> 0.565 | 0.644 -> 0.643 | 0.031 -> 0.031 |
| side_lunge | 60/-60 -> 60/-60 | 0.973 -> 0.972 | 0.000 -> 0.000 | 0.420 -> 0.492 | 0.834 -> 0.659 | 0.083 -> 0.080 |
| standing_knee_hug | 60 -> 60 | 0.975 -> 0.975 | 0.005 -> 0.005 | 0.318 -> 0.397 | 0.645 -> 0.638 | 0.258 -> 0.166 |
| standing_quad_stretch | 60 -> 60 | 0.973 -> 0.975 | 0.006 -> 0.006 | 0.352 -> 0.441 | 0.644 -> 0.643 | 0.004 -> 0.011 |
| standing_side_bend | 0 -> 0 | 0.969 -> 0.966 | 0.000 -> 0.000 | 0.220 -> 0.173 | 0.583 -> 0.570 | 0.001 -> 0.001 |
| star_stretch | 0 -> 0 | 0.976 -> 0.975 | 0.004 -> 0.004 | 0.394 -> 0.492 | 0.645 -> 0.644 | 0.975 -> 0.973 |
| wide_fold_clasp | 45 -> 45 | 0.971 -> 0.972 | 0.012 -> 0.006 | 0.344 -> 0.414 | 0.691 -> 0.598 | 0.973 -> 0.974 |
| wide_squat_shoulder_twist | 0 -> 0 | 0.975 -> 0.971 | 0.009 -> 0.008 | 0.337 -> 0.414 | 0.724 -> 0.626 | 0.003 -> 0.002 |

What changed with fix 1:

* **Correct** is unchanged within 0.015 (0.92-0.98 nominal, 0.89-0.98 level); every repetition still counts.
* **70 % of the range** went from 0.47-0.85 to 0.46-0.69 (nominal) and from 0.51-0.84 to 0.51-0.71 (level). The top
  end came down: the small movements whose 70 % lies inside the goal's tolerance (E01 0.838 -> 0.685, side lunge
  0.846 -> 0.645, E04 0.773 -> 0.635, E03 0.733 -> 0.593) no longer score like the goal, because the live score is
  capped by the share of the path covered until three quarters of it. A 70 % visitor holds no pose, counts no
  repetition and does not pass.
* **Half range** moved within -0.06..+0.10; every one stays more than 0.3 below its correct score.
* **Mirror.** E10's wrong side fell 0.122 -> 0.070 (nominal) and 0.258 -> 0.166 (level); every other one-sided
  exercise stays at or below 0.080.
* **Plan.** E08 30 -> 60 on the nominal camera (see the top of this file).

**Scoring v2 fix 2, before and after** (the same protocol; `out\versions_table_fix1.json` and
`out\versions_table_fix2.json`; `docs/ARCHITECTURE.md` 9.1-9.4, "round 2"). Fix 2 answers the second review of
scoring v2. What it changes is what this protocol's visitor (1.70 m at 2.6 m, on the axis, facing the plan) rarely
meets: a part outside the picture is not required (the gate decides on the rest), so correct visitors at the near edge
of the standing zone pass again; an element missing altogether although the view shows it counts as not moved (hiding
never pays); the return to a symmetric start pose of a plan that turns the visitor between the sides is measured
wherever the visitor stands; a single dip of a short hold is not a bounce; the hold counts from the end of the
visitor's movement; the acceptable range is judged on the view; and the framing warning predicts the runtime.

| camera | correct | still | half | 70 % | mirror |
|---|---|---|---|---|---|
| nominal (`high`) | 0.922-0.983 -> 0.923-0.983 (every one within 0.005) | unchanged | unchanged | unchanged (0.46-0.68) | within 0.003 |
| level (`low`) | 0.890-0.980 -> 0.891-0.980 (every one within 0.007) | unchanged | unchanged | within 0.004 | within 0.003 |

Where fix 2 shows (`research/tmp` sweeps of the review, harness visitors, quick timelines):

* **The near edge of the standing zone.** A sweep of 720 runs (18 exercises, four cameras: the nominal totem, the level
  camera, a portrait camera on top of the bar display and a 0.8 m camera; correct visitors 1.10-1.95 m at 2.0 and
  3.2 m, ±0.6 m beside the axis): 659 passed with fix 1, 705 with fix 2 (701 before fix 1). Of the 39 genuine passes
  fix 1 had lost (the totem forward lunge, quad stretch, wide fold, side bend and star at 2.0 m ...), 37 pass again,
  all 23 on the axis among them. What still fails is what this camera cannot grade where the visitor stands (the
  overhead reach's hands above the totem camera for 1.95 m visitors, the arms of a visitor 0.6 m beside a camera at
  2.0 m leaving its side - the framing check names the on-axis cases), and three visitors 0.6 m beside the axis who
  face parallel to it, 13 deg outside a narrow camera-relative range: they are told to turn and mostly withheld (two of
  the 39, and one knee-lift run that fix 1 passed on hold credit carried from before the visitor arrived).
* **Hiding the lazy limb.** Every moved limb group of every exercise on both cameras (102 triples): hiding gained more
  than 0.02 on 14 with fix 1 and turned three fails into passes; with fix 2 on one (the crossed-leg fold's far leg on
  the level camera, a constraint: known limit (c), no pass either way). Since the integration's heading-selection fix
  that case no longer pays (0.26 seen, 0.10 hidden), and the one case left is the crossed-leg fold's far arm on the
  totem camera: 0.20 seen, 0.90 hidden - a pass. With fix 2 the lazy arm passed even in plain view (0.95), because
  the fit drifted to where it is predicted hidden; known limit (c) remains for the scoring owner.
* **Turning early.** The side lunge on the level camera, a visitor who turns toward the second side while coming back
  from the first: 0.875-0.883 and no pass with fix 1, 0.98 and a pass now.

**R9's preferred views.** R9 prefers a side or 3/4 view for E02, E03, E04, E08, E11 and E13. On the nominal camera
the plan is 3/4 for E04, E08, E11 and E13 (E08 was front). It stays front for two of them:

* E02: from 45 deg on, the hands supporting the head hide the near ear and the head hides the far one; in the
  look-up the eyes and ear midpoint are hidden too. So neither the nose-ear relations nor the face is predicted visible
  on the look-up leg (coverage 0). From the front the nose-ear relations see the head pitch (coverage 0.71).
* E03: the front view covers every visitor (worst 0.71). At 45 deg the far forearm and hand are partly hidden and the
  near forearm pushes almost along the line of sight, so the worst visitor's coverage drops to 0.61.

`plan_report.py` gives the same table for the other installations.

## Findings for the engine, compiler and app owners

Findings 1-4 are resolved by the compiler v2 and finding 5 by the runner v2; they are kept here with what changed.
Finding 6 was mitigated by the runner v2 and its remaining cause resolved in the integration.

1. **The validator was stricter than the joint limits (resolved).**
   * It checked each authored shoulder and hip angle against `JOINT_LIMITS` in the normative chart order, while
     `posekiosk/kinematics/limits.py` accepts a rotation when either reading (normative or flexion-first) is inside the
     limits. So valid poses could not be written as angles, and `spec_from_pose` in the studio could produce files the
     validator refused.
   * Now `posekiosk/posekit/schema.py` applies `limit_violations` to the authored joint, the rule of the limits. A
     round-trip test checks 60 random in-limit poses: `spec_from_pose`, then validation, then the same pose within
     0.5 deg (`tests/posekit/test_schema_io.py`). The old rule refused 18 of them.
   * The old workarounds still validate and were left as they are:
     * E06's arm is written in the chart's second branch (flexion 128, abduction 98, rotation 89 instead of abduction
       -82).
     * E12's squat reads inside the normative box (hip abduction 44, where IK sumo squats read 51-60); it could now
       use the IK values.
     * The arm spin of a straight limb is the least rotation inside the box (`least_twist` in `pose_design.py`).
2. **Derived midpoints were hidden from the side (resolved).**
   * `posekiosk/kinematics/body_volume.py` gave a derived midpoint the minimum visibility of its two parents. So
     `shoulder_mid`, `hip_mid` and `ear_mid` counted as hidden as soon as one side was, and the trunk, neck and face
     lost coverage in any side view.
   * Now a midpoint is seen when both parents are, or when its own ray test sees the body region it stands for (its
     parents' primitives count as its own). The library was re-planned (see "R9's preferred views" above).
   * Contact landmarks (a hand on a shin, the palms of a clasp) are no longer buried in the partner limb's capsule.
     Thin limbs (arms, hands, shins, feet) wrap around them; on thicker parts (trunk, thighs, head) the point on the
     surface is tested. E10's hugging hands were hidden from every heading before.
3. **Inferred relations included incidental placements (resolved).**
   * Examples were a passive hand near the hip, or a wrist that moves past the ear.
   * Inference now proposes only contacts, and placements between two limbs the pose moves (one per limb pair). See
     "How a file is written".
4. **Added relations defaulted to a low weight (resolved).**
   * The default weight was `clip(d_rest / 0.3, 0.3, 1)`, so close pairs such as nose-ear got 0.3.
   * A named relation now weighs 1 unless the file says otherwise.
5. **Holds were all-or-nothing on the live score** (theta_in 0.7; resolved). Partial range earned little: 70 % of the
   range scored 0.17-0.82 up to the first hold (mean 0.39, sd 0.21; totem camera, 1.70 m at 2.6 m, 12 fps). The runner
   v2 credits the share of the range (progress credit, partial hold rate): 0.46-0.83 (mean 0.64, sd 0.10), monotone in
   the range on all 18. The top end was the small movements (E04 0.83, E01 0.81), whose 70 % lies inside the authored
   tolerance of the goal. Fix 1 caps the live score by the share of the path covered until three quarters of it:
   0.46-0.67 (mean 0.60, sd 0.06), monotone on all 18 (`out\versions_first_hold_fix1.json`).
6. **Move credit had no compliance term (mitigated).** A wrong side that resembles the goal in some visible parts
   earned part of the move legs: E10 0.255. Reach is taken at its peak and form along the way, so their product could
   credit a pose more than the live score ever showed. A move leg is now credited at most the sustained peak of its
   live score, and a return leg is worth the share of the pose that the live score showed: E10's wrong side scores
   0.122 on the nominal camera (0.169 before v2), and its first side's forward credit fell from 0.17 to 0.11 in
   `tests/verify`. The compiler's side check predicts the live score, which decides holds and repetitions (0.26 for
   E10, below theta_out 0.55); no wrong side holds or counts a repetition. What is left is a matcher effect. The
   fitted heading of the wrong side drifts about 10 deg into the next 15 deg visibility bin, where the lifted thigh of
   the goal is predicted hidden behind the hugging arms. There the arms, which look alike on both sides, carry the
   achievement. In an experiment with the thigh forced visible, the wrong side's forward credit fell from 0.170 to
   0.105. With the visibility table interpolated between grid headings instead of the nearest one, it was 0.143, and
   the drift remains. On the level camera the wrong side scored 0.258 with scoring v2 (planned 60 deg; it was 0.202 at
   the old 45 deg plan). Fix 1 lowers it further, 0.070 nominal and 0.166 level: before three quarters of the path a
   leg's live score is capped by its progress, and a return leg is worth the quality of the hold it returns from.
   **Resolved in the integration (2026-11-15):** the heading search no longer rewards predicted hiding - every
   candidate heading is judged on the same elements, weighted by the visibility the plan predicts at the leg's facing,
   and the visibility tables are interpolated between grid headings (`docs/ARCHITECTURE.md` 9.2). The drift is gone:
   the wrong side scores 0.032 nominal and 0.034 level, while every correct, still and half score of the library stays
   within 0.003 on the nominal camera (`out\versions_table_integration.json`). The same drift had withheld correct
   visitors: the knee lift's far thigh (17 %, 2 %, 23 % and 8 % of correct visitors inside the acceptable range on the
   totem, level, bar-top and 0.8 m cameras) and the quad stretch on the level and 0.8 m cameras (8 %, 13 %); since
   then 4 of 20 430 over three seed sets, 0.02 %: three within 2.1° of the range's end, one wide fold on the 0.8 m
   camera mid-range, withheld before the fix too (`research\library_check\withheld_sweep.py`, `out\withheld_sweep.json`,
   `_before.json`, `_seed42.json`, `_seed43.json`; the visitors are keyed by exercise id since the integration
   review, so `--only` reproduces them).
7. **The criteria beyond the 1.70 m visitor and the two verification cameras (open; integration review,
   2026-11-15).** The criteria tools measured one body (`BodyScale.default(1.70)`) on the totem and level cameras.
   `compare_versions.py` now takes `--cameras high low bar_top cam08` and `--bodies adult170 adult160 adult185
   child125` and lists the rows that miss the review's limits (correct > 0.85 with every repetition, standing still
   < 0.03, 70 % of the range 0.4-0.7, wrong side < 0.10); `simulate.py --body` runs its criteria for another body.
   The review's cases, re-measured with the true scale (`out\criteria_bodies_review_cases.json`; the review's seeded
   bodies and body scale v2's published scale gave the numbers in brackets):
   * **For the scoring owner** (the matcher, not the library):
     * overhead triceps, level camera, 1.25 m child: wrong side 0.190 (0.163; 0.177 with the matcher before the
       integration, so not caused by it).
     * standing still, 1.25 m child: clasp push forward on the bar-top camera 0.034 (0.035, 0.053 with the v2
       scale), hands behind back opener on the level camera 0.036 (0.024, 0.037 with the v2 scale).
     * overhead reach, 1.25 m child, 70 % of the range: 0.391 totem, 0.351 bar-top (0.389, 0.349).
   * **Owner decisions** (the installation, not a defect to fix blindly):
     * side lunge on the 0.8 m camera: wrong side 0.128 (1.70 m), 0.131 / 0.122 / 0.164 (1.60 / 1.85 m, child) -
       already an open owner item; the camera height decides whether the side lunge stays in the pools there.
     * neck side tilt, 70 % of the range: 0.711-0.715 on the level and the 0.8 m cameras (1.60-1.70 m; 0.708-0.730
       in the review), just above the 0.7 band: accept, or tighten the neck tilt's tolerance for those
       installations.
   No correct visitor fell below 0.85 in any of them. The full table (18 exercises x 4 cameras x 4 bodies) takes
   about 50 min on one core: `compare_versions.py --root . --out out\table_bodies.json --cameras high low bar_top
   cam08 --bodies adult170 adult160 adult185 child125`.

## Open items for the application (not fixable in the library)

* **Course overrides are not applied.**
  * `parse_courses` keeps only the ids, and `VisitorFlow._start_runners` sends `start_exercise` with `exercise_id` and
    options `adapt_range` and `difficulty_scale` only. The items' `repetitions` and `hold_scale` are therefore ignored,
    and today the 90 s course takes about 133 s and the 3-minute course about 230 s.
  * `Course.to_dict` and `_live_timeout` also use the unscaled exercise length.
  * Two ways to apply them:
    * send `start_exercise` with the `exercise` document already scaled;
    * add `options.repetitions` and `options.hold_scale`, which the engine maps to `replace(compiled, repetitions=n)`
      and `RunnerParams.hold_time_scale`.
  * Related: the engine's `_runner_params` does not read the `scoring.hold_scale` setting either.
* **The `head_down` gate is not implemented.** The flow has no per-item notice. Before an item with
  `gate: head_down` it should show `gates.head_down` (`class: ask`), or skip the item for walk-up audiences.
  `CoursesDoc` drops `gate`, `audience`, `about` and `budget_seconds` when the administrator saves.
* **The built-in wall uses only part of the pool.** `VisitorFlow._next_wall` picks `pool[(3n + 1) % len(pool)]`, which
  shows only a third of a pool whose size is a multiple of 3. The wall pool has 8 entries for that reason, and the
  test keeps it that way.
