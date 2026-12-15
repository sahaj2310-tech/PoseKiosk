"""Adversarial verification of the pose-studio kinematics: ``posekiosk.kinematics.ik``, ``fit`` and ``body_volume``.

* every IK operation is mirror symmetric (a pose edited on the left equals the mirror image of its mirror edited on
  the right), and no operation ever bends an elbow or a knee backwards or sideways;
* pinned feet hold under large pelvis moves (deep squats, wide shifts, rises beyond reach), knees bend over the toes,
  a symmetric stance moved symmetrically stays symmetric, and an incremental squat is continuous and reversible;
* ``fit_pose_to_landmarks`` reproduces poses near singular configurations (straight limbs overhead or forward, a straight
  leg with the foot hidden, a 90 deg fold, a strongly turned head, hinges bent the wrong way) inside the limits, mirror
  symmetrically, and is never further from the truth than its noisy input;
* the body volume hides what a body hides: hands behind the back from the front (also from the elevated camera), hands
  behind the head from a level camera in front, the face of a forward fold, the far side in a side view - and its
  visibility is mirror symmetric.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from posekiosk.core.rot import q_from_axis_angle, q_mirror_x
from posekiosk.core.skeleton_def import JOINT_INDEX, LANDMARK_INDEX, LANDMARK_MIRROR, NUM_BASE_LANDMARKS
from posekiosk.core.types import BodyScale, Pose
from posekiosk.kinematics import ik
from posekiosk.kinematics.anatomy import compose_pose, from_quat, residual_deg, to_quat
from posekiosk.kinematics.body_volume import visibility_for_headings
from posekiosk.kinematics.fit import fit_pose_to_landmarks
from posekiosk.kinematics.fk import pose_landmarks
from posekiosk.kinematics.limits import JOINT_LIMITS, limit_arrays, limit_violations
from posekiosk.kinematics.poseops import mirror_pose
from tests.verify.harness import CAMERAS, report

M = np.array([-1.0, 1.0, 1.0])
SCALE = BodyScale.default(1.70)
SWAP = {"l_arm": "r_arm", "r_arm": "l_arm", "l_leg": "r_leg", "r_leg": "l_leg"}
MIRROR_LM = list(LANDMARK_MIRROR)


def _lm(pose: Pose, scale: BodyScale = SCALE) -> np.ndarray:
    return ik.body_frames(pose, scale).landmarks


def mirror_error(a: Pose, b: Pose, scale: BodyScale = SCALE) -> float:
    """Largest distance (m) between the landmarks of ``b`` and the mirror image of the landmarks of ``a``."""
    return float(np.abs(_lm(b, scale) - (_lm(a, scale) * M)[MIRROR_LM]).max())


def hinge_problems(pose: Pose) -> list[str]:
    """Elbows and knees bent backwards, or turned about anything but their hinge axis."""
    bad = []
    for name in ("l_elbow", "r_elbow", "l_knee", "r_knee"):
        q = pose.quat[JOINT_INDEX[name]]
        flex = from_quat(name, q)["flexion"]
        res = residual_deg(name, q)
        if flex < -0.01 or res > 0.05:
            bad.append(f"{name}: flexion {flex:.2f} deg, off-hinge {res:.3f} deg")
    return bad


def random_pose(rng: np.random.Generator, shrink: float = 0.7) -> Pose:
    lo, hi = limit_arrays()
    return Pose(compose_pose(rng.uniform(lo * shrink, hi * shrink)))


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


# ------------------------------------------------------------------------------------------------------- IK symmetry
def _edits(p: Pose, rng: np.random.Generator) -> dict[str, tuple[Pose, Pose]]:
    """Every IK operation applied to ``p`` and, mirrored, to ``mirror_pose(p)``."""
    pm = mirror_pose(p)
    fr = ik.body_frames(p, SCALE)
    out: dict[str, tuple[Pose, Pose]] = {}
    for limb, root in (("l_arm", "l_shoulder"), ("l_leg", "l_hip")):
        l1, l2 = ik.limb_lengths(SCALE, limb)
        tgt = fr.pos[JOINT_INDEX[root]] + _unit(rng.normal(size=3)) * rng.uniform(0.5, 0.95) * (l1 + l2)
        for keep in (True, False):
            out[f"move {limb} keep_swivel={keep}"] = (ik.move_limb_end(p, SCALE, limb, tgt, keep_swivel=keep),
                                                      ik.move_limb_end(pm, SCALE, SWAP[limb], tgt * M, keep_swivel=keep))
        out[f"move {limb} keep_end"] = (ik.move_limb_end(p, SCALE, limb, tgt, keep_end_orientation=True),
                                        ik.move_limb_end(pm, SCALE, SWAP[limb], tgt * M, keep_end_orientation=True))
        angle = float(rng.uniform(-1.5, 1.5))
        out[f"swivel {limb}"] = (ik.set_swivel(p, SCALE, limb, angle), ik.set_swivel(pm, SCALE, SWAP[limb], angle))
    for target, mirrored in (("r_knee", "l_knee"), ("r_hip", "l_hip"), ("ear_mid", "ear_mid"), ("r_hand", "l_hand")):
        out[f"place l hand on {target}"] = (ik.place_hand_on(p, SCALE, "l", target)[0],
                                             ik.place_hand_on(pm, SCALE, "r", mirrored)[0])
    shift = rng.normal(size=3) * np.array([0.12, 0.2, 0.12])
    out["move pelvis"] = (ik.move_pelvis(p, SCALE, fr.pos[0] + shift), ik.move_pelvis(pm, SCALE, (fr.pos[0] + shift) * M))
    dq = q_from_axis_angle(rng.normal(size=3), float(rng.uniform(-0.6, 0.6))).astype(np.float64)
    out["rotate pelvis"] = (ik.rotate_pelvis(p, SCALE, dq), ik.rotate_pelvis(pm, SCALE, q_mirror_x(dq).astype(np.float64)))
    for eff in ik.SPINE_EFFECTORS:
        tgt = fr.pos[0] + np.array([rng.uniform(-0.5, 0.5), 0.6, rng.uniform(-0.3, 0.6)])
        out[f"bend {eff}"] = (ik.bend_spine(p, SCALE, tgt, eff), ik.bend_spine(pm, SCALE, tgt * M, eff))
    d = rng.normal(size=3)
    for joint in ("l_shoulder", "l_elbow", "l_hip", "l_knee"):
        out[f"bone {joint}"] = (ik.set_bone_direction(p, joint, d), ik.set_bone_direction(pm, "r_" + joint[2:], d * M))
    return out


def test_every_ik_operation_is_mirror_symmetric_and_hinges_stay_hinges():
    rng = np.random.default_rng(17)
    for trial in range(8):
        p = random_pose(rng)
        for name, (a, b) in _edits(p, rng).items():
            assert mirror_error(a, b) < 1e-4, (trial, name, mirror_error(a, b))
            for out in (a, b):
                assert not hinge_problems(out), (trial, name, hinge_problems(out))
                assert np.all(np.isfinite(out.quat))


def test_limit_driven_swivel_search_picks_the_nearest_side_on_both_sides():
    """Regression: when the elbow's swivel had to move off zero to clear the shoulder limits and the coarse 10-degree
    scan found the first feasible swivel at the same distance on both sides (+-40 deg), only the first one (-40) was
    refined. The true nearest boundary could be on the other side (+31.6 deg for the mirror image of a limb that got
    -31.6), so mirrored drags put the elbow up to 0.35 m apart and broke "the nearest feasible swivel is used".
    These are the four poses (of 400 random ones) where that happened."""
    rng = np.random.default_rng(5)
    lo, hi = limit_arrays()
    checked = 0
    for trial in range(372):
        p = Pose(compose_pose(rng.uniform(lo * 0.7, hi * 0.7)))
        d = _unit(rng.normal(size=3))
        reach = float(rng.uniform(0.5, 0.95))
        if trial not in (30, 282, 359, 371):
            continue
        fr = ik.body_frames(p, SCALE)
        l1, l2 = ik.limb_lengths(SCALE, "l_arm")
        tgt = fr.pos[JOINT_INDEX["l_shoulder"]] + d * reach * (l1 + l2)
        a = ik.move_limb_end(p, SCALE, "l_arm", tgt)
        b = ik.move_limb_end(mirror_pose(p), SCALE, "r_arm", tgt * M)
        assert mirror_error(a, b) < 1e-5, (trial, mirror_error(a, b))
        assert np.linalg.norm(ik.body_frames(a, SCALE).pos[JOINT_INDEX["l_wrist"]] - tgt) < 1e-5
        assert not limit_violations(a) or "l_shoulder" not in limit_violations(a)
        checked += 1
    assert checked == 4


# ----------------------------------------------------------------------------------------------------------- pins
def _wide() -> Pose:
    p = Pose.rest()
    for side in ("l", "r"):
        p.quat[JOINT_INDEX[f"{side}_hip"]] = to_quat(f"{side}_hip", abduction=20.0)
        p.quat[JOINT_INDEX[f"{side}_ankle"]] = to_quat(f"{side}_ankle", inversion=-20.0)
    return p


def _knee_forward(fr: ik.BodyFrames, side: str) -> float:
    """Signed distance (m) of the knee from the hip-ankle line along the foot's forward direction."""
    h, k, a = (fr.pos[JOINT_INDEX[f"{side}_{n}"]] for n in ("hip", "knee", "ankle"))
    fwd = fr.landmarks[LANDMARK_INDEX[f"{side}_big_toe"]] - fr.landmarks[LANDMARK_INDEX[f"{side}_heel"]]
    fwd[1] = 0.0
    n = _unit(a - h)
    off = (k - h) - ((k - h) @ n) * n
    return float(off @ _unit(fwd))


ANKLE_LIMITS = {k: (float(lo), float(hi)) for k, (lo, hi) in JOINT_LIMITS["l_ankle"].items()}
MOVES = {
    "down 0.15": (0.0, -0.15, 0.0), "down 0.35": (0.0, -0.35, 0.0), "down 0.6 (past full flexion)": (0.0, -0.6, 0.0),
    "up 0.2 (beyond reach)": (0.0, 0.2, 0.0), "left 0.3": (0.3, 0.0, 0.0), "right 0.35": (-0.35, 0.0, 0.0),
    "forward 0.3": (0.0, 0.0, 0.3), "back 0.3": (0.0, 0.0, -0.3), "diagonal": (0.2, -0.3, 0.2),
    "back and down": (0.0, -0.4, -0.25),
}


@pytest.mark.parametrize("stance", ["rest", "wide"])
def test_pinned_feet_hold_under_large_pelvis_moves(stance: str):
    start = Pose.rest() if stance == "rest" else _wide()
    fr0 = ik.body_frames(start, SCALE)
    pins = ik.Pins.supporting_feet(start, SCALE)
    ankles0 = fr0.pos[JOINT_INDEX["l_ankle"]] - fr0.pos[JOINT_INDEX["r_ankle"]]
    for name, d in MOVES.items():
        out = ik.move_pelvis(start, SCALE, fr0.pos[0] + np.array(d), pins)
        fr = ik.body_frames(out, SCALE)
        assert np.all(np.isfinite(out.quat)), name
        # The pins: each foot where it was (Pins.errors aligns the frames by the mean offset, so also check that
        # the feet did not slide relative to each other and that they kept their orientation).
        assert max(pins.errors(out, SCALE).values()) < 1e-3, name
        ankles = fr.pos[JOINT_INDEX["l_ankle"]] - fr.pos[JOINT_INDEX["r_ankle"]]
        assert np.linalg.norm(ankles - ankles0) < 1e-3, name
        for side in ("l", "r"):
            j = JOINT_INDEX[f"{side}_ankle"]
            turn = math.degrees(math.acos(min(1.0, (np.trace(fr0.rot[j].T @ fr.rot[j]) - 1.0) / 2.0)))
            ankle = from_quat(f"{side}_ankle", out.quat[j])
            at_stop = any(min(abs(v - lo), abs(v - hi)) < 0.1
                          for k, v in ankle.items() for lo, hi in [ANKLE_LIMITS[k]])
            # A held foot keeps its orientation while the ankle is inside its range; at a stop (30 deg dorsiflexion
            # in a deep squat, 20 deg eversion in a wide side shift) the foot turns instead - documented in ik.py.
            if not at_stop:
                assert turn < 0.1, (name, side, turn, ankle)
            assert _knee_forward(fr, side) > -1e-3, (name, side, "knee bent backward / away from the toes")
        assert not hinge_problems(out), (name, hinge_problems(out))
        assert not {k for k in limit_violations(out) if k[2:] in ("hip", "knee", "ankle")}, (name, limit_violations(out))
        if d[0] == 0.0:  # a symmetric stance moved in its plane of symmetry stays symmetric (Dykstra regression)
            flex = [from_quat(f"{s}_knee", out.quat[JOINT_INDEX[f"{s}_knee"]])["flexion"] for s in ("l", "r")]
            assert abs(flex[0] - flex[1]) < 0.1, (name, flex)
        if name.startswith("up"):  # a rise stops at straight legs - both of them
            flex = [from_quat(f"{s}_knee", out.quat[JOINT_INDEX[f"{s}_knee"]])["flexion"] for s in ("l", "r")]
            assert max(flex) < 0.5, (name, flex)


def test_pelvis_moves_are_mirror_symmetric_beyond_reach():
    """Regression: plain alternating projection onto the pins' reach shells returned a point that depended on the
    order of the pins; raising a symmetric wide stance beyond reach bent the left knee 29 deg and kept the right one
    straight. Dykstra's projection returns the nearest reachable point, independent of the order."""
    start = _wide()
    fr0 = ik.body_frames(start, SCALE)
    for d in ((0.0, 0.2, 0.0), (0.0, 0.0, 0.3), (0.0, 0.0, -0.3), (0.1, 0.25, 0.1), (0.05, -0.65, 0.0)):
        a = ik.move_pelvis(start, SCALE, fr0.pos[0] + np.array(d))
        b = ik.move_pelvis(mirror_pose(start), SCALE, (fr0.pos[0] + np.array(d)) * M)
        assert mirror_error(a, b) < 1e-5, (d, mirror_error(a, b))


def test_an_incremental_squat_is_continuous_and_reversible():
    start = _wide()
    fr0 = ik.body_frames(start, SCALE)
    pins = ik.Pins.supporting_feet(start, SCALE)
    pose, prev, worst = start, None, 0.0
    for dy in list(np.linspace(0.0, -0.55, 23)) + list(np.linspace(-0.55, 0.0, 23))[1:]:
        pose = ik.move_pelvis(pose, SCALE, fr0.pos[0] + np.array([0.0, dy, 0.0]), pins)
        fr = ik.body_frames(pose, SCALE)
        h, k, a = (fr.pos[JOINT_INDEX[f"l_{n}"]] for n in ("hip", "knee", "ankle"))
        n = _unit(a - h)
        off = (k - h) - ((k - h) @ n) * n
        if np.linalg.norm(off) > 1e-3:
            pole = _unit(off)
            if prev is not None:
                worst = max(worst, math.degrees(math.acos(min(1.0, float(pole @ prev)))))
            prev = pole
        assert max(pins.errors(pose, SCALE).values()) < 1e-3
    assert worst < 5.0, worst  # the knee never flips sideways between two 2.5 cm steps
    assert np.allclose(np.abs(np.sum(pose.quat * start.quat, axis=-1)), 1.0, atol=1e-5)


@pytest.mark.parametrize("deg", [45.0, 90.0, 120.0])
def test_folding_the_pelvis_over_planted_feet(deg: float):
    out = ik.rotate_pelvis(Pose.rest(), SCALE, q_from_axis_angle(np.array([1.0, 0.0, 0.0]), math.radians(deg)).astype(np.float64))
    pins = ik.Pins.supporting_feet(Pose.rest(), SCALE)
    assert max(pins.errors(out, SCALE).values()) < 1e-3
    assert not hinge_problems(out) and not limit_violations(out)


# ------------------------------------------------------------------------------------------------------------ fit
def _pose(**joints: dict[str, float]) -> Pose:
    p = Pose.rest()
    for name, angles in joints.items():
        p.quat[JOINT_INDEX[name]] = to_quat(name, **angles)
    return p


def _backward(joint: str, deg: float) -> Pose:
    """A hinge bent the wrong way (elbow flexion is R_x(-f), knee flexion R_x(+f))."""
    p = Pose.rest()
    sign = 1.0 if joint.endswith("elbow") else -1.0
    p.quat[JOINT_INDEX[joint]] = q_from_axis_angle(np.array([1.0, 0.0, 0.0]), math.radians(sign * deg))
    return p


SINGULAR = {
    "arms straight overhead (flexion)": _pose(l_shoulder={"flexion": 180.0}, r_shoulder={"flexion": 180.0}),
    "arms straight overhead (abduction)": _pose(l_shoulder={"abduction": 180.0}, r_shoulder={"abduction": 180.0}),
    "arms straight forward": _pose(l_shoulder={"flexion": 90.0}, r_shoulder={"flexion": 90.0}),
    "arm across the chest": _pose(l_shoulder={"flexion": 90.0, "abduction": -45.0}),
    "elbow fully flexed": _pose(l_shoulder={"flexion": 30.0}, l_elbow={"flexion": 150.0}),
    "straight leg forward, foot hidden": _pose(l_hip={"flexion": 90.0}),
    "trunk folded 90 deg": _pose(pelvis={"flexion": 60.0}, spine={"flexion": 20.0}, chest={"flexion": 10.0}),
    "head turned 80 deg": _pose(neck={"twist": 45.0}, head={"twist": 35.0}),
}


@pytest.mark.parametrize("name", list(SINGULAR))
def test_fit_reproduces_poses_near_singular_configurations(name: str):
    truth = SINGULAR[name]
    lm, _ = pose_landmarks(truth.quat, SCALE)
    lm = lm.astype(np.float64)
    w = np.ones(NUM_BASE_LANDMARKS)
    if "foot hidden" in name:
        for n in ("l_heel", "l_big_toe", "l_small_toe"):
            w[LANDMARK_INDEX[n]] = 0.0
    fitted, residual = fit_pose_to_landmarks(lm, w, SCALE)
    got, _ = pose_landmarks(fitted.quat, SCALE)
    seen = w > 0
    assert float(np.linalg.norm((got - lm)[:NUM_BASE_LANDMARKS][seen], axis=-1).max()) < 1e-3, name
    assert residual < 1e-3 and not limit_violations(fitted) and not hinge_problems(fitted)
    # The mirrored landmarks give the mirrored body.
    wm = w[MIRROR_LM[:NUM_BASE_LANDMARKS]]
    fm, _ = fit_pose_to_landmarks((lm * M)[MIRROR_LM], wm, SCALE)
    back = (pose_landmarks(fm.quat, SCALE)[0] * M)[MIRROR_LM]
    assert float(np.abs(back - got)[:NUM_BASE_LANDMARKS].max()) < 1e-4, name


@pytest.mark.parametrize("joint", ["l_knee", "l_elbow"])
def test_fit_of_a_hinge_bent_backwards_returns_a_valid_body(joint: str):
    """Landmarks of an elbow or knee bent 10 deg the wrong way (a detector error, or hyper-mobility): the fit stays
    inside the limits. An elbow has an exact valid equivalent (upper arm turned half a turn); a knee is straightened."""
    lm, _ = pose_landmarks(_backward(joint, 10.0).quat, SCALE)
    fitted, residual = fit_pose_to_landmarks(lm.astype(np.float64), None, SCALE)
    assert not limit_violations(fitted) and not hinge_problems(fitted)
    if joint.endswith("elbow"):
        assert residual < 1e-3
    else:
        assert residual < 0.01 and from_quat(joint, fitted.quat[JOINT_INDEX[joint]])["flexion"] < 1.0


@pytest.mark.parametrize("name", ["arms straight overhead (flexion)", "arms straight forward", "trunk folded 90 deg"])
def test_noisy_fits_near_singularities_are_closer_to_the_truth_than_the_input(name: str):
    rng = np.random.default_rng(23)
    lm, _ = pose_landmarks(SINGULAR[name].quat, SCALE)
    lm = lm.astype(np.float64)
    for _ in range(2):
        noisy = lm + rng.normal(0.0, 0.01, lm.shape)
        fitted, _ = fit_pose_to_landmarks(noisy, None, SCALE)
        d = (pose_landmarks(fitted.quat, SCALE)[0] - lm)[:NUM_BASE_LANDMARKS]
        d = d - d.mean(axis=0)  # poses carry no position: compare shapes
        n = (noisy - lm)[:NUM_BASE_LANDMARKS]
        assert np.sqrt(np.mean(np.sum(d * d, axis=-1))) < np.sqrt(np.mean(np.sum(n * n, axis=-1))), name
        assert not limit_violations(fitted)


# ---------------------------------------------------------------------------------------------------- visibility
def _vis(ex_id: str, key: str, stature: float, camera: str, distance: float, headings_deg) -> np.ndarray:
    pose = report(ex_id).compiled.poses[key].pose
    lm, _ = pose_landmarks(pose.quat, BodyScale.default(stature))
    return visibility_for_headings(lm, stature, CAMERAS[camera], distance, np.radians(np.asarray(headings_deg, float)))


def _v(vis_row: np.ndarray, *names: str) -> np.ndarray:
    return np.array([vis_row[LANDMARK_INDEX[n]] for n in names])


VIEWS = [(s, c, d) for s in (1.45, 1.90) for c in ("high", "low") for d in (2.0, 3.2)]


@pytest.mark.parametrize("stature,camera,distance", VIEWS)
def test_hands_clasped_behind_the_back_are_hidden_from_the_front_and_seen_from_behind(stature, camera, distance):
    vis = _vis("hands_behind_back_opener", "open", stature, camera, distance, [0.0, 180.0])
    hands = ("l_wrist", "r_wrist", "l_hand", "r_hand")
    assert _v(vis[0], *hands).max() < 0.2, _v(vis[0], *hands)  # front, also from the elevated camera
    assert _v(vis[1], *hands).min() > 0.8, _v(vis[1], *hands)  # behind
    assert _v(vis[0], "nose", "l_eye", "r_eye").min() > 0.8 and _v(vis[1], "nose").max() < 0.2


@pytest.mark.parametrize("stature,distance", [(1.45, 2.0), (1.90, 3.2)])
def test_hands_behind_the_head_are_hidden_from_a_level_camera_in_front(stature, distance):
    vis = _vis("neck_extension_flexion", "hands", stature, "low", distance, [0.0, 180.0])
    assert _v(vis[0], "l_hand", "r_hand").max() < 0.5, _v(vis[0], "l_hand", "r_hand")
    assert _v(vis[1], "l_hand", "r_hand", "l_wrist", "r_wrist").min() > 0.8
    assert _v(vis[0], "l_elbow", "r_elbow", "l_wrist", "r_wrist").min() > 0.8  # the elbows and wrists stick out


@pytest.mark.parametrize("stature,camera,distance", VIEWS)
def test_a_forward_fold_hides_the_face_but_not_the_ears_or_hands(stature, camera, distance):
    vis = _vis("crossed_leg_fold", "fold", stature, camera, distance, [0.0])[0]
    # Face down: never clearly visible (a tall visitor far from the level camera shows it at the silhouette, ~0.5).
    assert _v(vis, "nose", "l_eye", "r_eye").max() < 0.6, _v(vis, "nose", "l_eye", "r_eye")
    assert _v(vis, "l_ear", "r_ear", "l_wrist", "r_wrist").min() > 0.8


@pytest.mark.parametrize("ex_id,key", [("standing_side_bend", "hips"), ("crossed_leg_fold", "fold"),
                                       ("overhead_triceps", "left")])
@pytest.mark.parametrize("camera", ["high", "low"])
def test_side_views_hide_the_far_leg_and_show_the_near_one(ex_id, key, camera):
    """(Not for a lunge: its front knee sticks out in front of the body and is rightly seen from either side.)"""
    vis = _vis(ex_id, key, 1.70, camera, 2.6, [90.0, -90.0])
    # +90: turned toward their own left, the camera sees their right side.
    assert _v(vis[0], "l_hip", "l_knee").max() < 0.2 and _v(vis[0], "r_hip", "r_knee").min() > 0.8
    assert _v(vis[1], "r_hip", "r_knee").max() < 0.2 and _v(vis[1], "l_hip", "l_knee").min() > 0.8


@pytest.mark.parametrize("ex_id,key", [("hands_behind_back_opener", "open"), ("overhead_triceps", "left"),
                                       ("standing_quad_stretch", "left"), ("wide_squat_shoulder_twist", "press_left"),
                                       ("crossed_leg_fold", "fold")])
@pytest.mark.parametrize("camera", ["high", "low"])
def test_visibility_is_mirror_symmetric(ex_id, key, camera):
    """The mirror image of a pose seen from the mirrored heading shows the mirrored landmarks equally well."""
    pose = report(ex_id).compiled.poses[key].pose
    headings = np.radians(np.arange(0.0, 360.0, 15.0))
    lm, _ = pose_landmarks(pose.quat, SCALE)
    lmm, _ = pose_landmarks(mirror_pose(pose).quat, SCALE)
    vis = visibility_for_headings(lm, 1.70, CAMERAS[camera], 2.6, headings)
    vism = visibility_for_headings(lmm, 1.70, CAMERAS[camera], 2.6, -headings)
    assert np.abs(vism[:, MIRROR_LM] - vis).max() < 1e-3
