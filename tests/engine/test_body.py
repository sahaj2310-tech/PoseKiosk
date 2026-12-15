"""Tests of posekiosk.engine.body (per-visitor body scale) on synthetic visitors with known proportions.

Pure geometry: no models, no camera. The estimator is driven as ``posekiosk.engine.tracker.Tracker._apply`` drives it
(``PersonLocator.update`` then ``BodyEstimator.observe`` with the location's depth and stature) unless a test needs the
true depth to isolate the estimator.
"""
from __future__ import annotations

import math
import time

import numpy as np
import pytest

from posekiosk.core.camera import CameraModel
from posekiosk.core.rot import q_from_axis_angle, qmul, qnormalize
from posekiosk.core.skeleton_def import (
    JOINT_INDEX,
    LANDMARK_INDEX,
    NUM_BASE_LANDMARKS,
    SEGMENT_CHILD,
    SEGMENT_NAMES,
    SEGMENT_PARENT,
)
from posekiosk.core.types import BodyScale, Observation, Pose
from posekiosk.engine.body import CHANNELS, BodyEstimator, BodyParams, scale_from_lengths, signature
from posekiosk.geometry.floor import PersonLocator
from posekiosk.kinematics.fk import fill_derived_observation, pose_landmarks
from posekiosk.scoring.synth import world_landmarks

J = JOINT_INDEX
L = LANDMARK_INDEX
NB = NUM_BASE_LANDMARKS
X = np.array([1.0, 0.0, 0.0], np.float32)
Z = np.array([0.0, 0.0, 1.0], np.float32)
#: segment measured for each channel (left side for limbs)
CHANNEL_SEGMENTS = ("l_upper_arm", "l_forearm", "l_thigh", "l_shin", "shoulder_line", "pelvis_line", "trunk", "neck",
                    "ear_line")
SEG = np.array([SEGMENT_NAMES.index(s) for s in CHANNEL_SEGMENTS])
NOT_PROVIDED = [L["head_top"], L["l_small_toe"], L["r_small_toe"]]  # BlazePose has no head top and no small toes


def kiosk(pitch_deg: float = 20.0, height_m: float = 1.9) -> CameraModel:
    return CameraModel.from_fov(1920, 1080, hfov_deg=75.0, height_m=height_m, pitch_deg=pitch_deg)


def body(stature: float, legs: float = 1.0, arms: float = 1.0, skull: float = 1.0, width: float = 1.0) -> BodyScale:
    """A visitor: group factors relative to default proportions, rescaled to the exact standing height."""
    js = np.ones(len(J))
    ls = np.ones(NB)
    for n in ("l_knee", "r_knee", "l_ankle", "r_ankle"):
        js[J[n]] = legs
    for n in ("l_elbow", "r_elbow", "l_wrist", "r_wrist"):
        js[J[n]] = arms
    for n in ("l_shoulder", "r_shoulder", "l_hip", "r_hip"):
        js[J[n]] = width
    js[J["head_top"]] = skull
    for n in ("nose", "l_eye", "r_eye", "l_ear", "r_ear"):
        ls[L[n]] = skull
    s = BodyScale(stature, (js * stature).astype(np.float32), (ls * stature).astype(np.float32))
    k = stature / float(pose_landmarks(Pose.rest().quat, s)[0][L["head_top"], 1])
    return BodyScale(stature, s.joint_scale * k, s.landmark_scale * k)


def lengths_of(scale: BodyScale) -> np.ndarray:
    lm, _ = pose_landmarks(Pose.rest().quat, scale)
    return np.linalg.norm(lm[SEGMENT_CHILD] - lm[SEGMENT_PARENT], axis=-1)[SEG]


def observe(lm_w: np.ndarray, cam: CameraModel, rng: np.random.Generator, noise_px: float, t: float,
            outlier_p: float = 0.0, framed: bool = False, z_rel: bool = False) -> Observation:
    """``framed``: landmarks outside the image get 10 % confidence, as ``posekiosk.perception.layouts`` does. ``z_rel``: a
    relative depth like BlazePose's (relative to the hip centre, 6 cm of error per landmark)."""
    uv, depth = cam.project(lm_w)
    obs = Observation.empty()
    obs.xy[:] = uv
    if noise_px > 0:
        obs.xy[:NB] += rng.normal(0.0, noise_px, size=(NB, 2)).astype(np.float32)
    if outlier_p > 0:
        hit = rng.random(NB) < outlier_p
        obs.xy[:NB][hit] += rng.uniform(-150.0, 150.0, size=(int(hit.sum()), 2)).astype(np.float32)
    obs.conf[:NB] = 1.0
    obs.conf[:NB][depth[:NB] <= 0.05] = 0.0
    if framed:
        x, y = obs.xy[:NB, 0], obs.xy[:NB, 1]
        obs.conf[:NB][(x < 0) | (x > cam.width) | (y < 0) | (y > cam.height)] *= 0.1
    obs.conf[NOT_PROVIDED] = 0.0
    obs.sigma_px[:] = max(noise_px, 1.0)
    obs.bbox[:] = (*obs.xy[:NB].min(axis=0), *obs.xy[:NB].max(axis=0))
    obs.t_capture_ns = int(round(t * 1e9))
    if z_rel:
        hip = 0.5 * (depth[L["l_hip"]] + depth[L["r_hip"]])
        obs.z_rel = (depth - hip + rng.normal(0.0, 0.06, size=depth.shape)).astype(np.float32)
    return fill_derived_observation(obs)


def sway(rng: np.random.Generator, deg: float) -> np.ndarray:
    """Every articulated joint rotated about a random axis by N(0, deg)."""
    q = Pose.rest().quat.copy()
    idx = [J[n] for n in J if n not in ("pelvis", "head_top", "l_hand_tip", "r_hand_tip", "l_toe", "r_toe")]
    axes = rng.normal(size=(len(idx), 3)).astype(np.float32)
    ang = np.radians(rng.normal(0.0, deg, size=len(idx))).astype(np.float32)
    q[idx] = qnormalize(qmul(q[idx], q_from_axis_angle(axes, ang)))
    return q


def run(scale: BodyScale, cam: CameraModel, root: np.ndarray, *, frames: int = 60, fps: float = 30.0,
        noise_px: float = 0.0, seed: int = 0, heading: float = 0.0, posture_deg: float = 2.0,
        quat_at=None, outlier_p: float = 0.0, swap_p: float = 0.0, params: BodyParams | None = None,
        true_depth: bool = False, pass_root: bool = False) -> tuple[BodyEstimator, PersonLocator]:
    """Drive locator and estimator as the tracker does; returns both."""
    rng = np.random.default_rng(seed)
    base = sway(rng, posture_deg)
    loc, est = PersonLocator(), BodyEstimator(params)
    for i in range(frames):
        t = i / fps
        q = base if quat_at is None else quat_at(i, t, base)
        r = root if not callable(root) else root(t)
        lm = world_landmarks(q, scale, r, heading)
        obs = observe(lm, cam, rng, noise_px, t, outlier_p)
        if swap_p > 0 and rng.random() < swap_p:  # pose network swaps the knee labels
            obs.xy[[L["l_knee"], L["r_knee"]]] = obs.xy[[L["r_knee"], L["l_knee"]]]
        if true_depth:
            _, dep = cam.project(lm)
            est.observe(obs, cam, float(dep[L["pelvis"]]), scale.stature_m)
            continue
        loc_r = loc.update(obs, cam, est.scale, t)
        if loc_r.valid:
            if pass_root:
                est.observe(obs, cam, loc_r.depth_m, loc_r.stature_m, root_w=loc_r.root_w, t_s=t)
            else:
                est.observe(obs, cam, loc_r.depth_m, loc_r.stature_m)
    return est, loc


def ratios(est: BodyEstimator, scale: BodyScale, published: bool = True) -> np.ndarray:
    if published:
        return lengths_of(est.scale) / lengths_of(scale)
    post = est.posterior()
    return np.array([post[c][0] for c in CHANNELS]) / lengths_of(scale)


# ------------------------------------------------------------------------------------------------ lengths -> scale
@pytest.mark.parametrize("stature", [1.1, 1.62, 1.95])
def test_default_lengths_give_exactly_the_default_scale(stature):
    lm, _ = pose_landmarks(Pose.rest().quat)
    unit = np.linalg.norm(lm[SEGMENT_CHILD] - lm[SEGMENT_PARENT], axis=-1)[SEG]
    s = scale_from_lengths(unit * stature, stature)
    d = BodyScale.default(stature)
    np.testing.assert_allclose(s.joint_scale, d.joint_scale, rtol=1e-6)
    np.testing.assert_allclose(s.landmark_scale, d.landmark_scale, rtol=1e-6)


def test_scale_from_lengths_reproduces_every_channel_length():
    truth = body(1.25, legs=0.94, arms=0.95, skull=1.3, width=0.95)
    want = lengths_of(truth)
    got = lengths_of(scale_from_lengths(want, truth.stature_m))
    np.testing.assert_allclose(got, want, rtol=2e-3)


# ------------------------------------------------------------------------------------------------------- geometry
@pytest.mark.parametrize("pitch,height,dist,lateral", [
    (20.0, 1.9, 2.6, 0.0), (20.0, 1.9, 2.0, 0.35), (28.0, 2.2, 1.6, -0.3), (0.0, 1.2, 3.2, 0.2), (10.0, 1.9, 2.4, 0.0),
])
def test_pitched_camera_reads_true_lengths(pitch, height, dist, lateral):
    """The first version read thigh and shin 8-18 % short on a pitched camera (one pelvis depth for every landmark)."""
    scale = body(1.70)
    est, _ = run(scale, kiosk(pitch, height), np.array([lateral, 0.0, -dist], np.float32), frames=45, fps=15.0,
                 posture_deg=0.0)
    r = ratios(est, scale)
    assert np.all(np.abs(r - 1.0) < 0.02), dict(zip(CHANNELS, np.round(r, 3)))


def test_child_proportions_and_head_are_personalised():
    scale = body(1.25, legs=0.94, arms=0.94, skull=1.3, width=0.95)
    est, loc = run(scale, kiosk(), np.array([0.1, 0.0, -2.4], np.float32), frames=90, noise_px=1.0)
    r = ratios(est, scale)
    assert np.all(np.abs(r[:7] - 1.0) < 0.03), dict(zip(CHANNELS, np.round(r, 3)))
    assert abs(r[8] - 1.0) < 0.05  # ear line (skull): default proportions would be 23 % short
    default = lengths_of(BodyScale.default(loc.stature_m)) / lengths_of(scale)
    assert abs(default[8] - 1.0) > 0.15
    assert abs(loc.stature_m - 1.25) < 0.03  # the personalised head also corrects the locator's stature


# ------------------------------------------------------------------------------------------------------ statistics
@pytest.mark.parametrize("noise_px", [2.0, 5.0])
def test_noise_does_not_inflate_lengths(noise_px):
    """No per-frame maximum, no high quantile: the mean over visitors is unbiased within a few per cent."""
    scale = body(1.40)
    rs = [ratios(run(scale, kiosk(), np.array([0.0, 0.0, -3.0], np.float32), frames=60, noise_px=noise_px, seed=s,
                     posture_deg=0.0)[0], scale, published=False) for s in range(6)]
    bias = np.mean(rs, axis=0) - 1.0
    assert np.all(np.abs(bias) < 0.03), dict(zip(CHANNELS, np.round(bias, 3)))


def test_outliers_and_label_swaps_are_ignored():
    scale = body(1.60)
    est, _ = run(scale, kiosk(), np.array([0.0, 0.0, -2.5], np.float32), frames=90, noise_px=2.0, outlier_p=0.05,
                 swap_p=0.25)
    r = ratios(est, scale)
    assert np.all(np.abs(r[:6] - 1.0) < 0.03), dict(zip(CHANNELS, np.round(r, 3)))


def test_steep_close_view_of_a_small_child_recovers_from_the_locators_default_scale():
    """The locator starts with a 1.70 m adult scale; for a 1.10 m child at 1.5 m under a 28 deg camera it first puts
    the child 40 % too far and reports an impossible stature (below 1 m). Estimator and locator must converge within
    a second (the first v2 draft needed about 2 s and still had 29 % errors after 1 s)."""
    scale = body(1.10, legs=0.94, arms=0.94, skull=1.3)
    est, loc = run(scale, kiosk(28.0, 1.9), np.array([0.3, 0.0, -1.5], np.float32), frames=30, noise_px=1.0)
    assert abs(loc.stature_m - 1.10) < 0.04
    r = ratios(est, scale)
    assert np.all(np.abs(r[:6] - 1.0) < 0.05), dict(zip(CHANNELS, np.round(r, 3)))


def test_no_lock_in_after_gross_errors_in_the_first_frames():
    """Responsibilities are taken against the current estimate: gross errors absorbed while the prior is still wide
    (here the left shoulder and the ears misplaced by 15 % of the image stature in the first five frames) must not
    leave an estimate that then rejects every correct reading (the first v2 draft kept +36 % / +61 % / -24 %)."""
    scale = body(1.40, skull=1.15)
    cam = kiosk(20.0)
    root = np.array([0.1, 0.0, -2.2], np.float32)
    rng = np.random.default_rng(11)
    loc, est = PersonLocator(), BodyEstimator()
    for i in range(90):
        t = i / 30.0
        obs = observe(world_landmarks(Pose.rest().quat, scale, root, 0.0), cam, rng, 2.0, t)
        if i < 5:
            h_px = float(obs.bbox[3] - obs.bbox[1])
            obs.xy[L["l_shoulder"], 0] += 0.15 * h_px
            obs.xy[[L["l_ear"], L["r_ear"]], 0] += np.float32([0.15, -0.15]) * h_px
            fill_derived_observation(obs)
        loc_r = loc.update(obs, cam, est.scale, t)
        if loc_r.valid:
            est.observe(obs, cam, loc_r.depth_m, loc_r.stature_m, root_w=loc_r.root_w, t_s=t)
    r = ratios(est, scale)
    assert np.all(np.abs(r - 1.0) < 0.05), dict(zip(CHANNELS, np.round(r, 3)))


@pytest.mark.parametrize("pitch,roll", [(0.0, 0.0), (20.0, 0.0), (28.0, 0.0), (20.0, 4.0)])
def test_portrait_camera_and_roll_read_true_lengths(pitch, roll):
    """A camera mounted sideways (frames rotated to portrait: 1080 x 1920, the same focal length) sees the whole body
    at 1.5 m but with rays up to 37 deg off axis vertically; a slightly rolled mounting is calibrated as roll."""
    f = 960.0 / math.tan(math.radians(37.5))
    cam = CameraModel.from_fov(1080, 1920, hfov_deg=2.0 * math.degrees(math.atan(540.0 / f)), height_m=1.9,
                               pitch_deg=pitch, roll_deg=roll)
    for stature, dist, lateral in ((1.70, 1.5, 0.0), (1.20, 1.5, 0.2), (1.85, 2.8, -0.3)):
        scale = body(stature, legs=0.95, arms=1.04, skull=1.1)
        est, loc = run(scale, cam, np.array([lateral, 0.0, -dist], np.float32), frames=45, fps=15.0, posture_deg=0.0)
        r = ratios(est, scale)
        assert np.all(np.abs(r - 1.0) < 0.02), (stature, dist, dict(zip(CHANNELS, np.round(r, 3))))
        assert abs(loc.stature_m - stature) < 0.02


# ------------------------------------------------------------------------------------------- no lock-in, identity
def _arms(shoulder_back_deg: float, elbow_deg: float) -> np.ndarray:
    """Rest pose with both upper arms swung back (negative: forward) and both elbows flexed (forearms forward)."""
    q = Pose.rest().quat.copy()
    for s in "lr":
        q[J[f"{s}_shoulder"]] = q_from_axis_angle(X, math.radians(shoulder_back_deg))
        q[J[f"{s}_elbow"]] = q_from_axis_angle(X, -math.radians(elbow_deg))
    return q


def _tracker_step(loc: PersonLocator, est: BodyEstimator, obs: Observation, cam: CameraModel, t: float):
    """``posekiosk.engine.tracker.Tracker._apply``: locator, estimator, and a new locator when another person is in view."""
    loc_r = loc.update(obs, cam, est.scale, t)
    if loc_r.valid:
        est.observe(obs, cam, loc_r.depth_m, loc_r.stature_m, root_w=loc_r.root_w, t_s=t)
        if getattr(est, "person_changed", False):
            loc.reset()
    return loc_r


@pytest.mark.parametrize("turn_deg", [35.0, 60.0])
@pytest.mark.parametrize("with_cue", [True, False])
def test_a_turned_start_is_unlearnt_within_ten_seconds(turn_deg, with_cue):
    """A visitor stands turned toward a companion for 8 s: the girdles and the ear line are learnt short and trusted,
    and the first v2 then rejected every correct reading for good (60 deg: pelvis line -37 %, ear line -41 % a minute
    after facing the kiosk). Facing the kiosk, the girdles lie in the body plane (relative depth) and still contradict
    the estimate: the trust expires. Without a depth cue: their readings are longer than any tilt explains."""
    scale = body(1.75, skull=1.05)
    cam = kiosk(20.0)
    root = np.array([0.1, 0.0, -2.5], np.float32)
    rng = np.random.default_rng(4)
    est = BodyEstimator()
    for i in range(18 * 15):
        t = i / 15.0
        lm = world_landmarks(sway(rng, 1.5), scale, root, math.radians(turn_deg) if t < 8.0 else 0.0)
        _, dep = cam.project(lm)
        est.observe(observe(lm, cam, rng, 4.0, t, z_rel=with_cue), cam, float(dep[L["pelvis"]]), 1.75, root_w=root,
                    t_s=t)
        if i == 8 * 15 - 1:
            assert ratios(est, scale)[[4, 5, 8]].min() < 0.88  # learnt short while turned
    r = ratios(est, scale)
    assert np.all(np.abs(r - 1.0) < 0.03), dict(zip(CHANNELS, np.round(r, 3)))


@pytest.mark.parametrize("child", [False, True])
def test_a_waiting_posture_is_unlearnt(child):
    """A visitor arrives with the hands behind the back: the arms, swung back and away from a camera above, are learnt
    13-20 % short and the first v2 kept them for good. Once the arms hang they lie in the body plane (BlazePose's
    relative depth, averaged) and still contradict the estimate: the trust expires within seconds."""
    scale = body(1.25, legs=0.94, arms=0.94, skull=1.3, width=0.95) if child else body(1.60)
    cam = kiosk(28.0 if child else 20.0)
    root = np.array([0.15, 0.0, -2.0 if child else -2.3], np.float32)
    rng = np.random.default_rng(6)
    loc, est = PersonLocator(), BodyEstimator()
    for i in range(18 * 15):
        t = i / 15.0
        q = _arms(15.0, 0.0) if t < 6.0 else sway(rng, 1.5)
        _tracker_step(loc, est, observe(world_landmarks(q, scale, root, 0.0), cam, rng, 3.0, t, z_rel=True), cam, t)
        if i == 6 * 15 - 1:
            assert np.all(ratios(est, scale)[:2] < 0.9)  # learnt short
    r = ratios(est, scale)
    assert np.all(np.abs(r - 1.0) < 0.03), dict(zip(CHANNELS, np.round(r, 3)))


def test_a_waiting_posture_learnt_long_is_unlearnt():
    """Arms held forward and up while a child waits: a camera above reads the upper arms 14-16 % long, within what a
    tilt can do, so the readings alone cannot tell this from a held exercise pose (the first v2 kept it for good). The
    relative depth can: once the arms hang in the body plane the estimate is wrong, whichever way it is wrong."""
    scale = body(1.25, legs=0.94, arms=0.94, skull=1.3, width=0.95)
    cam = kiosk(28.0)
    root = np.array([0.15, 0.0, -2.0], np.float32)
    rng = np.random.default_rng(6)
    loc, est = PersonLocator(), BodyEstimator()
    for i in range(18 * 15):
        t = i / 15.0
        q = _arms(-30.0, 100.0) if t < 6.0 else sway(rng, 1.5)
        _tracker_step(loc, est, observe(world_landmarks(q, scale, root, 0.0), cam, rng, 3.0, t, z_rel=True), cam, t)
        if i == 6 * 15 - 1:
            assert ratios(est, scale)[0] > 1.1  # learnt long
    r = ratios(est, scale)
    assert np.all(np.abs(r - 1.0) < 0.03), dict(zip(CHANNELS, np.round(r, 3)))


@pytest.mark.parametrize("pose", ["forearms_forward", "elbows_forward"])
@pytest.mark.parametrize("with_cue", [True, False])
def test_a_long_held_exercise_pose_is_not_unlearnt(pose, with_cue):
    """The other side of trust expiry: an authored hold lasts up to 15 s per side. Forearms held tilted toward a steep
    camera above read up to sqrt(1 + c^2) long (here about 15 %); elbows held in front of the body (knee hug, clasped
    push) bring whole forearms toward the camera and read longer still. Out of the body plane (relative depth) such
    readings never expire the trust; without a depth cue only a contradiction of ``trust_short_s`` does."""
    scale = body(1.25, legs=0.94, arms=0.94, skull=1.3, width=0.95)
    cam = kiosk(28.0)
    root = np.array([0.1, 0.0, -2.0], np.float32)
    rng = np.random.default_rng(8)
    loc, est = PersonLocator(), BodyEstimator()
    hold = _arms(0.0, 35.0) if pose == "forearms_forward" else _arms(-50.0, 60.0)
    worst = 0.0
    for i in range(44 * 15):
        t = i / 15.0
        q = hold if 12.0 <= t < 38.0 else sway(rng, 1.5)  # two sides of a 12 s hold, back to back
        obs = observe(world_landmarks(q, scale, root, 0.0), cam, rng, 2.0, t, z_rel=with_cue)
        _tracker_step(loc, est, obs, cam, t)
        if t >= 10.0:
            worst = max(worst, float(np.abs(ratios(est, scale) - 1.0).max()))
    assert worst < 0.035


def test_knee_label_swaps_after_stopping_do_not_lengthen_the_legs():
    """Knee labels swapped for 3 s every 10 s from the first frame: the straight readings are then hip-to-opposite-knee
    diagonals, only about two standard deviations long at this noise. The swapped pair is the shorter one: it is read
    swapped (the first v2 ended with thigh and shin 4-8 % long)."""
    scale = body(1.75)
    cam = kiosk(20.0)
    root = np.array([0.1, 0.0, -2.5], np.float32)
    rng = np.random.default_rng(5)
    loc, est = PersonLocator(), BodyEstimator()
    for i in range(40 * 15):
        t = i / 15.0
        obs = observe(world_landmarks(sway(rng, 1.5), scale, root, 0.0), cam, rng, 5.0, t)
        if t % 10.0 < 3.0:
            obs.xy[[L["l_knee"], L["r_knee"]]] = obs.xy[[L["r_knee"], L["l_knee"]]]
            fill_derived_observation(obs)
        _tracker_step(loc, est, obs, cam, t)
    r = ratios(est, scale)
    assert np.all(np.abs(r[2:4] - 1.0) < 0.03), dict(zip(CHANNELS, np.round(r, 3)))


@pytest.mark.parametrize("first,second,pitch,dist", [(1.80, 1.20, 20.0, 2.5), (1.20, 1.80, 20.0, 2.5),
                                                     (1.80, 1.20, 28.0, 2.0)])
def test_another_person_in_the_track_is_detected_and_learnt(first, second, pitch, dist):
    """A tracker identity swap: another person stands where the first one stood. The first v2 kept the first person's
    body for good (+57-65 % / -34-36 %): the locator's stature stayed, a smaller person looked like a squatting one and a
    taller one like a nearer one with both feet in the air. Close to a steep camera the old scale also pulls the
    locator's depth: channels are then given up one by one rather than contradicted all at once - which counts too."""
    a = body(first) if first > 1.5 else body(first, legs=0.94, arms=0.94, skull=1.3, width=0.95)
    b = body(second) if second > 1.5 else body(second, legs=0.94, arms=0.94, skull=1.3, width=0.95)
    cam = kiosk(pitch)
    root = np.array([0.1, 0.0, -dist], np.float32)
    rng = np.random.default_rng(2)
    loc, est = PersonLocator(), BodyEstimator()
    changed_at = None
    for i in range(26 * 15):
        t = i / 15.0
        scale = a if t < 10.0 else b
        _tracker_step(loc, est, observe(world_landmarks(sway(rng, 1.5), scale, root, 0.0), cam, rng, 3.0, t), cam, t)
        if est.person_changed and changed_at is None:
            changed_at = t
    assert changed_at is not None and 10.0 < changed_at < 16.0
    r = ratios(est, b)
    assert np.all(np.abs(r - 1.0) < 0.03), dict(zip(CHANNELS, np.round(r, 3)))
    assert abs(loc.stature_m - second) < 0.03


def test_a_swapped_reading_longer_than_the_straight_one_is_never_used():
    """With a true locator and the identity check off: an adult is replaced by a child. The child's straight arm
    readings are much shorter than the estimate and the swapped ones - the child's shoulder-to-opposite-elbow and
    elbow-to-opposite-wrist diagonals - fitted it; the first v2 settled there (+50 % / +75 %)."""
    adult, child = body(1.80), body(1.20, legs=0.94, arms=0.94, skull=1.3, width=0.95)
    cam = kiosk(20.0)
    root = np.array([0.1, 0.0, -2.5], np.float32)
    rng = np.random.default_rng(3)
    est = BodyEstimator(BodyParams(identity_channels=99))
    for i in range(40 * 15):
        t = i / 15.0
        scale = adult if t < 10.0 else child
        lm = world_landmarks(sway(rng, 1.5), scale, root, 0.0)
        _, dep = cam.project(lm)
        est.observe(observe(lm, cam, rng, 2.0, t), cam, float(dep[L["pelvis"]]), scale.stature_m, root_w=root, t_s=t)
    r = ratios(est, child)
    assert np.all(np.abs(r[:2] - 1.0) < 0.03), dict(zip(CHANNELS, np.round(r, 3)))


def test_small_child_appearing_close_to_a_steep_camera_does_not_run_away():
    """The track starts with the child already there (stepped in from the side). In about 2 % of such children the
    first v2 ran away: the locator learnt its scale gain against the first scale, the estimator then personalised the
    lengths at nearly the same stature, the range moved, the feet were judged lifted and locator and estimator shrank
    together (depth -46 %, shin -42 %). The mechanism is pinned in tests/geometry/test_floor.py
    (test_learned_gain_follows_a_change_of_proportions_at_the_same_stature); this is the end-to-end guard."""
    scale = body(1.25, legs=0.94, arms=0.94, skull=1.3, width=0.95)
    cam = kiosk(28.0)
    root = np.array([-0.3, 0.0, -1.5], np.float32)
    rng = np.random.default_rng(1)
    loc, est = PersonLocator(), BodyEstimator()
    for i in range(8 * 30):
        t = i / 30.0
        lm = world_landmarks(sway(rng, 1.5), scale, root, 0.0)
        loc_r = _tracker_step(loc, est, observe(lm, cam, rng, 2.0, t), cam, t)
    _, dep = cam.project(lm)
    assert abs(loc_r.depth_m / dep[L["pelvis"]] - 1.0) < 0.05
    r = ratios(est, scale)
    assert np.all(np.abs(r - 1.0) < 0.05), dict(zip(CHANNELS, np.round(r, 3)))


def test_without_any_stature_few_versions_are_published():
    """Feet hidden (a bench in front) or out of the image: the locator never has a stature. The first v2 then stayed
    in its fast-forgetting start-up regime and published 60-80 versions a minute, each rebuilding the runner caches."""
    scale = body(1.70)
    cam = kiosk(20.0)
    root = np.array([0.1, 0.0, -2.5], np.float32)
    rng = np.random.default_rng(9)
    loc, est = PersonLocator(), BodyEstimator()
    feet = [L[n] for n in ("l_ankle", "r_ankle", "l_heel", "r_heel", "l_big_toe", "r_big_toe")]
    v10 = None
    for i in range(40 * 15):
        t = i / 15.0
        obs = observe(world_landmarks(sway(rng, 1.5), scale, root, 0.0), cam, rng, 4.0, t)
        obs.conf[feet] = 0.0
        _tracker_step(loc, est, fill_derived_observation(obs), cam, t)
        if i == 10 * 15:
            v10 = est.version
    assert math.isnan(loc.stature_m)
    assert est.version - v10 <= 1  # 30 s: at most 2 versions a minute
    r = ratios(est, scale)
    assert np.all(np.abs(r[:7] - 1.0) < 0.06), dict(zip(CHANNELS, np.round(r, 3)))


def test_framed_view_without_the_feet_keeps_the_size_measured_on_the_way_in():
    """Camera at 0 deg: the floor is visible beyond 4.4 m only. The stature is measured on the way in; when the feet leave
    the image the depth comes from the body scale, which came from that depth: the first v2 drifted 8-15 % long."""
    scale = body(1.75)
    cam = kiosk(0.0)
    rng = np.random.default_rng(12)

    def root(t):
        return np.array([0.1, 0.0, -max(2.5, 4.6 - 1.0 * t)], np.float32)

    loc, est = PersonLocator(), BodyEstimator()
    for i in range(25 * 15):
        t = i / 15.0
        q = _gait(i, t, sway(rng, 1.0), 2.1)
        _tracker_step(loc, est, observe(world_landmarks(q, scale, root(t), 0.0), cam, rng, 3.0, t, framed=True), cam, t)
    r = ratios(est, scale)
    assert abs(loc.stature_m - 1.75) < 0.05
    assert np.all(np.abs(r[[0, 1, 4, 5, 6, 7, 8]] - 1.0) < 0.06), dict(zip(CHANNELS, np.round(r, 3)))


# ----------------------------------------------------------------------------------------------- motion and cues
def _gait(i: int, t: float, base: np.ndarray, walk_s: float) -> np.ndarray:
    q = base.copy()
    if t >= walk_s:
        return q
    ph = 2.0 * math.pi * 0.9 * t
    for side, sgn in (("l", 1.0), ("r", -1.0)):
        q[J[f"{side}_hip"]] = q_from_axis_angle(X, -sgn * math.radians(22.0) * math.sin(ph))
        q[J[f"{side}_knee"]] = q_from_axis_angle(X, math.radians(50.0) * max(0.0, -sgn * math.sin(ph + 0.6)))
        q[J[f"{side}_shoulder"]] = q_from_axis_angle(X, sgn * math.radians(18.0) * math.sin(ph))
        q[J[f"{side}_elbow"]] = q_from_axis_angle(X, -math.radians(25.0))
    return q


def test_walking_in_does_not_bias_the_limbs():
    scale = body(1.55)
    walk_s = 2.0

    def root(t):
        return np.array([0.1, 0.0, -max(2.4, 4.4 - 1.0 * t)], np.float32)

    est, _ = run(scale, kiosk(), root, frames=150, fps=30.0, noise_px=1.0, posture_deg=1.0,
                 quat_at=lambda i, t, b: _gait(i, t, b, walk_s))
    r = ratios(est, scale)
    assert np.all(np.abs(r[:4] - 1.0) < 0.03), dict(zip(CHANNELS, np.round(r, 3)))


def test_depth_cue_reduces_the_error_of_limbs_held_out_of_the_plane():
    """Forearms held 35 deg toward a camera above read long in the body plane; an accurate relative depth fixes it."""
    scale = body(1.70)
    cam = kiosk(28.0, 2.2)
    root = np.array([0.0, 0.0, -2.0], np.float32)

    def bent(i, t, b):
        q = b.copy()
        for s in "lr":
            q[J[f"{s}_elbow"]] = q_from_axis_angle(X, -math.radians(35.0))
        return q

    def forearm_error(with_cue: bool) -> float:
        rng = np.random.default_rng(3)
        est = BodyEstimator(BodyParams(depth_cue_sigma_m=0.01))
        for i in range(60):
            lm = world_landmarks(bent(i, 0, Pose.rest().quat), scale, root, 0.0)
            obs = observe(lm, cam, rng, 0.5, i / 30.0)
            _, dep = cam.project(lm)
            if with_cue:
                obs.z_rel = (dep - dep[L["pelvis"]]).astype(np.float32)
            est.observe(obs, cam, float(dep[L["pelvis"]]), scale.stature_m)
        return abs(ratios(est, scale, published=False)[1] - 1.0)

    without, with_cue = forearm_error(False), forearm_error(True)
    assert without > 0.04
    assert with_cue < 0.02 and with_cue < 0.5 * without


def test_an_imprecise_relative_depth_changes_nothing():
    """BlazePose's world depth (about 6 cm of error per landmark) must neither bias nor disturb the lengths."""
    scale = body(1.55, legs=0.96)
    cam = kiosk(24.0, 2.0)
    root = np.array([0.15, 0.0, -2.3], np.float32)

    def lengths(with_cue: bool, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        zr = np.random.default_rng(seed + 100)
        base = sway(rng, 2.0)
        loc, est = PersonLocator(), BodyEstimator()
        for i in range(90):
            t = i / 30.0
            lm = world_landmarks(base, scale, root, 0.0)
            obs = observe(lm, cam, rng, 2.0, t)
            if with_cue:
                _, dep = cam.project(lm)
                hip = 0.5 * (dep[L["l_hip"]] + dep[L["r_hip"]])
                obs.z_rel = (dep - hip + zr.normal(0.0, 0.06, size=dep.shape)).astype(np.float32)
            loc_r = loc.update(obs, cam, est.scale, t)
            if loc_r.valid:
                est.observe(obs, cam, loc_r.depth_m, loc_r.stature_m, root_w=loc_r.root_w, t_s=t)
        return ratios(est, scale, published=False)

    for seed in range(3):
        diff = lengths(True, seed) - lengths(False, seed)
        assert np.all(np.abs(diff) < 0.01), dict(zip(CHANNELS, np.round(diff, 4)))


def test_frames_closer_than_min_interval_are_skipped():
    scale = body(1.6)
    cam = kiosk()
    root = np.array([0.0, 0.0, -2.5], np.float32)
    lm = world_landmarks(Pose.rest().quat, scale, root, 0.0)
    _, dep = cam.project(lm)
    rng = np.random.default_rng(2)
    for fps in (30.0, 15.0):
        est = BodyEstimator()
        used = 0
        for i in range(int(2 * fps)):
            est.observe(observe(lm, cam, rng, 1.0, i / fps), cam, float(dep[L["pelvis"]]), 1.6, t_s=i / fps)
            if est._t_prev == i / fps:  # the frame was used
                used += 1
                assert fps == 15.0 or i % 2 == 0
        assert used == 30  # 2 s: every frame at 15 fps, every second frame at 30 fps
        assert est.evidence > 0.9


def test_a_broken_landmark_or_depth_value_does_not_discard_the_frame():
    scale = body(1.6)
    cam = kiosk()
    root = np.array([0.0, 0.0, -2.5], np.float32)
    lm = world_landmarks(Pose.rest().quat, scale, root, 0.0)
    _, dep = cam.project(lm)
    rng = np.random.default_rng(1)
    est = BodyEstimator()
    for i in range(10):
        est.observe(observe(lm, cam, rng, 1.0, i / 15.0), cam, float(dep[L["pelvis"]]), 1.6)
    obs = observe(lm, cam, rng, 1.0, 10 / 15.0)
    obs.xy[L["l_wrist"]] = np.nan
    obs.sigma_px[L["r_wrist"]] = np.nan
    obs.z_rel = (dep - dep[L["pelvis"]]).astype(np.float32)
    obs.z_rel[L["l_knee"]] = np.nan
    n_before = est._n.copy()
    est.observe(obs, cam, float(dep[L["pelvis"]]), 1.6)
    grew = est._n > n_before
    assert grew[[0, 2, 3, 4, 5, 6, 7, 8]].all() and not grew[1]  # every channel but the forearms learnt from it
    assert np.isfinite(est._mu).all()


def test_root_w_and_pelvis_ray_anchor_agree():
    scale = body(1.75)
    root = np.array([0.25, 0.0, -2.7], np.float32)
    a, _ = run(scale, kiosk(), root, frames=45, fps=15.0, noise_px=2.0, seed=4)
    b, _ = run(scale, kiosk(), root, frames=45, fps=15.0, noise_px=2.0, seed=4, pass_root=True)
    np.testing.assert_allclose(ratios(a, scale, False), ratios(b, scale, False), atol=0.01)


# ------------------------------------------------------------------------------------------------------- versions
def test_standing_visitor_publishes_no_new_versions_once_learnt():
    scale = body(1.68)
    est = BodyEstimator()
    loc = PersonLocator()
    cam = kiosk()
    rng = np.random.default_rng(9)
    root = np.array([0.0, 0.0, -2.5], np.float32)
    base = sway(rng, 2.0)
    learnt_at = None
    for i in range(30 * 30):
        t = i / 30.0
        obs = observe(world_landmarks(base, scale, root, 0.0), cam, rng, 3.0, t)
        loc_r = loc.update(obs, cam, est.scale, t)
        if loc_r.valid:
            est.observe(obs, cam, loc_r.depth_m, loc_r.stature_m, root_w=loc_r.root_w, t_s=t)
        if learnt_at is None and t >= 10.0:  # learning takes about 6 s of standing evidence
            learnt_at = est.version
    assert 1 <= learnt_at <= 10
    assert est.version - learnt_at == 0  # 20 s more of standing: no new version


def test_api_reset_lengths_evidence_signature():
    scale = body(1.5, legs=0.95)
    est, _ = run(scale, kiosk(), np.array([0.0, 0.0, -2.5], np.float32), frames=45)
    assert 0.9 <= est.evidence <= 1.0
    keys = set(est.lengths())
    assert {"l_upper_arm", "l_forearm", "l_thigh", "l_shin", "shoulder_line", "pelvis_line"} <= keys
    assert {"trunk", "neck", "ear_line"} <= keys
    sig = signature(est.scale)
    assert sig.shape == (7,) and abs(sig[-1] - est.scale.stature_m / 1.7) < 1e-6
    unit = lengths_of(BodyScale.default(1.0))  # signature: the six first-version lengths / stature, then stature / 1.7
    np.testing.assert_allclose(signature(BodyScale.default(1.7))[:6], unit[:6], rtol=1e-5)
    v = est.version
    est.reset()
    assert est.version == v + 1 and est.evidence == 0.0
    np.testing.assert_allclose(est.scale.joint_scale, BodyScale.default(1.7).joint_scale)
    assert est.observe(Observation.empty(), kiosk(), math.nan, math.nan) is False


@pytest.mark.parametrize("with_cue", [False, True])
def test_observe_is_cheap(with_cue):
    """Budget: 0.2 ms per full update on the kiosk PC, with BlazePose's input (relative depth included) and the
    tracker's call. At 15 fps (the dev camera's raw mode) every call is a full update; at 30 fps every second call
    returns at once. This is a regression guard on a shared, possibly saturated test machine (calls there run up to
    about 1.4 times slower): the faster fifth of the full updates must stay within the budget plus 25 %, their median
    within twice it. The budget itself is measured by research/bench/body_scale/walkup.py (unloaded estimate)."""
    scale = body(1.7)
    cam = kiosk()
    rng = np.random.default_rng(0)
    root = np.array([0.0, 0.0, -2.5], np.float32)
    _, dep = cam.project(world_landmarks(Pose.rest().quat, scale, root, 0.0))
    obs = [observe(world_landmarks(sway(rng, 2.0), scale, root, 0.0), cam, rng, 3.0, i / 15.0, z_rel=with_cue)
           for i in range(100)]
    est = BodyEstimator()
    full, skipped = [], []
    for rep in range(6):
        fps = 15.0 if rep % 2 == 0 else 30.0
        for i, o in enumerate(obs):
            t_s = rep * 8.0 + i / fps
            t0 = time.perf_counter()
            est.observe(o, cam, float(dep[L["pelvis"]]), 1.7, root_w=root, t_s=t_s)
            dt = time.perf_counter() - t0
            if rep > 0:
                (full if est._t_prev == t_s else skipped).append(dt)
    full, skipped = np.array(full), np.array(skipped)
    assert float(np.percentile(full, 20)) < 0.25e-3
    assert float(np.median(full)) < 0.4e-3
    assert skipped.size > 50 and float(np.median(skipped)) < 0.03e-3
