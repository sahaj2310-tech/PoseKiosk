"""Tests of posekiosk.geometry.floor on synthetic people with known floor position, heading, stature and pose."""
from __future__ import annotations

import math

import numpy as np
import pytest

from posekiosk.core.camera import CameraModel
from posekiosk.core.rot import q_from_axis_angle, rot_y
from posekiosk.core.skeleton_def import FOOT_LANDMARKS, JOINT_INDEX, LANDMARK_INDEX, NUM_BASE_LANDMARKS
from posekiosk.core.types import BodyScale, Observation, Pose
from posekiosk.geometry.floor import (
    FloorEstimate,
    FloorParams,
    LocatorPrior,
    PersonLocator,
    estimate_stature,
    locate_person,
)
from posekiosk.kinematics.fk import pose_landmarks

X = np.array([1.0, 0.0, 0.0], np.float32)
Z = np.array([0.0, 0.0, 1.0], np.float32)
J = JOINT_INDEX
L = LANDMARK_INDEX
FEET = FOOT_LANDMARKS["l"] + FOOT_LANDMARKS["r"]
DT = 1.0 / 30.0

CAMERAS = {
    "top_pitched": CameraModel.from_fov(1920, 1080, hfov_deg=70, height_m=2.0, pitch_deg=20),
    "low_level": CameraModel.from_fov(1920, 1080, hfov_deg=90, height_m=1.2, pitch_deg=0),
    "top_steep": CameraModel.from_fov(1920, 1080, hfov_deg=75, height_m=2.3, pitch_deg=30),
    "portrait_rolled": CameraModel.from_fov(1080, 1920, hfov_deg=50, height_m=1.7, pitch_deg=10, roll_deg=3),
}
PERSONAL = LocatorPrior(scale_sigma_rel=0.02, prop_sigma_rel=0.015)  # the caller has measured this person's lengths


# ------------------------------------------------------------------------------------------------------------ helpers
def make_pose(kind: str = "rest", angle_deg: float = 90.0) -> np.ndarray:
    """Joint rotations of a few test poses (left leg is the acting leg where it matters)."""
    p = Pose.rest()
    a = math.radians(angle_deg)
    if kind == "quad":  # heel toward the buttock
        p.quat[J["l_knee"]] = q_from_axis_angle(X, a)
    elif kind == "knee_up":  # thigh lifted forward by `angle`, shin hanging vertically
        p.quat[J["l_hip"]] = q_from_axis_angle(X, -a)
        p.quat[J["l_knee"]] = q_from_axis_angle(X, a)
    elif kind == "balanced_quad":  # as "quad", with the pelvis shifted over the supporting right foot
        shift = math.asin(0.055 / (0.245 + 0.246))
        p.quat[J["l_knee"]] = q_from_axis_angle(X, a)
        p.quat[J["r_hip"]] = q_from_axis_angle(Z, shift)
        p.quat[J["r_ankle"]] = q_from_axis_angle(Z, -shift)
    elif kind == "stagger":  # left foot forward, right foot back, both flat on the floor
        p.quat[J["l_hip"]], p.quat[J["l_ankle"]] = q_from_axis_angle(X, -a), q_from_axis_angle(X, a)
        p.quat[J["r_hip"]], p.quat[J["r_ankle"]] = q_from_axis_angle(X, a), q_from_axis_angle(X, -a)
    elif kind == "squat":
        for s in "lr":
            p.quat[J[f"{s}_hip"]] = q_from_axis_angle(X, -math.radians(80))
            p.quat[J[f"{s}_knee"]] = q_from_axis_angle(X, math.radians(110))
            p.quat[J[f"{s}_ankle"]] = q_from_axis_angle(X, -math.radians(30))
    elif kind != "rest":
        raise ValueError(kind)
    return p.quat


def synth(camera, quat, scale, root_xz, heading_deg=0.0, *, noise=0.0, rng=None, drop=(), lift=0.0, t_s=0.0):
    """Observation of a posed person standing at ``root_xz`` plus the ground truth needed by the assertions."""
    lm_b, support = pose_landmarks(quat, scale)
    lm_w = lm_b @ rot_y(math.radians(heading_deg)).T + np.array([root_xz[0], lift, root_xz[1]], np.float32)
    uv, depth = camera.project(lm_w)
    assert np.all(depth > 0.3)
    obs = Observation.empty()
    obs.xy[:] = uv
    if noise > 0.0:
        obs.xy += rng.normal(0.0, noise, size=obs.xy.shape).astype(np.float32)
    obs.conf[:] = 1.0
    obs.sigma_px[:] = max(noise, 0.5)
    for name in drop:
        obs.conf[L[name]] = 0.0
    obs.t_capture_ns = int(round(t_s * 1e9))
    truth = {
        "root": np.array([root_xz[0], 0.0, root_xz[1]]),
        "depth": float(depth[L["pelvis"]]),
        "support": (bool(support[0]), bool(support[1])),
        "lm_w": lm_w,
    }
    return obs, truth


def root_error(est, truth) -> float:
    return float(np.linalg.norm(np.asarray(est.root_w, dtype=np.float64) - truth["root"]))


# --------------------------------------------------------------------------------------------------- standing people
@pytest.mark.parametrize("cam_name", list(CAMERAS))
def test_standing_person_floor_position_depth_and_stature(cam_name):
    camera = CAMERAS[cam_name]
    for stature, root, heading in [(1.70, (0.0, -2.5), 0.0), (1.52, (0.5, -2.5), 25.0), (1.88, (-0.4, -3.4), -70.0),
                                   (1.63, (0.25, -1.9), 150.0), (1.75, (-0.6, -2.8), 40.0)]:
        scale = BodyScale.default(stature)
        obs, truth = synth(camera, make_pose(), scale, root, heading)
        est = locate_person(obs, camera, scale)
        assert est.valid and est.method == "fused" and est.grounded == (True, True)
        assert root_error(est, truth) < 0.005  # the specification asks for about 5 cm at 2.5 m
        assert abs(est.depth_m - truth["depth"]) < 0.005
        assert est.distance_m == pytest.approx(-root[1], abs=0.005) and est.range_m == pytest.approx(math.hypot(*root), abs=0.005)
        assert est.quality > 0.9 and est.sigma_m < 0.04 and est.posture_drop < 0.01
        assert np.allclose(est.pelvis_w, truth["lm_w"][L["pelvis"]], atol=0.006)
        assert np.allclose(est.foot_w[:, (0, 2)], truth["lm_w"][[L["l_ankle"], L["r_ankle"]]][:, (0, 2)], atol=0.005)
        assert np.allclose(est.support_w, truth["root"], atol=0.005) and np.allclose(est.foot_lift_m, 0.0, atol=0.08)
        # both feet point where the body faces
        assert np.allclose(np.cos(est.foot_heading - math.radians(heading)), 1.0, atol=2e-3)
        for given_scale in (scale, None):  # metric offsets of the person's scale / proportional closed form
            st = estimate_stature(obs, camera, est, given_scale)
            assert st.valid and st.source == "head_top"
            assert abs(st.stature_m - stature) < 0.005  # the specification asks for about 2 cm
            assert 0.004 < st.sigma_m < 0.03 and st.head_height_m == pytest.approx(stature, abs=0.005)


def test_result_does_not_depend_on_prefilled_midpoints_or_default_scale_details():
    camera = CAMERAS["top_pitched"]
    scale = BodyScale.default(1.70)
    obs, truth = synth(camera, make_pose(), scale, (0.3, -2.5), 20.0)
    reference = locate_person(obs, camera, scale)
    obs.xy[NUM_BASE_LANDMARKS:] = 0.0  # derived midpoints never filled by the caller
    obs.conf[NUM_BASE_LANDMARKS:] = 0.0
    again = locate_person(obs, camera)  # scale omitted: default proportions at 1.70 m
    assert np.array_equal(again.root_w, reference.root_w) and again.method == reference.method
    assert root_error(again, truth) < 0.005


def test_stature_from_ears_eyes_and_nose_when_the_model_has_no_head_top():
    camera = CAMERAS["top_pitched"]
    stature = 1.81
    scale = BodyScale.default(stature)
    expected_source = [((), "head_top"), (("head_top",), "ear_mid"), (("head_top", "l_ear"), "eye_mid"),
                       (("head_top", "l_ear", "r_eye"), "nose")]
    for heading, tol in ((0.0, 0.006), (35.0, 0.02)):  # eyes and nose are modelled as facing the camera
        obs, truth = synth(camera, make_pose(), scale, (0.1, -2.5), heading)
        sigmas = []
        for drop, source in expected_source:
            for name in drop:
                obs.conf[L[name]] = 0.0
            for given_scale in (scale, None):
                st = estimate_stature(obs, camera, truth["root"], given_scale)
                assert st.valid and st.source == source
                assert abs(st.stature_m - stature) < (0.004 if source in ("head_top", "ear_mid") else tol)
            sigmas.append(st.sigma_m)
        assert sigmas[0] < sigmas[1] <= sigmas[3]  # fallbacks are reported as less certain
    obs.conf[L["nose"]] = 0.0
    assert not estimate_stature(obs, camera, truth["root"], scale).valid
    assert not estimate_stature(obs, camera, np.zeros(3), scale).valid  # a root below the camera has no bearing


def test_stature_error_budget_follows_the_geometry():
    scale = BodyScale.default(1.70)
    # Lens at head height: the head ray is horizontal, so a range error does not change the stature at all.
    level = CameraModel.from_fov(1920, 1080, hfov_deg=80, height_m=1.70, pitch_deg=5)
    # Low camera: the head is seen from below, d stature / d range = b = (H - h) / rho.
    low = CameraModel.from_fov(1920, 1080, hfov_deg=80, height_m=1.0, pitch_deg=-5)
    for camera, slope in ((level, 0.0), (low, (1.70 - 1.0) / 2.5)):
        obs, truth = synth(camera, make_pose(), scale, (0.0, -2.5))
        shifted = truth["root"] + np.array([0.0, 0.0, -0.10])  # 10 cm too far
        delta = estimate_stature(obs, camera, shifted, scale).stature_m - estimate_stature(obs, camera, truth["root"], scale).stature_m
        assert delta == pytest.approx(slope * 0.10, abs=1e-3)
        exact = estimate_stature(obs, camera, truth["root"], scale, root_sigma_m=0.0)
        loose = estimate_stature(obs, camera, truth["root"], scale, root_sigma_m=0.10)
        assert math.sqrt(loose.sigma_m**2 - exact.sigma_m**2) == pytest.approx(slope * 0.10, abs=1e-3)
    obs.sigma_px[:] = 4.0  # eight times the pixel noise: the pixel term of the budget grows eightfold
    noisy = estimate_stature(obs, low, truth["root"], scale, root_sigma_m=0.0)
    assert math.sqrt(noisy.sigma_m**2 - 0.005**2) == pytest.approx(8.0 * math.sqrt(exact.sigma_m**2 - 0.005**2), rel=0.02)


# ------------------------------------------------------------------------------------------------- one-leg stances
@pytest.mark.parametrize("cam_name", ["top_pitched", "low_level", "portrait_rolled"])
@pytest.mark.parametrize("kind", ["quad", "knee_up"])
def test_one_leg_stance_identifies_the_supporting_foot(cam_name, kind):
    camera = CAMERAS[cam_name]
    canonical = FloorParams(single_support_shift=1.0)  # the canonical skeleton keeps the pelvis between the hips
    for stature, root, heading in [(1.60, (0.0, -2.5), 0.0), (1.82, (0.4, -2.5), 30.0), (1.70, (-0.3, -3.0), -45.0)]:
        scale = BodyScale.default(stature)
        obs, truth = synth(camera, make_pose(kind, 100.0 if kind == "quad" else 90.0), scale, root, heading)
        assert truth["support"] == (False, True)
        est = locate_person(obs, camera, scale)
        assert est.grounded == (False, True) and est.method == "fused"
        assert root_error(est, truth) < 0.05 and abs(est.depth_m - truth["depth"]) < 0.05
        # the left foot appears above the floor; the right one is on it (up to the pelvis-to-ankle range offset)
        assert est.foot_lift_m[0] > 0.04 and abs(est.foot_lift_m[1]) < 0.05
        assert np.allclose(est.support_w[[0, 2]], truth["lm_w"][L["r_ankle"]][[0, 2]], atol=0.005)
        assert abs(estimate_stature(obs, camera, est, scale).stature_m - stature) < 0.02
        exact = locate_person(obs, camera, scale, params=canonical)
        assert exact.grounded == (False, True) and root_error(exact, truth) < 0.006


def test_single_support_shift_spans_balanced_and_canonical_stances():
    # A person who really balances has the pelvis over the supporting foot (shift 0); the canonical skeleton with a
    # vertical leg has it half a hip width away (shift 1). The default splits the difference.
    camera = CAMERAS["top_pitched"]
    scale = BodyScale.default(1.75)
    hip_half = 0.055 * 1.75
    for heading in (-90.0, 60.0):  # seen (almost) from the side, where the offset lies along the viewing direction
        obs, truth = synth(camera, make_pose("balanced_quad", 100.0), scale, (0.0, -2.5), heading)
        assert abs(truth["lm_w"][L["r_ankle"]][0] - truth["root"][0]) < 0.01 and truth["support"] == (False, True)
        assert root_error(locate_person(obs, camera, scale, params=FloorParams(single_support_shift=0.0)), truth) < 0.012
        assert root_error(locate_person(obs, camera, scale), truth) < 0.5 * hip_half + 0.012
        obs, truth = synth(camera, make_pose("quad", 100.0), scale, (0.0, -2.5), heading)
        assert root_error(locate_person(obs, camera, scale, params=FloorParams(single_support_shift=1.0)), truth) < 0.006
        assert root_error(locate_person(obs, camera, scale), truth) < 0.5 * hip_half + 0.006
        off = root_error(locate_person(obs, camera, scale, params=FloorParams(single_support_shift=0.0)), truth)
        assert off == pytest.approx(hip_half * abs(math.sin(math.radians(heading))), abs=0.01)


def test_staggered_stance_keeps_both_feet_on_the_floor():
    scale = BodyScale.default(1.70)
    for cam_name in ("top_pitched", "low_level"):
        camera = CAMERAS[cam_name]
        for heading in (0.0, 30.0, 180.0):
            obs, truth = synth(camera, make_pose("stagger", 7.0), scale, (0.2, -2.5), heading)  # feet 20 cm apart
            gap = np.linalg.norm(truth["lm_w"][L["l_ankle"]] - truth["lm_w"][L["r_ankle"]])
            assert gap > 0.25 and truth["support"] == (True, True)
            est = locate_person(obs, camera, scale)
            assert est.grounded == (True, True) and root_error(est, truth) < 0.01


def test_wide_split_stance_needs_and_uses_the_scale_cue():
    # Feet 60 cm apart along the viewing direction: from the feet alone this cannot be told from a lifted rear foot.
    # A body whose size says "between the feet" decides for the split stance once the person's scale is known.
    camera = CAMERAS["low_level"]
    scale = BodyScale.default(1.70)
    obs, truth = synth(camera, make_pose("stagger", 21.0), scale, (0.0, -2.8), 0.0)
    assert truth["support"] == (True, True)
    assert abs(truth["lm_w"][L["l_ankle"]][2] - truth["lm_w"][L["r_ankle"]][2]) > 0.55
    est = locate_person(obs, camera, scale, prior=PERSONAL)
    assert est.grounded == (True, True) and root_error(est, truth) < 0.05
    # without any knowledge of the body (no trunk, no head) the nearer foot is taken as the only support
    body = [n for n in LANDMARK_INDEX if n not in FEET and n not in ("pelvis", "l_hip", "r_hip", "l_knee", "r_knee")]
    blind, _ = synth(camera, make_pose("stagger", 21.0), scale, (0.0, -2.8), 0.0, drop=body)
    assert locate_person(blind, camera, scale).grounded == (True, False)


# ------------------------------------------------------------------------------------------------- missing feet
@pytest.mark.parametrize("cam_name", list(CAMERAS))
def test_missing_feet_fall_back_to_body_scale(cam_name):
    camera = CAMERAS[cam_name]
    for stature, root, heading in [(1.70, (0.0, -2.5), 0.0), (1.55, (0.4, -2.0), 30.0), (1.85, (-0.3, -3.2), -50.0)]:
        scale = BodyScale.default(stature)
        obs, truth = synth(camera, make_pose(), scale, root, heading, drop=FEET)
        est = locate_person(obs, camera, scale)
        assert est.valid and est.method == "scale" and est.grounded == (False, False)
        assert root_error(est, truth) < 0.04 and abs(est.depth_m - truth["depth"]) < 0.04
        assert np.isnan(est.foot_w).all() and np.isnan(est.support_w).all() and math.isnan(est.range_feet_m)
        with_feet = locate_person(synth(camera, make_pose(), scale, root, heading)[0], camera, scale)
        # honest about being the weaker cue: larger sigma, lower quality; better once the scale is personal
        assert est.sigma_m > 3.0 * with_feet.sigma_m and est.quality < 0.5 * with_feet.quality
        personal = locate_person(obs, camera, scale, prior=PERSONAL)
        assert personal.sigma_m < 0.6 * est.sigma_m and personal.quality > 1.5 * est.quality
        assert abs(estimate_stature(obs, camera, est, scale).stature_m - stature) < 0.02


def test_partial_foot_information_is_enough():
    camera = CAMERAS["top_pitched"]
    scale = BodyScale.default(1.70)
    soles = [n for n in FEET if not n.endswith("ankle")]
    for heading in (0.0, 40.0):
        # body-17 style models: ankles only
        obs, truth = synth(camera, make_pose(), scale, (0.3, -2.5), heading, drop=soles)
        est = locate_person(obs, camera, scale)
        assert est.grounded == (True, True) and root_error(est, truth) < 0.006 and np.isnan(est.foot_heading).all()
        # heels and toes without ankles
        obs, truth = synth(camera, make_pose(), scale, (0.3, -2.5), heading, drop=("l_ankle", "r_ankle"))
        assert root_error(locate_person(obs, camera, scale), truth) < 0.006
        # one foot hidden behind something: the visible one carries the estimate
        obs, truth = synth(camera, make_pose(), scale, (0.3, -2.5), heading, drop=FOOT_LANDMARKS["l"])
        est = locate_person(obs, camera, scale)
        assert est.grounded == (False, True) and root_error(est, truth) < 0.06
    # no pelvis, no shoulders, no knees: no body ruler, and the bearing falls back to the feet themselves
    trunk = ("pelvis", "l_hip", "r_hip", "l_shoulder", "r_shoulder", "neck", "l_knee", "r_knee")
    obs, truth = synth(camera, make_pose(), scale, (0.3, -2.5), 0.0, drop=trunk)
    est = locate_person(obs, camera, scale)
    assert est.valid and est.method == "feet" and math.isnan(est.range_scale_m) and root_error(est, truth) < 0.03


def test_wrong_scale_prior_hurts_the_scale_cue_not_the_feet():
    camera = CAMERAS["top_pitched"]
    tall = BodyScale.default(1.87)  # the person; the system still assumes 1.70 m
    obs, truth = synth(camera, make_pose(), tall, (0.0, -2.5), 0.0)
    with_feet = locate_person(obs, camera)
    assert with_feet.grounded == (True, True) and root_error(with_feet, truth) < 0.03
    without, _ = synth(camera, make_pose(), tall, (0.0, -2.5), 0.0, drop=FEET)
    blind = locate_person(without, camera)
    # every segment is 10 % longer than assumed, so the person seems 10 % closer; the reported sigma covers it
    assert blind.range_m == pytest.approx(2.5 * 1.70 / 1.87, rel=0.02)
    assert abs(blind.range_m - 2.5) < 2.5 * blind.sigma_m


def test_unusable_observations_are_reported_invalid():
    camera = CAMERAS["top_pitched"]
    est = locate_person(Observation.empty(), camera)
    assert isinstance(est, FloorEstimate) and not est.valid and est.method == "none" and est.quality == 0.0
    assert np.isnan(est.root_w).all() and math.isinf(est.sigma_m)
    obs, _ = synth(camera, make_pose(), BodyScale.default(), (0.0, -2.5))
    obs.conf[:] = 0.2  # everything below the confidence floor
    assert not locate_person(obs, camera).valid
    obs.conf[:] = 1.0
    obs.xy[L["l_ankle"]] = np.nan  # a NaN landmark is skipped, not propagated
    assert locate_person(obs, camera).valid and np.isfinite(locate_person(obs, camera).root_w).all()


# ---------------------------------------------------------------------------------------------- postures and jumps
def test_feet_off_the_floor_are_not_mistaken_for_floor_contact():
    camera = CAMERAS["top_pitched"]
    scale = BodyScale.default(1.70)
    obs, truth = synth(camera, make_pose(), scale, (0.0, -2.5), 0.0, lift=0.30)  # mid-jump, 30 cm up
    est = locate_person(obs, camera, scale, prior=PERSONAL)
    assert est.method == "scale" and est.grounded == (False, False)
    assert root_error(est, truth) < 0.08
    assert est.range_feet_m - 2.5 > 0.35  # what the floor assumption alone would have claimed
    assert np.all(est.foot_lift_m > 0.2)


def test_squat_shifts_trust_from_the_feet_to_the_body():
    camera = CAMERAS["top_pitched"]
    scale = BodyScale.default(1.70)
    standing = locate_person(synth(camera, make_pose(), scale, (0.0, -2.5))[0], camera, scale, prior=PERSONAL)
    obs, truth = synth(camera, make_pose("squat"), scale, (0.0, -2.5), 0.0)
    feet_centre = 0.5 * (truth["lm_w"][L["l_ankle"]] + truth["lm_w"][L["r_ankle"]])
    assert truth["root"][2] - feet_centre[2] < -0.15  # the hips are well behind the feet
    est = locate_person(obs, camera, scale, prior=PERSONAL)
    assert est.grounded == (True, True) and est.posture_drop > 0.12
    assert est.sigma_feet_m > 4.0 * standing.sigma_feet_m  # the feet no longer pin the pelvis down
    assert root_error(est, truth) < 0.08 < abs(est.range_feet_m - 2.5)  # better than the support centre
    assert est.quality < 0.8 * standing.quality and est.sigma_m > 2.0 * standing.sigma_m
    assert np.allclose(est.support_w[[0, 2]], feet_centre[[0, 2]], atol=0.01)  # the contact itself is still exact


# ------------------------------------------------------------------------------------------------------ pixel noise
def test_three_pixel_noise_degrades_gracefully():
    rng = np.random.default_rng(42)
    camera = CAMERAS["top_pitched"]
    scale = BodyScale.default(1.70)
    err_feet, err_scale, z_feet, z_scale, err_stature, flips = [], [], [], [], [], 0
    for _ in range(150):
        root = (float(rng.uniform(-0.6, 0.6)), -2.5)
        heading = float(rng.uniform(-40.0, 40.0))
        obs, truth = synth(camera, make_pose(), scale, root, heading, noise=3.0, rng=rng)
        est = locate_person(obs, camera, scale)
        flips += est.grounded != (True, True)
        err_feet.append(root_error(est, truth))
        z_feet.append((est.range_m - math.hypot(*root)) / est.sigma_m)
        err_stature.append(estimate_stature(obs, camera, est, scale).stature_m - 1.70)
        obs.conf[[L[n] for n in FEET]] = 0.0
        est = locate_person(obs, camera, scale, prior=PERSONAL)
        err_scale.append(root_error(est, truth))
        z_scale.append((est.range_m - math.hypot(*root)) / est.sigma_m)
    assert flips == 0
    assert np.median(err_feet) < 0.02 and np.percentile(err_feet, 95) < 0.05 and max(err_feet) < 0.08
    assert np.median(err_scale) < 0.05 and np.percentile(err_scale, 95) < 0.12
    assert float(np.std(err_stature)) < 0.015 and abs(float(np.mean(err_stature))) < 0.004
    # The reported sigmas also budget for posture and proportions, which this simulation does not vary (the next
    # test does), so here they must merely not be optimistic.
    assert float(np.sqrt(np.mean(np.square(z_feet)))) < 1.0
    assert float(np.sqrt(np.mean(np.square(z_scale)))) < 1.0


def test_reported_uncertainty_covers_anthropometric_and_postural_variation():
    # People of unknown stature (sigma 5 %) and individual proportions (3 % per bone, left = right), standing with
    # natural sway (whole-body lean 1.5 deg, hips 2 deg, spine 3 deg, feet flat), while the system assumes the 1.70 m
    # default. The errors of both cues must be described by the sigmas they report.
    rng = np.random.default_rng(99)
    camera = CAMERAS["top_pitched"]
    bones = (("spine",), ("chest",), ("neck",), ("head",), ("head_top",), ("l_knee", "r_knee"), ("l_ankle", "r_ankle"))
    z_feet, z_scale, rel_scale, err_feet = [], [], [], []
    for _ in range(200):
        scale = BodyScale.default(float(np.clip(rng.normal(1.70, 0.085), 1.45, 1.95)))
        for names in bones:
            scale.joint_scale[[J[n] for n in names]] *= 1.0 + float(rng.normal(0.0, 0.03))
        quat = make_pose()
        lean = float(rng.normal(0.0, math.radians(1.5)))
        quat[J["pelvis"]] = q_from_axis_angle(X, lean)
        quat[J["spine"]] = q_from_axis_angle(X, float(rng.normal(0.0, math.radians(3.0))))
        for side in "lr":
            hip = float(rng.normal(0.0, math.radians(2.0)))
            quat[J[f"{side}_hip"]] = q_from_axis_angle(X, hip)
            quat[J[f"{side}_ankle"]] = q_from_axis_angle(X, -(hip + lean))  # the feet stay flat on the floor
        root = (float(rng.uniform(-0.5, 0.5)), float(rng.uniform(-3.5, -1.8)))
        heading = float(rng.uniform(-30.0, 30.0))
        true_range = math.hypot(*root)
        obs, truth = synth(camera, quat, scale, root, heading)
        est = locate_person(obs, camera)
        err_feet.append(root_error(est, truth))
        z_feet.append((est.range_m - true_range) / est.sigma_m)
        obs.conf[[L[n] for n in FEET]] = 0.0
        est = locate_person(obs, camera)
        assert est.method == "scale"
        rel_scale.append(est.range_m / true_range - 1.0)
        z_scale.append((est.range_m - true_range) / est.sigma_m)
    # with feet: centimetres, limited by how far the pelvis sways from above the ankles
    assert np.median(err_feet) < 0.03 and np.percentile(err_feet, 95) < 0.08
    assert 0.6 < float(np.sqrt(np.mean(np.square(z_feet)))) < 1.4
    # without feet: the anthropometric prior limits the body ruler to about 6 %
    assert 0.04 < float(np.std(rel_scale)) < 0.08 and abs(float(np.mean(rel_scale))) < 0.02
    assert 0.6 < float(np.sqrt(np.mean(np.square(z_scale)))) < 1.4


# ------------------------------------------------------------------------------------------------ stateful locator
def test_locator_smooths_noise_and_measures_stature():
    rng = np.random.default_rng(7)
    camera = CAMERAS["top_pitched"]
    stature, root = 1.78, (0.35, -2.6)
    scale = BodyScale.default(stature)
    locator = PersonLocator()
    raw_err, smooth_err = [], []
    for i in range(120):
        obs, truth = synth(camera, make_pose(), scale, root, 15.0, noise=3.0, rng=rng, t_s=i * DT)
        loc = locator.update(obs, camera)  # the scale is not given: the locator has to find the stature itself
        assert loc.valid and loc.raw.valid and loc.t_s == pytest.approx(i * DT)
        if i >= 30:
            raw_err.append(loc.raw.root_w - truth["root"])
            smooth_err.append(loc.root_w - truth["root"])
    raw_err, smooth_err = np.array(raw_err), np.array(smooth_err)
    assert np.linalg.norm(smooth_err.mean(axis=0)) < 0.01
    assert np.linalg.norm(smooth_err.std(axis=0)) < 0.6 * np.linalg.norm(raw_err.std(axis=0))
    assert loc.grounded == (True, True) and loc.quality > 0.8 and loc.method == "fused"
    assert abs(loc.depth_m - truth["depth"]) < 0.02 and loc.distance_m == pytest.approx(2.6, abs=0.02)
    assert abs(loc.stature_m - stature) < 0.02 and loc.stature_sigma_m < 0.02  # 0.8-quantile of noisy measurements
    assert locator.stature_m == loc.stature_m and locator.scale_gain == pytest.approx(1.0, abs=0.03)


def test_locator_follows_a_walking_person_with_little_lag():
    camera = CAMERAS["top_pitched"]
    scale = BodyScale.default(1.70)
    locator = PersonLocator(min_cutoff=1.0, beta=3.0)
    speed = 1.0  # m/s toward the kiosk
    for i in range(60):
        z = -3.8 + speed * i * DT
        obs, truth = synth(camera, make_pose(), scale, (0.2, z), 0.0, t_s=i * DT)
        loc = locator.update(obs, camera, scale)
    # steady-state lag of the speed-adaptive low-pass: v / (2 pi (f_min + beta v)) = 4 cm at walking speed
    assert z - float(loc.root_w[2]) == pytest.approx(speed / (2.0 * math.pi * 4.0), abs=0.01)
    assert abs(float(loc.root_w[0]) - 0.2) < 0.01


def run_sequence(camera, scale, root, heading, kind, top_angle, noise=0.0, seed=0):
    """Stand for 1 s, move into ``kind`` within 1 s, hold: debounced support states, errors, last frame."""
    rng = np.random.default_rng(seed)
    locator = PersonLocator()
    states, errors = [], []
    for i in range(110):
        angle = 0.0 if i < 30 else min(top_angle, (i - 30) * top_angle / 30.0)
        obs, truth = synth(camera, make_pose(kind, angle), scale, root, heading, t_s=i * DT, noise=noise, rng=rng)
        loc = locator.update(obs, camera, scale)
        states.append(loc.grounded)
        errors.append(root_error(loc, truth))
    return states, errors, obs, truth


def test_locator_keeps_the_support_state_consistent_over_time():
    # A person steps into a 27 cm staggered stance, seen obliquely by a steep top camera. From the last frame alone
    # the rear foot is judged to be in the air (the single frame cannot tell); the locator, which saw both feet on
    # the floor all the way, keeps both down and the root in place.
    camera = CAMERAS["top_steep"]
    scale = BodyScale.default(1.55)
    states, errors, obs, truth = run_sequence(camera, scale, (0.3, -2.5), -60.0, "stagger", 9.0)
    assert truth["support"] == (True, True) and all(s == (True, True) for s in states)
    assert max(errors) < 0.015
    stateless = locate_person(obs, camera, scale)
    assert stateless.grounded == (True, False) and root_error(stateless, truth) > 0.08


@pytest.mark.parametrize("kind,top_angle", [("knee_up", 90.0), ("quad", 100.0)])
@pytest.mark.parametrize("noise", [0.0, 3.0])
def test_locator_follows_a_leg_lift_without_flicker(kind, top_angle, noise):
    camera = CAMERAS["top_pitched"]
    scale = BodyScale.default(1.70)
    states, errors, _, truth = run_sequence(camera, scale, (0.0, -2.5), 0.0, kind, top_angle, noise=noise, seed=3)
    assert truth["support"] == (False, True)
    assert all(s == (True, True) for s in states[:30]) and all(s == (False, True) for s in states[65:])
    changes = sum(a != b for a, b in zip(states[:-1], states[1:], strict=True))
    assert changes == 1  # one clean transition, no flicker (also under 3 px noise)
    assert max(errors) < 0.09 and max(errors[70:]) < 0.03  # brief excursion while the foot leaves the floor


def test_knee_lifted_toward_a_steep_camera_is_resolved_by_the_apparent_foot_size():
    # The lifted foot back-projects only 7 cm behind the standing one, so ranges alone say "two feet on the floor".
    # Its floor back-projection is 20 % too large for a foot that stands on the floor, which gives it away.
    camera = CAMERAS["top_steep"]
    scale = BodyScale.default(1.55)
    obs, truth = synth(camera, make_pose("knee_up", 90.0), scale, (0.3, -2.5), -60.0)
    est = locate_person(obs, camera, scale)
    assert abs(float(est.foot_w[0] @ est.root_w - est.foot_w[1] @ est.root_w)) / est.range_m < 0.08
    assert est.grounded == truth["support"] == (False, True) and root_error(est, truth) < 0.05
    # models without heel/toe landmarks cannot use that cue: the frame stays ambiguous and is read as a two-foot stance
    soles = [n for n in FEET if not n.endswith("ankle")]
    ankles_only, _ = synth(camera, make_pose("knee_up", 90.0), scale, (0.3, -2.5), -60.0, drop=soles)
    assert locate_person(ankles_only, camera, scale).grounded == (True, True)


def test_locator_hands_over_from_feet_to_scale_without_a_jump():
    # The person is 1.87 m, the system only has its 1.70 m default. While the feet are visible the locator learns
    # how wrong the body ruler is; when the feet leave the image (person steps close) the range does not jump.
    camera = CAMERAS["top_pitched"]
    tall = BodyScale.default(1.87)
    fixed = BodyScale.default(1.70)
    locator = PersonLocator()
    for i in range(45):
        obs, truth = synth(camera, make_pose(), tall, (0.0, -2.5), 0.0, t_s=i * DT)
        before = locator.update(obs, camera, fixed)
    assert before.method == "fused" and locator.scale_gain == pytest.approx(1.87 / 1.70, rel=0.01)
    for i in range(45, 60):
        obs, truth = synth(camera, make_pose(), tall, (0.0, -2.5), 0.0, t_s=i * DT, drop=FEET)
        after = locator.update(obs, camera, fixed)
        assert after.method == "scale" and root_error(after, truth) < 0.03 and root_error(after.raw, truth) < 0.03
    assert after.grounded == (False, False)
    cold = PersonLocator().update(obs, camera, fixed)  # the same frame without the learned correction
    assert root_error(cold, truth) > 0.20


def _proportions(stature: float, legs: float, trunk: float) -> BodyScale:
    """The default scale at ``stature`` with legs and trunk (incl. clavicles) scaled: personalised proportions."""
    s = BodyScale.default(stature)
    js = s.joint_scale.copy()
    for n in ("l_knee", "r_knee", "l_ankle", "r_ankle"):
        js[J[n]] *= legs
    for n in ("spine", "chest", "l_clavicle", "r_clavicle"):
        js[J[n]] *= trunk
    return BodyScale(stature, js, s.landmark_scale.copy())


def test_learned_gain_follows_a_change_of_proportions_at_the_same_stature():
    # A body estimator personalises the lengths at an unchanged stature. The gain the locator learned against the old
    # scale must be re-expressed, or the calibrated scale range jumps and (the estimator reads its lengths at the
    # locator's depth) the two run away together: a small child close to a steep camera ended at half its depth.
    camera = CAMERAS["top_steep"]
    child = BodyScale.default(1.25)
    locator = PersonLocator()
    for i in range(30):
        obs, truth = synth(camera, make_pose(), child, (-0.3, -1.6), 0.0, t_s=i * DT)
        before = locator.update(obs, camera, child)
    assert before.method == "fused" and before.grounded == (True, True) and locator.scale_gain == pytest.approx(1.0, 0.01)
    reading = _proportions(1.25, 1.0, 0.85)  # the estimator publishes other proportions at the same stature
    for i in range(30, 60):
        obs, truth = synth(camera, make_pose(), child, (-0.3, -1.6), 0.0, t_s=i * DT)
        after = locator.update(obs, camera, reading)
        assert after.raw.method == "fused" and after.grounded == (True, True)
        assert after.raw.range_scale_m == pytest.approx(before.raw.range_scale_m, rel=0.01)
    assert root_error(after, truth) < 0.02 and abs(after.depth_m - truth["depth"]) < 0.02


def test_scale_cue_against_two_visible_feet_is_recalibrated_after_a_moment():
    # Two visible feet clearly beyond the body are taken as lifted, briefly. For longer than anybody hovers the scale
    # is wrong: here the track's person changed (identity swap) and the caller still passes the first person's scale.
    camera = CAMERAS["top_pitched"]
    child, adult = BodyScale.default(1.20), BodyScale.default(1.80)
    locator = PersonLocator()
    for i in range(30):
        obs, _ = synth(camera, make_pose(), child, (0.0, -2.4), 0.0, t_s=i * DT)
        locator.update(obs, camera, child)
    states = []
    for i in range(30, 120):  # the adult stands where the child stood; the scale is still the child's
        obs, truth = synth(camera, make_pose(), adult, (0.0, -2.4), 0.0, t_s=i * DT)
        loc = locator.update(obs, camera, child)
        states.append((loc.raw.method, loc.grounded))
    # at first the adult looks like a child much closer, with both feet in the air (0.8 m too close)
    assert ("scale", (False, False)) in states[:15]
    # after the hover time the feet hold the range again (the child's foot template still fits one foot poorly)
    assert all(m == "fused" and g != (False, False) for m, g in states[-30:])
    assert root_error(loc, truth) < 0.05 and abs(loc.depth_m - truth["depth"]) < 0.05


def test_locator_personalises_its_own_scale_for_a_short_person():
    camera = CAMERAS["top_pitched"]
    child = BodyScale.default(1.42)
    locator = PersonLocator()
    for i in range(40):
        obs, truth = synth(camera, make_pose(), child, (0.0, -2.5), 0.0, t_s=i * DT)
        loc = locator.update(obs, camera)
    # with the 1.70 m default a short person looks like someone crouching; after the stature is known they do not
    assert locate_person(obs, camera).posture_drop > 0.05
    assert loc.raw.posture_drop < 0.01 and abs(loc.stature_m - 1.42) < 0.01 and root_error(loc, truth) < 0.01
    assert locator.scale_gain == pytest.approx(1.0, abs=0.02)


def test_locator_handles_dropouts_gaps_and_reset():
    camera = CAMERAS["top_pitched"]
    scale = BodyScale.default(1.70)
    locator = PersonLocator(reset_gap_s=1.0)
    first = locator.update(Observation.empty(), camera, scale, t_s=0.0)
    assert not first.valid and math.isnan(first.stature_m) and first.grounded == (False, False)
    for i in range(1, 31):
        obs, truth = synth(camera, make_pose(), scale, (0.0, -2.5), 0.0)
        loc = locator.update(obs, camera, scale, t_s=i * DT)  # explicit time stamps override the observation's
    assert loc.valid and loc.quality > 0.9 and abs(loc.stature_m - 1.70) < 0.01
    held = locator.update(Observation.empty(), camera, scale, t_s=31 * DT)  # one unusable frame: hold, lose quality
    assert held.valid and not held.raw.valid and np.array_equal(held.root_w, loc.root_w) and held.quality < loc.quality
    # after a long gap the track restarts where the person is now, but the person's stature is remembered
    obs, truth = synth(camera, make_pose(), scale, (0.8, -3.5), 0.0)
    back = locator.update(obs, camera, scale, t_s=40.0)
    assert root_error(back, truth) < 0.01 and back.stature_m == pytest.approx(loc.stature_m, abs=1e-3)
    locator.reset()
    assert math.isnan(locator.stature_m) and math.isinf(locator.stature_sigma_m) and locator.scale_gain == 1.0
    assert not locator.update(Observation.empty(), camera, scale, t_s=41.0).valid
