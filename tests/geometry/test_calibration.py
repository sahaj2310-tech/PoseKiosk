"""Tests of posekiosk.geometry.calibration on synthetic standing people with a known camera.

People of several statures (canonical skeleton, ``pose_landmarks`` of the upright rest pose) stand at 5-12 distances
and at random lateral offsets in front of cameras with 50-120 deg field of view, 0-35 deg pitch and lens heights of
1.0-2.2 m (landscape and portrait images). They are projected with :class:`CameraModel`, optionally with Gaussian
pixel noise and corrupted ("outlier") samples, and the calibration must give the camera back, report what it could not
determine (one single depth, a level camera) and use metric knowledge (lens height, stature, field of view) when given.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pytest

from posekiosk.core.camera import CameraModel
from posekiosk.core.rot import q_from_axis_angle, rot_y
from posekiosk.core.skeleton_def import JOINT_INDEX, LANDMARK_INDEX
from posekiosk.core.types import BodyScale, Observation, Pose
from posekiosk.geometry.calibration import (
    CALIB_LANDMARKS,
    CalibrationAccumulator,
    CalibrationPriors,
    CalibrationSample,
    estimate_camera,
    is_upright_standing,
    upright_report,
)
from posekiosk.geometry.floor import locate_person
from posekiosk.kinematics.fk import pose_landmarks

L = LANDMARK_INDEX
J = JOINT_INDEX
X_AXIS = np.array([1.0, 0.0, 0.0], np.float32)
STATURES = (1.58, 1.72, 1.86)
#: residual scale above which the calibration reports a poor model of the samples
MAX_NOISE_SCALE = CalibrationPriors().max_noise_scale
#: landmarks that must be inside the image for a sample to count as "fully visible"
_VISIBLE = [L[n] for n in ("head_top", "l_heel", "r_heel", "l_big_toe", "r_big_toe", "l_small_toe", "r_small_toe",
                            "l_ear", "r_ear", "l_shoulder", "r_shoulder")]
_FEET = ("l_ankle", "r_ankle", "l_heel", "r_heel", "l_big_toe", "r_big_toe", "l_small_toe", "r_small_toe")
_UPPER = (("head_top", 1.0), ("l_eye", 0.94), ("r_eye", 0.94), ("l_ear", 0.93), ("r_ear", 0.93), ("nose", 0.92),
          ("l_shoulder", 0.82), ("r_shoulder", 0.82), ("l_hip", 0.53), ("r_hip", 0.53))


# ------------------------------------------------------------------------------------------------------------ scenes
@dataclass(frozen=True)
class Rig:
    """A camera installation: image size, horizontal field of view, pitch, lens height, roll."""

    width: int
    height: int
    hfov_deg: float
    pitch_deg: float
    height_m: float
    roll_deg: float = 0.0

    def camera(self) -> CameraModel:
        return CameraModel.from_fov(self.width, self.height, self.hfov_deg, self.height_m, self.pitch_deg,
                                    self.roll_deg)


RIGS: dict[str, Rig] = {
    "top_90": Rig(1920, 1080, 90.0, 15.0, 2.0),  # dev-camera optics on top of a kiosk
    "low_70": Rig(1920, 1080, 70.0, 8.0, 1.4),
    "wide_120": Rig(1920, 1080, 120.0, 35.0, 2.2),
    "narrow_50": Rig(1280, 720, 50.0, 12.0, 1.8),
    "portrait_60": Rig(1080, 1920, 60.0, 25.0, 2.0),
    "low_1m": Rig(1280, 960, 75.0, 6.0, 1.0),
}


@dataclass
class Scene:
    rig: Rig
    samples: list[CalibrationSample]
    truth: list[tuple[float, float, float, float]]  #: (stature, x, z, heading_deg) per sample
    outliers: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))

    @property
    def size(self) -> tuple[int, int]:
        return (self.rig.width, self.rig.height)


@lru_cache(maxsize=64)
def _upright_body(stature: float) -> np.ndarray:
    """Grounded rest-pose landmarks in the body frame (cached: scenes place the same people many times)."""
    lm_b, _ = pose_landmarks(Pose.rest().quat, BodyScale.default(stature))
    lm_b.flags.writeable = False
    return lm_b


def person_landmarks(stature: float, x: float, z: float, heading_deg: float = 0.0,
                     quat: np.ndarray | None = None) -> np.ndarray:
    """World landmarks of a person standing on the floor point ``(x, 0, z)`` (upright rest pose by default)."""
    lm_b = _upright_body(float(stature)) if quat is None else pose_landmarks(quat, BodyScale.default(stature))[0]
    return lm_b @ rot_y(math.radians(heading_deg)).T + np.array([x, 0.0, z], np.float32)


def fully_visible(camera: CameraModel, lm_w: np.ndarray, margin: float = 0.02) -> bool:
    uv, depth = camera.project(lm_w)
    if np.any(depth[_VISIBLE] <= 0.3):
        return False
    u, v = uv[_VISIBLE, 0], uv[_VISIBLE, 1]
    mu, mv = margin * camera.width, margin * camera.height
    return bool(np.all((u > mu) & (u < camera.width - mu) & (v > mv) & (v < camera.height - mv)))


@lru_cache(maxsize=64)
def nearest_full_view(rig: Rig, stature: float) -> float:
    """Smallest distance at which a person of ``stature`` on the image centre line is fully visible."""
    camera = rig.camera()
    for d in np.arange(0.5, 15.0, 0.05):
        if fully_visible(camera, person_landmarks(stature, 0.0, -float(d))):
            return float(d)
    raise AssertionError("this camera never sees a whole standing person")


def observe(camera: CameraModel, lm_w: np.ndarray, rng: np.random.Generator | None, noise_px: float) -> Observation:
    uv, _ = camera.project(lm_w)
    obs = Observation.empty()
    obs.xy[:] = uv
    if noise_px > 0.0:
        assert rng is not None
        obs.xy += rng.normal(0.0, noise_px, size=obs.xy.shape).astype(np.float32)
    obs.conf[:] = 1.0
    obs.sigma_px[:] = max(noise_px, 1.0)
    return obs


def corrupt(obs: Observation, kind: int, rng: np.random.Generator) -> None:
    """Make a sample wrong in one of three ways a real detector or a real visitor would."""
    length = float(np.linalg.norm(obs.xy[L["head_top"]] - 0.5 * (obs.xy[L["l_heel"]] + obs.xy[L["r_heel"]])))
    if kind == 0:  # a raised hand taken for the top of the head
        obs.xy[L["head_top"]] += np.array([rng.uniform(-0.05, 0.05), -rng.uniform(0.08, 0.2)], np.float32) * length
    elif kind == 1:  # feet found too high (occluded by a bench, or a foot lifted)
        lift = np.array([0.0, -rng.uniform(0.06, 0.15)], np.float32) * length
        for name in _FEET:
            obs.xy[L[name]] += lift
    else:  # leaning to one side
        shift = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.06, 0.15) * length)
        for name, frac in _UPPER:
            obs.xy[L[name], 0] += frac * shift


def scene(
    rig: Rig,
    *,
    n_depths: int = 8,
    statures: tuple[float, ...] = STATURES,
    noise_px: float = 0.0,
    outlier_frac: float = 0.0,
    heading_sd_deg: float = 0.0,
    seed: int = 0,
    depths: np.ndarray | None = None,
    lateral: float = 0.85,
    max_lateral_m: float = math.inf,
    face_camera: bool = False,
) -> Scene:
    """Every person of ``statures`` at each of ``n_depths`` distances, at a random visible lateral offset.

    People face the kiosk (heading 0, plus Gaussian scatter of ``heading_sd_deg``), or the camera itself with
    ``face_camera``.
    """
    rng = np.random.default_rng(seed)
    camera = rig.camera()
    if depths is None:
        near = nearest_full_view(rig, max(statures)) + 0.1
        depths = np.linspace(near, max(near * 1.6, min(near + 4.0, 8.0)), n_depths)
    samples, truth, obs_list = [], [], []
    for pid, stature in enumerate(statures):
        for d in depths:
            for _ in range(100):
                half = min(float(d) * math.tan(0.5 * camera.hfov) * lateral, max_lateral_m)
                x = float(rng.uniform(-half, half))
                heading = float(rng.normal(0.0, heading_sd_deg)) if heading_sd_deg > 0.0 else 0.0
                if face_camera:  # body +Z toward the camera's floor point: R_y(psi) Z = (sin psi, 0, cos psi)
                    heading += math.degrees(math.atan2(-x, float(d)))
                lm_w = person_landmarks(stature, x, -float(d), heading)
                if fully_visible(camera, lm_w):
                    break
            else:
                raise AssertionError(f"no visible position at {d:.2f} m")
            obs_list.append((observe(camera, lm_w, rng, noise_px), pid))
            truth.append((stature, x, -float(d), heading))
    n_out = int(round(outlier_frac * len(obs_list)))
    outliers = np.sort(rng.choice(len(obs_list), size=n_out, replace=False)) if n_out else np.zeros(0, dtype=int)
    for k, i in enumerate(outliers):
        corrupt(obs_list[i][0], k % 3, rng)
    for i, (obs, pid) in enumerate(obs_list):
        samples.append(CalibrationSample.from_observation(obs, person_id=pid, t_s=float(i)))
    return Scene(rig, samples, truth, outliers)


def errors(rig: Rig, diag) -> tuple[float, float]:
    """(field of view error, pitch error) in degrees."""
    return diag.hfov_deg - rig.hfov_deg, diag.pitch_deg - rig.pitch_deg


def look(camera: CameraModel, stature: float, x: float, z: float, t_s: float, *, heading_deg: float = 0.0,
         quat: np.ndarray | None = None) -> Observation:
    """One noise-free observation at time ``t_s`` (for the stateful accumulator and the upright checks)."""
    obs = observe(camera, person_landmarks(stature, x, z, heading_deg, quat), None, 0.0)
    obs.t_capture_ns = int(round(t_s * 1e9))
    return obs


def posed(**joints: tuple[np.ndarray, float]) -> np.ndarray:
    """Joint rotations of a pose given as ``joint=(axis, angle_deg)`` (all other joints at rest)."""
    pose = Pose.rest()
    for name, (axis, angle) in joints.items():
        pose.quat[J[name]] = q_from_axis_angle(axis, math.radians(angle))
    return pose.quat


Z_AXIS = np.array([0.0, 0.0, 1.0], np.float32)
POSES = {
    "squat": posed(l_hip=(X_AXIS, -80.0), r_hip=(X_AXIS, -80.0), l_knee=(X_AXIS, 110.0), r_knee=(X_AXIS, 110.0),
                   l_ankle=(X_AXIS, -30.0), r_ankle=(X_AXIS, -30.0)),
    "knee_up": posed(l_hip=(X_AXIS, -90.0), l_knee=(X_AXIS, 90.0)),
    "forward_fold": posed(spine=(X_AXIS, 75.0)),
    "side_bend": posed(spine=(Z_AXIS, 25.0)),
    "arms_up": posed(l_shoulder=(Z_AXIS, 170.0), r_shoulder=(Z_AXIS, -170.0)),
}


# --------------------------------------------------------------------------------------------------- exact recovery
@pytest.mark.parametrize("rig_name", list(RIGS))
def test_noise_free_people_give_the_camera_back_almost_exactly(rig_name):
    rig = RIGS[rig_name]
    sc = scene(rig, n_depths=8)
    camera, diag = estimate_camera(sc.samples, sc.size)
    d_fov, d_pitch = errors(rig, diag)
    assert diag.success and diag.identifiable and camera.calibrated
    assert abs(d_fov) < 0.05 and abs(d_pitch) < 0.02
    assert diag.roll_deg == 0.0 and camera.roll == 0.0 and diag.n_inliers == diag.n_used == len(sc.samples)
    assert diag.rms_px < 0.05 and diag.condition_number < 1e3
    assert (camera.width, camera.height, camera.cx, camera.cy) == (rig.width, rig.height, rig.width / 2, rig.height / 2)
    assert camera.f == pytest.approx(diag.f_px) and math.degrees(camera.hfov) == pytest.approx(diag.hfov_deg)
    # Without a metric reference the scale rests on the stature prior: people are taken as 1.70 m on average, so
    # lens height and every stature are off by one common factor (the stature ratios themselves are exact).
    assert diag.scale_assumed and diag.scale_source == "assumed_stature"
    assert any("absolute scale assumed" in w for w in diag.warnings)
    factor = diag.height_m / rig.height_m
    est = np.array([diag.statures_m[p] for p in range(len(STATURES))])
    assert np.allclose(est / np.array(STATURES), factor, rtol=2e-4)
    expected = 1.70 * sum(STATURES) / sum(s * s for s in STATURES)  # least-squares fit of the prior N(1.70, 0.10)
    assert factor == pytest.approx(expected, rel=5e-3)


# ------------------------------------------------------------------------------------------- pixel noise, outliers
NOISY_CASES = [(rig, noise, out) for rig in RIGS for noise in (1.0, 3.0) for out in (0.0, 0.2)]


@pytest.mark.parametrize("rig_name,noise,outliers", NOISY_CASES)
def test_noisy_people_with_outliers_give_the_camera_within_tolerance(rig_name, noise, outliers):
    # People turned up to about 15 deg away from the kiosk, Gaussian pixel noise on every landmark, and 20 % of the
    # samples corrupted (raised hand taken for the head, feet found too high, leaning person).
    rig = RIGS[rig_name]
    seed = 10 * list(RIGS).index(rig_name) + int(noise) + (5 if outliers else 0)
    sc = scene(rig, n_depths=8, noise_px=noise, outlier_frac=outliers, heading_sd_deg=15.0, seed=seed)
    camera, diag = estimate_camera(sc.samples, sc.size)
    d_fov, d_pitch = errors(rig, diag)
    assert diag.success and diag.identifiable and camera.calibrated
    assert abs(d_fov) < 2.0 and abs(d_pitch) < 1.0  # the accuracy the kiosk needs
    if noise == 1.0 and not outliers:
        assert abs(d_fov) < 0.75 and abs(d_pitch) < 0.25
    # the reported uncertainty describes the actual error
    assert abs(d_fov) < 3.5 * diag.sigma_hfov_deg + 0.05 and abs(d_pitch) < 3.5 * diag.sigma_pitch_deg + 0.02
    assert diag.sigma_hfov_deg < 2.0 and diag.sigma_pitch_deg < 0.5
    assert 0.2 <= diag.noise_scale < MAX_NOISE_SCALE and diag.depth_ratio > 1.5
    clean = np.setdiff1d(np.arange(len(sc.samples)), sc.outliers)
    # Good samples are kept. (Near people turned away from the kiosk carry a few pixels of model error - left and
    # right landmarks are averaged in the image - which at 1 px noise can exceed the inlier gate.)
    assert diag.inlier[clean].mean() >= 0.9
    if outliers:
        assert sc.outliers.size == round(0.2 * len(sc.samples))
        # The robust loss discounts corrupted samples several times more than clean ones (a corrupted sample has one
        # or two bad points among its ten residuals, so its average weight stays well above zero).
        deficit_bad = 1.0 - float(diag.sample_weight[sc.outliers].mean())
        deficit_clean = 1.0 - float(diag.sample_weight[clean].mean())
        assert deficit_bad > 2.5 * deficit_clean
        assert diag.n_inliers < len(sc.samples)


def test_robust_loss_resists_outliers_that_bias_plain_least_squares():
    robust_err, plain_err = [], []
    for k, name in enumerate(("top_90", "low_70", "narrow_50", "portrait_60")):
        rig = RIGS[name]
        sc = scene(rig, n_depths=8, noise_px=1.0, outlier_frac=0.2, heading_sd_deg=15.0, seed=200 + k)
        _, robust = estimate_camera(sc.samples, sc.size)
        _, plain = estimate_camera(sc.samples, sc.size, robust=False)
        robust_err.append(np.abs(errors(rig, robust)))
        plain_err.append(np.abs(errors(rig, plain)))
        assert robust.rms_px < plain.rms_px
    robust_mean, plain_mean = np.mean(robust_err, axis=0), np.mean(plain_err, axis=0)
    assert np.all(robust_mean < 0.6 * plain_mean), (robust_mean, plain_mean)


# ----------------------------------------------------------------------------------------- what cannot be resolved
def test_people_at_one_single_depth_are_reported_as_degenerate():
    rig = RIGS["top_90"]
    one_depth = scene(rig, depths=np.full(4, 3.0), noise_px=1.0, seed=31, max_lateral_m=0.6)
    camera, diag = estimate_camera(one_depth.samples, one_depth.size)
    assert diag.success and not diag.identifiable and not camera.calibrated
    assert diag.depth_ratio < 1.05
    assert any("too little depth" in w for w in diag.warnings)
    assert diag.sigma_hfov_deg > 5.0  # a whole family of cameras explains the samples
    # The guided wizard would not even offer it: the apparent sizes do not spread.
    acc = CalibrationAccumulator(one_depth.size)
    for s in one_depth.samples:
        acc.add(s)
    assert not acc.ready() and acc.coverage().size_ratio < 1.3
    # A second distance resolves it ...
    two_depths = scene(rig, depths=np.array([3.0, 3.0, 5.0, 5.0]), noise_px=1.0, seed=31, max_lateral_m=0.6)
    camera, diag = estimate_camera(two_depths.samples, two_depths.size)
    d_fov, d_pitch = errors(rig, diag)
    assert diag.identifiable and camera.calibrated and abs(d_fov) < 2.0 and abs(d_pitch) < 0.5
    # ... and so does metric knowledge that removes the one-depth ambiguity: the field of view fixes the focal
    # length, lens height and stature together fix the stature-to-height ratio. Either alone does not.
    for kwargs, ok in ((dict(known_hfov_deg=rig.hfov_deg), True),
                       (dict(known_height_m=rig.height_m, known_stature_m=STATURES[0]), True),
                       (dict(known_height_m=rig.height_m), False),
                       (dict(known_stature_m=STATURES[0]), False)):
        camera, diag = estimate_camera(one_depth.samples, one_depth.size, **kwargs)
        assert diag.identifiable == camera.calibrated == ok, kwargs
        if ok:
            d_fov, d_pitch = errors(rig, diag)
            assert abs(d_fov) < 2.0 and abs(d_pitch) < 1.0
            assert any("the result rests on the given" in w for w in diag.warnings)


def test_visitors_seen_once_each_do_not_separate_focal_length_from_pitch():
    # Ten different visitors, each at one distance between 2.6 and 6.5 m: the depth span is large, but every visitor
    # brings a stature of their own, so each sample is explained by the same one-depth family of cameras.
    rig = RIGS["top_90"]
    camera = rig.camera()
    rng = np.random.default_rng(141)
    samples, statures = [], []
    for pid, d in enumerate(np.linspace(2.6, 6.5, 10)):
        statures.append(float(rng.uniform(1.5, 1.9)))
        lm_w = person_landmarks(statures[-1], float(rng.uniform(-0.4, 0.4)) * float(d), -float(d))
        samples.append(CalibrationSample.from_observation(observe(camera, lm_w, rng, 1.0), person_id=pid))
    acc = CalibrationAccumulator((rig.width, rig.height))
    for s in samples:
        acc.add(s)
    assert len(acc) == 10 and not acc.ready() and acc.coverage().size_ratio == 1.0
    camera_est, diag = estimate_camera(samples, (rig.width, rig.height))
    assert diag.depth_ratio > 2.0 and diag.person_depth_ratio == 1.0
    assert not diag.identifiable and not camera_est.calibrated
    assert any("no person was seen at clearly different distances" in w for w in diag.warnings)
    # Statures typed in for everybody tie the visitors together through the single unknown lens height.
    for s, stature in zip(samples, statures, strict=True):
        s.stature_m = stature
    acc.clear()
    for s in samples:
        acc.add(s)
    assert acc.ready() and acc.coverage().size_ratio > 2.0
    camera_est, diag = estimate_camera(samples, (rig.width, rig.height))
    d_fov, d_pitch = errors(rig, diag)
    assert diag.identifiable and camera_est.calibrated and diag.person_depth_ratio > 2.0
    assert abs(d_fov) < 1.0 and abs(d_pitch) < 0.3 and abs(diag.height_m - rig.height_m) < 0.03


def test_a_level_camera_needs_the_field_of_view_from_the_data_sheet():
    # Pitch 0: standing people do not lean in the image, so their images do not depend on the focal length at all.
    level = Rig(1920, 1080, 100.0, 0.0, 1.2)
    sc = scene(level, n_depths=8, noise_px=1.0, heading_sd_deg=15.0, seed=41)
    camera, diag = estimate_camera(sc.samples, sc.size)
    assert diag.success and not diag.identifiable and not camera.calibrated
    assert any("level camera" in w and "Enter the field of view" in w for w in diag.warnings)
    assert diag.sigma_hfov_deg > 20.0  # nothing but the prior
    assert abs(diag.pitch_deg) < 0.1  # the horizon is still measured
    camera, diag = estimate_camera(sc.samples, sc.size, known_hfov_deg=100.0)
    assert diag.identifiable and camera.calibrated and abs(diag.pitch_deg) < 0.1 and diag.sigma_pitch_deg < 0.1
    assert math.degrees(camera.hfov) == pytest.approx(100.0) and diag.sigma_hfov_deg == 0.0


# ----------------------------------------------------------------------------------------------- metric knowledge
def test_known_height_and_known_stature_fix_the_scale_and_tighten_the_fit():
    rig = RIGS["top_90"]
    sc = scene(rig, n_depths=8, noise_px=3.0, outlier_frac=0.2, heading_sd_deg=15.0, seed=51)
    _, free = estimate_camera(sc.samples, sc.size)
    assert free.scale_source == "assumed_stature" and free.scale_assumed
    # nothing metric: height and statures share the error of the assumed 1.70 m average
    assert abs(free.height_m / rig.height_m - 1.0) > 0.01
    _, by_height = estimate_camera(sc.samples, sc.size, known_height_m=rig.height_m)
    assert by_height.scale_source == "known_height" and not by_height.scale_assumed
    assert by_height.height_m == rig.height_m and by_height.sigma_height_m == 0.0
    assert all(abs(by_height.statures_m[p] - s) < 0.04 for p, s in enumerate(STATURES))
    assert not any("absolute scale assumed" in w for w in by_height.warnings)
    _, by_stature = estimate_camera(sc.samples, sc.size, known_stature_m=STATURES[0])
    assert by_stature.scale_source == "known_stature" and by_stature.statures_m[0] == pytest.approx(STATURES[0])
    assert abs(by_stature.height_m - rig.height_m) < 0.04 and by_stature.sigma_height_m < 0.05
    assert all(abs(by_stature.statures_m[p] - s) < 0.04 for p, s in enumerate(STATURES))
    # both together pin the stature-to-height ratio of that person and tighten field of view and pitch
    _, both = estimate_camera(sc.samples, sc.size, known_height_m=rig.height_m, known_stature_m=STATURES[0])
    assert both.sigma_hfov_deg < 0.9 * free.sigma_hfov_deg and both.sigma_pitch_deg < 0.95 * free.sigma_pitch_deg
    assert both.condition_number < 0.7 * free.condition_number
    d_fov, d_pitch = errors(rig, both)
    assert abs(d_fov) < 2.0 and abs(d_pitch) < 1.0
    # a known field of view removes the focal length altogether
    _, by_fov = estimate_camera(sc.samples, sc.size, known_hfov_deg=rig.hfov_deg)
    assert by_fov.hfov_deg == pytest.approx(rig.hfov_deg) and by_fov.sigma_hfov_deg == 0.0
    assert abs(by_fov.pitch_deg - rig.pitch_deg) < 1.0


def test_one_visitor_of_known_stature_calibrates_metrically():
    # The guided wizard: one person whose stature was typed in walks to five places.
    rig = RIGS["low_70"]
    sc = scene(rig, n_depths=5, statures=(1.75,), noise_px=2.0, heading_sd_deg=10.0, seed=61)
    for s in sc.samples:
        s.stature_m = 1.75  # carried by the samples themselves
    camera, diag = estimate_camera(sc.samples, sc.size)
    d_fov, d_pitch = errors(rig, diag)
    assert diag.scale_source == "known_stature" and camera.calibrated and diag.n_persons == 1
    assert abs(d_fov) < 2.0 and abs(d_pitch) < 0.5 and abs(diag.height_m - rig.height_m) < 0.03
    for s in sc.samples:
        s.stature_m = None
    _, unknown = estimate_camera(sc.samples, sc.size)
    assert unknown.information < diag.information and unknown.sigma_hfov_deg >= diag.sigma_hfov_deg


# ------------------------------------------------------------------------------------------ portrait, roll, heads
def test_portrait_camera_calibrates_and_then_locates_visitors_on_the_floor():
    rig = RIGS["portrait_60"]
    sc = scene(rig, n_depths=10, noise_px=2.0, heading_sd_deg=15.0, seed=71)
    camera, diag = estimate_camera(sc.samples, sc.size, known_height_m=rig.height_m)
    d_fov, d_pitch = errors(rig, diag)
    assert camera.calibrated and (camera.width, camera.height, camera.cx, camera.cy) == (1080, 1920, 540.0, 960.0)
    assert abs(d_fov) < 1.0 and abs(d_pitch) < 0.5
    assert math.degrees(camera.vfov) > math.degrees(camera.hfov) + 25.0  # the tall axis is the vertical one
    # The calibrated camera is what the floor localisation runs on: fresh visitors are found within centimetres.
    truth = rig.camera()
    for x, z, heading in ((0.3, -2.5, 10.0), (-0.5, -3.5, -20.0), (0.0, -4.5, 0.0), (0.8, -3.0, 30.0)):
        obs = look(truth, 1.75, x, z, 0.0, heading_deg=heading)
        est = locate_person(obs, camera, BodyScale.default(1.75))
        assert est.valid and math.hypot(float(est.root_w[0]) - x, float(est.root_w[2]) - z) < 0.03
    # The same samples read as a landscape frame cannot be explained, and the calibration says so.
    _, wrong = estimate_camera(sc.samples, (1920, 1080), known_height_m=rig.height_m)
    assert wrong.noise_scale > MAX_NOISE_SCALE
    assert any("wrong image size or orientation" in w for w in wrong.warnings)


def test_camera_roll_is_estimated_on_request():
    rolled = Rig(1920, 1080, 90.0, 15.0, 2.0, roll_deg=3.0)
    sc = scene(rolled, n_depths=8, noise_px=1.0, heading_sd_deg=10.0, seed=81)
    camera, diag = estimate_camera(sc.samples, sc.size, estimate_roll=True)
    d_fov, d_pitch = errors(rolled, diag)
    assert camera.calibrated and abs(diag.roll_deg - 3.0) < 0.1 and diag.sigma_roll_deg < 0.1
    assert abs(d_fov) < 0.75 and abs(d_pitch) < 0.25 and camera.roll == pytest.approx(math.radians(diag.roll_deg))
    assert "roll_deg" in diag.param_names and diag.covariance[2, 2] > 0.0
    # ignoring the roll leaves every person apparently leaning: the misfit is reported
    _, ignored = estimate_camera(sc.samples, sc.size)
    assert ignored.rms_px > 5.0 * diag.rms_px and ignored.roll_deg == 0.0
    assert any("estimate the roll" in w for w in ignored.warnings)
    # an unrolled camera gives a roll of zero within its uncertainty
    level_roll = scene(RIGS["top_90"], n_depths=8, noise_px=1.0, heading_sd_deg=10.0, seed=82)
    _, plain = estimate_camera(level_roll.samples, level_roll.size, estimate_roll=True)
    assert abs(plain.roll_deg) < 3.0 * plain.sigma_roll_deg + 0.02


def test_ears_and_eyes_stand_in_for_a_missing_head_top():
    rig = RIGS["top_90"]
    found: dict[tuple[bool, str], tuple[float, float]] = {}
    for face_camera in (False, True):
        sc = scene(rig, n_depths=8, seed=91, face_camera=face_camera)
        for drop, source in (((), "head_top"), (("head_top",), "ear_mid"), (("head_top", "l_ear", "r_ear"), "eye_mid")):
            for s in sc.samples:
                s.conf[[CALIB_LANDMARKS.index(n) for n in drop]] = 0.0
            camera, diag = estimate_camera(sc.samples, sc.size)
            assert set(diag.head_sources) == {source} and camera.calibrated
            found[face_camera, source] = errors(rig, diag)
    # People facing the kiosk: head-top and ear midpoint lie on the body axis and the model is exact. The eyes sit in
    # front of it and are modelled for a person facing the camera, which these people (off the centre line) do not.
    for source in ("head_top", "ear_mid"):
        assert np.all(np.abs(found[False, source]) < (0.02, 0.01)), source
    assert np.all(np.abs(found[False, "eye_mid"]) < (0.5, 0.1))
    # People facing the camera (turned by up to 40 deg): the eye model is right, and all three head points share the
    # small error of averaging left and right trunk landmarks in the image.
    for source in ("head_top", "ear_mid", "eye_mid"):
        assert np.all(np.abs(found[True, source]) < (0.3, 0.1)), source
    assert np.all(np.abs(np.subtract(found[True, "eye_mid"], found[True, "head_top"])) < (0.05, 0.02))


# ---------------------------------------------------------------------------------------------- inputs and outputs
def test_too_few_or_unusable_samples_fall_back_to_the_prior_camera():
    rig = RIGS["top_90"]
    sc = scene(rig, n_depths=2, statures=(1.70,), seed=101)
    headless = CalibrationSample.from_points({"l_heel": (900.0, 800.0), "r_heel": (920.0, 800.0)})
    camera, diag = estimate_camera(sc.samples + [headless], sc.size)
    assert not diag.success and not diag.identifiable and not camera.calibrated
    assert diag.n_samples == 3 and diag.n_used == 2 and "need at least 3" in diag.message
    pri = CalibrationPriors()
    assert diag.hfov_deg == pri.hfov_deg and camera.pitch == pytest.approx(math.radians(pri.pitch_deg))
    assert camera.height_m == pri.height_m and diag.inlier.shape == (3,) and not diag.inlier.any()
    # with a known lens height and field of view the fallback camera carries them
    camera, _ = estimate_camera(sc.samples[:1], sc.size, known_height_m=2.0, known_hfov_deg=90.0)
    assert camera.height_m == 2.0 and math.degrees(camera.hfov) == pytest.approx(90.0)
    # unusable samples next to good ones are ignored and reported as such
    good = scene(rig, n_depths=6, statures=(1.70,), seed=102).samples
    footless = CalibrationSample.from_points({"head_top": (950.0, 300.0)})
    camera, diag = estimate_camera([footless] + good + [headless], sc.size)
    assert camera.calibrated and diag.n_samples == 8 and diag.n_used == 6
    assert not diag.inlier[0] and not diag.inlier[-1] and diag.inlier[1:-1].all()
    assert diag.sample_weight[0] == 0.0 and diag.head_sources[0] == "head_top" and diag.head_sources[-1] == "none"


def test_diagnostics_describe_the_parameters_of_every_person():
    rig = RIGS["low_70"]
    sc = scene(rig, n_depths=6, noise_px=1.0, seed=111)
    ids = (7, 42, 3)
    for s in sc.samples:
        s.person_id = ids[s.person_id]
    _, diag = estimate_camera(sc.samples, sc.size)
    assert diag.param_names == ("hfov_deg", "pitch_deg", "roll_deg", "height_m", "stature_7", "stature_42", "stature_3")
    assert set(diag.statures_m) == set(ids) and diag.n_persons == 3
    assert diag.covariance.shape == (7, 7) and np.allclose(diag.covariance, diag.covariance.T)
    sig = np.sqrt(np.diag(diag.covariance))
    assert sig[0] == pytest.approx(diag.sigma_hfov_deg) and sig[1] == pytest.approx(diag.sigma_pitch_deg)
    assert sig[3] == pytest.approx(diag.sigma_height_m) and diag.sigma_roll_deg == 0.0 == diag.covariance[2, 2]
    assert diag.covariance_inflation >= 1.0 and diag.information > 1.0 and diag.nfev > 0 and math.isfinite(diag.cost)
    assert 0.0 < diag.lateral_span < 1.0 and diag.depth_min_m < diag.depth_max_m
    assert diag.f_px == pytest.approx(0.5 * rig.width / math.tan(math.radians(diag.hfov_deg) / 2.0))


def test_invalid_metric_inputs_are_rejected():
    sc = scene(RIGS["top_90"], n_depths=3, statures=(1.70,), seed=121)
    for kwargs in (dict(known_hfov_deg=20.0), dict(known_height_m=5.0), dict(known_stature_m=0.5)):
        with pytest.raises(ValueError):
            estimate_camera(sc.samples, sc.size, **kwargs)


def test_samples_from_points_and_from_observations():
    s = CalibrationSample.from_points({"head_top": (10.0, 20.0), "l_heel": (11.0, 200.0, 0.4)}, sigma_px=3.0,
                                      person_id=5, stature_m=1.6)
    assert s.xy.shape == (len(CALIB_LANDMARKS), 2) and s.person_id == 5 and s.stature_m == 1.6
    i = CALIB_LANDMARKS.index("l_heel")
    assert tuple(s.xy[i]) == (11.0, 200.0) and s.conf[i] == pytest.approx(0.4) and np.all(s.sigma_px == 3.0)
    assert s.conf[CALIB_LANDMARKS.index("r_heel")] == 0.0
    with pytest.raises(KeyError):
        CalibrationSample.from_points({"nose": (1.0, 2.0)})
    obs = look(RIGS["top_90"].camera(), 1.7, 0.2, -3.0, 12.5)
    s = CalibrationSample.from_observation(obs, person_id=2)
    assert s.t_s == pytest.approx(12.5) and s.person_id == 2
    assert np.array_equal(s.xy, obs.xy[[L[n] for n in CALIB_LANDMARKS]])


# ------------------------------------------------------------------------------------------------- upright checks
def test_upright_check_accepts_standing_people_with_any_arm_position():
    camera = RIGS["top_90"].camera()
    # (Turned much further, the two ankles lie one behind the other and perspective lifts the far one in the image,
    # so a side-on stance is rejected as "feet not level": conservative, it only costs samples.)
    for heading in (0.0, 25.0, -35.0):
        rep = upright_report(look(camera, 1.7, 0.4, -3.0, 0.0, heading_deg=heading))
        assert rep.upright and rep.reason == "" and rep.knee_bend < math.radians(2.0)
    assert is_upright_standing(look(camera, 1.7, -0.5, -3.5, 0.0, quat=POSES["arms_up"]))


@pytest.mark.parametrize("pose", ["squat", "knee_up", "forward_fold", "side_bend"])
def test_upright_check_rejects_other_postures(pose):
    camera = RIGS["top_90"].camera()
    obs = look(camera, 1.7, 0.2, -3.0, 0.0, quat=POSES[pose])
    rep = upright_report(obs)
    assert not rep.upright and rep.reason not in ("", "missing landmarks", "missing head")
    assert not is_upright_standing(obs)


def test_upright_check_needs_its_landmarks():
    camera = RIGS["top_90"].camera()
    obs = look(camera, 1.7, 0.0, -3.0, 0.0)
    obs.conf[L["l_knee"]] = 0.0
    assert upright_report(obs).reason == "missing landmarks"
    obs = look(camera, 1.7, 0.0, -3.0, 0.0)
    obs.conf[[L[n] for n in ("head_top", "l_ear", "r_ear", "l_eye", "r_eye", "nose")]] = 0.0
    assert upright_report(obs).reason == "missing head"
    obs.conf[L["nose"]] = 1.0
    assert upright_report(obs).upright  # the nose is the last head fallback
    # Bent knees are seen from the side (from the front the bend lies along the line of sight); thresholds can be
    # relaxed one by one.
    bent = posed(l_knee=(X_AXIS, 20.0), r_knee=(X_AXIS, 20.0), l_hip=(X_AXIS, -10.0), r_hip=(X_AXIS, -10.0))
    side = look(camera, 1.7, 0.0, -3.0, 0.0, quat=bent, heading_deg=90.0)
    assert upright_report(side).reason == "knee bent"
    assert is_upright_standing(side, max_knee_bend_deg=60.0, max_feet_level=0.1)
    assert is_upright_standing(look(camera, 1.7, 0.0, -3.0, 0.0, quat=bent))  # from the front it is not visible


# ---------------------------------------------------------------------------------------------------- accumulator
def test_accumulator_keeps_still_upright_people_spread_over_depth():
    rig = RIGS["top_90"]
    camera = rig.camera()
    acc = CalibrationAccumulator((rig.width, rig.height), min_samples=6)
    t = 0.0

    def offer(z: float, x: float = 0.3, *, pid: int = 0, quat: np.ndarray | None = None, dt: float = 0.25) -> bool:
        nonlocal t
        t += dt
        return acc.offer(look(camera, 1.75 if pid == 0 else 1.62, x, z, t, quat=quat), person_id=pid)

    assert not offer(-2.6)  # stillness needs two looks
    assert offer(-2.6)
    assert not offer(-2.6)  # same place, no better: the cell is not churned
    assert not offer(-3.4, dt=0.1)  # walking 8 m/s is not standing still
    assert not offer(-3.4, quat=POSES["squat"])  # not upright
    assert not offer(-3.4)  # the squat broke the stillness chain: two looks again
    assert offer(-3.4)
    for z in (-4.2, -5.0, -5.8):
        assert not offer(z)  # just arrived: moved 0.8 m since the last look
        assert offer(z)
    for z in (-2.9, -4.6):  # a second visitor
        assert not offer(z, x=-0.6, pid=1)
        assert offer(z, x=-0.6, pid=1)
    cov = acc.coverage()
    assert len(acc) == 7 and cov.n_samples == 7 and cov.n_persons == 2 and cov.ready and acc.ready()
    assert cov.size_ratio > 1.8 and cov.depth_bins >= 5
    assert [s.person_id for s in acc.samples] == [0, 0, 0, 0, 0, 1, 1]
    est, diag = acc.estimate(known_height_m=rig.height_m)
    d_fov, d_pitch = errors(rig, diag)
    assert est.calibrated and abs(d_fov) < 0.1 and abs(d_pitch) < 0.05
    acc.clear()
    assert len(acc) == 0 and not acc.ready() and acc.coverage().n_samples == 0


def test_accumulator_evicts_from_the_most_crowded_depth():
    rig = RIGS["top_90"]
    acc = CalibrationAccumulator((rig.width, rig.height), max_samples=4, lateral_bins=5)
    sc = scene(rig, depths=np.array([2.6, 2.6, 2.6, 2.6, 5.0, 6.0]), statures=(1.7,), seed=131, lateral=0.9)
    for s in sc.samples:
        acc.add(s)
    assert len(acc) == 4
    kept = {id(s) for s in acc.samples}
    depths = sorted(-z for (_, _, z, _), s in zip(sc.truth, sc.samples, strict=True) if id(s) in kept)
    assert depths.count(2.6) <= 2 and 5.0 in depths and 6.0 in depths  # the far samples survive
