"""Camera calibration from standing people: focal length, pitch, lens height (and optionally roll) without a target.

Nobody holds a checkerboard in front of a kiosk. What the camera does see, all day, is people standing upright on the
floor at different distances. This module turns such observations into a :class:`posekiosk.core.camera.CameraModel`.
Conventions are those of docs/ARCHITECTURE.md section 4; the principal point is fixed at the image centre.

Maths in brief
==============

**One person is a vertical ruler.** Let ``K = diag(f, f, 1)`` (pixels relative to the principal point), ``R`` the
camera-to-world rotation (pitch ``theta``, roll ``rho``), ``C = (0, h, 0)`` the lens. The vertical direction in camera
coordinates is the second row of ``R``::

    y_c = R^T Y = (-sin(rho) cos(theta), -cos(rho) cos(theta), -sin(theta))

A point on the floor has homogeneous image ``g ~ K R^T (G - C)``. Write its pixel as ``x = (a, b)`` and
``xb = (a / f, b / f, 1)``; since it lies ``h`` below the lens, its camera depth is ``z_G = h / n`` with
``n(x) = -y_c . xb`` (``n = 0`` is the horizon, ``n > 0`` below it). A body landmark at height ``y`` above that floor
point is at ``z_G xb + y y_c`` in camera coordinates, so its image is::

    q = xb + eta n(x) y_c,     eta = y / h,     (u, v) = f (q_x / q_z, q_y / q_z)                      (1)

This is a planar homology ``I + eta v l^T`` with vertex ``v = K y_c`` (the vertical vanishing point), axis ``l`` (the
horizon) and characteristic ratio set by ``eta``: the image of a standing person depends on the camera only through
``f``, ``theta``, ``rho`` and on the scene only through the *ratios* ``y / h``. For landmarks in front of the body
axis (the eyes) the same expression holds with ``eta y_c`` replaced by ``eta y_c - omega e(x)``, where ``omega`` is
the forward offset over ``h`` and ``e`` the unit horizontal direction from the camera to the person (the person is
assumed to face the camera when the eyes are what the model sees).

**What is identifiable.** Each sample contributes two unknowns (its floor point) and two coordinates per landmark.
Head and feet of one person at one place give 4 - 2 = 2 equations for the three camera unknowns
``(f, theta, H / h)``:

* the lean of the person in the image fixes the vertical vanishing point, i.e. ``f cot(theta)`` - but only if the
  person stands off the image centre line;
* the image height fixes one more combination of horizon position ``f tan(theta)`` and ``H / h``.

People at one single depth therefore leave a one-parameter family of cameras: a wider lens that is pitched and
mounted differently explains them equally well. A second, different depth breaks the tie, because ``v_head`` as a
function of ``v_foot`` is then sampled at two points of the homology. With all people on the centre line the
separation of ``f`` from ``theta`` rests on the non-linearity of ``tan`` across the field of view alone and three
well separated depths are needed. Hence the depth span of the samples is the quantity to watch; it is reported and
an explicit warning is raised when it is insufficient.

**Scale.** Equation (1) contains only ``y / h``: the metric scale is not observable from images. It is fixed by,
in this order, a tape-measured lens height, a person of known stature, or the assumption that people are
``priors.stature_m`` tall on average (reported as an assumed scale). A known field of view removes ``f`` from the
unknowns and improves conditioning, but it does not fix the scale. Different visitors have different statures: each
person gets a nuisance parameter ``e_p = log(H_p / h)``, with a weak Gaussian prior on ``H_p``.

**Measurements.** For an upright person the following points lie on the body axis at known fractions of stature
(from the canonical skeleton): the sole point between the feet (0), the ankle midpoint (0.039), the hip midpoint
(0.530), the shoulder midpoint (0.818) and the head point: head-top (1.000) or, as documented fallbacks, the ear
midpoint (0.928) or the eye midpoint (0.936, 0.050 forward). Left/right midpoints are used because they do not
depend on the heading; the midpoint of two projections stands for the projection of the midpoint, which is exact
for a person facing the camera and off by the second-order term ``f (w / z)^2 sin(2 psi) / 2`` otherwise (half-width
``w``, depth ``z``, heading ``psi``; below 2 px for shoulders at 20 degrees). The sole point is the floor point below
the ankles, ``lam`` of the way from the heel midpoint to the toe midpoint *on the floor*. Heel and toes differ in
depth by several per cent, so it is not their fixed image combination: floor points have depth ``h / n(x)``, hence
the image of the 3-D combination is the pixel combination with weights ``(1 - lam) / n(x_heel)`` and
``lam / n(x_toe)``, which is re-evaluated for every camera hypothesis.

Residuals are expressed along and across the image of the body axis. Across the axis every point is trusted to its
pixel noise plus a small sway term; along the axis each point additionally carries the uncertainty of its height
fraction, which is small for head and feet and large for hips and shoulders. Trunk points therefore act through
their lateral position (they stabilise the vertical vanishing point) and hardly through their position along the
axis, where person-to-person proportions would otherwise bias the result.

**Estimation.** Minimise over camera parameters ``p``, statures and all floor points::

    sum_i sum_k rho( |W_ik (proj(p, eta_ik, x_i) - o_ik)|^2 ) + priors

The floor points are eliminated by variable projection: for given ``p`` each ``x_i`` is found by a few Gauss-Newton
steps on its own 2 x 2 normal equations (the map (1) is nearly affine in ``x`` over the few pixels concerned), with
the same robust weights as the outer problem. The outer problem (3 to 4 camera parameters plus one per person) is
solved by the bounded Levenberg-Marquardt solver of :mod:`posekiosk.geometry._lsq` (NumPy only, because SciPy may not
be loaded at run time: box bounds by projection with an active set, Cauchy loss on the data residuals by iteratively
reweighted residuals, a plain quadratic on the priors), started from a grid search over (field of view, pitch) on a
scale-free cost: for each candidate camera every sample yields its own ``eta`` in closed form, and the right camera
is the one for which the samples of a person agree. The noise level is re-estimated from the head and foot residuals
(median absolute deviation) and the fit repeated with rescaled weights, so that outlier rejection and the covariance
do not depend on the nominal pixel sigma being right.

**Diagnostics.** The parameter covariance is ``(J^T W J)^-1`` of the reduced problem including priors. As a guard
against weights that do not describe the actual scatter it is compared with the cluster-robust covariance
``B (sum_i s_i s_i^T + J_p^T J_p) B`` (one cluster per sample, ``s_i`` its score, ``B`` the inverse normal matrix)
and inflated by the largest variance ratio when that exceeds one. Conditioning is measured on the data rows alone
with every column scaled by the prior sigma of its parameter: a singular value is then the number of prior sigmas
by which the data constrain a direction, the smallest one (``information``) says whether the result leans on the
prior, and their ratio is the reported condition number. A solution counts as identifiable when the samples span
enough depth, the condition number is moderate and field of view and pitch come out with a usable sigma. Two
situations defeat any amount of data and are reported in words: all samples at one depth, and a (nearly) level
camera, in whose image standing people do not lean - the vertical vanishing point is at infinity, ``f`` drops out
of equation (1) and only the field of view from the data sheet can supply it. The one-depth family is removed by
metric knowledge - a known field of view fixes ``f``, a known lens height together with a known stature fixes
``eta`` - and then a short depth span alone does not reject the result. A residual scale well above the landmark
noise (``noise_scale``) is reported as a poor model of the samples (typically an unmodelled camera roll, or an image
size or orientation that does not match the samples).
"""
from __future__ import annotations

import logging
import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from ..core.camera import CameraModel
from ..core.skeleton_def import LANDMARK_INDEX
from ..core.types import Observation, Pose
from ..kinematics.fk import pose_landmarks
from ._lsq import LsqResult, least_squares

_LOG = logging.getLogger(__name__)

ScaleSource = Literal["known_height", "known_stature", "assumed_stature"]

#: Landmarks stored in a :class:`CalibrationSample`, in this order.
CALIB_LANDMARKS: tuple[str, ...] = (
    "head_top", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_hip", "r_hip",
    "l_ankle", "r_ankle", "l_heel", "r_heel", "l_big_toe", "r_big_toe", "l_small_toe", "r_small_toe",
)
_CI = {n: i for i, n in enumerate(CALIB_LANDMARKS)}
_CALIB_TO_CANONICAL = np.array([LANDMARK_INDEX[n] for n in CALIB_LANDMARKS], dtype=np.intp)

# Canonical positions of the axis points for unit stature (rest pose of the canonical skeleton).
_REST = pose_landmarks(Pose.rest().quat)[0].astype(np.float64)


def _rest(name: str) -> np.ndarray:
    return _REST[LANDMARK_INDEX[name]]


_C_ANKLE = float(0.5 * (_rest("l_ankle")[1] + _rest("r_ankle")[1]))
_C_HIP = float(0.5 * (_rest("l_hip")[1] + _rest("r_hip")[1]))
_C_SHOULDER = float(0.5 * (_rest("l_shoulder")[1] + _rest("r_shoulder")[1]))
_C_HEAD_TOP = float(_rest("head_top")[1])
_C_EAR = float(0.5 * (_rest("l_ear")[1] + _rest("r_ear")[1]))
_C_EYE = float(0.5 * (_rest("l_eye")[1] + _rest("r_eye")[1]))
_FWD_EYE = float(0.5 * (_rest("l_eye")[2] + _rest("r_eye")[2]))
# The floor point below the ankles divides heel-to-toe in the ratio of their distances from the ankle.
_Z_HEEL = float(_rest("l_heel")[2])
_LAMBDA_BIG = -_Z_HEEL / (float(_rest("l_big_toe")[2]) - _Z_HEEL)
_LAMBDA_SMALL = -_Z_HEEL / (float(_rest("l_small_toe")[2]) - _Z_HEEL)

_SOLE, _ANKLE, _HIP, _SHOULDER, _HEAD = range(5)
_K = 5  # axis points per sample

HeadSource = Literal["head_top", "ear_mid", "eye_mid", "none"]


# --------------------------------------------------------------------------------------------------------------------
# Public data types
# --------------------------------------------------------------------------------------------------------------------
@dataclass(slots=True)
class CalibrationSample:
    """Image positions of the landmarks of one upright standing person (layout: :data:`CALIB_LANDMARKS`)."""

    xy: np.ndarray  #: float32[len(CALIB_LANDMARKS), 2] pixels in the unmirrored image
    conf: np.ndarray  #: float32[len(CALIB_LANDMARKS)] in [0, 1]; 0 = not available
    sigma_px: np.ndarray  #: float32[len(CALIB_LANDMARKS)] localisation standard deviation in pixels
    person_id: int = 0  #: samples with the same id share one stature
    t_s: float = 0.0  #: capture time in seconds
    stature_m: float | None = None  #: known stature of this person, if any

    @classmethod
    def from_observation(
        cls, obs: Observation, person_id: int = 0, t_s: float | None = None, stature_m: float | None = None
    ) -> "CalibrationSample":
        """Take the calibration landmarks out of a canonical :class:`Observation`."""
        return cls(
            xy=np.array(obs.xy[_CALIB_TO_CANONICAL], dtype=np.float32),
            conf=np.array(obs.conf[_CALIB_TO_CANONICAL], dtype=np.float32),
            sigma_px=np.array(obs.sigma_px[_CALIB_TO_CANONICAL], dtype=np.float32),
            person_id=int(person_id),
            t_s=obs.t_capture_ns * 1e-9 if t_s is None else float(t_s),
            stature_m=stature_m,
        )

    @classmethod
    def from_points(
        cls,
        points: Mapping[str, Sequence[float]],
        *,
        sigma_px: float = 2.0,
        person_id: int = 0,
        t_s: float = 0.0,
        stature_m: float | None = None,
    ) -> "CalibrationSample":
        """Build a sample from named points ``{"head_top": (u, v), "l_ankle": (u, v, conf), ...}``."""
        k = len(CALIB_LANDMARKS)
        xy = np.zeros((k, 2), dtype=np.float32)
        conf = np.zeros(k, dtype=np.float32)
        for name, value in points.items():
            if name not in _CI:
                raise KeyError(f"{name!r} is not a calibration landmark; expected one of {CALIB_LANDMARKS}")
            xy[_CI[name]] = value[:2]
            conf[_CI[name]] = float(value[2]) if len(value) > 2 else 1.0
        return cls(xy, conf, np.full(k, float(sigma_px), dtype=np.float32), int(person_id), float(t_s), stature_m)


@dataclass(slots=True)
class CalibrationPriors:
    """Weak priors, bounds and model uncertainties of the calibration (angles in degrees: this is a settings object)."""

    hfov_deg: float = 78.0
    hfov_sigma_deg: float = 35.0
    hfov_bounds_deg: tuple[float, float] = (40.0, 130.0)
    pitch_deg: float = 15.0
    pitch_sigma_deg: float = 30.0
    pitch_bounds_deg: tuple[float, float] = (-10.0, 50.0)
    roll_sigma_deg: float = 4.0
    roll_bounds_deg: tuple[float, float] = (-15.0, 15.0)
    height_m: float = 1.6
    height_sigma_m: float = 1.0
    height_bounds_m: tuple[float, float] = (0.5, 3.0)
    stature_m: float = 1.70  #: default stature (the scale assumption when nothing metric is known)
    stature_sigma_m: float = 0.10
    stature_bounds_m: tuple[float, float] = (0.9, 2.3)
    min_conf: float = 0.3  #: landmarks below this confidence are not used
    min_sigma_px: float = 0.5  #: floor of the pixel sigma of a landmark
    #: 1-sigma uncertainty of the height fraction of each axis point (sole, ankle, hip, shoulder), fractions of stature
    height_sigma_frac: tuple[float, float, float, float] = (0.004, 0.008, 0.030, 0.020)
    head_sigma_frac: tuple[float, float, float] = (0.005, 0.012, 0.012)  #: head-top, ear midpoint, eye midpoint
    sway_sigma: float = 0.010  #: lean of a standing person (rad): lateral sigma of a point at height y is sway * y
    loss_scale: float = 2.5  #: Cauchy scale in sigmas
    min_depth_ratio: float = 1.25  #: farthest / nearest sample distance below which identifiability is flagged
    max_condition: float = 1e3  #: condition number of the data Jacobian above which identifiability is flagged
    max_sigma_hfov_deg: float = 8.0  #: 1-sigma of the field of view above which it counts as not determined
    max_sigma_pitch_deg: float = 5.0  #: 1-sigma of the pitch above which it counts as not determined
    #: estimated residual scale (relative to the landmark sigmas) above which the fit is reported as a poor model of the
    #: samples; honest fits stay near 1, an unmodelled camera roll of 2 deg or more exceeds it
    max_noise_scale: float = 2.5


@dataclass(slots=True)
class CalibrationDiagnostics:
    """How good, and how trustworthy, a calibration is."""

    success: bool
    message: str
    identifiable: bool  #: False when the data alone do not determine the camera (the result then leans on the priors)
    warnings: list[str]
    scale_source: ScaleSource
    scale_assumed: bool  #: True when the absolute scale comes from the default stature
    n_samples: int  #: samples offered
    n_used: int  #: samples with a foot point and a head point
    n_inliers: int
    n_persons: int
    rms_px: float  #: RMS reprojection residual of head and foot points of inlier samples, pixels
    rms_px_all: float  #: RMS over all points of all used samples, pixels
    noise_scale: float  #: estimated residual scale relative to the nominal sigmas (1 = as expected)
    hfov_deg: float
    pitch_deg: float
    roll_deg: float
    height_m: float
    f_px: float
    sigma_hfov_deg: float
    sigma_pitch_deg: float
    sigma_roll_deg: float
    sigma_height_m: float
    param_names: tuple[str, ...]  #: order of ``covariance``: hfov_deg, pitch_deg, roll_deg, height_m, stature_<id>...
    covariance: np.ndarray  #: float64[n, n] in the units of ``param_names`` (zero rows for fixed parameters)
    covariance_inflation: float  #: factor (>= 1) by which the scatter between samples exceeded the weight model
    condition_number: float  #: of the data Jacobian with prior-scaled columns (priors excluded); large = ill-conditioned
    information: float  #: its smallest singular value: prior sigmas of constraint along the weakest direction
    depth_min_m: float
    depth_max_m: float
    depth_ratio: float  #: farthest / nearest inlier sample (horizontal distance from the lens)
    lateral_span: float  #: horizontal spread of the foot points as a fraction of the image width
    statures_m: dict[int, float] = field(default_factory=dict)  #: estimated (or given) stature per person id
    sample_weight: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))  #: robust weight per sample
    inlier: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))  #: per offered sample
    head_sources: tuple[str, ...] = ()  #: head landmark used per offered sample
    cost: float = math.nan
    nfev: int = 0
    #: largest farthest / nearest ratio among the inlier samples of one person (persons of known stature count as one
    #: group): only samples that share the unknown stature-to-height ratio separate focal length from pitch
    person_depth_ratio: float = math.nan


# --------------------------------------------------------------------------------------------------------------------
# Upright-standing heuristic (image space, no camera needed)
# --------------------------------------------------------------------------------------------------------------------
@dataclass(slots=True)
class UprightReport:
    """Image-space measurements behind :func:`is_upright_standing` (``nan`` where not measurable)."""

    upright: bool
    reason: str  #: empty when upright, else the first failed check
    axis_tilt: float = math.nan  #: angle of ankles->shoulders from image vertical, rad
    trunk_bend: float = math.nan  #: angle between legs (ankles->hips) and trunk (hips->shoulders), rad
    knee_bend: float = math.nan  #: largest angle between thigh and shin in the image, rad
    thigh_shin_ratio: float = math.nan  #: smallest ratio of the shorter to the longer of thigh and shin
    leg_trunk_ratio: float = math.nan  #: (ankles->hips) / (hips->shoulders)
    feet_separation: float = math.nan  #: ankle distance over body length
    feet_level: float = math.nan  #: ankle offset along the body axis over body length
    head_offset: float = math.nan  #: distance of the head point from the body axis over body length
    shoulder_tilt: float = math.nan  #: deviation of the shoulder line from perpendicular to the body axis, rad


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    cross = float(a[0] * b[1] - a[1] * b[0])
    return abs(math.atan2(cross, float(a @ b)))


def upright_report(
    obs: Observation,
    *,
    min_conf: float = 0.5,
    max_axis_tilt_deg: float = 20.0,
    max_trunk_bend_deg: float = 10.0,
    max_knee_bend_deg: float = 14.0,
    max_feet_separation: float = 0.24,
    max_feet_level: float = 0.045,
    max_head_offset: float = 0.06,
    max_shoulder_tilt_deg: float = 12.0,
) -> UprightReport:
    """Measure, in the image, how much a person looks like "standing upright" and say which check fails first.

    The checks need shoulders, hips, knees and ankles on both sides and a head point (head-top, ear midpoint, eye
    midpoint or nose) with confidence ``>= min_conf``. With ``L`` the image length ankles -> head:

    * the body axis (ankle midpoint -> shoulder midpoint) points up within ``max_axis_tilt_deg`` of the image vertical
      (perspective lean and a few degrees of camera roll are tolerated);
    * the trunk continues the legs: angle between ankles -> hips and hips -> shoulders ``<= max_trunk_bend_deg``, and
      the length ratio legs / trunk lies in ``[1.15, 2.4]`` (1.70 for the canonical proportions; a squat or a
      forward fold leaves this band);
    * the legs are straight: thigh and shin are collinear within ``max_knee_bend_deg`` and similar in length
      (shorter / longer ``>= 0.72``; a knee bent toward the camera foreshortens the thigh);
    * the feet are together-ish and on the floor: ankle distance ``<= max_feet_separation * L`` and their offset
      along the body axis ``<= max_feet_level * L`` (a lifted or far staggered foot fails);
    * the head sits on the axis: distance from the axis ``<= max_head_offset * L``;
    * the shoulders are level: when the shoulder line is at least ``0.08 L`` long it is perpendicular to the body
      axis within ``max_shoulder_tilt_deg``.

    Arm landmarks are not looked at: the arms may be anywhere.
    """
    xy = np.asarray(obs.xy, dtype=np.float64)
    conf = np.asarray(obs.conf, dtype=np.float64)

    def pt(name: str) -> np.ndarray | None:
        i = LANDMARK_INDEX[name]
        if conf[i] >= min_conf and np.isfinite(xy[i]).all():
            return xy[i]
        return None

    def mid(a: str, b: str) -> np.ndarray | None:
        pa, pb = pt(a), pt(b)
        return None if pa is None or pb is None else 0.5 * (pa + pb)

    names = ("l_shoulder", "r_shoulder", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle")
    pts = {n: pt(n) for n in names}
    if any(p is None for p in pts.values()):
        return UprightReport(False, "missing landmarks")
    head = pt("head_top")
    if head is None:
        head = mid("l_ear", "r_ear")
    if head is None:
        head = mid("l_eye", "r_eye")
    if head is None:
        head = pt("nose")
    if head is None:
        return UprightReport(False, "missing head")
    ankle = 0.5 * (pts["l_ankle"] + pts["r_ankle"])
    hip = 0.5 * (pts["l_hip"] + pts["r_hip"])
    shoulder = 0.5 * (pts["l_shoulder"] + pts["r_shoulder"])
    axis = shoulder - ankle
    axis_len = float(np.linalg.norm(axis))
    length = float(np.linalg.norm(head - ankle))
    if axis_len < 1e-6 or length < 1e-6:
        return UprightReport(False, "degenerate")
    axis_u = axis / axis_len
    rep = UprightReport(True, "")
    rep.axis_tilt = abs(math.atan2(float(axis[0]), float(-axis[1])))
    legs, trunk = hip - ankle, shoulder - hip
    trunk_len = float(np.linalg.norm(trunk))
    rep.trunk_bend = _angle(legs, trunk) if trunk_len > 1e-6 else math.pi
    rep.leg_trunk_ratio = float(np.linalg.norm(legs)) / max(trunk_len, 1e-6)
    bends, ratios = [], []
    for s in "lr":
        thigh = pts[f"{s}_knee"] - pts[f"{s}_hip"]
        shin = pts[f"{s}_ankle"] - pts[f"{s}_knee"]
        lt, ls = float(np.linalg.norm(thigh)), float(np.linalg.norm(shin))
        bends.append(_angle(thigh, shin) if min(lt, ls) > 1e-6 else math.pi)
        ratios.append(min(lt, ls) / max(lt, ls, 1e-6))
    rep.knee_bend = max(bends)
    rep.thigh_shin_ratio = min(ratios)
    feet = pts["l_ankle"] - pts["r_ankle"]
    rep.feet_separation = float(np.linalg.norm(feet)) / length
    rep.feet_level = abs(float(feet @ axis_u)) / length
    rel = head - ankle
    rep.head_offset = abs(float(rel[0] * axis_u[1] - rel[1] * axis_u[0])) / length
    sh = pts["l_shoulder"] - pts["r_shoulder"]
    if float(np.linalg.norm(sh)) >= 0.08 * length:
        rep.shoulder_tilt = abs(math.pi / 2.0 - _angle(sh, axis_u))
    checks = (
        (float(rel @ axis_u) > 0.0 and rep.axis_tilt <= math.radians(max_axis_tilt_deg), "body axis not upright"),
        (rep.trunk_bend <= math.radians(max_trunk_bend_deg), "trunk not in line with the legs"),
        (1.15 <= rep.leg_trunk_ratio <= 2.4, "leg / trunk proportion"),
        (rep.knee_bend <= math.radians(max_knee_bend_deg), "knee bent"),
        (rep.thigh_shin_ratio >= 0.72, "thigh / shin proportion"),
        (rep.feet_separation <= max_feet_separation, "feet apart"),
        (rep.feet_level <= max_feet_level, "feet not level"),
        (rep.head_offset <= max_head_offset, "head off the body axis"),
        (math.isnan(rep.shoulder_tilt) or rep.shoulder_tilt <= math.radians(max_shoulder_tilt_deg), "shoulders not level"),
    )
    for ok, reason in checks:
        if not ok:
            rep.upright = False
            rep.reason = reason
            break
    return rep


def is_upright_standing(obs: Observation, **thresholds: float) -> bool:
    """True when the person in ``obs`` stands upright with straight legs and feet together-ish (arms anywhere).

    An image-space heuristic that needs no camera calibration; see :func:`upright_report` for the checks and for the
    keyword thresholds that can be overridden.
    """
    return upright_report(obs, **thresholds).upright


# --------------------------------------------------------------------------------------------------------------------
# Sample preparation: axis points per sample
# --------------------------------------------------------------------------------------------------------------------
@dataclass(slots=True)
class _Data:
    n: int  # usable samples
    index: np.ndarray  # intp[n] position of each usable sample in the input list
    obs: np.ndarray  # float64[n, K, 2] axis points, pixels relative to the principal point
    heel: np.ndarray  # float64[n, 2] heel midpoint (the sole point is recombined from heel and toe per camera)
    toe: np.ndarray  # float64[n, 2] toe midpoint
    lam: np.ndarray  # float64[n] position of the sole point between heel (0) and toe (1) on the floor
    mask: np.ndarray  # bool[n, K]
    c: np.ndarray  # float64[n, K] height fraction of each point
    fwd: np.ndarray  # float64[n, K] forward offset fraction of each point
    sig_px: np.ndarray  # float64[n, K] pixel sigma of each point
    sig_frac: np.ndarray  # float64[n, K] sigma of the height fraction
    frame: np.ndarray  # float64[n, 2, 2] rows: unit vector along the body axis, unit vector across
    size_px: np.ndarray  # float64[n] image length of one stature
    low: np.ndarray  # intp[n] index of the lowest available point (sole or ankle)
    person: np.ndarray  # intp[n] index into ``person_ids``
    person_ids: list[int]
    known_stature: np.ndarray  # float64[P] (nan = unknown)
    head_sources: list[str]  # per input sample
    width: int
    height: int


def _pair(xy: np.ndarray, sg: np.ndarray, ok: np.ndarray, a: str, b: str) -> tuple[np.ndarray, float] | None:
    """Midpoint of two landmarks and its pixel sigma, or None if either is unusable."""
    ia, ib = _CI[a], _CI[b]
    if ok[ia] and ok[ib]:
        return 0.5 * (xy[ia] + xy[ib]), 0.5 * math.hypot(sg[ia], sg[ib])
    return None


def _prepare(samples: Sequence[CalibrationSample], image_size: tuple[int, int], pri: CalibrationPriors) -> _Data:
    """Reduce every sample to its axis points (sole, ankle, hip, shoulder, head) and index the persons."""
    width, height = int(image_size[0]), int(image_size[1])
    cx, cy = 0.5 * width, 0.5 * height
    n_in = len(samples)
    obs = np.zeros((n_in, _K, 2))
    mask = np.zeros((n_in, _K), dtype=bool)
    c = np.zeros((n_in, _K))
    fwd = np.zeros((n_in, _K))
    sig_px = np.ones((n_in, _K))
    sig_frac = np.zeros((n_in, _K))
    heels = np.zeros((n_in, 2))
    toes = np.zeros((n_in, 2))
    lams = np.zeros(n_in)
    head_sources: list[str] = ["none"] * n_in
    c[:, _ANKLE], c[:, _HIP], c[:, _SHOULDER] = _C_ANKLE, _C_HIP, _C_SHOULDER
    sig_frac[:, :4] = pri.height_sigma_frac
    for i, s in enumerate(samples):
        xy = np.asarray(s.xy, dtype=np.float64)
        conf = np.asarray(s.conf, dtype=np.float64)
        sg = np.maximum(np.asarray(s.sigma_px, dtype=np.float64), pri.min_sigma_px)
        ok = (conf >= pri.min_conf) & np.isfinite(xy).all(axis=1)
        heel = _pair(xy, sg, ok, "l_heel", "r_heel")
        toe, lam = _pair(xy, sg, ok, "l_big_toe", "r_big_toe"), _LAMBDA_BIG
        if toe is None:
            toe, lam = _pair(xy, sg, ok, "l_small_toe", "r_small_toe"), _LAMBDA_SMALL
        if heel is not None and toe is not None:
            obs[i, _SOLE] = (1.0 - lam) * heel[0] + lam * toe[0]  # first guess; recombined per camera in the solver
            sig_px[i, _SOLE] = math.hypot((1.0 - lam) * heel[1], lam * toe[1])
            mask[i, _SOLE] = True
            heels[i], toes[i], lams[i] = heel[0], toe[0], lam
        for k, (a, b) in ((_ANKLE, ("l_ankle", "r_ankle")), (_HIP, ("l_hip", "r_hip")),
                          (_SHOULDER, ("l_shoulder", "r_shoulder"))):
            m = _pair(xy, sg, ok, a, b)
            if m is not None:
                obs[i, k], sig_px[i, k] = m
                mask[i, k] = True
        if ok[_CI["head_top"]]:
            obs[i, _HEAD], sig_px[i, _HEAD] = xy[_CI["head_top"]], sg[_CI["head_top"]]
            c[i, _HEAD], sig_frac[i, _HEAD] = _C_HEAD_TOP, pri.head_sigma_frac[0]
            mask[i, _HEAD], head_sources[i] = True, "head_top"
        else:
            ear, eye = _pair(xy, sg, ok, "l_ear", "r_ear"), _pair(xy, sg, ok, "l_eye", "r_eye")
            if ear is not None:
                obs[i, _HEAD], sig_px[i, _HEAD] = ear
                c[i, _HEAD], sig_frac[i, _HEAD] = _C_EAR, pri.head_sigma_frac[1]
                mask[i, _HEAD], head_sources[i] = True, "ear_mid"
            elif eye is not None:
                obs[i, _HEAD], sig_px[i, _HEAD] = eye
                c[i, _HEAD], fwd[i, _HEAD], sig_frac[i, _HEAD] = _C_EYE, _FWD_EYE, pri.head_sigma_frac[2]
                mask[i, _HEAD], head_sources[i] = True, "eye_mid"
    obs[..., 0] -= cx
    obs[..., 1] -= cy
    heels -= (cx, cy)
    toes -= (cx, cy)
    usable = mask[:, _HEAD] & (mask[:, _SOLE] | mask[:, _ANKLE])
    low = np.where(mask[:, _SOLE], _SOLE, _ANKLE)
    rows = np.arange(n_in)
    axis = obs[rows, _HEAD] - obs[rows, low]
    length = np.linalg.norm(axis, axis=1)
    span = c[rows, _HEAD] - c[rows, low]
    usable &= length > 8.0  # a person a few pixels tall carries no information
    keep = np.flatnonzero(usable)
    along = axis[keep] / length[keep, None]
    frame = np.stack((along, np.stack((-along[:, 1], along[:, 0]), axis=1)), axis=1)
    ids = sorted({int(samples[i].person_id) for i in keep}, key=lambda pid: min(j for j in keep if samples[j].person_id == pid))
    pid_index = {pid: j for j, pid in enumerate(ids)}
    known = np.full(len(ids), np.nan)
    for i in keep:
        st = samples[i].stature_m
        if st is not None and math.isfinite(st) and st > 0.0:
            known[pid_index[int(samples[i].person_id)]] = float(st)
    return _Data(
        n=int(keep.size), index=keep, obs=obs[keep], heel=heels[keep], toe=toes[keep], lam=lams[keep],
        mask=mask[keep], c=c[keep], fwd=fwd[keep], sig_px=sig_px[keep],
        sig_frac=sig_frac[keep], frame=frame, size_px=length[keep] / span[keep], low=low[keep],
        person=np.array([pid_index[int(samples[i].person_id)] for i in keep], dtype=np.intp), person_ids=ids,
        known_stature=known, head_sources=head_sources, width=width, height=height,
    )


# --------------------------------------------------------------------------------------------------------------------
# The reduced least-squares problem
# --------------------------------------------------------------------------------------------------------------------
def _vertical_in_camera(pitch: np.ndarray, roll: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """World up (+Y) expressed in camera coordinates: the second row of ``CameraModel.r_wc``."""
    cp, sp = np.cos(pitch), np.sin(pitch)
    return -np.sin(roll) * cp, -np.cos(roll) * cp, -sp


class _Problem:
    """Parameter layout, residuals and Jacobian of the reduced (variable projection) problem."""

    def __init__(
        self,
        data: _Data,
        pri: CalibrationPriors,
        known_height: float | None,
        known_hfov_deg: float | None,
        estimate_roll: bool,
        robust: bool,
    ) -> None:
        self.d = data
        self.pri = pri
        self.robust = robust
        self.noise_scale = 1.0
        d = data
        self.n_person = len(d.person_ids)
        self.h_known = known_height
        self.lf_known = None if known_hfov_deg is None else math.log(0.5 / math.tan(math.radians(known_hfov_deg) * 0.5))
        names: list[str] = []
        lo: list[float] = []
        hi: list[float] = []

        def add(name: str, a: float, b: float) -> int:
            names.append(name)
            lo.append(a)
            hi.append(b)
            return len(names) - 1

        t_lo = math.tan(math.radians(pri.hfov_bounds_deg[0]) * 0.5)
        t_hi = math.tan(math.radians(pri.hfov_bounds_deg[1]) * 0.5)
        self.i_lf = None if self.lf_known is not None else add("lf", math.log(0.5 / t_hi), math.log(0.5 / t_lo))
        self.i_pitch = add("pitch", math.radians(pri.pitch_bounds_deg[0]), math.radians(pri.pitch_bounds_deg[1]))
        self.i_roll = add("roll", math.radians(pri.roll_bounds_deg[0]), math.radians(pri.roll_bounds_deg[1])) if estimate_roll else None
        self.i_lh = None if known_height is not None else add("lh", math.log(pri.height_bounds_m[0]), math.log(pri.height_bounds_m[1]))
        self.i_e: list[int | None] = []
        e_lo = math.log(pri.stature_bounds_m[0] / pri.height_bounds_m[1])
        e_hi = math.log(pri.stature_bounds_m[1] / pri.height_bounds_m[0])
        for p in range(self.n_person):
            self.i_e.append(None if math.isfinite(d.known_stature[p]) else add(f"e{p}", e_lo, e_hi))
        self.names = names
        self.lower = np.array(lo)
        self.upper = np.array(hi)
        self.n_par = len(names)
        # rotation of pixel residuals into the body-axis frame of each sample
        self.t = d.frame[:, 0, :]  # [N, 2]
        self.q = d.frame[:, 1, :]
        self.maskf = d.mask.astype(np.float64)
        self._set_weights()
        self.n_data = d.n * _K * 2
        self.prior_rows = self._count_priors()
        self.is_data = np.zeros(self.n_data + self.prior_rows, dtype=bool)
        self.is_data[: self.n_data] = True

    # ------------------------------------------------------------------ weights
    def _set_weights(self) -> None:
        d, pri = self.d, self.pri
        s = self.noise_scale
        size = d.size_px[:, None]
        sig_al = np.sqrt(d.sig_px**2 + (d.sig_frac * size) ** 2) * s
        sig_pe = np.sqrt(d.sig_px**2 + (pri.sway_sigma * d.c * size) ** 2) * s
        self.w_al = self.maskf / sig_al  # [N, K] inverse sigmas, 0 where the point is missing
        self.w_pe = self.maskf / sig_pe

    def set_noise_scale(self, scale: float) -> None:
        self.noise_scale = float(scale)
        self._set_weights()

    # ------------------------------------------------------------------ parameters
    def unpack(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """``x [B, n]`` -> focal length ``f [B]`` (px), pitch, roll, height ``h [B]`` and ``eta [B, P] = H_p / h``."""
        b = x.shape[0]
        lf = x[:, self.i_lf] if self.i_lf is not None else np.full(b, self.lf_known)
        f = self.d.width * np.exp(lf)
        pitch = x[:, self.i_pitch]
        roll = x[:, self.i_roll] if self.i_roll is not None else np.zeros(b)
        h = np.exp(x[:, self.i_lh]) if self.i_lh is not None else np.full(b, float(self.h_known))
        eta = np.empty((b, self.n_person))
        for p, i in enumerate(self.i_e):
            eta[:, p] = np.exp(x[:, i]) if i is not None else self.d.known_stature[p] / h
        return f, pitch, roll, h, eta

    def _count_priors(self) -> int:
        return (self.i_lf is not None) + 1 + (self.i_roll is not None) + (self.i_lh is not None) + sum(
            i is not None for i in self.i_e
        )

    def prior_sigma(self) -> np.ndarray:
        """Prior standard deviation of every parameter in the units of the parameter vector."""
        pri = self.pri
        s = np.ones(self.n_par)
        if self.i_lf is not None:  # d lf / d hfov = -1 / sin(hfov)
            s[self.i_lf] = math.radians(pri.hfov_sigma_deg) / math.sin(math.radians(pri.hfov_deg))
        s[self.i_pitch] = math.radians(pri.pitch_sigma_deg)
        if self.i_roll is not None:
            s[self.i_roll] = math.radians(pri.roll_sigma_deg)
        if self.i_lh is not None:
            s[self.i_lh] = pri.height_sigma_m / pri.height_m
        for i in self.i_e:
            if i is not None:
                s[i] = pri.stature_sigma_m / pri.stature_m
        return s

    def _priors(self, f: np.ndarray, pitch: np.ndarray, roll: np.ndarray, h: np.ndarray, eta: np.ndarray) -> np.ndarray:
        pri = self.pri
        rows = []
        if self.i_lf is not None:
            hfov = 2.0 * np.arctan(0.5 * self.d.width / f)
            rows.append((hfov - math.radians(pri.hfov_deg)) / math.radians(pri.hfov_sigma_deg))
        rows.append((pitch - math.radians(pri.pitch_deg)) / math.radians(pri.pitch_sigma_deg))
        if self.i_roll is not None:
            rows.append(roll / math.radians(pri.roll_sigma_deg))
        if self.i_lh is not None:
            rows.append((h - pri.height_m) / pri.height_sigma_m)
        for p, i in enumerate(self.i_e):
            if i is not None:
                rows.append((eta[:, p] * h - pri.stature_m) / pri.stature_sigma_m)
        return np.stack(rows, axis=1)

    # ------------------------------------------------------------------ model
    def _observations(
        self, f: np.ndarray, yc: tuple[np.ndarray, np.ndarray, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Observed axis points ``[B, N, K]`` (u, v) for each parameter set.

        All points are plain image measurements except the sole point: it is the floor point that divides
        heel -> toe in the ratio ``lam`` *on the floor*. Floor points have camera depth ``h / n(x)``, so the image
        of that 3-D combination is the depth-weighted combination of the two pixels, with weights ``(1 - lam) / n``
        and ``lam / n`` that depend on the camera hypothesis (heel and toe differ in depth by several per cent).
        """
        d = self.d
        bsz = f.shape[0]
        yx, yy, yz = (v[:, None] for v in yc)
        fb = f[:, None]
        n_heel = np.maximum(-(yx * d.heel[:, 0] / fb + yy * d.heel[:, 1] / fb + yz), 1e-4)  # [B, N]
        n_toe = np.maximum(-(yx * d.toe[:, 0] / fb + yy * d.toe[:, 1] / fb + yz), 1e-4)
        w_heel, w_toe = (1.0 - d.lam) / n_heel, d.lam / n_toe
        ou = np.broadcast_to(d.obs[..., 0], (bsz, d.n, _K)).copy()
        ov = np.broadcast_to(d.obs[..., 1], (bsz, d.n, _K)).copy()
        ou[:, :, _SOLE] = (w_heel * d.heel[:, 0] + w_toe * d.toe[:, 0]) / (w_heel + w_toe)
        ov[:, :, _SOLE] = (w_heel * d.heel[:, 1] + w_toe * d.toe[:, 1]) / (w_heel + w_toe)
        return ou, ov

    def _project(
        self, f: np.ndarray, yc: tuple[np.ndarray, np.ndarray, np.ndarray], eta: np.ndarray, omega: np.ndarray,
        a: np.ndarray, b: np.ndarray, ou: np.ndarray, ov: np.ndarray,
    ) -> tuple[np.ndarray, ...]:
        """Equation (1) for floor pixels ``(a, b) [B, N]``: pixel residual components and their 2 x 2 Jacobian."""
        yx, yy, yz = (v[:, None] for v in yc)  # [B, 1]
        fb = f[:, None]
        ab, bb = a / fb, b / fb
        n = np.maximum(-(yx * ab + yy * bb + yz), 1e-4)  # [B, N]; clamped at the horizon
        gx, gy, gz = ab + n * yx, bb + n * yy, 1.0 + n * yz  # horizontal direction camera -> person
        gn = np.sqrt(gx * gx + gy * gy + gz * gz)
        yx3, yy3, yz3, n3 = yx[..., None], yy[..., None], yz[..., None], n[..., None]
        wx = eta * yx3 - omega * (gx / gn)[..., None]  # [B, N, K]
        wy = eta * yy3 - omega * (gy / gn)[..., None]
        wz = eta * yz3 - omega * (gz / gn)[..., None]
        qz = np.maximum(1.0 + n3 * wz, 1e-3)
        tx = (ab[..., None] + n3 * wx) / qz
        ty = (bb[..., None] + n3 * wy) / qz
        f3 = fb[..., None]
        du = f3 * tx - ou
        dv = f3 * ty - ov
        dx, dy = wx - tx * wz, wy - ty * wz
        j11, j12 = (1.0 - dx * yx3) / qz, -dx * yy3 / qz
        j21, j22 = -dy * yx3 / qz, (1.0 - dy * yy3) / qz
        return du, dv, j11, j12, j21, j22, n

    def solve(self, x: np.ndarray, iterations: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Eliminate the floor points for parameter sets ``x [B, n]``.

        Returns the weighted residuals along / across the body axis ``[B, N, K]`` each, the floor pixels ``a, b
        [B, N]`` and the horizon coordinate ``n [B, N]``.
        """
        d = self.d
        f, pitch, roll, _, eta_p = self.unpack(x)
        yc = _vertical_in_camera(pitch, roll)
        eta_n = eta_p[:, d.person]  # [B, N]
        eta = eta_n[..., None] * d.c  # [B, N, K]
        omega = eta_n[..., None] * d.fwd
        rows = np.arange(d.n)
        ou, ov = self._observations(f, yc)
        a = ou[:, rows, d.low].copy()  # start at the lowest observed point
        b = ov[:, rows, d.low].copy()
        tx, ty, qx, qy = self.t[:, 0, None], self.t[:, 1, None], self.q[:, 0, None], self.q[:, 1, None]
        c2 = self.pri.loss_scale**2
        r_al = r_pe = n = None
        for it in range(iterations + 1):
            du, dv, j11, j12, j21, j22, n = self._project(f, yc, eta, omega, a, b, ou, ov)
            r_al = (tx * du + ty * dv) * self.w_al
            r_pe = (qx * du + qy * dv) * self.w_pe
            if it == iterations:
                break
            ja_a, ja_b = (tx * j11 + ty * j21) * self.w_al, (tx * j12 + ty * j22) * self.w_al
            jp_a, jp_b = (qx * j11 + qy * j21) * self.w_pe, (qx * j12 + qy * j22) * self.w_pe
            if self.robust:
                wa, wp = 1.0 / (1.0 + r_al * r_al / c2), 1.0 / (1.0 + r_pe * r_pe / c2)
            else:
                wa = wp = 1.0
            a11 = np.sum(wa * ja_a * ja_a + wp * jp_a * jp_a, axis=-1)
            a12 = np.sum(wa * ja_a * ja_b + wp * jp_a * jp_b, axis=-1)
            a22 = np.sum(wa * ja_b * ja_b + wp * jp_b * jp_b, axis=-1)
            g1 = np.sum(wa * ja_a * r_al + wp * jp_a * r_pe, axis=-1)
            g2 = np.sum(wa * ja_b * r_al + wp * jp_b * r_pe, axis=-1)
            det = a11 * a22 - a12 * a12
            det = np.where(det > 1e-18, det, 1.0)
            a = a - np.clip((a22 * g1 - a12 * g2) / det, -200.0, 200.0)
            b = b - np.clip((a11 * g2 - a12 * g1) / det, -200.0, 200.0)
        return r_al, r_pe, a, b, n

    def residuals(self, x: np.ndarray) -> np.ndarray:
        """Reduced residual vectors ``[B, M]`` (data rows first, then prior rows) for ``x [B, n]``."""
        r_al, r_pe, _, _, _ = self.solve(x)
        f, pitch, roll, h, eta = self.unpack(x)
        bsz = x.shape[0]
        r = np.concatenate((r_al.reshape(bsz, -1), r_pe.reshape(bsz, -1), self._priors(f, pitch, roll, h, eta)), axis=1)
        return np.nan_to_num(r, nan=1e6, posinf=1e6, neginf=-1e6)  # the optimiser needs finite residuals

    def fun(self, x: np.ndarray) -> np.ndarray:
        return self.residuals(x[None, :])[0]

    def jac(self, x: np.ndarray) -> np.ndarray:
        """Central-difference Jacobian; all perturbed parameter sets are evaluated in one vectorised call."""
        n = self.n_par
        step = 1e-6 * np.maximum(1.0, np.abs(x))
        xs = np.repeat(x[None, :], 2 * n, axis=0)
        idx = np.arange(n)
        xs[idx, idx] += step
        xs[n + idx, idx] -= step
        r = self.residuals(xs)
        return ((r[:n] - r[n:]) / (2.0 * step[:, None])).T


def _grid_start(prob: _Problem) -> np.ndarray:
    """Starting point from a scale-free grid search over (field of view, pitch); see the module docstring."""
    d, pri = prob.d, prob.pri
    rows = np.arange(d.n)
    foot = d.obs[rows, d.low]  # [N, 2]
    head = d.obs[rows, _HEAD]
    c_f, c_t = d.c[rows, d.low], d.c[rows, _HEAD]
    sig = np.sqrt(d.sig_px[rows, d.low] ** 2 + d.sig_px[rows, _HEAD] ** 2 + (0.01 * d.size_px) ** 2)
    if prob.lf_known is not None:
        lf_grid = np.array([prob.lf_known])
    else:
        hf = np.radians(np.arange(pri.hfov_bounds_deg[0], pri.hfov_bounds_deg[1] + 1e-9, 5.0))
        lf_grid = np.log(0.5 / np.tan(0.5 * hf))
    pitch_grid = np.radians(np.arange(pri.pitch_bounds_deg[0], pri.pitch_bounds_deg[1] + 1e-9, 2.5))
    lf, pitch = (g.reshape(-1) for g in np.meshgrid(lf_grid, pitch_grid, indexing="ij"))
    f = (d.width * np.exp(lf))[:, None]  # [G, 1]
    yy, yz = -np.cos(pitch)[:, None], -np.sin(pitch)[:, None]
    fx, fy, hx, hy = foot[:, 0] / f, foot[:, 1] / f, head[:, 0] / f, head[:, 1] / f  # [G, N]
    n = -(yy * fy + yz)
    ca, cb = hx * yz, hy * yz - yy
    den = ca * ca + cb * cb
    lam = ((fx - hx) * ca + (fy - hy) * cb) / den
    with np.errstate(divide="ignore", invalid="ignore"):
        eta_rel = lam / n  # (c_t - c_f) H / (h - c_f H)
        eta = eta_rel / ((c_t - c_f) + c_f * eta_rel)  # H / h
        lean = f * ((fx - hx) * cb - (fy - hy) * ca) / np.sqrt(den)
    valid = (n > 1e-3) & (lam > 0.0) & np.isfinite(eta) & (eta > 0.15) & (eta < 5.0)
    eta = np.where(valid, eta, np.nan)
    cap = 9.0
    cost = np.where(valid, np.minimum((lean / sig) ** 2, cap), 2.0 * cap).sum(axis=1)
    log_eta_p = np.full((f.shape[0], prob.n_person), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices are expected for impossible cameras
        for p in range(prob.n_person):
            sel = d.person == p
            med = np.nanmedian(eta[:, sel], axis=1, keepdims=True)  # [G, 1]
            dev = d.size_px[sel] * (c_t[sel] - c_f[sel]) * (eta[:, sel] / med - 1.0)
            cost += np.where(np.isfinite(dev), np.minimum((dev / sig[sel]) ** 2, cap), 0.0).sum(axis=1)
            log_eta_p[:, p] = np.log(med[:, 0])
        # statures (known, or the prior) tie the persons together: log(eta_p) - log(H_p) = -log(h) for all of them
        stature = np.where(np.isfinite(d.known_stature), d.known_stature, pri.stature_m)
        tol = np.where(np.isfinite(d.known_stature), 0.01, pri.stature_sigma_m / pri.stature_m)
        neg_log_h = log_eta_p - np.log(stature)  # [G, P]
        centre = -math.log(prob.h_known) if prob.h_known is not None else np.nanmedian(neg_log_h, axis=1, keepdims=True)
        spread = np.minimum(((neg_log_h - centre) / tol) ** 2, cap)
        cost += np.where(np.isfinite(spread), spread, cap).sum(axis=1)
    hfov = 2.0 * np.arctan(0.5 / np.exp(lf))
    cost += ((hfov - math.radians(pri.hfov_deg)) / math.radians(pri.hfov_sigma_deg)) ** 2
    cost += ((pitch - math.radians(pri.pitch_deg)) / math.radians(pri.pitch_sigma_deg)) ** 2
    g = int(np.argmin(cost))
    x0 = np.zeros(prob.n_par)
    if prob.i_lf is not None:
        x0[prob.i_lf] = lf[g]
    x0[prob.i_pitch] = pitch[g]
    le = np.where(np.isfinite(log_eta_p[g]), log_eta_p[g], math.log(pri.stature_m / pri.height_m))
    if prob.i_lh is not None:
        nl = neg_log_h[g]
        x0[prob.i_lh] = -float(np.nanmedian(nl)) if np.isfinite(nl).any() else math.log(pri.height_m)
    for p, i in enumerate(prob.i_e):
        if i is not None:
            x0[i] = le[p]
    eps = 1e-6
    return np.clip(x0, prob.lower + eps, prob.upper - eps)


# --------------------------------------------------------------------------------------------------------------------
# Public estimator
# --------------------------------------------------------------------------------------------------------------------
def _fallback(
    image_size: tuple[int, int], pri: CalibrationPriors, known_height: float | None, known_hfov: float | None,
    n_samples: int, n_used: int, message: str, head_sources: Sequence[str], scale_source: ScaleSource,
) -> tuple[CameraModel, CalibrationDiagnostics]:
    width, height = int(image_size[0]), int(image_size[1])
    hfov = pri.hfov_deg if known_hfov is None else known_hfov
    cam = CameraModel.from_fov(width, height, hfov, pri.height_m if known_height is None else known_height, pri.pitch_deg)
    diag = CalibrationDiagnostics(
        success=False, message=message, identifiable=False, warnings=[message], scale_source=scale_source,
        scale_assumed=scale_source == "assumed_stature", n_samples=n_samples, n_used=n_used, n_inliers=0, n_persons=0,
        rms_px=math.nan, rms_px_all=math.nan, noise_scale=math.nan, hfov_deg=hfov, pitch_deg=pri.pitch_deg,
        roll_deg=0.0, height_m=cam.height_m, f_px=cam.f, sigma_hfov_deg=math.inf, sigma_pitch_deg=math.inf,
        sigma_roll_deg=math.inf, sigma_height_m=math.inf, param_names=("hfov_deg", "pitch_deg", "roll_deg", "height_m"),
        covariance=np.full((4, 4), np.nan), covariance_inflation=math.nan, condition_number=math.inf,
        information=0.0, depth_min_m=math.nan, depth_max_m=math.nan,
        depth_ratio=math.nan, lateral_span=math.nan, sample_weight=np.zeros(n_samples, dtype=np.float32),
        inlier=np.zeros(n_samples, dtype=bool), head_sources=tuple(head_sources),
    )
    _LOG.warning("camera calibration not possible: %s", message)
    return cam, diag


def estimate_camera(
    samples: Sequence[CalibrationSample],
    image_size: tuple[int, int],
    known_height_m: float | None = None,
    known_hfov_deg: float | None = None,
    known_stature_m: float | None = None,
    priors: CalibrationPriors | None = None,
    *,
    estimate_roll: bool = False,
    robust: bool = True,
) -> tuple[CameraModel, CalibrationDiagnostics]:
    """Estimate focal length, pitch and lens height (optionally roll) from upright standing people.

    Parameters
    ----------
    samples:
        Standing people, ideally the same person at several distances and different people at different places.
        Samples without a head point or without a foot point are ignored.
    image_size:
        ``(width, height)`` of the image the pixel coordinates refer to. The principal point is its centre.
    known_height_m:
        Tape-measured height of the lens above the floor. Fixes the metric scale.
    known_hfov_deg:
        Horizontal field of view from the data sheet. Removes the focal length from the unknowns; it does *not* fix
        the metric scale.
    known_stature_m:
        Stature of the reference person, i.e. of the person of the first usable sample (all samples with that
        ``person_id``). Fixes the metric scale. Per-sample ``CalibrationSample.stature_m`` does the same for any
        person and takes precedence.
    priors:
        Weak priors, bounds and model uncertainties (:class:`CalibrationPriors`).
    estimate_roll:
        Also estimate the roll of the camera about its optical axis (default: assume 0).
    robust:
        Use the Cauchy loss (default). ``False`` gives plain weighted least squares.

    Returns
    -------
    (CameraModel, CalibrationDiagnostics)
        The camera is marked ``calibrated`` only when the fit succeeded *and* the data determine it
        (``diagnostics.identifiable``). With too little data the prior camera is returned and
        ``diagnostics.success`` is false. If no metric information is given, the scale assumes that people are
        ``priors.stature_m`` tall on average and ``diagnostics.scale_assumed`` is set.
    """
    pri = priors or CalibrationPriors()
    if known_hfov_deg is not None and not pri.hfov_bounds_deg[0] <= known_hfov_deg <= pri.hfov_bounds_deg[1]:
        raise ValueError(f"known_hfov_deg must lie within {pri.hfov_bounds_deg}")
    if known_height_m is not None and not pri.height_bounds_m[0] <= known_height_m <= pri.height_bounds_m[1]:
        raise ValueError(f"known_height_m must lie within {pri.height_bounds_m}")
    if known_stature_m is not None and not pri.stature_bounds_m[0] <= known_stature_m <= pri.stature_bounds_m[1]:
        raise ValueError(f"known_stature_m must lie within {pri.stature_bounds_m}")
    data = _prepare(samples, image_size, pri)
    if data.n and known_stature_m is not None and not math.isfinite(data.known_stature[0]):
        data.known_stature[0] = float(known_stature_m)
    have_stature = bool(np.isfinite(data.known_stature).any()) if data.n else known_stature_m is not None
    scale_source: ScaleSource = (
        "known_height" if known_height_m is not None else "known_stature" if have_stature else "assumed_stature"
    )
    if data.n < 3:
        return _fallback(image_size, pri, known_height_m, known_hfov_deg, len(samples), data.n,
                         f"need at least 3 usable samples of standing people, got {data.n}", data.head_sources,
                         scale_source)
    prob = _Problem(data, pri, known_height_m, known_hfov_deg, estimate_roll, robust)
    x = _grid_start(prob)

    def run(x_start: np.ndarray) -> LsqResult:
        # Cauchy loss on the data rows only: the prior rows stay plain Gaussian penalties.
        return least_squares(
            prob.fun, x_start, jac=prob.jac, bounds=(prob.lower, prob.upper), loss="cauchy" if robust else "linear",
            f_scale=pri.loss_scale, loss_mask=prob.is_data, x_scale="jac", xtol=1e-12, ftol=1e-12, gtol=1e-12,
            max_nfev=200,
        )

    sol = run(x)
    nfev = int(sol.nfev)
    # Re-estimate the noise level from the residuals and refit with rescaled weights. Only head and foot points are
    # consulted: they carry the camera, and their budget is mostly pixel noise (trunk points are budgeted for
    # proportions that a given set of people may or may not exhibit).
    rows = np.arange(data.n)
    primary = np.zeros_like(data.mask)
    primary[rows, data.low] = True
    primary[:, _HEAD] = True
    primary &= data.mask
    active = np.concatenate((primary.reshape(-1), primary.reshape(-1)))
    noise = 1.0
    for _ in range(2):
        r = sol.fun[: prob.n_data]  # residuals at the solution, for the noise scale the fit was run with
        dof = max(int(active.sum()) - 2 * data.n - prob.n_par, 1)
        mad = 1.4826 * float(np.median(np.abs(r[active]))) * math.sqrt(active.sum() / dof)
        factor = min(max(mad, 0.2 / max(prob.noise_scale, 1e-9)), 20.0)
        if 0.8 < factor < 1.25:
            break
        noise = prob.noise_scale * factor
        prob.set_noise_scale(noise)
        sol = run(np.clip(sol.x, prob.lower + 1e-9, prob.upper - 1e-9))
        nfev += int(sol.nfev)
    noise = prob.noise_scale
    xb = sol.x[None, :]
    f_a, pitch_a, roll_a, h_a, eta_a = prob.unpack(xb)
    f, pitch, roll, h = float(f_a[0]), float(pitch_a[0]), float(roll_a[0]), float(h_a[0])
    statures = eta_a[0] * h
    r_al, r_pe, a_px, b_px, n_hor = (v[0] for v in prob.solve(xb))

    # ---- residual statistics in pixels, robust weights and inliers
    with np.errstate(divide="ignore", invalid="ignore"):
        px_al = np.where(data.mask, r_al / prob.w_al, 0.0)
        px_pe = np.where(data.mask, r_pe / prob.w_pe, 0.0)
    c2 = pri.loss_scale**2
    w_res = np.stack((1.0 / (1.0 + r_al**2 / c2), 1.0 / (1.0 + r_pe**2 / c2)), axis=-1) if robust else np.ones(r_al.shape + (2,))
    cnt = np.maximum(data.mask.sum(axis=1), 1)
    sample_w = (w_res.mean(axis=-1) * data.mask).sum(axis=1) / cnt
    worst = np.max(np.where(data.mask, np.maximum(np.abs(r_al), np.abs(r_pe)), 0.0), axis=1)
    inl = worst <= 3.0 * pri.loss_scale
    sq = px_al**2 + px_pe**2
    sel = primary & inl[:, None]
    rms = math.sqrt(float(sq[sel].sum()) / max(2 * int(sel.sum()), 1)) if sel.any() else math.nan
    rms_all = math.sqrt(float(sq[data.mask].sum()) / max(2 * int(data.mask.sum()), 1))

    # ---- depth span of the inlier samples (horizontal distance of the floor points from the lens)
    z_g = h / np.maximum(n_hor, 1e-4)
    dist = np.sqrt(np.maximum(z_g**2 * (1.0 + (a_px / f) ** 2 + (b_px / f) ** 2) - h * h, 0.0))
    use = inl if inl.sum() >= 2 else np.ones(data.n, dtype=bool)
    d_min, d_max = float(dist[use].min()), float(dist[use].max())
    depth_ratio = d_max / max(d_min, 1e-6)
    lateral = float(np.ptp(a_px[use])) / data.width
    # Only samples that share the unknown stature-to-height ratio separate focal length from pitch: those of one
    # person, or of all persons whose stature is given (they share the single unknown lens height).
    group = np.where(np.isfinite(data.known_stature)[data.person], -1, data.person)
    person_ratio = 1.0
    for g in np.unique(group[use]):
        span = dist[use & (group == g)]
        if span.size >= 2:
            person_ratio = max(person_ratio, float(span.max()) / max(float(span.min()), 1e-6))

    # ---- covariance and conditioning (the solver returns residuals and Jacobian at its solution)
    jac = sol.jac
    res = sol.fun
    w_row = np.ones(res.size)
    if robust:
        w_row[: prob.n_data] = 1.0 / (1.0 + res[: prob.n_data] ** 2 / c2)
    jw = jac * np.sqrt(w_row)[:, None]
    try:
        cov_x = np.linalg.inv(jw.T @ jw)
    except np.linalg.LinAlgError:
        cov_x = np.linalg.pinv(jw.T @ jw)
    # Guard against optimism when the weights do not describe the actual scatter: cluster-robust ("sandwich")
    # covariance with one cluster per sample, B (sum_i s_i s_i^T + priors) B with s_i the score of sample i. Where it
    # exceeds the model covariance, the model covariance is inflated by the largest variance ratio.
    score = jac[: prob.n_data] * (w_row[: prob.n_data] * res[: prob.n_data])[:, None]
    per_sample = np.zeros((data.n, prob.n_par))
    np.add.at(per_sample, np.tile(np.repeat(np.arange(data.n), _K), 2), score)
    jp = jac[prob.n_data:]
    meat = per_sample.T @ per_sample * (data.n / max(data.n - 1, 1)) + jp.T @ jp
    var_model = np.diag(cov_x)
    var_sandwich = np.diag(cov_x @ meat @ cov_x)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(var_model > 0.0, var_sandwich / var_model, 1.0)
    inflation = float(min(max(np.nanmax(ratio), 1.0), 100.0))
    cov_x = cov_x * inflation
    # Conditioning of the data alone. Columns are scaled by the prior sigma of their parameter, so a singular value
    # is the number of prior sigmas by which the data constrain that direction: comparable across parameters, and
    # small exactly when the result would lean on the prior. (The height column is pure gauge without a stature.)
    data_cols = [i for i in range(prob.n_par) if i != prob.i_lh or have_stature]
    sv = np.linalg.svd(jw[: prob.n_data][:, data_cols] * prob.prior_sigma()[data_cols], compute_uv=False)
    cond = float(sv[0] / sv[-1]) if sv[-1] > 0.0 else math.inf
    information = float(sv[-1])
    # transform to (hfov_deg, pitch_deg, roll_deg, height_m, stature_p ...)
    names = ["hfov_deg", "pitch_deg", "roll_deg", "height_m"] + [f"stature_{pid}" for pid in data.person_ids]
    t = np.zeros((len(names), prob.n_par))
    hfov = 2.0 * math.atan(0.5 * data.width / f)
    deg = 180.0 / math.pi
    if prob.i_lf is not None:
        t[0, prob.i_lf] = -math.sin(hfov) * deg
    t[1, prob.i_pitch] = deg
    if prob.i_roll is not None:
        t[2, prob.i_roll] = deg
    if prob.i_lh is not None:
        t[3, prob.i_lh] = h
    for p, i in enumerate(prob.i_e):
        if i is not None:
            t[4 + p, i] = statures[p]
            if prob.i_lh is not None:
                t[4 + p, prob.i_lh] = statures[p]
    cov = t @ cov_x @ t.T
    sig = np.sqrt(np.maximum(np.diag(cov), 0.0))

    # ---- verdict
    warnings: list[str] = []
    identifiable = True
    # One depth leaves a one-parameter family of cameras (module docstring) unless metric knowledge removes it: a known
    # field of view fixes f, a known lens height together with a known stature fixes eta = H / h. Then a short depth
    # span is no reason to reject the result by itself; the conditioning and sigma checks below decide.
    lifted_by = (
        "the given field of view" if known_hfov_deg is not None
        else "the given lens height and stature" if known_height_m is not None and have_stature
        else None
    )
    if depth_ratio < pri.min_depth_ratio:
        if lifted_by is None:
            identifiable = False
            warnings.append(
                f"samples span too little depth (farthest / nearest = {depth_ratio:.2f}, need >= "
                f"{pri.min_depth_ratio:.2f}): focal length, pitch and height cannot be separated; let people stand at "
                "clearly different distances"
            )
        else:
            warnings.append(
                f"samples span little depth (farthest / nearest = {depth_ratio:.2f}): the result rests on {lifted_by}"
            )
    elif person_ratio < pri.min_depth_ratio and lifted_by is None:
        identifiable = False
        warnings.append(
            f"no person was seen at clearly different distances (largest farthest / nearest ratio of one person = "
            f"{person_ratio:.2f}, need >= {pri.min_depth_ratio:.2f}): a person of unknown stature separates focal "
            "length, pitch and height only across their own distances; let one person stand at several distances, or "
            "enter the visitors' statures or the field of view"
        )
    if cond > pri.max_condition:
        identifiable = False
        warnings.append(f"ill-conditioned: condition number of the data Jacobian is {cond:.3g}")
    if int(inl.sum()) < 3:
        identifiable = False
        warnings.append(f"only {int(inl.sum())} inlier samples")
    if known_hfov_deg is None and sig[0] > pri.max_sigma_hfov_deg:
        identifiable = False
        warnings.append(
            f"field of view is not determined by the samples (1-sigma {sig[0]:.1f} deg). Typical causes: all samples "
            "at one depth, or a (nearly) level camera, in whose image standing people do not lean and therefore carry "
            "no information about the focal length. Enter the field of view of the lens or add samples"
        )
    elif known_hfov_deg is None and sig[0] > 0.5 * pri.max_sigma_hfov_deg:
        warnings.append(f"field of view is poorly constrained (1-sigma {sig[0]:.1f} deg)")
    if sig[1] > pri.max_sigma_pitch_deg:
        identifiable = False
        warnings.append(f"pitch is not determined by the samples (1-sigma {sig[1]:.1f} deg)")
    elif sig[1] > 0.5 * pri.max_sigma_pitch_deg:
        warnings.append(f"pitch is poorly constrained (1-sigma {sig[1]:.1f} deg)")
    at_bound = [prob.names[i] for i in range(prob.n_par) if min(sol.x[i] - prob.lower[i], prob.upper[i] - sol.x[i]) < 1e-5]
    if at_bound:
        warnings.append("parameters at their bounds: " + ", ".join(at_bound))
    if noise > pri.max_noise_scale:
        warnings.append(
            f"the residuals are {noise:.1f} times the expected landmark noise: the samples are not explained well ("
            + ("a rolled camera - estimate the roll -, " if not estimate_roll else "")
            + "a wrong image size or orientation, lens distortion, or people who did not stand upright)"
        )
    if scale_source == "assumed_stature":
        warnings.append(
            f"absolute scale assumed: no lens height and no stature given, people taken to be {pri.stature_m:.2f} m on average"
        )
    success = bool(sol.success) and math.isfinite(rms_all)
    camera = CameraModel(
        width=data.width, height=data.height, f=f, cx=0.5 * data.width, cy=0.5 * data.height, height_m=h, pitch=pitch,
        roll=roll, calibrated=success and identifiable,
    )
    n_in = len(samples)
    weight_full = np.zeros(n_in, dtype=np.float32)
    weight_full[data.index] = sample_w
    inlier_full = np.zeros(n_in, dtype=bool)
    inlier_full[data.index] = inl
    diag = CalibrationDiagnostics(
        success=success, message=str(sol.message), identifiable=identifiable, warnings=warnings,
        scale_source=scale_source, scale_assumed=scale_source == "assumed_stature", n_samples=n_in, n_used=data.n,
        n_inliers=int(inl.sum()), n_persons=prob.n_person, rms_px=rms, rms_px_all=rms_all, noise_scale=float(noise),
        hfov_deg=math.degrees(hfov), pitch_deg=math.degrees(pitch), roll_deg=math.degrees(roll), height_m=h, f_px=f,
        sigma_hfov_deg=float(sig[0]), sigma_pitch_deg=float(sig[1]), sigma_roll_deg=float(sig[2]),
        sigma_height_m=float(sig[3]), param_names=tuple(names), covariance=cov, covariance_inflation=inflation,
        condition_number=cond, information=information,
        depth_min_m=d_min, depth_max_m=d_max, depth_ratio=depth_ratio, lateral_span=lateral,
        statures_m={pid: float(statures[p]) for p, pid in enumerate(data.person_ids)}, sample_weight=weight_full,
        inlier=inlier_full, head_sources=tuple(data.head_sources), cost=float(sol.cost), nfev=nfev,
        person_depth_ratio=person_ratio,
    )
    for w in warnings:
        _LOG.info("camera calibration: %s", w)
    return camera, diag


# --------------------------------------------------------------------------------------------------------------------
# Accumulating samples over time and visitors
# --------------------------------------------------------------------------------------------------------------------
@dataclass(slots=True)
class CalibrationCoverage:
    """How well the accumulated samples cover the image."""

    n_samples: int
    n_persons: int
    #: largest / smallest apparent size among the samples of one person (persons of known stature together, sizes
    #: divided by it): a scale-free proxy of the depth span that separates focal length from pitch
    size_ratio: float
    lateral_span: float  #: horizontal spread of the foot points as a fraction of the image width
    depth_bins: int  #: number of distinct apparent-size bins that hold a sample
    ready: bool


class CalibrationAccumulator:
    """Collects well-spread samples of upright standing people over time and across visitors.

    Offer every observation of every tracked person (:meth:`offer`). A sample is kept when the person stands upright
    (:func:`is_upright_standing`), stands still (the body moved less than ``max_speed`` body lengths per second since
    the previous offer of the same person) and adds coverage: the image is divided into cells of apparent size (a
    scale-free proxy of depth, ``size_step`` per cell) times lateral position (``lateral_bins`` columns); every
    (person, cell) keeps its best sample only. When the store is full, the most crowded size bin gives up its worst
    sample, so the store converges to an even spread over depth.

    Different visitors may be mixed freely: :func:`estimate_camera` solves one stature per ``person_id``. Readiness
    asks for one person (or the persons of known stature together) seen at clearly different sizes, because only
    samples that share one unknown stature separate focal length from pitch.
    """

    def __init__(
        self,
        image_size: tuple[int, int],
        *,
        max_samples: int = 48,
        min_samples: int = 6,
        min_size_ratio: float = 1.3,
        size_step: float = 0.07,
        lateral_bins: int = 5,
        min_conf: float = 0.5,
        max_speed: float = 0.25,
        min_interval_s: float = 0.2,
        priors: CalibrationPriors | None = None,
    ) -> None:
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.max_samples = int(max_samples)
        self.min_samples = int(min_samples)
        self.min_size_ratio = float(min_size_ratio)
        self.size_step = float(size_step)
        self.lateral_bins = int(lateral_bins)
        self.min_conf = float(min_conf)
        self.max_speed = float(max_speed)
        self.min_interval_s = float(min_interval_s)
        self.priors = priors or CalibrationPriors()
        self._store: dict[tuple[int, int, int], tuple[float, int, float, CalibrationSample]] = {}
        #: (centre, apparent size, foot u) of every stored sample, so that coverage() need not prepare them again
        self._geom: dict[tuple[int, int, int], tuple[np.ndarray, float, float]] = {}
        self._last: dict[int, tuple[float, np.ndarray, float]] = {}  # person -> (time, centre, size)
        self._serial = 0

    # ------------------------------------------------------------------ feeding
    def offer(self, obs: Observation, person_id: int = 0, t_s: float | None = None, stature_m: float | None = None) -> bool:
        """Consider one observation of a tracked person; returns True if it was stored as a calibration sample."""
        t = obs.t_capture_ns * 1e-9 if t_s is None else float(t_s)
        if not is_upright_standing(obs, min_conf=self.min_conf):
            self._last.pop(int(person_id), None)
            return False
        sample = CalibrationSample.from_observation(obs, person_id, t, stature_m)
        geom = self._geometry(sample)
        if geom is None:
            return False
        centre, size, _ = geom
        prev = self._last.get(int(person_id))
        self._last[int(person_id)] = (t, centre, size)
        if prev is None:
            return False  # stillness needs two looks
        dt = t - prev[0]
        if dt <= 0.0 or dt > 2.0:
            return False
        speed = float(np.linalg.norm(centre - prev[1])) / size / dt + abs(math.log(size / prev[2])) / dt
        if speed > self.max_speed:
            return False
        return self._insert(sample, geom, quality=float(np.min(sample.conf[sample.conf > 0.0])) * (1.0 - speed / self.max_speed))

    def add(self, sample: CalibrationSample) -> bool:
        """Store a sample that is already known to show an upright, still person (e.g. from a guided wizard)."""
        geom = self._geometry(sample)
        if geom is None:
            return False
        valid = sample.conf[sample.conf > 0.0]
        return self._insert(sample, geom, quality=float(valid.min()) if valid.size else 0.0)

    def _geometry(self, sample: CalibrationSample) -> tuple[np.ndarray, float, float] | None:
        data = _prepare([sample], self.image_size, self.priors)
        if data.n != 1:
            return None
        foot = data.obs[0, data.low[0]] + np.array([0.5 * self.image_size[0], 0.5 * self.image_size[1]])
        head = data.obs[0, _HEAD] + np.array([0.5 * self.image_size[0], 0.5 * self.image_size[1]])
        return 0.5 * (foot + head), float(data.size_px[0]), float(foot[0])

    def _insert(self, sample: CalibrationSample, geom: tuple[np.ndarray, float, float], quality: float) -> bool:
        _, size, foot_u = geom
        size_bin = int(math.floor(math.log(size) / self.size_step))
        lat_bin = min(max(int(foot_u / self.image_size[0] * self.lateral_bins), 0), self.lateral_bins - 1)
        key = (int(sample.person_id), size_bin, lat_bin)
        held = self._store.get(key)
        # a cell is only overwritten by a clearly later and better sample (no churn while a person stands still)
        if held is not None and (quality <= held[0] or sample.t_s - held[2] < self.min_interval_s):
            return False
        self._serial += 1
        self._store[key] = (quality, self._serial, sample.t_s, sample)
        self._geom[key] = geom
        while len(self._store) > self.max_samples:
            self._evict()
        return key in self._store

    def _evict(self) -> None:
        counts: dict[int, int] = {}
        for _, size_bin, _ in self._store:
            counts[size_bin] = counts.get(size_bin, 0) + 1
        crowded = max(counts.items(), key=lambda kv: (kv[1], -kv[0]))[0]
        victim = min((k for k in self._store if k[1] == crowded), key=lambda k: (self._store[k][0], self._store[k][1]))
        del self._store[victim]
        self._geom.pop(victim, None)

    # ------------------------------------------------------------------ reading
    def __len__(self) -> int:
        return len(self._store)

    @property
    def samples(self) -> list[CalibrationSample]:
        """The stored samples in the order they were accepted."""
        return [v[3] for v in sorted(self._store.values(), key=lambda v: v[1])]

    def coverage(self) -> CalibrationCoverage:
        """Spread of the stored samples; ``ready`` when there are enough samples and one person (or the persons of
        known stature together) spans a sufficient depth."""
        if not self._store:
            return CalibrationCoverage(0, 0, 1.0, 0.0, 0, False)
        # Apparent size is a proxy of depth only within one person (statures differ from person to person); persons
        # of known stature form one group after dividing by it. Visitors seen at one distance each do not separate
        # focal length from pitch, however different their distances (estimate_camera reports that case too).
        groups: dict[tuple[str, int], list[float]] = {}
        lats = []
        for key, v in self._store.items():
            pid = key[0]
            sample = v[3]
            geom = self._geom.get(key) or self._geometry(sample)
            if geom is None:
                continue
            st = sample.stature_m
            if st is not None and math.isfinite(st) and st > 0.0:
                groups.setdefault(("known", 0), []).append(geom[1] / st)
            else:
                groups.setdefault(("person", int(pid)), []).append(geom[1])
            lats.append(geom[2])
        ratio = max((max(g) / min(g) for g in groups.values()), default=1.0)
        span = (max(lats) - min(lats)) / self.image_size[0] if lats else 0.0
        bins = len({k[1] for k in self._store})
        persons = len({k[0] for k in self._store})
        ready = len(self._store) >= self.min_samples and ratio >= self.min_size_ratio
        return CalibrationCoverage(len(self._store), persons, float(ratio), float(span), bins, ready)

    def ready(self) -> bool:
        """True when :meth:`estimate` is worth calling."""
        return self.coverage().ready

    def progress(self) -> dict[str, int | float | bool]:
        """The ``calibration_progress`` event data (posekiosk.core.protocol.EVENT_FIELDS), plain JSON values.

        ``samples``: stored samples (accepted upright, still people; one per person, apparent-size bin and lateral bin,
        so a person standing still adds one); ``needed``: samples required (``min_samples``); ``persons``: distinct
        people among them; ``size_ratio``: largest / smallest apparent size of one person (persons of known stature
        together), the scale-free proxy of the depth spread; ``target_ratio``: the ratio required
        (``min_size_ratio``); ``lateral_span``: horizontal spread of the foot points as a fraction of the image width;
        ``depth_bins``: distinct apparent-size bins; ``ready``: ``samples >= needed`` and ``size_ratio >=
        target_ratio`` (the same rule as :meth:`ready`).
        """
        cov = self.coverage()
        return {
            "samples": int(cov.n_samples), "needed": int(self.min_samples), "persons": int(cov.n_persons),
            "size_ratio": round(float(cov.size_ratio), 3), "target_ratio": float(self.min_size_ratio),
            "lateral_span": round(float(cov.lateral_span), 3), "depth_bins": int(cov.depth_bins),
            "ready": bool(cov.ready),
        }

    def clear(self) -> None:
        """Drop all samples and the per-person motion memory."""
        self._store.clear()
        self._geom.clear()
        self._last.clear()

    def estimate(
        self,
        known_height_m: float | None = None,
        known_hfov_deg: float | None = None,
        known_stature_m: float | None = None,
        *,
        estimate_roll: bool = False,
    ) -> tuple[CameraModel, CalibrationDiagnostics]:
        """Run :func:`estimate_camera` on the stored samples."""
        return estimate_camera(self.samples, self.image_size, known_height_m, known_hfov_deg, known_stature_m,
                               self.priors, estimate_roll=estimate_roll)


__all__ = [
    "CALIB_LANDMARKS", "CalibrationSample", "CalibrationPriors", "CalibrationDiagnostics", "CalibrationCoverage",
    "CalibrationAccumulator", "UprightReport", "upright_report", "is_upright_standing", "estimate_camera",
]
