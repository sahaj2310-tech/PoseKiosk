"""Where a person stands: floor-plane localisation, camera depth and stature from one calibrated RGB camera.

All geometry follows docs/ARCHITECTURE.md section 4 (world W: origin on the floor below the lens, +Y up, visitors at
negative Z; camera centre ``C = (0, h, 0)``). The *root* of a person is the floor point below the pelvis centre.

Maths in brief
==============

**Body-plane (gnomonic) coordinates.** Let ``n`` be the horizontal unit vector from the camera's floor point toward
the person (the horizontal part of the pelvis ray), ``e = n x Y`` the horizontal direction to its right-hand side as
seen from the camera, and ``r`` the world ray of a pixel. Define::

    a = (r . e) / (r . n)        b = (r . Y) / (r . n)

A point seen under ``(a, b)`` that lies on the vertical plane ``P . n = rho`` (the "body plane" at range ``rho``) is
``P = C + rho (n + a e + b Y)``: its lateral offset is ``rho a`` and its height ``h + rho b`` (``-b`` is the tangent
of the depression angle). The body plane is the fronto-parallel plane of an upright person for a *pitched* camera,
which is why everything below is written in ``(a, b)`` rather than in pixels: camera pitch and roll enter exactly
through the rays, with no small-angle or weak-perspective approximation. By construction the pelvis has ``a = 0``, so
the root is ``rho n``: its bearing is measured directly by the pelvis pixel and only the range ``rho`` is estimated.

**(1) Range from the feet.** A landmark at known height ``y0`` above the floor lies at range::

    rho = (y0 - h) / b                       sigma_rho = |rho / b| sigma_b  (+)  rho / |h - y0| sigma_y0

Heels and toes are taken at floor height, ankles at their nominal height for the person's scale. The landmarks of
one foot are fitted with the rigid foot template of the canonical skeleton (weighted 2-D Procrustes on the floor),
which yields the floor point below the ankle and the heading of the foot from any subset of its landmarks. Which
feet carry the body is decided by comparing three hypotheses - both feet, only the foot nearer to the camera, only
the farther foot - with a cost made of

* a stagger term ``min((d_rho / sigma_st)^2, c_st)`` for *both* (a natural stance has both feet at a similar range),
* a size term for *both*: the template fit also yields the apparent size of each foot on the floor, which is the true
  size for a foot that stands on it and ``h / (h - y)`` times larger for a foot lifted by ``y``; two grounded feet
  must therefore have equal apparent sizes (tested on the log ratio, with a dead zone so that noise cannot flip the
  state, and free of footwear and anthropometric bias because the two feet of one person are compared),
* constant penalties for one-leg stances (the farther foot lifted is common, the nearer foot lifted and held in front
  is rare),
* a reach term: with a foot on the floor its ankle is a known 3-D point, and the knee - which lies on its own pixel
  ray - must be reachable from it; if the ray passes farther from the ankle than the shin is long, the foot cannot be
  where the hypothesis puts it (this never rejects the true configuration),
* agreement of the implied body range with the independent scale-based range (2) and, when a caller supplies them,
  with the previous range and the previous support state (hysteresis).

A lifted foot back-projects onto the floor *beyond* its true position (for a camera above it), i.e. it appears higher
than the floor at the body's range by ``(h - y_ankle)(1 - rho_body / rho_foot)``; this apparent lift is reported per
foot. The *support centre* of a hypothesis is the midpoint of the grounded ankles. For a single support the pelvis
is displaced from the ankle by a fraction ``single_support_shift`` of the hip half-width along the lateral axis of the
foot (0 = pelvis balanced over the foot, 1 = the canonical skeleton with a vertical leg; the default 0.5 halves the
worst-case error of either extreme).

**(2) Range from body scale.** A segment of true length ``l`` whose end points are seen under ``g_i = (a_i, b_i)`` and
``g_j`` and which lies in the body plane satisfies ``l = rho |g_j - g_i|``, hence::

    rho_s = l_s / |g_j - g_i|

This is exact for the trunk, thighs and shins of an upright person, for the shoulder line of a person facing the
camera and for pelvis-to-head when standing straight. A segment tilted out of the body plane by ``tau`` (lower end
toward the camera) and seen under depression ``phi`` appears scaled by ``cos(tau - phi) / cos(phi)``, i.e.
``1 + tau tan(phi)`` to first order: it can look shorter (foreshortening) or - for a camera above - longer, so a
tilted segment may err in either direction, and the more so the more steeply it is viewed. Each candidate therefore
carries the variance ``(sigma_px-term)^2 + prop^2 + (tilt_sigma tan(phi))^2`` and the candidates are combined by a
robust location estimate: weighted median, refined by a redescending (Gaussian-kernel) weighted mean. Segments near
lens height dominate, steeply viewed legs count little. The reported uncertainty adds the common scale uncertainty
of the person (anthropometric prior) and the weighted median absolute deviation of the candidates, so a body whose
segments disagree is reported as an unreliable ruler.

**(3) Fusion.** The feet measure the support centre, the scale cue measures the pelvis directly. They are linked by
``rho_pelvis = rho_support + delta`` with ``delta ~ N(0, sigma_d^2)``: ``sigma_d`` is small for an upright person
and grows with the *posture drop* - how far pelvis and shoulders are below their standing heights when placed at the
support range (squat, forward fold, lunge: the hips may move well behind the feet). If the two ranges agree within
their uncertainties (including ``sigma_d``) they are averaged with inverse-variance weights (``fused``): feet dominate
while upright, body scale takes over as the posture drops. If the feet appear clearly beyond the body they are not on
the floor and the scale range is used; if the body appears clearly beyond the feet the feet are kept at reduced
quality. Quality in ``[0, 1]``: ``conf * agree / (1 + (sigma_rho / (rho * q_ref))^2)``.

**Stature.** With the root known, the head-top ray meets the body plane at height ``h + rho b_head``. If the model
has no head-top, the ear midpoint, eye midpoint or nose is used with the offset of the canonical skeleton (documented
in :func:`estimate_stature`). Uncertainty: ``sigma^2 = (rho sigma_b)^2 + (b sigma_rho)^2 + sigma_model^2``; the
second term vanishes when the head is at lens height, where stature is insensitive to range errors.

The per-frame functions are stateless; :class:`PersonLocator` adds smoothing, support-state debouncing, a personal
calibration of the scale cue against the foot cue (so that it can arbitrate the support state and take over without
a jump when the feet leave the image) and a robust running stature.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from ..core.camera import CameraModel
from ..core.skeleton_def import DERIVED_PAIRS, LANDMARK_INDEX, NUM_BASE_LANDMARKS, NUM_LANDMARKS
from ..core.types import BodyScale, Observation, Pose
from ..kinematics.fk import pose_landmarks
from .filters import DebouncedBool, OneEuroFilter, RobustMax, ema_alpha

_LOG = logging.getLogger(__name__)

LocateMethod = Literal["feet", "scale", "fused", "none"]
StatureSource = Literal["head_top", "ear_mid", "eye_mid", "nose", "none"]

_L = LANDMARK_INDEX
_NB = NUM_BASE_LANDMARKS
_DA = DERIVED_PAIRS[:, 0]
_DB = DERIVED_PAIRS[:, 1]

#: Landmarks of each foot in template order: ankle, heel, big toe, small toe. Row 0 = left, row 1 = right.
_FOOT_LM = np.array(
    [[_L[f"{s}_ankle"], _L[f"{s}_heel"], _L[f"{s}_big_toe"], _L[f"{s}_small_toe"]] for s in ("l", "r")], dtype=np.intp
)
_KNEE_LM = (_L["l_knee"], _L["r_knee"])
#: Landmarks that may define the bearing of the body, best first; the first two are the pelvis itself.
_BEARING_LM = (_L["pelvis"], _L["hip_mid"], _L["shoulder_mid"], _L["neck"])
_SHOULDER_MID = _L["shoulder_mid"]
#: Scale candidates: (name, landmark i, landmark j). The last three are alternatives (pelvis to the best head point).
_CANDIDATES: tuple[tuple[str, str, str], ...] = (
    ("trunk", "hip_mid", "shoulder_mid"),
    ("l_thigh", "l_hip", "l_knee"),
    ("r_thigh", "r_hip", "r_knee"),
    ("l_shin", "l_knee", "l_ankle"),
    ("r_shin", "r_knee", "r_ankle"),
    ("shoulder_line", "r_shoulder", "l_shoulder"),
    ("pelvis_head_top", "hip_mid", "head_top"),
    ("pelvis_ear_mid", "hip_mid", "ear_mid"),
    ("pelvis_eye_mid", "hip_mid", "eye_mid"),
)
_CAND_I = np.array([_L[c[1]] for c in _CANDIDATES], dtype=np.intp)
_CAND_J = np.array([_L[c[2]] for c in _CANDIDATES], dtype=np.intp)
_N_BODY_CAND = 6  # the first six are real body segments, the rest are head alternatives
#: Typical share of each candidate in the scale consensus (trunk and pelvis-to-ear dominate, steeply viewed legs and
#: the shoulder line count little); used to re-express the scale gain until a frame has measured the actual shares.
_NOMINAL_CAND_W = np.array([1.0, 0.4, 0.4, 0.3, 0.3, 0.1, 0.0, 1.0, 0.0])
#: Statures (m) a visitor can have; a running stature outside this range was measured at a wrong range.
_STATURE_LO, _STATURE_HI = 1.0, 2.3
#: Extra relative variance per candidate: the shoulder line is only fronto-parallel when the person faces the camera.
_CAND_EXTRA_VAR = np.array([0.10**2 if c[0] == "shoulder_line" else 0.0 for c in _CANDIDATES])
#: Head points for stature, best first, with the model uncertainty (m) of their offset to the top of the head.
_HEAD_POINTS: tuple[tuple[StatureSource, int, float], ...] = (
    ("head_top", _L["head_top"], 0.005),
    ("ear_mid", _L["ear_mid"], 0.015),
    ("eye_mid", _L["eye_mid"], 0.015),
    ("nose", _L["nose"], 0.02),
)


# --------------------------------------------------------------------------------------------------------------------
# Parameters and results
# --------------------------------------------------------------------------------------------------------------------
@dataclass(slots=True)
class FloorParams:
    """Tunable constants of the localisation (lengths are fractions of stature unless stated)."""

    min_conf: float = 0.3  #: landmarks below this confidence are not used
    ankle_height_sigma: float = 0.006  #: uncertainty of the nominal ankle height (model + footwear)
    sole_height_sigma: float = 0.004  #: uncertainty of "heel/toe are at floor height"
    stagger_sigma: float = 0.10  #: natural front/back offset of two grounded feet (1 sigma)
    stagger_cap: float = 3.5  #: largest cost charged to a staggered two-foot stance
    single_cost: float = 2.0  #: prior cost of "only the nearer foot is grounded"
    front_cost: float = 5.0  #: prior cost of "only the farther foot is grounded" (nearer foot lifted in front)
    evidence_cap: float = 9.0  #: largest cost of disagreeing with one independent range cue
    reach_cap: float = 9.0  #: largest cost of an unreachable knee
    foot_size_sigma: float = 0.04  #: tolerated relative difference of the two feet's apparent sizes on the floor
    foot_size_dead_zone: float = 2.0  #: size differences below this many sigmas are free (noise must not flip the state)
    foot_size_cap: float = 4.0  #: largest cost of unequal foot sizes in a two-foot stance
    hysteresis_bonus: float = 1.0  #: cost bonus of the support state of the previous frame
    single_support_shift: float = 0.5  #: pelvis-to-support-ankle offset as a fraction of the hip half-width
    upright_offset_sigma: float = 0.015  #: sigma of the pelvis-to-support offset along the view when upright
    drop_dead_zone: float = 0.03  #: posture drop that is still regarded as upright
    drop_offset_gain: float = 0.6  #: growth of that sigma per unit of posture drop beyond the dead zone
    prop_sigma_rel: float = 0.03  #: person-to-person variation of one segment's share of stature
    tilt_sigma: float = 0.08  #: typical tilt (rad) of a nominally vertical segment out of the body plane
    scale_sigma_rel: float = 0.05  #: relative uncertainty of the person's overall scale while it is only a prior
    consensus_width: float = 2.0  #: kernel width (in sigmas) of the scale consensus
    fuse_gate: float = 3.0  #: the two cues are averaged when they agree within this many sigmas
    quality_ref: float = 0.04  #: relative range uncertainty at which the quality drops to one half
    min_range_m: float = 0.3  #: plausible horizontal range (metres)
    max_range_m: float = 15.0


_DEFAULT_PARAMS = FloorParams()


@dataclass(slots=True)
class LocatorPrior:
    """What a stateful caller knows from earlier frames or about the person (all optional)."""

    range_m: float | None = None  #: previous body range ``|root_xz|``
    range_sigma_m: float = 0.25  #: how far it may have changed since
    grounded: tuple[bool, bool] | None = None  #: previous support state (left, right)
    scale_gain: float = 1.0  #: personal correction factor of the scale-based range
    scale_sigma_rel: float | None = None  #: relative uncertainty of the person's overall size (default: ``FloorParams``)
    prop_sigma_rel: float | None = None  #: relative uncertainty of individual segment lengths (default: ``FloorParams``)


_NO_PRIOR = LocatorPrior()


@dataclass(slots=True)
class FloorEstimate:
    """Single-frame localisation of one person."""

    valid: bool
    root_w: np.ndarray  #: float32[3] floor point below the pelvis in W (Y = 0)
    pelvis_w: np.ndarray  #: float32[3] pelvis centre in W
    depth_m: float  #: camera-frame depth (along the optical axis) of the pelvis centre
    range_m: float  #: horizontal distance of the root from the camera's floor point
    sigma_m: float  #: 1-sigma uncertainty of the range
    quality: float  #: 0..1
    method: LocateMethod  #: which cue produced the range
    grounded: tuple[bool, bool]  #: (left, right) foot judged to be on the floor
    support_w: np.ndarray  #: float32[3] floor point midway between the grounded ankles (NaN without foot contact)
    foot_w: np.ndarray  #: float32[2, 3] floor point below each ankle *if that foot is on the floor* (NaN = unseen)
    foot_lift_m: np.ndarray  #: float32[2] apparent height of each ankle above its standing height at the body range
    foot_heading: np.ndarray  #: float32[2] heading of each foot on the floor (rad, body-heading convention; NaN = unknown)
    range_feet_m: float = math.nan  #: range of the pelvis implied by the feet alone
    sigma_feet_m: float = math.nan  #: its uncertainty (landmarks, heights and posture offset)
    range_scale_m: float = math.nan  #: range from body scale alone (after the prior's gain)
    sigma_scale_m: float = math.nan
    posture_drop: float = 0.0  #: how far pelvis/shoulders are below standing height, as a fraction of stature

    @property
    def distance_m(self) -> float:
        """Distance from the kiosk plane, ``-Z`` of the root (the ``PersonModel.distance_m`` convention)."""
        return float(-self.root_w[2])

    @classmethod
    def invalid(cls) -> "FloorEstimate":
        """An estimate that says "could not locate the person"."""
        nan3 = np.full(3, np.nan, dtype=np.float32)
        return cls(
            valid=False, root_w=nan3, pelvis_w=nan3.copy(), depth_m=math.nan, range_m=math.nan, sigma_m=math.inf,
            quality=0.0, method="none", grounded=(False, False), support_w=nan3.copy(),
            foot_w=np.full((2, 3), np.nan, dtype=np.float32), foot_lift_m=np.full(2, np.nan, dtype=np.float32),
            foot_heading=np.full(2, np.nan, dtype=np.float32),
        )


@dataclass(slots=True)
class StatureEstimate:
    """Single-frame stature measurement (meaningful for an upright person)."""

    valid: bool
    stature_m: float
    sigma_m: float
    source: StatureSource
    head_height_m: float = math.nan  #: height above the floor of the landmark that was used


_NO_STATURE = StatureEstimate(False, math.nan, math.inf, "none")


@dataclass(slots=True)
class PersonLocation:
    """Output of :class:`PersonLocator`: smoothed location plus the raw single-frame estimate."""

    valid: bool
    t_s: float
    root_w: np.ndarray  #: float32[3] smoothed floor point below the pelvis
    depth_m: float  #: camera-frame depth of the pelvis for the smoothed root
    range_m: float
    quality: float  #: smoothed quality in [0, 1]
    method: LocateMethod  #: method of the latest raw estimate
    grounded: tuple[bool, bool]  #: debounced support state (left, right)
    stature_m: float  #: robust running stature (NaN until measured)
    stature_sigma_m: float
    raw: FloorEstimate = field(default_factory=FloorEstimate.invalid)

    @property
    def distance_m(self) -> float:
        """Distance from the kiosk plane, ``-Z`` of the smoothed root."""
        return float(-self.root_w[2])


# --------------------------------------------------------------------------------------------------------------------
# Per-scale constants (cached)
# --------------------------------------------------------------------------------------------------------------------
@dataclass(slots=True)
class _ScaleInfo:
    stature: float
    rest: np.ndarray  # float64[NUM_LANDMARKS, 3] grounded rest-pose landmarks in metres
    foot_h: np.ndarray  # float64[2, 4] standing height of the foot landmarks
    foot_tpl: np.ndarray  # float64[2, 4, 2] (x, z) offset of the foot landmarks from the ankle, body frame
    ankle_x: np.ndarray  # float64[2] lateral offset of the ankles from the pelvis, body frame
    shin: np.ndarray  # float64[2] knee-ankle distance
    cand_len: np.ndarray  # float64[len(_CANDIDATES)]
    pelvis_h: float
    shoulder_h: float


_SCALE_CACHE: dict[bytes, _ScaleInfo] = {}
_REST_QUAT = Pose.rest().quat
_UNIT_REST = pose_landmarks(_REST_QUAT)[0].astype(np.float64)  # rest-pose landmarks for unit stature


def _scale_info(scale: BodyScale) -> _ScaleInfo:
    key = scale.joint_scale.tobytes() + scale.landmark_scale.tobytes() + np.float64(scale.stature_m).tobytes()
    info = _SCALE_CACHE.get(key)
    if info is None:
        rest = pose_landmarks(_REST_QUAT, scale)[0].astype(np.float64)
        ankles = rest[_FOOT_LM[:, 0]]
        foot = rest[_FOOT_LM]  # [2, 4, 3]
        info = _ScaleInfo(
            stature=float(scale.stature_m),
            rest=rest,
            foot_h=foot[:, :, 1].copy(),
            foot_tpl=(foot - ankles[:, None, :])[:, :, (0, 2)].copy(),
            ankle_x=(ankles[:, 0] - rest[_L["pelvis"], 0]).copy(),
            shin=np.linalg.norm(rest[list(_KNEE_LM)] - ankles, axis=1),
            cand_len=np.linalg.norm(rest[_CAND_J] - rest[_CAND_I], axis=1),
            pelvis_h=float(rest[_L["pelvis"], 1]),
            shoulder_h=float(rest[_SHOULDER_MID, 1]),
        )
        if len(_SCALE_CACHE) >= 64:
            _SCALE_CACHE.clear()
        _SCALE_CACHE[key] = info
    return info


_DEFAULT_SCALE = BodyScale.default()


# --------------------------------------------------------------------------------------------------------------------
# View of one observation in body-plane coordinates
# --------------------------------------------------------------------------------------------------------------------
class _View:
    """Rays and body-plane coordinates of all landmarks of one observation."""

    __slots__ = ("valid", "n", "e", "cam_h", "ok", "conf", "a", "b", "var_b", "var_g", "ray", "pelvis_lm", "scale_w")

    def __init__(self, obs: Observation, camera: CameraModel, min_conf: float) -> None:
        self.scale_w: np.ndarray | None = None  # share of each scale candidate in the last consensus (_scale_range)
        xy = np.array(obs.xy, dtype=np.float64)
        conf = np.array(obs.conf, dtype=np.float64)
        sig = np.array(obs.sigma_px, dtype=np.float64)
        # Derived midpoints are recomputed here so that the result does not depend on the caller having filled them.
        xy[_NB:] = 0.5 * (xy[_DA] + xy[_DB])
        conf[_NB:] = np.minimum(conf[_DA], conf[_DB])
        sig[_NB:] = 0.5 * np.sqrt(sig[_DA] ** 2 + sig[_DB] ** 2)
        ok = (conf >= min_conf) & np.isfinite(xy).all(axis=1)
        xy[~ok] = 0.0
        # Rays of every landmark and of its two one-pixel neighbours (numerical image Jacobian, any camera model).
        px = np.empty((3, NUM_LANDMARKS, 2), dtype=np.float32)
        px[:] = xy
        px[1, :, 0] += 1.0
        px[2, :, 1] += 1.0
        rays = np.asarray(camera.ray(px), dtype=np.float64)  # [3, L, 3]
        self.ok = ok
        self.conf = conf
        self.cam_h = float(camera.height_m)
        self.ray = rays[0]
        self.valid = False
        self.pelvis_lm = -1  # landmark that stands for the pelvis, if any
        n = None
        for rank, lm in enumerate(_BEARING_LM):
            if ok[lm]:
                hx, hz = float(rays[0, lm, 0]), float(rays[0, lm, 2])
                norm = math.hypot(hx, hz)
                if norm > 1e-3:
                    n = (hx / norm, hz / norm)
                    if rank < 2:
                        self.pelvis_lm = int(lm)
                    break
        if n is None:  # no trunk landmark: fall back to the mean bearing of whatever is visible of the feet
            feet = _FOOT_LM.reshape(-1)
            sel = feet[ok[feet]]
            if sel.size:
                hx, hz = float(rays[0, sel, 0].mean()), float(rays[0, sel, 2].mean())
                norm = math.hypot(hx, hz)
                if norm > 1e-3:
                    n = (hx / norm, hz / norm)
        if n is None:
            return
        nx, nz = n
        self.n = np.array([nx, 0.0, nz])
        self.e = np.array([-nz, 0.0, nx])  # n x Y
        s = rays[..., 0] * nx + rays[..., 2] * nz  # r . n
        ok &= s[0] > 1e-6
        s_safe = np.where(s > 1e-6, s, 1.0)
        a = (rays[..., 2] * nx - rays[..., 0] * nz) / s_safe  # (r . e) / (r . n)
        b = rays[..., 1] / s_safe
        self.a = a[0]
        self.b = b[0]
        var_px = sig * sig
        da2 = (a[1] - a[0]) ** 2 + (a[2] - a[0]) ** 2
        db2 = (b[1] - b[0]) ** 2 + (b[2] - b[0]) ** 2
        self.var_b = var_px * db2
        self.var_g = 0.5 * var_px * (da2 + db2)  # per-axis variance of the plane coordinates, isotropic approximation
        self.valid = True


# --------------------------------------------------------------------------------------------------------------------
# (1) feet
# --------------------------------------------------------------------------------------------------------------------
@dataclass(slots=True)
class _Foot:
    valid: bool = False
    rho: float = math.nan  # range of the floor point below the ankle, along n
    lat: float = math.nan  # its lateral coordinate, along e
    var: float = math.inf  # variance of rho
    heading_v: float = math.nan  # heading of the foot relative to the view frame (NaN = not observable)
    size: float = math.nan  # apparent size of the foot on the floor relative to the template (NaN = not observable)
    size_var: float = math.inf
    conf: float = 0.0
    reach_excess: float = 0.0  # how much farther the knee ray passes from the grounded ankle than the shin is long
    reach_sigma: float = 1.0
    ankle_h: float = 0.0
    pelvis_shift: float = 0.0  # range of the pelvis minus range of this ankle when it is the only support


def _fit_foot(view: _View, info: _ScaleInfo, side: int, p: FloorParams, length_sigma_rel: float) -> _Foot:
    """Floor point below the ankle of one foot, assuming that foot is on the floor.

    ``length_sigma_rel`` is the relative uncertainty of the person's shin length (used by the reach test).
    """
    foot = _Foot(ankle_h=float(info.foot_h[side, 0]))
    lms = _FOOT_LM[side]
    h = view.cam_h
    qx: list[float] = []
    qz: list[float] = []
    tx: list[float] = []
    tz: list[float] = []
    wts: list[float] = []
    lvar: list[float] = []
    inv_var = 0.0
    conf = 0.0
    for k in range(4):
        lm = int(lms[k])
        if not view.ok[lm]:
            continue
        y0 = float(info.foot_h[side, k])
        b = float(view.b[lm])
        if abs(b) < 1e-9:
            continue
        rho = (y0 - h) / b
        if not p.min_range_m < rho < p.max_range_m:
            continue
        sig_y = (p.ankle_height_sigma if k == 0 else p.sole_height_sigma) * info.stature
        var_px = (rho / b) ** 2 * float(view.var_b[lm])
        var = var_px + (rho / max(abs(h - y0), 1e-3) * sig_y) ** 2
        qx.append(rho * float(view.a[lm]))
        qz.append(-rho)  # view frame: x' = e, z' = -n (toward the camera)
        tx.append(float(info.foot_tpl[side, k, 0]))
        tz.append(float(info.foot_tpl[side, k, 1]))
        wts.append(float(view.conf[lm]) / var)
        lvar.append(var_px)  # the height model error moves a foot as a whole and does not change its apparent size
        inv_var += 1.0 / var
        conf = max(conf, float(view.conf[lm]))
    if not wts:
        return foot
    wsum = sum(wts)
    mqx = sum(w * v for w, v in zip(wts, qx, strict=True)) / wsum
    mqz = sum(w * v for w, v in zip(wts, qz, strict=True)) / wsum
    mtx = sum(w * v for w, v in zip(wts, tx, strict=True)) / wsum
    mtz = sum(w * v for w, v in zip(wts, tz, strict=True)) / wsum
    alpha = 0.0  # with one landmark the heading is unobservable: assume the foot points toward the camera
    var = 1.0 / inv_var
    if len(wts) >= 2:
        # Weighted 2-D Procrustes with the rotation convention of R_y: X = c x + s z, Z = -s x + c z.
        num = den = spread = spread_var = 0.0
        for w, lv, x, z, u, v in zip(wts, lvar, qx, qz, tx, tz, strict=True):
            x, z, u, v = x - mqx, z - mqz, u - mtx, v - mtz
            num += w * (x * v - z * u)
            den += w * (x * u + z * v)
            spread += w * (u * u + v * v)
            spread_var += w * w * (u * u + v * v) * lv
        if (num != 0.0 or den != 0.0) and spread > 1e-12:
            alpha = math.atan2(num, den)
            foot.heading_v = alpha
            # Best similarity scale of the template: 1 for a foot on the floor, h / (h - y) for one lifted by y.
            foot.size = math.hypot(num, den) / spread
            foot.size_var = spread_var / (spread * spread)
    else:
        var += tx[0] ** 2 + tz[0] ** 2  # the template offset of that landmark is uncertain in direction
    c, s = math.cos(alpha), math.sin(alpha)
    foot.valid = True
    foot.rho = -(mqz - (-s * mtx + c * mtz))
    foot.lat = mqx - (c * mtx + s * mtz)
    foot.var = var
    foot.conf = conf
    if math.isfinite(foot.heading_v):
        # pelvis = ankle - R(alpha) (shift * x_ankle, 0): its range differs from the ankle's by -sin(alpha) * x * shift
        foot.pelvis_shift = -s * float(info.ankle_x[side]) * p.single_support_shift
    # Reach test: the knee must lie within one shin length of the ankle of a grounded foot.
    knee = _KNEE_LM[side]
    if view.ok[knee]:
        ankle_c = foot.rho * view.n + foot.lat * view.e
        ankle_c[1] = foot.ankle_h - h  # ankle relative to the camera centre
        d = view.ray[knee]
        along = float(ankle_c @ d)
        perp = ankle_c - max(along, 0.0) * d
        shin = float(info.shin[side])
        foot.reach_excess = float(np.linalg.norm(perp)) - shin
        t = max(along, 1e-3)
        foot.reach_sigma = math.sqrt(
            length_sigma_rel**2 * shin * shin + 2.0 * t * t * float(view.var_g[knee]) + foot.var
        )
    return foot


# --------------------------------------------------------------------------------------------------------------------
# (2) scale
# --------------------------------------------------------------------------------------------------------------------
def _scale_range(
    view: _View, info: _ScaleInfo, p: FloorParams, gain: float, scale_sigma_rel: float, prop_sigma_rel: float
) -> tuple[float, float, float]:
    """Range of the body plane from apparent segment sizes: ``(rho, sigma, mean confidence)`` or ``(nan, inf, 0)``."""
    i, j = _CAND_I, _CAND_J
    dist = np.hypot(view.a[j] - view.a[i], view.b[j] - view.b[i])
    usable = view.ok[i] & view.ok[j] & (dist > 1e-6)
    # one head alternative at most: head-top, else ear midpoint, else eye midpoint
    head = np.flatnonzero(usable[_N_BODY_CAND:])
    if head.size > 1:
        usable[_N_BODY_CAND + head[1:]] = False
    if not usable.any():
        return math.nan, math.inf, 0.0
    dist = dist[usable]
    rho = info.cand_len[usable] / dist * gain
    conf = np.minimum(view.conf[i], view.conf[j])[usable]
    # Relative uncertainty of each candidate: pixel noise, proportions, and its first-order sensitivity
    # tan(phi) to a tilt out of the body plane (phi = depression of the segment as seen from the camera).
    tan_phi = -0.5 * (view.b[i] + view.b[j])[usable]
    sig = rho * np.sqrt(
        (view.var_g[i] + view.var_g[j])[usable] / (dist * dist) + prop_sigma_rel**2 + (p.tilt_sigma * tan_phi) ** 2
        + _CAND_EXTRA_VAR[usable]
    )
    keep = (rho > p.min_range_m) & (rho < p.max_range_m)
    if not keep.any():
        return math.nan, math.inf, 0.0
    rho, conf, sig = rho[keep], conf[keep], sig[keep]
    w = conf / (sig * sig)
    order = np.argsort(rho)
    cum = np.cumsum(w[order])
    est = float(rho[order][np.searchsorted(cum, 0.5 * cum[-1])])  # weighted median
    wt = w
    for _ in range(4):
        r = (rho - est) / (p.consensus_width * sig)
        wt = w * np.exp(-0.5 * r * r)
        est = float(np.sum(wt * rho) / np.sum(wt))
    shares = np.zeros(len(_CANDIDATES))
    shares[np.flatnonzero(usable)[keep]] = wt
    view.scale_w = shares
    dev = np.abs(rho - est)
    if rho.size >= 3:
        order = np.argsort(dev)
        cum = np.cumsum(w[order])
        spread = float(dev[order][np.searchsorted(cum, 0.5 * cum[-1])])  # weighted median absolute deviation
    else:
        spread = float(dev.max())
    var = 1.0 / float(np.sum(wt)) + (scale_sigma_rel * est) ** 2 + spread * spread
    return est, math.sqrt(var), float(np.sum(wt * conf) / np.sum(wt))


# --------------------------------------------------------------------------------------------------------------------
# (3) fusion
# --------------------------------------------------------------------------------------------------------------------
def _locate(
    obs: Observation, camera: CameraModel, scale: BodyScale | None, prior: LocatorPrior | None, p: FloorParams,
    view: _View | None = None,
) -> tuple[FloorEstimate, _View | None]:
    info = _scale_info(scale or _DEFAULT_SCALE)
    view = view or _View(obs, camera, p.min_conf)
    if not view.valid:
        return FloorEstimate.invalid(), None
    pr = prior or _NO_PRIOR
    scale_sigma_rel = p.scale_sigma_rel if pr.scale_sigma_rel is None else pr.scale_sigma_rel
    prop_sigma_rel = p.prop_sigma_rel if pr.prop_sigma_rel is None else pr.prop_sigma_rel
    rho_s, sig_s, conf_s = _scale_range(view, info, p, pr.scale_gain, scale_sigma_rel, prop_sigma_rel)
    have_scale = math.isfinite(rho_s)
    var_s = sig_s * sig_s
    length_sigma_rel = math.hypot(scale_sigma_rel, prop_sigma_rel)
    feet = (_fit_foot(view, info, 0, p, length_sigma_rel), _fit_foot(view, info, 1, p, length_sigma_rel))
    h = view.cam_h
    stature = info.stature

    def posture(rho: float) -> tuple[float, float]:
        """Posture drop at support range ``rho`` and the variance of the pelvis-to-support offset it implies."""
        drop = 0.0
        if view.pelvis_lm >= 0:
            drop = max(drop, (info.pelvis_h - (h + rho * float(view.b[view.pelvis_lm]))) / stature)
        if view.ok[_SHOULDER_MID]:
            drop = max(drop, (info.shoulder_h - (h + rho * float(view.b[_SHOULDER_MID]))) / stature)
        excess = max(drop - p.drop_dead_zone, 0.0)
        return drop, (p.upright_offset_sigma**2 + (p.drop_offset_gain * excess) ** 2) * stature * stature

    def evidence(rho: float, var: float) -> float:
        cost = 0.0
        if have_scale:
            cost += min((rho - rho_s) ** 2 / (var_s + var), p.evidence_cap)
        if pr.range_m is not None:
            cost += min((rho - pr.range_m) ** 2 / (pr.range_sigma_m**2 + var), p.evidence_cap)
        return cost

    def reach(foot: _Foot) -> float:
        if foot.reach_excess <= 0.0:
            return 0.0
        return min((foot.reach_excess / foot.reach_sigma) ** 2, p.reach_cap)

    def bonus(state: tuple[bool, bool]) -> float:
        return p.hysteresis_bonus if pr.grounded is not None and tuple(pr.grounded) == state else 0.0

    # ---- which feet carry the body: (cost, grounded, pelvis range, variance, confidence, drop)
    best: tuple[float, tuple[bool, bool], float, float, float, float] | None = None
    left, right = feet
    if left.valid and right.valid:
        near, far = (0, 1) if left.rho <= right.rho else (1, 0)
        fn, ff = feet[near], feet[far]
        gap = ff.rho - fn.rho
        var_gap = (p.stagger_sigma * stature) ** 2 + fn.var + ff.var
        # Two feet on the floor have the same apparent size there; a lifted one looks larger (camera above it).
        size_cost = 0.0
        if math.isfinite(fn.size) and math.isfinite(ff.size) and fn.size > 0.0 and ff.size > 0.0:
            z_size = abs(math.log(ff.size / fn.size)) / math.sqrt(p.foot_size_sigma**2 + fn.size_var + ff.size_var)
            size_cost = min(max(z_size - p.foot_size_dead_zone, 0.0) ** 2, p.foot_size_cap)
        candidates = (
            (min(gap * gap / var_gap, p.stagger_cap) + size_cost + reach(fn) + reach(ff), (True, True),
             0.5 * (fn.rho + ff.rho), 0.25 * (fn.var + ff.var), max(fn.conf, ff.conf)),
            (p.single_cost + reach(fn), (near == 0, near == 1), fn.rho + fn.pelvis_shift, fn.var, fn.conf),
            (p.front_cost + reach(ff), (far == 0, far == 1), ff.rho + ff.pelvis_shift, ff.var, ff.conf),
        )
        for cost, state, rho_h, var_h, conf_h in candidates:
            drop_h, var_d = posture(rho_h)
            cost += evidence(rho_h, var_h + var_d) - bonus(state)
            if best is None or cost < best[0]:
                best = (cost, state, rho_h, var_h + var_d, conf_h, drop_h)
    elif left.valid or right.valid:
        side = 0 if left.valid else 1
        foot = feet[side]
        rho_h = foot.rho + foot.pelvis_shift
        drop_h, var_d = posture(rho_h)
        var_h = foot.var + var_d
        # A single visible foot is taken as the support unless the knee or the body scale contradict it.
        contradicted = reach(foot) >= p.reach_cap
        if have_scale and rho_h - rho_s > p.fuse_gate * math.sqrt(var_s + var_h):
            contradicted = True
        if not contradicted:
            best = (0.0, (side == 0, side == 1), rho_h, var_h, foot.conf, drop_h)

    # ---- fuse the two cues
    grounded = (False, False)
    rho_f, var_f, drop = math.nan, math.inf, 0.0
    if best is not None:
        _, grounded, rho_f, var_f, conf_f, drop = best
        if have_scale:
            z = (rho_f - rho_s) / math.sqrt(var_f + var_s)
            if abs(z) <= p.fuse_gate:
                w_f, w_s = 1.0 / var_f, 1.0 / var_s
                rho = (w_f * rho_f + w_s * rho_s) / (w_f + w_s)
                var = 1.0 / (w_f + w_s)
                method: LocateMethod = "fused"
                conf = (w_f * conf_f + w_s * conf_s) / (w_f + w_s)
                agree = math.exp(-0.125 * max(abs(z) - 1.0, 0.0) ** 2)
            elif z < 0.0:  # the body looks clearly farther than the support allows: keep the feet, at reduced quality
                rho, var, method, conf, agree = rho_f, var_f, "feet", conf_f, 0.6
            else:  # the feet look clearly beyond the body: they are not on the floor
                rho, var, method, conf, agree = rho_s, var_s, "scale", conf_s, 0.6
                grounded = (False, False)
        else:
            rho, var, method, conf, agree = rho_f, var_f, "feet", conf_f, 1.0
    elif have_scale:
        rho, var, method, conf, agree = rho_s, var_s, "scale", conf_s, 1.0
    else:
        return FloorEstimate.invalid(), view

    sigma = math.sqrt(var)
    quality = max(0.0, min(1.0, conf * agree / (1.0 + (sigma / (rho * p.quality_ref)) ** 2)))
    root = rho * view.n
    pelvis = root.copy()
    pelvis[1] = h + rho * float(view.b[view.pelvis_lm]) if view.pelvis_lm >= 0 else info.pelvis_h
    z_c = np.asarray(camera.r_wc, dtype=np.float64)[:, 2]
    depth = float((pelvis - np.array([0.0, h, 0.0])) @ z_c)

    foot_w = np.full((2, 3), np.nan, dtype=np.float32)
    lift = np.full(2, np.nan, dtype=np.float32)
    heading = np.full(2, np.nan, dtype=np.float32)
    support = np.full(3, np.nan, dtype=np.float32)
    beta = math.atan2(-view.n[0], -view.n[2])  # rotation about Y that takes the view frame to W
    acc, count = np.zeros(3), 0
    for side in (0, 1):
        foot = feet[side]
        if foot.valid:
            fw = foot.rho * view.n + foot.lat * view.e
            foot_w[side] = fw
            lift[side] = (h - foot.ankle_h) * (1.0 - rho / foot.rho)
            if math.isfinite(foot.heading_v):
                heading[side] = math.remainder(foot.heading_v + beta, math.tau)
            if grounded[side]:
                acc += fw
                count += 1
    if count:
        support[:] = acc / count
    est = FloorEstimate(
        valid=True,
        root_w=root.astype(np.float32),
        pelvis_w=pelvis.astype(np.float32),
        depth_m=depth,
        range_m=float(rho),
        sigma_m=float(sigma),
        quality=float(quality),
        method=method,
        grounded=grounded,
        support_w=support,
        foot_w=foot_w,
        foot_lift_m=lift,
        foot_heading=heading,
        range_feet_m=float(rho_f),
        sigma_feet_m=math.sqrt(var_f) if best is not None else math.nan,
        range_scale_m=float(rho_s),
        sigma_scale_m=float(sig_s) if have_scale else math.nan,
        posture_drop=float(drop),
    )
    return est, view


def locate_person(
    obs: Observation,
    camera: CameraModel,
    scale: BodyScale | None = None,
    *,
    prior: LocatorPrior | None = None,
    params: FloorParams | None = None,
) -> FloorEstimate:
    """Locate one person on the floor from a single observation.

    Parameters
    ----------
    obs:
        Canonical landmarks of the person (derived midpoints need not be filled).
    camera:
        Calibrated camera (focal length, pitch, roll, lens height).
    scale:
        The person's body scale; ``None`` uses default proportions at 1.70 m. It sets the nominal ankle height, the
        foot template, the standing heights used for the posture drop and the segment lengths of the scale cue.
    prior:
        Optional knowledge from earlier frames or about the person (:class:`LocatorPrior`): previous range and
        support state, a personal gain of the scale cue and how well the scale is known. :class:`PersonLocator`
        supplies it; a caller that passes a personalised ``scale`` should at least set ``scale_sigma_rel``.
    params:
        Tuning constants; ``None`` uses the defaults of :class:`FloorParams`.

    Returns
    -------
    FloorEstimate
        ``valid`` is false when neither feet nor body give a range. ``method`` tells which cue was used: ``"feet"``,
        ``"scale"``, ``"fused"`` (both, inverse-variance weighted) or ``"none"``.
    """
    return _locate(obs, camera, scale, prior, params or _DEFAULT_PARAMS)[0]


# --------------------------------------------------------------------------------------------------------------------
# Stature
# --------------------------------------------------------------------------------------------------------------------
def _stature_from_plane(
    source: StatureSource, lm: int, b0: float, var_b: float, rho: float, sig_rho: float, cam_h: float,
    rest: np.ndarray, metric: bool, sigma_model: float,
) -> StatureEstimate | None:
    """Stature from one head landmark seen under vertical plane coordinate ``b0`` at body range ``rho``."""
    top = rest[_L["head_top"]]
    c_h, fwd = float(rest[lm, 1]), float(rest[lm, 2] - top[2])
    if metric:  # offsets in metres from the person's scale
        head_y = cam_h + (rho - fwd) * b0
        stature = head_y + float(top[1]) - c_h
        gain = 1.0
    else:  # offsets proportional to the unknown stature: H = (h + rho b) / (c + f b)
        denom = c_h + fwd * b0
        if denom <= 1e-6:
            return None
        stature = (cam_h + rho * b0) / denom
        head_y = c_h * stature
        gain = 1.0 / denom
        if source != "head_top":
            sigma_model *= max(stature, 0.0) / 1.7
    if not 0.3 < stature < 3.0:
        return None
    var = gain * gain * (rho * rho * var_b + b0 * b0 * sig_rho * sig_rho) + sigma_model**2
    return StatureEstimate(True, float(stature), math.sqrt(var), source, float(head_y))


def estimate_stature(
    obs: Observation,
    camera: CameraModel,
    root: np.ndarray | FloorEstimate,
    scale: BodyScale | None = None,
    *,
    root_sigma_m: float | None = None,
    min_conf: float = 0.3,
) -> StatureEstimate:
    """Stature of an upright person from the height of the head above the floor contact.

    The best available head landmark is intersected with the vertical plane through ``root`` that faces the camera:

    ========== =========================== ==================================================================
    source     canonical position          how stature follows
    ========== =========================== ==================================================================
    head_top   1.000 H on the body axis    the measured height itself
    ear_mid    0.928 H on the body axis    plus the ear-to-vertex offset
    eye_mid    0.936 H, 0.050 H forward    plus the eye-to-vertex offset; assumed to face the camera
    nose       0.915 H, 0.062 H forward    plus the nose-to-vertex offset; assumed to face the camera
    ========== =========================== ==================================================================

    With ``scale`` given, the offsets are those of that body scale in metres (head size is nearly independent of
    stature in adults, so a prior scale is adequate). With ``scale=None`` they are taken proportional to the unknown
    stature and the relation is solved in closed form: ``H = (h + rho b) / (c + f b)`` for a landmark at height
    ``c H`` and forward offset ``f H`` seen under vertical plane coordinate ``b``.

    Parameters
    ----------
    root:
        Floor point below the pelvis, ``[3]`` in W, or the :class:`FloorEstimate` it came from (then its range
        uncertainty is used unless ``root_sigma_m`` is given).
    root_sigma_m:
        1-sigma uncertainty of the root's range, for the error budget.

    The result is only meaningful while the person stands upright; any other posture lowers the head, so callers
    should aggregate with a high quantile over time (:class:`PersonLocator` does).
    """
    if isinstance(root, FloorEstimate):
        if root_sigma_m is None and math.isfinite(root.sigma_m):
            root_sigma_m = root.sigma_m
        root = root.root_w
    root = np.asarray(root, dtype=np.float64)
    sig_rho = 0.0 if root_sigma_m is None else float(root_sigma_m)
    rho = math.hypot(float(root[0]), float(root[2]))
    if not math.isfinite(rho) or rho < 1e-3:
        return _NO_STATURE
    nx, nz = float(root[0]) / rho, float(root[2]) / rho
    xy = np.array(obs.xy, dtype=np.float64)
    conf = np.array(obs.conf, dtype=np.float64)
    sig = np.array(obs.sigma_px, dtype=np.float64)
    xy[_NB:] = 0.5 * (xy[_DA] + xy[_DB])
    conf[_NB:] = np.minimum(conf[_DA], conf[_DB])
    sig[_NB:] = 0.5 * np.sqrt(sig[_DA] ** 2 + sig[_DB] ** 2)
    rest = _scale_info(scale).rest if scale is not None else _UNIT_REST
    for source, lm, sigma_model in _HEAD_POINTS:
        if conf[lm] < min_conf or not np.isfinite(xy[lm]).all():
            continue
        px = np.empty((3, 2), dtype=np.float32)
        px[:] = xy[lm]
        px[1, 0] += 1.0
        px[2, 1] += 1.0
        r = np.asarray(camera.ray(px), dtype=np.float64)
        s = r[:, 0] * nx + r[:, 2] * nz
        if s[0] <= 1e-6:
            continue
        b = r[:, 1] / np.where(s > 1e-6, s, 1.0)
        var_b = float(sig[lm]) ** 2 * float((b[1] - b[0]) ** 2 + (b[2] - b[0]) ** 2)
        st = _stature_from_plane(source, lm, float(b[0]), var_b, rho, sig_rho, float(camera.height_m), rest,
                                 scale is not None, sigma_model)
        if st is not None:
            return st
    return _NO_STATURE


def _stature_from_view(view: _View, est: FloorEstimate, scale: BodyScale | None) -> StatureEstimate:
    """Same as :func:`estimate_stature` for the view that produced ``est`` (its plane already faces the root)."""
    rest = _scale_info(scale).rest if scale is not None else _UNIT_REST
    for source, lm, sigma_model in _HEAD_POINTS:
        if view.ok[lm]:
            st = _stature_from_plane(source, lm, float(view.b[lm]), float(view.var_b[lm]), est.range_m, est.sigma_m,
                                     view.cam_h, rest, scale is not None, sigma_model)
            if st is not None:
                return st
    return _NO_STATURE


# --------------------------------------------------------------------------------------------------------------------
# Stateful locator
# --------------------------------------------------------------------------------------------------------------------
class PersonLocator:
    """Tracks where one person stands: smoothed root, debounced support state, running stature.

    Feed one observation per frame of the same track. Besides smoothing, the locator learns the ratio between the
    foot-based and the scale-based range while both feet are reliably on the floor and the person is upright, and
    applies it to the scale cue. That makes the scale cue personal (free of anthropometric prior error), so it can
    arbitrate the support state in one-leg stances and take over without a jump when the feet leave the image. The
    caller's scale usually comes from a body estimator that reads its lengths at this locator's depth; so that the two
    cannot feed back on each other, the gain is re-expressed whenever that scale changes (see :meth:`_carry_gain`), and
    when both feet are seen but judged off the floor for longer than ``hover_s`` the scale cue is recalibrated to the
    feet (nobody hovers: the scale is wrong - after a tracker identity swap it is somebody else's).

    Parameters
    ----------
    params:
        Tuning constants of the single-frame estimator.
    min_cutoff, beta:
        One-Euro parameters of the root smoothing (Hz, and Hz per metre/second).
    reset_gap_s:
        A gap between observations longer than this restarts the track state (stature and scale gain are kept).
    support_delay_s:
        Debounce time of the per-foot support state.
    stature_quantile, stature_half_life:
        The running stature is this quantile of the single-frame measurements with this forgetting half-life (in
        samples); a posture can only lower the head, so a high quantile tracks the upright value.
    stature_interval_s:
        Minimum time between two stature measurements (they are cheap but need not run every frame).
    hover_s:
        Both feet seen but judged off the floor for this long recalibrate the scale cue to the feet.
    """

    def __init__(
        self,
        params: FloorParams | None = None,
        *,
        min_cutoff: float = 1.0,
        beta: float = 3.0,
        reset_gap_s: float = 1.0,
        support_delay_s: float = 0.1,
        stature_quantile: float = 0.8,
        stature_half_life: float = 150.0,
        stature_interval_s: float = 0.09,
        hover_s: float = 1.5,
    ) -> None:
        self.params = params or FloorParams()
        self.reset_gap_s = float(reset_gap_s)
        self.stature_interval_s = float(stature_interval_s)
        self.hover_s = float(hover_s)
        self._root = OneEuroFilter((2,), min_cutoff=min_cutoff, beta=beta, vector_speed=True, conf_lo=0.02,
                                   conf_hi=0.3, reset_gap_s=reset_gap_s)
        self._support = DebouncedBool(support_delay_s, support_delay_s, shape=(2,))
        self._stature = RobustMax(1, 0.8, 2.4, quantile=stature_quantile, half_life=stature_half_life, bins=320,
                                  gate_rel=0.08, gate_min_count=15.0, gate_patience=15)
        self._xy2 = np.zeros(2, dtype=np.float32)
        self._flags = np.zeros(2, dtype=bool)
        self._gain_log = 0.0  # log of range_feet / range_scale (personal correction of the scale cue)
        self._gain_weight = 0.0
        self._gain_info: _ScaleInfo | None = None  # the scale the gain refers to
        self._cand_w = _NOMINAL_CAND_W.copy()  # share of each candidate in the last scale consensus
        self._stature_var = 0.0  # running mean of the single-frame stature variance
        self._stature_sigma = math.inf
        self._t_stature = -math.inf
        self._own_scale: BodyScale | None = None  # default proportions at the measured stature
        self._reset_track()

    def _reset_track(self) -> None:
        self._root.reset()
        self._support.reset(False)
        self._have_root = False
        self._t_prev = -math.inf
        self._pelvis_h = math.nan
        self._quality = 0.0
        self._hover_s = 0.0  # how long both feet have been seen but judged off the floor

    # ------------------------------------------------------------------ state
    def reset(self, keep_person: bool = False) -> None:
        """Forget the track; with ``keep_person`` the stature and the personal scale gain survive."""
        self._reset_track()
        if not keep_person:
            self._stature.reset()
            self._gain_log = 0.0
            self._gain_weight = 0.0
            self._gain_info = None
            self._cand_w = _NOMINAL_CAND_W.copy()
            self._stature_var = 0.0
            self._stature_sigma = math.inf
            self._t_stature = -math.inf
            self._own_scale = None

    def _scale_for(self, scale: BodyScale | None) -> BodyScale | None:
        """The caller's scale, or default proportions at the stature measured so far (once it is credible)."""
        if scale is not None:
            return scale
        if float(self._stature.count[0]) < 8.0:
            return None
        stature = round(self.stature_m, 2)  # centimetre steps keep the per-scale cache small
        if self._own_scale is None or self._own_scale.stature_m != stature:
            self._own_scale = BodyScale.default(stature)
        return self._own_scale

    @property
    def stature_m(self) -> float:
        """Robust running stature in metres (NaN until at least one valid measurement)."""
        return float(self._stature.estimate[0])

    @property
    def stature_sigma_m(self) -> float:
        """Uncertainty of the running stature: single-frame noise shrinking with evidence, plus the spread of the
        upper half of the measurements (large when the person was rarely upright), plus a 5 mm floor."""
        return self._stature_sigma

    @property
    def scale_gain(self) -> float:
        """Learned ratio between the foot-based and the scale-based range (1 until learned)."""
        return math.exp(self._gain_log)

    # ------------------------------------------------------------------ update
    def update(
        self,
        obs: Observation,
        camera: CameraModel,
        scale: BodyScale | None = None,
        t_s: float | None = None,
    ) -> PersonLocation:
        """Process one observation of the tracked person and return the smoothed location.

        ``t_s`` defaults to ``obs.t_capture_ns * 1e-9``. ``scale`` is the person's current body scale; with ``None``
        the locator uses default proportions at 1.70 m until it has measured the stature itself, then at that stature.
        """
        p = self.params
        t = obs.t_capture_ns * 1e-9 if t_s is None else float(t_s)
        dt = t - self._t_prev
        if self._have_root and abs(dt) > self.reset_gap_s:
            self._reset_track()
            dt = math.inf
        used_scale = self._scale_for(scale)
        info = _scale_info(used_scale or _DEFAULT_SCALE)
        view = None
        if self._gain_info is not None and info is not self._gain_info and self._anchored():
            view = _View(obs, camera, p.min_conf)  # the scale changed: re-express the gain on this frame
        self._carry_gain(info, view)
        prior = LocatorPrior()
        if self._have_root:
            prev = self._root.value
            prior.range_m = math.hypot(float(prev[0]), float(prev[1]))
            prior.range_sigma_m = 0.10 + 1.5 * max(min(dt, 1.0), 0.0)
            state = self._support.state
            prior.grounded = (bool(state[0]), bool(state[1]))
        prior.scale_gain = math.exp(self._gain_log)
        if self._gain_weight > 0.0:
            prior.scale_sigma_rel = self._scale_sigma_rel()  # from the prior uncertainty down to 2 % with evidence
        raw, view = _locate(obs, camera, used_scale, prior, p, view)
        if view is not None and view.scale_w is not None and float(view.scale_w.sum()) > 0.0:
            self._cand_w = view.scale_w
        self._t_prev = t
        alpha_q = ema_alpha(max(min(dt, 1.0), 0.0), 0.25) if math.isfinite(dt) else 1.0
        if raw.valid:
            self._xy2[0], self._xy2[1] = raw.root_w[0], raw.root_w[2]
            self._root.update(self._xy2, t, raw.quality)
            self._flags[0], self._flags[1] = raw.grounded
            if self._have_root:
                self._support.update(self._flags, t)
            else:
                self._support.reset(self._flags)  # a new track starts in the state it is first seen in
            self._have_root = bool(self._root.initialised[0])
            pelvis_h = float(raw.pelvis_w[1])
            if math.isfinite(dt) and math.isfinite(self._pelvis_h):
                self._pelvis_h += ema_alpha(max(dt, 0.0), 0.15) * (pelvis_h - self._pelvis_h)
            else:
                self._pelvis_h = pelvis_h
            self._quality += alpha_q * (raw.quality - self._quality)
            self._check_hover(raw, prior, dt)
            self._learn_gain(raw, prior)
            if view is not None and (raw.grounded[0] or raw.grounded[1]) and t - self._t_stature >= self.stature_interval_s:
                self._measure_stature(_stature_from_view(view, raw, scale), t)
        else:
            self._quality += alpha_q * (0.0 - self._quality)
        return self._location(raw, camera, t)

    def _carry_gain(self, info: _ScaleInfo, view: _View | None) -> None:
        """Re-express the scale gain when the caller's body scale changes.

        A body estimator reads its lengths at the depth this locator reports, which comes partly from the scale range,
        which comes from those lengths: unless the range is anchored, the two feed back on each other (a small child
        close to a steep camera ran away to half its depth; with the feet out of the image every length drifted up by
        10-15 %). The anchors: a learned gain calibrates the range against the feet, so any change of the scale - of
        its stature or of its proportions - is absorbed and the calibrated range is kept (carrying the gain over on a
        change of stature only was not enough). Without a learned gain a measured, plausible stature anchors the level:
        only a change of the scale's stature moves the range, a change of its proportions is absorbed. Otherwise (no
        stature yet, or an impossible one measured at a wrong first range) the scale is used as it is. The shift is the
        ratio of the scale ranges the two scales give on the current frame (``view``), else the change of the
        candidates' lengths weighted by their shares in the last consensus.
        """
        ref = self._gain_info
        if ref is not None and (ref is info or np.array_equal(ref.cand_len, info.cand_len)):
            return
        if ref is not None and self._anchored():
            stature_shift = math.log(info.stature / ref.stature) if info.stature > 0.0 and ref.stature > 0.0 else 0.0
            shift = math.nan
            if view is not None and view.valid:
                s_rel, p_rel = self._scale_sigma_rel(), self.params.prop_sigma_rel
                r_old = _scale_range(view, ref, self.params, 1.0, s_rel, p_rel)[0]
                r_new = _scale_range(view, info, self.params, 1.0, s_rel, p_rel)[0]
                if r_old > 0.0 and r_new > 0.0:  # (nan compares false)
                    shift = math.log(r_new / r_old)
            if not math.isfinite(shift):
                w = self._cand_w
                ok = (w > 0.0) & (ref.cand_len > 0.0) & (info.cand_len > 0.0)
                shift = float(np.sum(w[ok] * np.log(info.cand_len[ok] / ref.cand_len[ok])) / np.sum(w[ok])) \
                    if ok.any() else stature_shift
            self._gain_log -= shift if self._gain_weight > 0.0 else shift - stature_shift
        self._gain_info = info

    def _anchored(self) -> bool:
        """The scale range has an absolute anchor: a gain learned from the feet, or a plausible measured stature."""
        return self._gain_weight > 0.0 or _STATURE_LO < self.stature_m < _STATURE_HI

    def _scale_sigma_rel(self) -> float:
        """Relative uncertainty of the person's overall size given to the scale cue: from the prior down to 2 %."""
        p = self.params
        if self._gain_weight > 0.0:
            return max(0.02, p.scale_sigma_rel / math.sqrt(1.0 + self._gain_weight))
        return p.scale_sigma_rel

    def _measure_stature(self, st: StatureEstimate, t: float) -> None:
        if not st.valid:
            return
        self._t_stature = t
        self._stature.update(st.stature_m, max(0.1, min(1.0, 0.03 / max(st.sigma_m, 1e-3))))
        if bool(self._stature.rejected[0]):
            return
        n = float(self._stature.count[0])
        k = min(n, 30.0)
        self._stature_var += (st.sigma_m**2 - self._stature_var) / max(k, 1.0)
        spread = float(self._stature.estimate[0] - self._stature.quantile(0.5)[0])
        self._stature_sigma = math.sqrt(self._stature_var / max(k, 1.0) + 0.25 * spread * spread + 0.005**2)

    def _check_hover(self, raw: FloorEstimate, prior: LocatorPrior, dt: float) -> None:
        """Both feet seen yet judged off the floor (the scale cue put the body clearly nearer than the feet) for longer
        than anybody hovers: the scale cue is wrong, not the feet - the scale belongs to somebody else (a tracker
        identity swap) or ran away from the feet. Recalibrate it to the feet, with little confidence."""
        both_seen = bool(np.isfinite(raw.foot_w).all()) and math.isfinite(raw.range_feet_m)
        if raw.method != "scale" or not both_seen or not math.isfinite(raw.range_scale_m) or raw.range_scale_m <= 0.0:
            self._hover_s = 0.0
            return
        self._hover_s += max(min(dt, 1.0), 0.0) if math.isfinite(dt) else 0.0
        if self._hover_s >= self.hover_s:
            self._gain_log = math.log(raw.range_feet_m / raw.range_scale_m * prior.scale_gain)
            self._gain_weight = 1.0
            self._hover_s = 0.0

    def _learn_gain(self, raw: FloorEstimate, prior: LocatorPrior) -> None:
        """Calibrate the scale cue against the feet while both feet are down and the person is upright."""
        if not (raw.grounded[0] and raw.grounded[1]) or raw.posture_drop > self.params.drop_dead_zone:
            return
        if not (math.isfinite(raw.range_feet_m) and math.isfinite(raw.range_scale_m)):
            return
        ratio = raw.range_feet_m / raw.range_scale_m * prior.scale_gain  # against the uncorrected scale range
        if not 0.7 < ratio < 1.4:
            return
        self._gain_weight = min(self._gain_weight + 1.0, 60.0)
        self._gain_log += (math.log(ratio) - self._gain_log) / self._gain_weight

    def _location(self, raw: FloorEstimate, camera: CameraModel, t: float) -> PersonLocation:
        if not self._have_root:
            return PersonLocation(False, t, np.full(3, np.nan, dtype=np.float32), math.nan, math.nan, 0.0, raw.method,
                                  (False, False), self.stature_m, self._stature_sigma, raw)
        xz = self._root.value
        x, z = float(xz[0]), float(xz[1])
        z_c = np.asarray(camera.r_wc, dtype=np.float64)[:, 2]
        depth = x * float(z_c[0]) + (self._pelvis_h - float(camera.height_m)) * float(z_c[1]) + z * float(z_c[2])
        state = self._support.state
        return PersonLocation(
            valid=True,
            t_s=t,
            root_w=np.array([x, 0.0, z], dtype=np.float32),
            depth_m=depth,
            range_m=math.hypot(x, z),
            quality=float(self._quality),
            method=raw.method,
            grounded=(bool(state[0]), bool(state[1])),
            stature_m=self.stature_m,
            stature_sigma_m=self._stature_sigma,
            raw=raw,
        )


__all__ = [
    "LocateMethod", "StatureSource", "FloorParams", "LocatorPrior", "FloorEstimate", "StatureEstimate",
    "PersonLocation", "locate_person", "estimate_stature", "PersonLocator",
]
