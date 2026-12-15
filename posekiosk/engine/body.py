"""Per-visitor body scale from what the camera sees (the "personalised" part of the reprojection matcher).

Stature comes from the floor locator (``posekiosk.geometry.floor.PersonLocator``). Nine lengths are learned per visitor
(upper arm, forearm, thigh, shin - left and right share one estimate -, shoulder line, pelvis line, trunk, neck and
ear line) and turned into a :class:`~posekiosk.core.types.BodyScale`. The geometry is exact for a calibrated, pitched
perspective camera, and the lengths are an online Bayesian estimate under an explicit measurement model: unbiased
(not an upper envelope of noisy projections), robust to mis-detections, and fast to converge.

Maths in brief
==============

**Per-landmark geometry (body plane).** Landmark ``i`` is seen along the ray ``C + t r_i`` (``r_i`` has unit camera-z
component, so ``t`` is the camera depth). The pelvis lies on its ray at the camera depth ``depth_m`` the locator
measured (or above ``root_w`` when the caller passes it). An upright person's landmarks lie close to the vertical
*body plane* through the pelvis, ``(X - P0) . n = 0``; each landmark is reconstructed where its ray meets that plane,
``X_i = C + t_i r_i`` with ``t_i = (P0 - C) . n / (r_i . n)``, so every landmark has its own depth. A segment in the
plane is measured exactly at any camera pitch, height, distance and lateral offset (the first version converted every
segment with the single pelvis depth). ``n`` is horizontal, halfway between the direction from the lens to the pelvis
and the kiosk normal: a visitor faces the screen or the lens, so the plane is at most ``alpha0`` (half the angle
between the two, known) from the body's frontal plane.

**Out of the plane** (the premise "projection can only shorten a segment" is false for a pitched camera). Moving a
point along its ray onto the plane displaces it by ``e m``, ``m = r / (r . n)`` (``e``: its offset along ``n``), so the
true segment is ``d + e_B m_B - e_A m_A`` for the plane reading ``d = l u``. For a true segment
``L (cos tau e1 + sin tau n)`` the reading has length ``L f(tau)``, ``log f = -c tau - k tau^2 / 2 + O(tau^3)``,
``c = u . m``, ``k = 2 - |m|^2 + 2 c^2``: tilted toward a camera above, a segment reads *longer* (by up to
``sqrt(1 + c^2)``, when it is perpendicular to its ray); pointing at the lens it reads much shorter. For a tilt
``tau ~ N(0, s^2)`` the log reading has mean ``log L - k s^2 / 2`` and variance ``c^2 s^2``. ``s`` is the posture
spread of the segment's tilt (horizontal segments: of the body's yaw, plus ``alpha0^2``, the plane's offset of unknown
sign).

**Learned relative depth** (``Observation.z_rel``, relative to the hip centre, which the plane contains). It gives
every landmark's own offset ``e_i``; the relative offset ``e_B - e_A`` is fused with the posture prior, which is a
mixture of the narrow posture spread and a wide "held out of the plane" state (uniform over +-L). The wide state is
considered only in proportion to how precisely the cue places the segment, so an imprecise cue (8 cm on a 15 cm
segment, or BlazePose's world depth on any segment while standing) changes nothing, while a precise one corrects a
limb held out of the plane through the exact relation above (shrunk by the fusion weight).

**Noise.** Pixel noise ``sigma_px`` is mapped onto the plane with the Jacobian of the ray-plane intersection,
``dX/du = (t / f) (R0 - r (n . R0) / (r . n))``; a landmark's in-plane noise is treated as isotropic (its two singular
values differ by ``1 / cos(elevation)``), for which the logarithm of a noisy length is unbiased to second order. The
corrected log reading ``y = log l + k s^2 / 2`` is an unbiased observation of ``log L`` with variance
``R = c^2 s^2 + s_par^2 / L^2 + model^2``, ``s_par^2`` the noise along the segment. ``L`` there is the current
estimate, never the reading itself: a weight ``1 / R`` computed from the noisy reading would grow with it and bias the
mean upward by about twice the relative noise variance (with a depth cue the tilt variance is likewise converted with
the estimate, not with the corrected reading). There is no maximum and no high quantile (the first version's per-frame
maximum over left/right and 0.92 quantile inflated lengths by up to 21 % at 5 px).

**Robust weighting of informative frames.** A reading is explained by a mixture: the plane model (Gaussian in ``y``),
an *out-of-plane* reading (anything from the longest a tilted segment can read, ``sqrt(1 + c^2) L``, down; a flat box
in log-length kept at least three standard deviations above the estimate so that it is flat across the noise band and
cannot bias the mean) and a gross error (uniform). The responsibility ``rho`` of the plane model weights the reading: a
segment pointing at the camera, a mis-detection or a left/right swap get ``rho ~ 0``; a steeply viewed segment counts
less through its larger ``R``. Limb pairs are also read with their children swapped (a pose-network label swap costs
nothing): a label swap turns both limbs into cross-body diagonals, which are longer than the limbs, so the swapped
assignment is used only if it is the shorter one - shorter by more than the noise, or fitting the estimate clearly
better. A longer swapped pair is never used: with a wrong estimate (another person in view) the diagonals could fit it
and hold it there for good. Readings enter information sums per
channel, ``Lambda += rho w / R`` and ``eta += rho w y / R``, forgotten with a half-life in accepted evidence; the
estimate is ``(Lambda0 mu0 + eta) / (Lambda0 + Lambda)`` with posterior variance ``1 / (Lambda0 + Lambda)``. The weight
``w`` is the frame's share of ``corr_time_s`` (consecutive frames are not independent: evidence accrues per unit time,
not per frame; for the same reason a frame closer than ``min_interval_s`` to the last one used is skipped, which halves
the cost at 30 fps) times the landmark confidence times three gates:

* *walking* - limb readings are discounted while the pelvis moves (speed from the plane anchor; a new track is assumed
  to walk until its speed is known);
* *posture drop* - vertical readings are discounted while pelvis or shoulders are well below standing height (squat,
  lunge, forward fold: poses the plane model does not describe); a pelvis far below it on two straight legs is no such
  pose but a smaller person than the stature says (the locator's stature after a tracker identity swap) and is not
  discounted;
* *coherence* - a sustained run of same-sign innovations of one body side against a confident estimate (its mean over
  ``coherence_s``, in standard deviations) is a pose held out of the plane or a turned body, not a different body; that
  side is down-weighted while it lasts. *Confident* means ``trust_evidence`` of accepted evidence (about 1 s of
  standing for the limbs, 2 s for single channels): an estimate is trusted only once the data have earned it.

**No lock-in.** Responsibilities are taken against the current estimate, so an estimate built from bad readings (a
mis-detection in the first frames while the prior is still wide, a reading taken at a wrong depth, a body turned toward
a companion or a waiting posture held while the visitor arrived) would reject exactly the readings that could correct
it - and evidence forgotten only in proportion to *accepted* evidence would never be forgotten. Four rules prevent that.

* An *acceptance monitor* per channel (the share of recent readings the plane model explains, time constant
  ``accept_s``) makes an untrusted estimate that keeps failing to explain the data forget itself (half-life
  ``reject_half_life``), after which the prior judges the readings again.
* *Trust expires.* A trusted channel whose readings keep contradicting it (few of them explained, or their mean
  innovation over ``drift_s`` beyond ``drift_z`` standard deviations and ``drift_rel`` in length) shows a held pose -
  or a wrong estimate. The estimate is shown wrong when, with the learned relative depth, the readings corrected with
  the held segment's time-averaged offsets still disagree with it (in the same direction as the raw ones, while the
  segment is still - a changing pose, whose averaged offsets lag, holds the time - and near the body plane, where that
  correction is reliable), and without it when the readings are longer than any tilt can make the segment read
  (``sqrt(1 + c^2)`` plus ``elong_margin``, for segments whose parent end lies in the plane). The lock-ins form in a
  track's first seconds (a body turned toward a companion, a waiting posture), so a *young* estimate (below
  ``trust_mature`` of accepted evidence; a contradicted channel's evidence does not grow) is given up after
  ``trust_long_s`` of that, a mature one after ``trust_mature_s`` (with the depth cue only: short-lived correction
  errors of a held exercise pose stay below it), and any estimate after ``trust_short_s`` of any contradiction (longer
  than both sides of the longest authored hold). The channel then drops its evidence and the prior and the new readings
  decide again. The time counts up while the channel is contradicted and down while it is not.
* *Another person.* When at least ``identity_channels`` channels are strongly contradicted in the same direction for
  ``identity_s``, or were given up in that direction within ``identity_window_s``, it is no pose but another person in
  the track (a tracker identity swap): the estimator starts over and sets :attr:`person_changed`, and the tracker starts
  the floor locator over too (its stature is the other person's: a channel that starts over on its own would be held
  by a prior centred on it).
* While the locator has not settled, evidence is forgotten by time, not only by accepted evidence.

**The locator settles first.** Every reading scales with the depth the locator reports, and the locator starts with
this estimator's default 1.70 m scale: for a small child close to a steep camera it first places the child far too
far away and reports an impossible stature (below 1 m). Until its stature is plausible and stable (``settle_rate``), no
posture gate is applied, evidence is forgotten quickly and readings are judged leniently; an implausible stature still
centres the (wide) prior on the nearest plausible one (``stature_lo`` / ``stature_hi``) and is published, so the
locator, which uses this scale for its depth, is not held at the 1.70 m default. Estimator and locator then reach their
common fixed point within a few frames instead of locking in readings taken at the wrong depth. Without any stature at
all (feet never seen) the estimator settles after ``nostature_settle_s`` with its wide prior: fast forgetting for ever
published a new version every second. The overall size is then only as good as the 1.70 m prior (the locator's depth
comes from this scale: nothing in the image measures absolute size without the floor contact).

**Prior.** ``log L ~ N(mu0, s0^2)``, ``mu0`` the default proportion at the measured stature times a mild allometric
factor ``(stature / 1.70)^a`` (children of a given height have relatively shorter legs, a longer trunk and a larger
head), so a new visitor starts with plausible proportions; the data take over within about a second.

**Head.** The ear line (skull size) and the neck (shoulder midpoint to ear midpoint) lie in the body plane in a
frontal view and are measured like the other channels; the posterior blends them with the prior by their precision (a
short, noisy ear line far away counts little). Through the published scale this also corrects the locator's
ear-to-vertex offset, hence the stature of children. The face (ear midpoint to nose) points along the line of sight
from the front and is not observable; it follows the skull scale.

**From lengths to a BodyScale** (:func:`scale_from_lengths`). Limbs and the pelvis line scale their joints directly.
Trunk and shoulder line share the clavicles, so the trunk scale (spine, chest, clavicles) and the shoulder scale
(shoulder joints) are solved from both; the neck scale (neck and head joints) follows from the neck length given skull
and shoulders; the skull scale sets the head-top joint and the face landmarks. Default lengths give exactly
``BodyScale.default(stature)``.

**Versions.** A new ``BodyScale`` (``version`` + 1) is published only on a real change. While a channel is being
learnt: when its length moved by more than ``max(change_threshold, change_sigmas x posterior sd)`` since the last
published one, or by more than ``change_threshold`` with its uncertainty at least halved (a handful of such steps per
visitor). When it becomes learnt (``learnt_evidence``, about 6 s of standing evidence) its value is published once
more if it moved by more than ``sync_threshold``; after that only a change beyond ``maintain_threshold`` that persists
for ``maintain_s`` (a pose held for a moment is not a different body). And when the stature moved by more than
``stature_change``. Runner caches are rebuilt on real changes only.

**Cost.** Budget 0.2 ms per full update. About 0.13 ms per full update without and 0.15 ms with BlazePose's relative
depth on an unloaded kiosk PC (numpy on fixed small arrays; every per-reading quantity is one matrix product); at 15 fps
every call is a full update, at 30 fps every second call returns at once (a few microseconds).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..core.camera import CameraModel
from ..core.skeleton_def import (
    JOINT_INDEX,
    JOINT_REST_OFFSET,
    LANDMARK_INDEX,
    LANDMARK_OFFSET,
    SEGMENT_CHILD,
    SEGMENT_INDEX,
    SEGMENT_PARENT,
)
from ..core.types import BodyScale, Observation, Pose
from ..kinematics.fk import pose_landmarks

_L = LANDMARK_INDEX
_J = JOINT_INDEX

# --------------------------------------------------------------------------------------------------------------------
# Channels
# --------------------------------------------------------------------------------------------------------------------
#: Learned lengths, in this order.
CHANNELS: tuple[str, ...] = (
    "upper_arm", "forearm", "thigh", "shin", "shoulder_line", "pelvis_line", "trunk", "neck", "ear_line",
)
_NC = len(CHANNELS)
_TRUNK, _NECK, _SKULL = 6, 7, 8
#: Kind of each channel: 0 arm, 1 leg, 2 girdle (horizontal), 3 axial (trunk, neck), 4 skull (ear line, horizontal).
_KIND = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4], dtype=np.intp)
#: Allometric exponent of the prior: default length at stature H times (H / 1.70)^a.
_ALLOMETRY = np.array([0.08, 0.08, 0.15, 0.15, 0.05, 0.05, -0.08, -0.20, -0.50])
#: Prior log-standard deviation of each length around that default.
_PRIOR_SD = np.array([0.07, 0.07, 0.07, 0.07, 0.08, 0.08, 0.06, 0.12, 0.18])

#: Measured segment names of the first version (``lengths()`` keys and ``signature`` use them).
_MEASURED = ("l_upper_arm", "l_forearm", "l_thigh", "l_shin", "shoulder_line", "pelvis_line")
#: ``lengths()`` key of each channel.
_LENGTH_KEYS = ("l_upper_arm", "l_forearm", "l_thigh", "l_shin", "shoulder_line", "pelvis_line", "trunk", "neck",
                "ear_line")

#: Channel -> joints whose rest offsets it scales (see :func:`scale_from_lengths`).
SEGMENT_JOINTS: dict[str, tuple[str, ...]] = {
    "upper_arm": ("l_elbow", "r_elbow"),
    "forearm": ("l_wrist", "r_wrist", "l_hand_tip", "r_hand_tip"),
    "thigh": ("l_knee", "r_knee"),
    "shin": ("l_ankle", "r_ankle", "l_toe", "r_toe"),
    "shoulder_line": ("l_shoulder", "r_shoulder"),
    "pelvis_line": ("l_hip", "r_hip"),
    "trunk": ("spine", "chest", "l_clavicle", "r_clavicle"),  # and the "neck" landmark
    "neck": ("neck", "head"),
    "ear_line": ("head_top",),  # and the face landmarks: nose, eyes, ears
}

# --------------------------------------------------------------------------------------------------------------------
# Unit-stature geometry of the canonical skeleton
# --------------------------------------------------------------------------------------------------------------------
_UNIT_REST = pose_landmarks(Pose.rest().quat)[0].astype(np.float64)


def _unit_len(a: str, b: str) -> float:
    return float(np.linalg.norm(_UNIT_REST[_L[b]] - _UNIT_REST[_L[a]]))


_UNIT = np.array([
    _unit_len("l_shoulder", "l_elbow"), _unit_len("l_elbow", "l_wrist"), _unit_len("l_hip", "l_knee"),
    _unit_len("l_knee", "l_ankle"), _unit_len("r_shoulder", "l_shoulder"), _unit_len("r_hip", "l_hip"),
    _unit_len("hip_mid", "shoulder_mid"), _unit_len("shoulder_mid", "ear_mid"), _unit_len("r_ear", "l_ear"),
])
_LOG_UNIT = np.log(_UNIT)


def _default_lengths() -> dict[str, float]:
    lm, _ = pose_landmarks(Pose.rest().quat)
    out = {}
    for name in _MEASURED:
        s = SEGMENT_INDEX[name]
        out[name] = float(np.linalg.norm(lm[SEGMENT_CHILD[s]] - lm[SEGMENT_PARENT[s]]))
    return out


_DEFAULT_UNIT = _default_lengths()  # unit stature, keys of the first version

_OFF = JOINT_REST_OFFSET.astype(np.float64)
_CLAV = _OFF[_J["l_clavicle"]]
_SHO = _OFF[_J["l_shoulder"]]
_NECKHEAD_Y = float(_OFF[_J["neck"], 1] + _OFF[_J["head"], 1])
_EAR = LANDMARK_OFFSET[_L["l_ear"]].astype(np.float64)
#: [trunk, shoulder line] = _TS @ [sT, sS]   (sT: spine, chest, clavicles; sS: shoulder joints)
_TS = np.array([[_OFF[_J["spine"], 1] + _OFF[_J["chest"], 1] + _CLAV[1], _SHO[1]],
                [2.0 * abs(_CLAV[0]), 2.0 * abs(_SHO[0])]])
_TS_INV = np.linalg.inv(_TS)
_ANKLE_H = float(-LANDMARK_OFFSET[_L["l_heel"], 1])  # ankle height above the sole, unit stature
_JOINT_GROUPS = {
    "elbow": [_J["l_elbow"], _J["r_elbow"]],
    "wrist": [_J["l_wrist"], _J["r_wrist"], _J["l_hand_tip"], _J["r_hand_tip"]],
    "knee": [_J["l_knee"], _J["r_knee"]],
    "ankle": [_J["l_ankle"], _J["r_ankle"], _J["l_toe"], _J["r_toe"]],
    "hip": [_J["l_hip"], _J["r_hip"]],
    "trunk": [_J["spine"], _J["chest"], _J["l_clavicle"], _J["r_clavicle"]],
    "shoulder": [_J["l_shoulder"], _J["r_shoulder"]],
    "neck": [_J["neck"], _J["head"]],
    "skull": [_J["head_top"]],
}
_FACE_LM = [_L[n] for n in ("nose", "l_eye", "r_eye", "l_ear", "r_ear")]
_NECK_LM = _L["neck"]

# --------------------------------------------------------------------------------------------------------------------
# Landmarks reconstructed per frame and the readings taken from them
# --------------------------------------------------------------------------------------------------------------------
_PT_NAMES = ("l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_hip", "r_hip", "l_knee",
             "r_knee", "l_ankle", "r_ankle", "l_ear", "r_ear", "pelvis")
_PT = np.array([_L[n] for n in _PT_NAMES], dtype=np.intp)
_NP = len(_PT_NAMES)
_PELVIS = _NP - 1
#: Reconstructed points: the landmarks above, then shoulder_mid, hip_mid and ear_mid as 3-D midpoints.
_EXT = np.zeros((_NP + 3, _NP))
_EXT[:_NP, :_NP] = np.eye(_NP)
for _k, (_a, _b) in enumerate(((0, 1), (6, 7), (12, 13))):
    _EXT[_NP + _k, _a] = _EXT[_NP + _k, _b] = 0.5
_SM, _HM, _EM = _NP, _NP + 1, _NP + 2
#: (channel, parent point, child point). 0-7: limbs as labelled (left, right per channel); 8-15: the same with the
#: children of each pair swapped; 16-20: single segments.
_READINGS = (
    (0, 0, 2), (0, 1, 3), (1, 2, 4), (1, 3, 5), (2, 6, 8), (2, 7, 9), (3, 8, 10), (3, 9, 11),
    (0, 0, 3), (0, 1, 2), (1, 2, 5), (1, 3, 4), (2, 6, 9), (2, 7, 8), (3, 8, 11), (3, 9, 10),
    (4, 1, 0), (5, 7, 6), (6, _HM, _SM), (7, _SM, _EM), (8, 13, 12),
)
_NR = len(_READINGS)
_PAIRED = 8
_RCH = np.array([r[0] for r in _READINGS], dtype=np.intp)
_RA = np.array([r[1] for r in _READINGS], dtype=np.intp)
_RB = np.array([r[2] for r in _READINGS], dtype=np.intp)
#: Linear maps from the landmark arrays to per-reading quantities (one matrix product per quantity and frame).
_DIFF = _EXT[_RB] - _EXT[_RA]  # child minus parent
_MEAN = 0.5 * (_EXT[_RA] + _EXT[_RB])  # average of the two ends
_SQ = _EXT[_RA] ** 2 + _EXT[_RB] ** 2  # variance weights of independent landmark noise
_USES_B = (_EXT[_RA] + _EXT[_RB]) > 0  # landmarks a reading depends on
_USES = _USES_B.astype(np.float64)
_AGG = np.zeros((_NC, _NR))
_AGG[_RCH, np.arange(_NR)] = 1.0
#: Reading slot (one per body side and channel; a swapped reading belongs to the side of its parent).
_SLOT = np.concatenate((np.arange(_PAIRED), np.arange(_PAIRED), _PAIRED + np.arange(_NR - 2 * _PAIRED)))
_NSLOT = _NR - _PAIRED
_SLOT_AGG = np.zeros((_NSLOT, _NR))
_SLOT_AGG[_SLOT, np.arange(_NR)] = 1.0
_USE_STRAIGHT = np.ones(_NR, dtype=bool)
_USE_STRAIGHT[_PAIRED:2 * _PAIRED] = False
_AGG_T = np.ascontiguousarray(_AGG.T)  #: [stacked per-reading rows] @ _AGG_T = per-channel sums
_SLOT_AGG_T = np.ascontiguousarray(_SLOT_AGG.T)
_RCOUNT = np.bincount(_RCH[_USE_STRAIGHT], minlength=_NC).astype(np.float64)  #: readings per channel and frame
_SLOT_CH = np.zeros(_NSLOT, dtype=np.intp)  #: channel of each reading slot
_SLOT_CH[_SLOT] = _RCH
_SLOT_MEAN = np.zeros((_NSLOT, _NC))  #: [per-slot values] @ _SLOT_MEAN = per-channel means
_SLOT_MEAN[np.arange(_NSLOT), _SLOT_CH] = 1.0
_SLOT_MEAN /= _SLOT_MEAN.sum(axis=0)
#: [limb readings 0-15] @ _GAP = straight minus swapped sum of each pair (4 pairs); _GAP_ABS sums all four readings
_GAP = np.zeros((2 * _PAIRED, 4))
for _k in range(4):
    _GAP[2 * _k:2 * _k + 2, _k] = 1.0
    _GAP[_PAIRED + 2 * _k:_PAIRED + 2 * _k + 2, _k] = -1.0
_GAP_ABS = np.abs(_GAP)
_SST_SRC = np.array([1, 1, 2, 3, 4], dtype=np.intp)  #: per-slot sums feeding the rows of ``BodyEstimator._sst``
#: Straight readings (labels as given): their end points, channels and [readings] @ _AGG_S_T = per-channel counts
_STRAIGHT = np.flatnonzero(_USE_STRAIGHT)
_RA_S, _RB_S, _RCH_S = _RA[_STRAIGHT], _RB[_STRAIGHT], _RCH[_STRAIGHT]
_AGG_S_T = np.ascontiguousarray(_AGG_T[_STRAIGHT].astype(np.float64))
_SCOUNT = _AGG_S_T.sum(axis=0)
#: Channels whose parent end lies in the body plane while standing (not forearm and shin: an elbow or a knee held in
#: front of the body brings the whole segment toward the camera, which magnifies its reading beyond sqrt(1 + c^2)).
_PARENT_IN_PLANE = np.array([True, False, True, False, True, True, True, True, True])
_R_KIND = _KIND[_RCH]
_R_HORIZ = ((_R_KIND == 2) | (_R_KIND == 4)).astype(np.float64)
_R_LIMB = _R_KIND <= 1
_R_VERT = (_R_KIND == 1) | (_R_KIND == 3)
_SQRT_2PI = math.sqrt(2.0 * math.pi)
_TWO_PI = 2.0 * math.pi


@dataclass(slots=True)
class BodyParams:
    """Tunable constants (lengths in metres, angles in radians)."""

    min_conf: float = 0.5  #: landmarks below this confidence are not used
    corr_time_s: float = 0.10  #: frames closer together than this count fractionally (they are not independent)
    min_interval_s: float = 0.045  #: frames closer than this to the last frame used are skipped (time stamps needed)
    nominal_dt_s: float = 1.0 / 30.0  #: frame interval assumed when observations carry no time stamps
    reset_gap_s: float = 1.0  #: a gap longer than this restarts the motion state
    half_life: float = 400.0  #: forgetting half-life in accepted evidence (units of ``corr_time_s``)
    plane_kiosk_weight: float = 0.5  #: 0 = body plane faces the lens, 1 = parallel to the kiosk; 0.5 = halfway
    arm_tilt: float = 0.05  #: posture spread of an arm segment's tilt out of the body plane while standing
    leg_tilt: float = 0.04
    yaw_sigma: float = 0.07  #: spread of the body's yaw about the frontal plane (girdles)
    axial_tilt: float = 0.04  #: forward/backward lean of trunk and neck
    head_yaw_sigma: float = 0.10  #: spread of the head's yaw (ear line)
    model_sigma: float = 0.012  #: relative floor of every reading's uncertainty (model and landmark-definition error)
    p_fore: tuple[float, float, float, float, float] = (0.15, 0.10, 0.15, 0.05, 0.20)  #: out-of-plane share, by kind
    fore_width: float = 0.5  #: out-of-plane readings: log-length from the upper edge down to ``fore_width`` below it
    p_outlier: float = 0.03  #: share of gross errors (mis-detections)
    outlier_density: float = 0.4  #: their density in log-length (uniform over about 2.5 in log)
    coherence_s: float = 0.4  #: time constant of the per-channel mean innovation (sustained excursions are poses)
    coherence_z: float = 1.2  #: ... which down-weights a reading slot beyond this many standard deviations
    swap_margin: float = 6.0  #: chi-square advantage needed to read a limb pair with swapped children ...
    swap_geo_z: float = 2.0  #: ... or the swapped pair being shorter by this many standard deviations (geometry alone)
    depth_cue_sigma_m: float = 0.08  #: assumed error of a model-provided relative depth, per landmark
    cue_wide_p: float = 0.2  #: prior share of segments held well out of the plane, when fusing that depth cue ...
    cue_precise: float = 0.15  #: ... considered only where the cue places the tilt to about this many radians
    walk_lo: float = 0.20  #: pelvis speed (m/s) below which the visitor stands
    walk_hi: float = 0.50  #: ... and above which limb readings are discounted fully
    walk_discount: float = 0.95
    motion_prior_s: float = 0.15  #: a new track is assumed to walk until its speed is known (time constant)
    drop_lo: float = 0.05  #: posture drop (stature fraction) where vertical readings start to be discounted
    drop_span: float = 0.04
    straight_drop: float = 0.10  #: a pelvis this far below standing height on straight legs is a smaller person
    evidence_full: float = 10.0  #: accepted evidence (units of ``corr_time_s``) for ``evidence == 1``
    change_threshold: float = 0.01  #: smallest relative length change that publishes a new version while learning
    change_sigmas: float = 1.5  #: ... and it must exceed this many posterior standard deviations ...
    info_step: float = 0.5  #: ... unless the uncertainty fell below this share of the published one
    learnt_evidence: float = 60.0  #: past this accepted evidence a channel is learnt (published once more if it moved
    sync_threshold: float = 0.005  #: by more than this since the last version); after that ...
    maintain_threshold: float = 0.02  #: ... a change must exceed this ...
    maintain_s: float = 2.0  #: ... for this long before it is published (a held pose is not a new body)
    stature_change: float = 0.02  #: relative stature change that publishes a new version
    unknown_stature_sd: float = 0.25  #: extra prior log-sd while the locator has no stature
    settle_rate: float = 0.04  #: the locator counts as settled once its stature changes by less than this per second
    settle_s: float = 0.5  #: ... and has been valid for this long
    unsettled_half_life: float = 3.0  #: forgetting half-life while it is not, in time (readings depend on its depth)
    unsettled_sd: float = 0.08  #: floor of the estimate's sd when judging readings while it is not
    stature_lo: float = 1.0  #: plausible stature of a visitor (m); outside this range the locator has not settled
    stature_hi: float = 2.3
    trust_evidence: float = 20.0  #: accepted evidence that makes a channel's estimate confident (coherence gate)
    accept_s: float = 0.5  #: time constant of the per-channel acceptance monitor
    accept_low: float = 0.25  #: an untrusted estimate explaining less than this share of the readings is forgotten ...
    reject_half_life: float = 2.0  #: ... with this half-life (units of ``corr_time_s``)
    drift_s: float = 1.5  #: time constant of the per-slot mean innovation that tells a persistent contradiction ...
    drift_z: float = 0.4  #: ... beyond this many standard deviations ...
    drift_rel: float = 0.05  #: ... and this relative length (close by, unmodelled sway exceeds any z threshold)
    trust_long_s: float = 3.0  #: a trusted channel contradicted this long - by its readings corrected with the held
    plane_abs_m: float = 0.25  #: segment's offsets (relative depth averaged over ``drift_s``; both ends within this
    plane_rel: float = 0.6  #: of the plane and within this share of its length of each other) - loses its trust;
    plane_still_m: float = 0.08  #: (... while still: single frames within this of the average - a pose changing is not;
    plane_wait_s: float = 5.0  #: not still for this long: the cue is too noisy there, the rules without it apply)
    elong_margin: float = 0.04  #: without a depth cue: readings longer than any tilt explains (``sqrt(1+c^2)`` + this)
    trust_short_s: float = 45.0  #: ... or any contradiction for this long (two sides of the longest authored hold)
    trust_mature: float = 100.0  #: accepted evidence (about 10 s of standing) beyond which an estimate is mature: ...
    trust_mature_s: float = 10.0  #: ... with a depth cue it takes this long instead of ``trust_long_s``; without, the latter
    identity_s: float = 2.0  #: this many channels contradicted in the same direction for this long (or given up in
    identity_channels: int = 6  #: ... it within ``identity_window_s``) are a different person in view (a tracker
    identity_window_s: float = 15.0  #: ... identity swap): the estimator starts over
    nostature_settle_s: float = 1.0  #: without any stature for this long (feet never seen) the estimator settles anyway


# --------------------------------------------------------------------------------------------------------------------
# Lengths -> BodyScale
# --------------------------------------------------------------------------------------------------------------------
def scale_from_lengths(lengths: np.ndarray | dict[str, float], stature_m: float) -> BodyScale:
    """The ``BodyScale`` of a person with the given channel lengths (metres, :data:`CHANNELS` order or a dict keyed by
    channel name; missing channels take the default at ``stature_m``) and stature. Joint scales are kept within
    0.5-2 x stature."""
    h = float(stature_m)
    if isinstance(lengths, dict):
        ln = _UNIT * h
        for k, name in enumerate(CHANNELS):
            if name in lengths:
                ln[k] = float(lengths[name])
    else:
        ln = np.asarray(lengths, dtype=np.float64)
    lo, hi = 0.5 * h, 2.0 * h

    def clamp(v: float) -> float:
        return min(max(float(v), lo), hi)

    s_t, s_s = (clamp(v) for v in _TS_INV @ np.array([ln[_TRUNK], ln[4]]))
    s_k = clamp(ln[_SKULL] / (2.0 * abs(_EAR[0])))
    s_n = clamp((ln[_NECK] + _CLAV[1] * s_t + _SHO[1] * s_s - _EAR[1] * s_k) / _NECKHEAD_Y)
    scale = BodyScale.default(h)
    js, ls = scale.joint_scale, scale.landmark_scale
    for group, value in (("elbow", ln[0] / _UNIT[0]), ("wrist", ln[1] / _UNIT[1]), ("knee", ln[2] / _UNIT[2]),
                         ("ankle", ln[3] / _UNIT[3]), ("hip", ln[5] / _UNIT[5]), ("trunk", s_t), ("shoulder", s_s),
                         ("neck", s_n), ("skull", s_k)):
        js[_JOINT_GROUPS[group]] = clamp(value)
    ls[_FACE_LM] = s_k
    ls[_NECK_LM] = s_t
    return scale


# --------------------------------------------------------------------------------------------------------------------
# Estimator
# --------------------------------------------------------------------------------------------------------------------
class BodyEstimator:
    """Learns one visitor's body proportions; ``scale`` returns the current ``BodyScale`` (``version`` bumps on a real
    change). Feed :meth:`observe` once per frame of the same track."""

    def __init__(self, params: BodyParams | None = None) -> None:
        self.p = params or BodyParams()
        p = self.p
        tilt = np.array([p.arm_tilt, p.leg_tilt, p.yaw_sigma, p.axial_tilt, p.head_yaw_sigma])
        self._r_tilt2 = tilt[_R_KIND] ** 2
        self._r_pfore = np.asarray(p.p_fore, dtype=np.float64)[_R_KIND]
        self._r_gco = (1.0 - self._r_pfore - p.p_outlier) / _SQRT_2PI
        self._r_fdens = self._r_pfore / p.fore_width  # density of the out-of-plane component inside its box
        self._out_dens = p.p_outlier * p.outlier_density
        self._cue_var2 = 2.0 * p.depth_cue_sigma_m**2  # variance of a claimed relative offset of two landmarks
        self._cam_key: tuple | None = None
        self._cam: tuple = ()
        self._ray = np.ones((_NP, 3))
        self._nvec = np.zeros(3)
        self.version = 0
        #: True after the :meth:`observe` call that found a different person in view (the estimator started over; the
        #: caller should start the floor locator over too)
        self.person_changed = False
        self._reset_state()

    # ------------------------------------------------------------------ state
    def _reset_state(self) -> None:
        self._stature = 1.70
        self._have_stature = False
        self._lam = np.zeros(_NC)
        self._acc = np.ones(_NC)  # per channel: share of recent readings the plane model explains
        self._eta = np.zeros(_NC)
        self._n = np.zeros(_NC)
        self._t_prev: float | None = None
        self._stat_rate = 0.3  # smoothed |d log stature / dt| of the locator (1/s)
        self._stat_valid_s = 0.0  # how long the locator's stature has been valid
        self._nostat_s = 0.0  # how long the locator has had no stature at all
        self._contra = np.zeros(_NC)  # trusted channels: signed seconds their readings contradict them (+ = longer)
        self._expired_t = np.full(_NC, -np.inf)  # when each channel's trust last expired ...
        self._expired_sgn = np.zeros(_NC)  # ... and in which direction its readings contradicted it
        self._eplane = np.zeros(_NP)  # per landmark: offset from the body plane by the relative depth, over drift_s ...
        self._emove = np.zeros(_NP)  # ... the mean absolute deviation of the single frames from it ...
        self._moving = np.zeros(_NC)  # per channel: how long its segment has not been still (by the relative depth)
        self._eweight = np.zeros(_NP)  # ... and how established that average is (0..1)
        self._anchor: tuple[float, float] | None = None
        self._vel = (0.0, 0.0)
        self._speed = 0.0
        self._motion_age = 0.0
        self._clock = 0.0  # seconds observed (time stamps, or nominal intervals)
        #: per side and channel (reading slot): mean normalised innovation over the last ``coherence_s`` (row 0) and
        #: ``drift_s`` (1), mean log innovation (2), its excess over the longest a tilted segment reads (3) and the mean
        #: log innovation of the readings corrected with the time-averaged offsets (4), over ``drift_s``
        self._sst = np.zeros((5, _NSLOT))
        self._over_since = np.full(_NC, np.inf)  # learnt channels: since when the estimate is off the published value
        self._learnt_pub = np.zeros(_NC, dtype=bool)  # channels that were learnt when the current version was published
        self._update_prior()
        self._posterior()
        self._pub_mu = self._mu.copy()
        self._pub_var = self._var.copy()
        self._pub_stature = self._stature
        self._pub_len = np.exp(self._mu)
        self._scale = BodyScale.default(self._stature)

    def reset(self) -> None:
        """Forget the visitor (default proportions at 1.70 m); bumps ``version``."""
        self._reset_state()
        self.version += 1

    def _update_prior(self) -> None:
        h = self._stature
        self._mu0 = _LOG_UNIT + (1.0 + _ALLOMETRY) * math.log(h) - _ALLOMETRY * math.log(1.70)
        sd2 = _PRIOR_SD**2 if self._have_stature else _PRIOR_SD**2 + self.p.unknown_stature_sd**2
        self._lam0 = 1.0 / sd2

    def _posterior(self) -> None:
        lam = self._lam0 + self._lam
        self._mu = (self._lam0 * self._mu0 + self._eta) / lam
        self._var = 1.0 / lam
        self._est = np.exp(self._mu)
        # per-reading copies used by the next observation (one indexing for all of them)
        inv_len = 1.0 / self._est
        per = np.array((self._mu, self._var, self._est * self._est, inv_len * inv_len, 0.5 * inv_len))[:, _RCH]
        self._mu_r, self._var_r, self._len2_r, self._inv_len2_r = per[0], per[1], per[2], per[3]
        self._half_inv_len_r = per[4]  # density of the "held out of the plane" offset, uniform over +-L
        self._cue_wide_r = per[3] * (-1.0 / self.p.cue_precise**2)

    @property
    def scale(self) -> BodyScale:
        return self._scale

    @property
    def _zbar(self) -> np.ndarray:
        """Per reading slot: mean normalised innovation over ``coherence_s`` (row 0 of ``_sst``; the earlier name)."""
        return self._sst[0]

    @property
    def evidence(self) -> float:
        """0..1 how personalised the limb proportions are (accepted evidence of the four limb channels)."""
        n = float(np.median(self._n[:4]))
        return min(1.0, n / self.p.evidence_full)

    def lengths(self) -> dict[str, float]:
        """Published lengths in metres (keys of the first version plus ``trunk``, ``neck``, ``ear_line``)."""
        return {k: float(v) for k, v in zip(_LENGTH_KEYS, self._pub_len)}

    def posterior(self) -> dict[str, tuple[float, float]]:
        """Current (not necessarily published) estimate per channel: (length m, relative standard deviation)."""
        return {name: (float(math.exp(self._mu[k])), float(math.sqrt(self._var[k]))) for k, name in enumerate(CHANNELS)}

    # ------------------------------------------------------------------ camera constants
    def _camera(self, camera: CameraModel) -> tuple:
        key = (camera.f, camera.cx, camera.cy, camera.k1, camera.height_m, camera.pitch, camera.roll)
        if key != self._cam_key:
            r = np.asarray(camera.r_wc, dtype=np.float64)
            # (a finite stand-in ray for unusable landmarks: they must not reach the matrix products as nan)
            self._cam = (float(camera.f), np.array([camera.cx, camera.cy], dtype=np.float64), float(camera.k1),
                         float(camera.height_m), r.T.copy(), tuple(r[:, 0].tolist()), tuple(r[:, 1].tolist()),
                         r.sum(axis=1))
            self._cam_key = key
        return self._cam

    # ------------------------------------------------------------------ update
    def observe(self, obs: Observation, camera: CameraModel, depth_m: float, stature_m: float, *,
                root_w: np.ndarray | None = None, t_s: float | None = None) -> bool:
        """Feed one observation of the visitor. Returns True when a new ``BodyScale`` version was published (a frame
        less than ``min_interval_s`` after the last one used is skipped and returns False).

        ``depth_m`` is the camera depth of the pelvis and ``stature_m`` the running stature, both from the floor
        locator (``PersonLocation.depth_m`` / ``.stature_m``). Optional: ``root_w`` (the locator's floor point below
        the pelvis; it then anchors the body plane instead of the pelvis ray at ``depth_m``) and ``t_s`` (capture time
        in seconds; default ``obs.t_capture_ns``, or a nominal frame interval when that is 0).
        """
        p = self.p
        self.person_changed = False
        # ---- time: evidence accrues per unit time, not per frame
        if t_s is None and obs.t_capture_ns > 0:
            t_s = obs.t_capture_ns * 1e-9
        if t_s is None or not math.isfinite(t_s):  # no clock: assume the nominal frame interval
            dt = p.nominal_dt_s
            self._t_prev = None
        else:
            t_now = float(t_s)
            if self._t_prev is None:
                dt = p.nominal_dt_s
            else:
                dt = t_now - self._t_prev
                if 0.0 <= dt < p.min_interval_s:
                    # a frame this close to the last one used adds almost no independent evidence (at 30 fps every
                    # second frame is skipped: half the cost)
                    return False
            self._t_prev = t_now
        if dt < 0.0 or dt > p.reset_gap_s:
            self._anchor = None
            dt = p.nominal_dt_s
        w_frame = min(1.0, dt / p.corr_time_s)
        self._clock += dt

        # ---- the locator: stature, and whether it has settled (all lengths scale with the depth it reports)
        if math.isfinite(stature_m) and stature_m > 0.3:
            self._nostat_s = 0.0
            # an implausible stature still says which way to go: the (wide) prior is centred on the nearest plausible
            # one and published, so that a small child whom the locator first places far too far away (its depth
            # comes partly from this scale) is not held at the default 1.70 m proportions
            in_range = p.stature_lo < stature_m < p.stature_hi
            h = min(max(float(stature_m), p.stature_lo), p.stature_hi)
            if in_range:
                if self._have_stature and self._stat_valid_s > 0.0:
                    rate = abs(math.log(h / self._stature)) / max(dt, 1e-3)
                    self._stat_rate += (1.0 - math.exp(-dt / 0.4)) * (rate - self._stat_rate)
                self._stat_valid_s += dt
            else:
                self._stat_valid_s = 0.0
                self._stat_rate = 0.3
            if in_range != self._have_stature or abs(h - self._stature) > 1e-4:
                self._stature = h
                self._have_stature = in_range
                self._update_prior()
                self._posterior()
        else:
            self._stat_valid_s = 0.0
            self._stat_rate = 0.3
            self._nostat_s += dt
        # Without any stature (feet never seen) the locator's depth comes from this scale alone and will not settle
        # any better: after ``nostature_settle_s`` the estimator settles with its wide prior (no endless fast forgetting,
        # which would publish a new version every second).
        settled = (self._stat_valid_s >= p.settle_s and self._stat_rate < p.settle_rate) or \
            self._nostat_s >= p.nostature_settle_s
        if not (math.isfinite(depth_m) and depth_m > 0.3) or w_frame <= 0.0:
            return self._maybe_publish()

        f, cxy, k1, cam_h, rot_t, r0, r1, ray_fill = self._camera(camera)
        conf = obs.conf[_PT]
        cam_rays = self._ray  # [P, 3] rows (xn, yn, 1) in the camera frame
        cam_rays[:, :2] = (obs.xy[_PT] - cxy) / f
        if k1 != 0.0:
            cam_rays[:, :2] /= (1.0 + k1 * (cam_rays[:, :2] ** 2).sum(axis=1))[:, None]
        ray = cam_rays @ rot_t  # world rays with unit camera-z component: the point at camera depth t is C + t ray
        sig = obs.sigma_px[_PT]
        ok = (conf >= p.min_conf) & np.isfinite(ray.sum(axis=1) + sig)
        if not ok.all():  # unusable landmarks must not reach the matrix products below (0 * nan = nan)
            ray[~ok] = ray_fill
            sig = np.where(ok, sig, 0.0)

        # ---- body plane: vertical, through the pelvis
        if ok[_PELVIS]:
            rpx, rpy, rpz = ray[_PELVIS].tolist()
        elif ok[6] and ok[7]:
            rpx, rpy, rpz = (0.5 * (ray[6] + ray[7])).tolist()
        else:
            return self._maybe_publish()
        ax, az = depth_m * rpx, depth_m * rpz
        pelvis_y = cam_h + depth_m * rpy
        if root_w is not None:
            rx, rz = float(root_w[0]), float(root_w[2])
            if math.isfinite(rx) and math.isfinite(rz):
                ax, az = rx, rz
        rng = math.hypot(ax, az)
        if rng < 0.3:
            return self._maybe_publish()
        ncx, ncz = ax / rng, az / rng
        beta = p.plane_kiosk_weight
        nx, nz = (1.0 - beta) * ncx, (1.0 - beta) * ncz + (beta if az >= 0.0 else -beta)
        nn = math.hypot(nx, nz)
        nx, nz = nx / nn, nz / nn
        cos_a0 = max(-1.0, min(1.0, nx * ncx + nz * ncz))
        alpha0_2 = math.acos(cos_a0) ** 2
        s_plane = ax * nx + az * nz  # (anchor - lens) . n; the lens is on the vertical axis through the origin
        nvec = self._nvec
        nvec[0], nvec[2] = nx, nz
        den = ray @ nvec
        ok &= (den > 1e-3) & (den * 0.3 < s_plane)  # in front of the lens, and the plane point deeper than 0.3 m
        inv_den = 1.0 / np.where(ok, den, 1.0)
        t = s_plane * inv_den  # camera depth of each landmark on the plane
        pts = t[:, None] * ray
        pts[:, 1] += cam_h
        # Pixel noise on the plane: Jacobian columns (t / f)(R_k - r (n . R_k) / (r . n)), k = image x, y. The in-plane
        # noise of one landmark is treated as isotropic (its two singular values differ by 1 / cos(elevation)): this
        # sets the weights; the bias it would correct is below 0.1 % even at 5 px. With unit columns R_k the summed
        # squared norms are 2 - 2 (r . g) / (r . n) + q |r|^2 / (r . n)^2, g = sum (n . R_k) R_k, q = sum (n . R_k)^2.
        (r0x, r0y, r0z), (r1x, r1y, r1z) = r0, r1
        a0, a1 = r0x * nx + r0z * nz, r1x * nx + r1z * nz
        tf = t * sig / f
        noise = tf * tf * (2.0 - inv_den * (2.0 * (ray @ np.array((a0 * r0x + a1 * r1x, a0 * r0y + a1 * r1y,
                                                                     a0 * r0z + a1 * r1z)))
                                            - (a0 * a0 + a1 * a1) * inv_den * np.einsum("ij,ij->i", ray, ray)))
        m = ray * inv_den[:, None]

        # ---- readings: one matrix product per quantity
        d = _DIFF @ pts
        ell = np.sqrt(np.einsum("ij,ij->i", d, d))
        valid = (_USES @ ~ok == 0.0) & (ell > 1e-3)
        ell = np.where(valid, ell, 1.0)
        mm = _MEAN @ m
        c = np.einsum("ij,ij->i", d, mm) / ell
        c2 = c * c
        kk = 2.0 - np.einsum("ij,ij->i", mm, mm) + 2.0 * c2
        noise_rel = (0.5 * (_SQ @ noise)) * self._inv_len2_r  # relative noise variance along the segment
        conf_r = np.where(_USES_B, conf, 1.0).min(axis=1)

        # ---- posture: walking (limbs) and drop below standing height (vertical channels)
        speed = self._motion(ax, az, dt)
        h = self._stature
        est = self._est
        stand_pelvis = _ANKLE_H * h + est[2] + est[3]
        pelvis_drop = (stand_pelvis - (float(pts[_PELVIS, 1]) if ok[_PELVIS] else pelvis_y)) / h
        drop = pelvis_drop
        if ok[0] and ok[1]:
            drop = max(drop, (stand_pelvis + est[_TRUNK] - 0.5 * float(pts[0, 1] + pts[1, 1])) / h)
        cw = w_frame * conf_r
        if settled and self._have_stature and drop > p.drop_lo:  # standing heights need a settled, real stature
            # A pelvis well below its standing height on two straight legs is no squat or lunge (both bend the knees)
            # but a smaller person than the stature and the estimate say - after a tracker identity swap the
            # locator's stature is somebody else's. Gating would hold the estimate for good; the readings decide.
            if pelvis_drop < p.straight_drop or not self._legs_straight(pts, ok):
                g_vert = min(max(1.0 - (drop - p.drop_lo) / p.drop_span, 0.0), 1.0)
                g_free = min(max(1.0 - (drop - p.drop_lo - 0.03) / (1.5 * p.drop_span), 0.0), 1.0)
                cw = cw * np.where(_R_VERT, g_vert, g_free)
        var_tau = self._r_tilt2 + alpha0_2 * _R_HORIZ if alpha0_2 > 1e-8 else self._r_tilt2
        fdens = self._r_fdens
        gco = self._r_gco
        # walking: limbs swing out of the plane. A new track is assumed to walk until its speed is known.
        kappa = min(max((speed - p.walk_lo) / max(p.walk_hi - p.walk_lo, 1e-6), 0.0), 1.0)
        kappa = max(kappa, math.exp(-self._motion_age / p.motion_prior_s))
        if kappa > 1e-3:
            var_tau = np.where(_R_LIMB, var_tau * (1.0 + 3.0 * kappa) ** 2, var_tau)
            pfore = np.where(_R_LIMB, self._r_pfore + (0.5 - self._r_pfore) * kappa, self._r_pfore)
            fdens = pfore / p.fore_width
            gco = (1.0 - pfore - p.p_outlier) / _SQRT_2PI
            cw = cw * np.where(_R_LIMB, 1.0 - p.walk_discount * kappa, 1.0)

        # ---- corrected log reading: posture prior on the tilt, fused with a learned relative depth if there is one.
        # ell_v: the (corrected) segment length; c_v: its sensitivity to the relative n-offset of its ends, per unit
        # length; var_rel: the variance of that offset relative to L^2 (L = the estimate, never the reading)
        ell_v, c_v, var_rel = ell, c, var_tau
        z_obs = obs.z_rel
        a_plane = 1.0 - math.exp(-dt / p.drift_s)
        cue_seen = y_full = False
        y_avg = None  # log readings corrected with the time-averaged offsets (trust expiry)
        if z_obs is not None and p.depth_cue_sigma_m > 0.0:
            # offset of every landmark from the plane along n claimed by the network (z_rel is relative to the hip
            # centre, which the plane contains): camera-depth difference x (n-offset per unit of camera depth)
            zc = z_obs[_PT]
            z_ok = ok & np.isfinite(zc)
            cue = valid & (_USES @ ~z_ok == 0.0)
            if cue.any():
                cue_seen = True
                t_pel = float(t[_PELVIS]) if ok[_PELVIS] else depth_m
                e_cue = np.where(z_ok, (t_pel + zc - t) * den, 0.0)
                # time average of each landmark's offset (``drift_s``): far more precise than one frame - it gives the
                # segment as it is held, whatever the pose (trust expiry: do the readings, so corrected, still
                # contradict the estimate?)
                dev = e_cue - self._eplane
                every = bool(z_ok.all())
                if every:  # (the usual case: fewer operations)
                    self._eplane += a_plane * dev
                    self._emove += a_plane * (np.abs(dev) - self._emove)  # a pose changing, or noise
                    self._eweight += a_plane * (1.0 - self._eweight)
                else:
                    self._eplane += np.where(z_ok, a_plane * dev, 0.0)
                    self._emove += np.where(z_ok, a_plane * (np.abs(dev) - self._emove), 0.0)
                    self._eweight += np.where(z_ok, a_plane * (1.0 - self._eweight), -a_plane * self._eweight)
                est_pt = self._eweight > 0.6
                y_full = every and bool(est_pt.all())
                if y_full:
                    dv_a = d + _DIFF @ (self._eplane[:, None] * m)
                    y_avg = 0.5 * np.log(np.maximum(np.einsum("ij,ij->i", dv_a, dv_a), 1e-6))
                elif est_pt.any():
                    dv_a = d + _DIFF @ (np.where(est_pt, self._eplane, 0.0)[:, None] * m)
                    y_avg = np.where(_USES @ ~est_pt == 0.0,
                                     0.5 * np.log(np.maximum(np.einsum("ij,ij->i", dv_a, dv_a), 1e-6)), np.nan)
                dhat = np.where(cue, _DIFF @ e_cue, 0.0)
                mz = _MEAN @ inv_den
                var_cue = np.where(cue, self._cue_var2 / (mz * mz), 1e6)
                # prior: posture spread (narrow) or held out of the plane (wide, uniform over +-L). Without a cue the
                # wide state is the reading mixture's out-of-plane box (down-weighted, not corrected); with a cue it
                # is considered in proportion to how precisely the cue places the segment (a 15 cm segment and an
                # 8 cm depth error say nothing about it).
                var_pri = var_tau * self._len2_r
                s2 = var_pri + var_cue
                one_g = var_cue / s2  # 1 - gain of the posture-prior fusion
                p_wide = p.cue_wide_p * np.exp(var_cue * self._cue_wide_r)
                like_n = (1.0 - p_wide) * np.exp(-0.5 * dhat * dhat / s2) / np.sqrt(_TWO_PI * s2)
                w_n = like_n / (like_n + p_wide * self._half_inv_len_r)
                # the network's offsets shrunk by the fusion (1 = trusted, 0 = posture prior); the variance of the
                # fused offset is that of the narrow/wide mixture
                shrink = 1.0 - w_n * one_g
                dd = dhat * one_g
                var_d = var_cue * shrink + w_n * (1.0 - w_n) * dd * dd
                # exact segment given the offsets: true = plane vector + e_B m_B - e_A m_A
                dv = d + (shrink * cue)[:, None] * (_DIFF @ (e_cue[:, None] * m))
                ell_v = np.sqrt(np.maximum(np.einsum("ij,ij->i", dv, dv), 1e-6))
                c_v = np.einsum("ij,ij->i", dv, mm) / ell_v
                var_rel = var_d * self._inv_len2_r
        if not cue_seen and self._eweight.max() > 1e-3:
            self._eweight *= 1.0 - a_plane  # no cue this frame: the average lapses
        y = np.log(ell_v) + 0.5 * kk * var_rel
        r_var = c_v * c_v * var_rel + noise_rel + p.model_sigma**2

        # ---- mixture responsibilities against the current estimate. Out-of-plane readings: anything from the
        # longest a tilted segment can read, sqrt(1 + c^2) (perpendicular to its ray), downward; their box is kept at
        # least three standard deviations above the estimate so that it is flat across the noise band (no noise bias).
        var_r = self._var_r if settled else np.maximum(self._var_r, p.unsettled_sd**2)
        sd = np.sqrt(var_r + r_var)
        zs = (y - self._mu_r) / sd
        g = gco * np.exp(-0.5 * zs * zs) / sd
        elong = 0.5 * np.log1p(c2)  # log of the longest a tilted segment can read, relative to its length
        top = np.maximum(elong / sd, 3.0)
        fore = fdens / (1.0 + np.exp(np.minimum(1.702 * (zs - top), 50.0)))
        rho = g / (g + fore + self._out_dens)
        # limb pairs: read with the children swapped after a pose-network label swap. A label swap turns both limbs
        # into cross-body diagonals, which are longer than the limbs, so the swapped reading must be the shorter pair:
        # then it is used when it is shorter by more than the noise (geometry alone), or when it fits the estimate
        # clearly better. A swapped pair that is longer is never used: with a wrong estimate (another person in view,
        # an estimate learnt from a held pose) the diagonals could fit it and hold it at the wrong value for good.
        mask = valid & _USE_STRAIGHT
        lim = 2 * _PAIRED
        gap = y[:lim] @ _GAP  # straight minus swapped log length of each pair (> 0: swapped is shorter)
        if (gap > 0.0).any():
            both = valid[:lim] @ _GAP_ABS == 4.0
            v_gap = noise_rel[:lim] @ _GAP_ABS + 4.0 * p.model_sigma**2
            chi = np.minimum(zs[:lim] ** 2, 25.0).reshape(2, 4, 2).sum(axis=2)
            swap = both & (gap > 0.0) & ((gap * gap > p.swap_geo_z**2 * v_gap) |
                                         ((chi[0] > p.swap_margin) & (chi[1] + p.swap_margin < chi[0])))
            if swap.any():
                swap = np.repeat(swap, 2)
                mask[:_PAIRED] &= ~swap
                mask[_PAIRED:lim] = swap
        mask &= np.isfinite(y)
        trusted = self._n >= p.trust_evidence
        # acceptance monitor: the share of a channel's (gated, confidence-weighted) readings the plane model explains
        cwm = np.where(mask, cw, 0.0)
        acc = np.array((cwm, cwm * rho)) @ _AGG_T
        have = acc[0] > 1e-6
        if have.any():
            a_step = 1.0 - np.exp((-dt / p.accept_s) * np.minimum(acc[0] / (w_frame * _RCOUNT), 1.0))
            self._acc += np.where(have, a_step * (acc[1] / np.maximum(acc[0], 1e-9) - self._acc), 0.0)
        # coherence: a run of same-sign innovations against a confident estimate is a held pose (a limb held out of
        # the plane, a turned body), not a different body - the channel is down-weighted while it lasts
        # Per slot: mean normalised innovation over ``coherence_s`` and over ``drift_s``, mean log innovation and its
        # excess over the longest a tilted segment can read, both over ``drift_s`` (rows of ``_sst``).
        innov = np.where(mask, y - self._mu_r, 0.0)
        # (the last row: of the readings corrected with the held segment's time-averaged offsets, where known)
        c_innov = innov if y_avg is None else np.where(mask, y_avg - self._mu_r, 0.0)
        if y_avg is not None and not y_full:  # (some readings without established offsets: nan)
            c_innov = np.where(y_avg == y_avg, c_innov, innov)
        zsum = np.array((mask, np.where(mask, zs, 0.0), innov, innov - np.where(mask, elong, 0.0), c_innov)) \
            @ _SLOT_AGG_T
        a_coh, a_long = 1.0 - math.exp(-dt / p.coherence_s), 1.0 - math.exp(-dt / p.drift_s)
        sst = self._sst
        sst += (np.array((a_coh, a_long, a_long, a_long, a_long))[:, None] * (zsum[0] > 0.0)) * \
            (zsum[_SST_SRC] / np.maximum(zsum[0], 1.0) - sst)  # slots without a reading keep their means
        zbar = sst[0]
        low = self._acc < p.accept_low
        lost = low & ~trusted
        if trusted.any():
            excess = np.where(trusted[_SLOT_CH], np.abs(zbar) - p.coherence_z, 0.0)
            if excess.max() > 0.0:
                cw = cw * np.exp(-8.0 * np.maximum(excess, 0.0) ** 2)[_SLOT]
        # Trust expires (see "No lock-in" in the module docstring). Contradicted: few readings explained, or their mean
        # innovation over ``drift_s`` beyond ``drift_z`` and ``drift_rel``; with the held segment's offsets known from
        # the relative depth, only if the readings corrected with them disagree too, in the same direction (a held
        # pose is explained by its offsets; a changing pose, whose averaged offsets lag, is not raw-contradicted). The
        # time counts up while contradicted and down while not.
        c = self._contra
        expire = None
        if trusted.any():
            zb, zl, dl, xl, dc = sst @ _SLOT_MEAN
            raw = (np.abs(zl) > p.drift_z) & (np.abs(dl) > p.drift_rel)
            contra = trusted & have & (low | raw)
            if contra.any() or c.any():
                cued = near = hold = None
                sgn = np.where(np.where(low, zb, zl) > 0.0, 1.0, -1.0)
                if y_avg is not None:
                    cued, near = self._plane_state()
                    # a segment that is not still: a pose changing - hold the time; still not after ``plane_wait_s``:
                    # the cue is too noisy here, use the rules without it
                    self._moving = np.where(cued, 0.0, self._moving + dt)
                    hold = ~cued & (self._moving < p.plane_wait_s)
                    contra &= ~cued | (near & raw & (np.abs(dc) > p.drift_rel) & (dc * dl > 0.0))
                    sgn = np.where(cued, np.where(dc > 0.0, 1.0, -1.0), sgn)
                step = np.where(contra, np.where(c * sgn > 0.0, c + sgn * dt, sgn * dt),
                                np.where(have, np.sign(c) * np.maximum(np.abs(c) - dt, 0.0), c))
                c[:] = step if hold is None else np.where(hold, c, step)
                c[~trusted] = 0.0
                strong = contra & (low | (np.abs(zb) > 2.0 * p.coherence_z))
                recent = (self._clock - self._expired_t) < p.identity_window_s  # given up lately, in that direction
                if max(int(((strong & (c >= p.identity_s)) | (recent & (self._expired_sgn > 0.0))).sum()),
                       int(((strong & (c <= -p.identity_s)) | (recent & (self._expired_sgn < 0.0))).sum())) \
                        >= p.identity_channels:
                    # nearly every channel strongly contradicted (or given up) in the same direction: not a pose but
                    # another person (a tracker identity swap) - whose stature the locator does not have either, so a
                    # channel that starts over on its own is held by a prior centred on the wrong stature. Start over;
                    # the caller resets the floor locator.
                    self.reset()
                    self.person_changed = True
                    return True
                # without a depth cue: readings longer than any tilt explains (parent end in the plane), else long
                young = self._n < p.trust_mature
                fast = (c >= p.trust_long_s) & (xl > p.elong_margin) & _PARENT_IN_PLANE & young
                slow = np.abs(c) >= p.trust_short_s
                if cued is not None:
                    # a young estimate (learnt in the track's first seconds, where turned bodies and waiting postures
                    # lock in) is given up quickly; one learnt over many seconds of standing only after longer
                    fast = np.where(cued, near & (np.abs(c) >= np.where(young, p.trust_long_s, p.trust_mature_s)),
                                    fast & ~hold)
                    slow &= ~hold
                expire = trusted & (fast | slow)
            elif self._moving.any():  # no contradiction episode: the next one starts its own wait
                self._moving.fill(0.0)
        elif c.any():
            c[:] = 0.0
        wt = np.where(mask, rho * cw, 0.0)  # (where, not a product: a nan of an unused reading must not leak)
        a = wt / r_var
        sums = np.array((wt, a, a * np.where(mask, y, 0.0))) @ _AGG_T
        # forgetting: in accepted evidence; while the locator has not settled also in time (its depth was wrong); and
        # an untrusted estimate that keeps failing to explain the readings forgets itself (no lock-in)
        if settled:
            decay = np.exp2(sums[0] * (-1.0 / p.half_life))
        else:
            decay = np.exp2(np.maximum(sums[0], w_frame) * (-1.0 / p.unsettled_half_life))
        if lost.any():
            decay = np.where(lost, decay * math.exp2(-w_frame / p.reject_half_life), decay)
        self._lam = self._lam * decay + sums[1]
        self._eta = self._eta * decay + sums[2]
        self._n = self._n * decay + sums[0]
        if expire is not None and expire.any():  # the estimate starts over: the prior and the new readings decide
            self._lam[expire] = 0.0
            self._eta[expire] = 0.0
            self._n[expire] = 0.0
            self._expired_t[expire] = self._clock
            self._expired_sgn[expire] = np.sign(c[expire])
            c[expire] = 0.0
        self._posterior()
        return self._maybe_publish()

    def _plane_state(self) -> tuple[np.ndarray, np.ndarray]:
        """Per channel (every reading of it), from the time-averaged relative depth: whether the held segment is known
        - the average established and the segment still (single frames within ``plane_still_m`` of the average: a
        changing pose, whose average lags, is not; nor is a cue too noisy to use) - and whether it lies near enough to
        the body plane for the correction by the averaged offsets to be reliable (both ends within ``plane_abs_m``,
        their difference within ``plane_rel`` of the length)."""
        p = self.p
        e = _EXT @ self._eplane
        w = _EXT @ self._eweight
        mv = _EXT @ self._emove
        ea, eb = e[_RA_S], e[_RB_S]
        known_r = (w[_RA_S] > 0.6) & (w[_RB_S] > 0.6) & (np.maximum(mv[_RA_S], mv[_RB_S]) < p.plane_still_m)
        near_r = known_r & (np.maximum(np.abs(ea), np.abs(eb)) < p.plane_abs_m) & \
            (np.abs(eb - ea) < p.plane_rel * self._est[_RCH_S])
        return (known_r @ _AGG_S_T) == _SCOUNT, (near_r @ _AGG_S_T) == _SCOUNT

    @staticmethod
    def _legs_straight(pts: np.ndarray, ok: np.ndarray) -> bool:
        """Both legs seen and straight: thigh and shin within about 20 degrees of each other."""
        if not ok[6:12].all():
            return False
        thigh = pts[8:10] - pts[6:8]
        shin = pts[10:12] - pts[8:10]
        dot = np.einsum("ij,ij->i", thigh, shin)
        norm = np.sqrt(np.einsum("ij,ij->i", thigh, thigh) * np.einsum("ij,ij->i", shin, shin))
        return bool((dot > 0.94 * norm).all())

    def _motion(self, ax: float, az: float, dt: float) -> float:
        """Pelvis speed (m/s) from the plane anchor: low-passed position, then low-passed velocity."""
        if self._anchor is None:
            self._anchor = (ax, az)
            self._vel = (0.0, 0.0)
            self._speed = 0.0
            self._motion_age = 0.0
            return 0.0
        self._motion_age += dt
        a = 1.0 - math.exp(-dt / 0.2)
        px, pz = self._anchor
        nx, nz = px + a * (ax - px), pz + a * (az - pz)
        self._anchor = (nx, nz)
        b = 1.0 - math.exp(-dt / 0.25)
        vx, vz = self._vel
        vx += b * ((nx - px) / dt - vx)
        vz += b * ((nz - pz) / dt - vz)
        self._vel = (vx, vz)
        self._speed = math.hypot(vx, vz)
        return self._speed

    # ------------------------------------------------------------------ publishing
    def _maybe_publish(self) -> bool:
        p = self.p
        dev = np.abs(self._mu - self._pub_mu)
        learnt = self._n >= p.learnt_evidence
        changed = abs(self._stature - self._pub_stature) > p.stature_change * self._pub_stature
        if not changed and float(dev.max()) <= min(p.sync_threshold, p.change_threshold):
            # nothing moved enough to publish (the common case): the learnt channels are in sync
            self._learnt_pub |= learnt
            self._over_since.fill(np.inf)
            return False
        newly = learnt & ~self._learnt_pub  # learnt since the last version: publish the learnt value once
        if (newly & (dev > p.sync_threshold)).any():
            changed = True
        else:
            self._learnt_pub |= newly  # already in sync
        if not changed and float(dev.max()) > p.change_threshold:
            big = dev > p.change_threshold
            sig = dev * dev > p.change_sigmas**2 * self._var
            # learning: publish when the estimate moved by more than its noise, or is now much better informed
            learning = ~learnt & big & (sig | (self._var < p.info_step**2 * self._pub_var))
            # learnt: only a change that persists (a pose held for a moment is not a different body)
            off = learnt & sig & (dev > p.maintain_threshold)
            self._over_since = np.where(off, np.minimum(self._over_since, self._clock), np.inf)
            changed = bool(learning.any() or (self._clock - self._over_since >= p.maintain_s).any())
        else:
            self._over_since.fill(np.inf)
        if not changed:
            return False
        self._learnt_pub = learnt.copy()
        self._over_since.fill(np.inf)
        self._pub_mu = self._mu.copy()
        self._pub_var = self._var.copy()
        self._pub_stature = self._stature
        self._pub_len = np.exp(self._mu)
        self._scale = scale_from_lengths(self._pub_len, self._stature)
        self.version += 1
        return True


def signature(scale: BodyScale) -> np.ndarray:
    """Appearance-free identity vector: limb and girdle lengths relative to stature (used to keep player identity)."""
    lm, _ = pose_landmarks(Pose.rest().quat, scale)
    out = []
    for name in _MEASURED:
        s = SEGMENT_INDEX[name]
        out.append(float(np.linalg.norm(lm[SEGMENT_CHILD[s]] - lm[SEGMENT_PARENT[s]])) / scale.stature_m)
    out.append(scale.stature_m / 1.7)
    return np.array(out, dtype=np.float32)


__all__ = ["BodyParams", "BodyEstimator", "CHANNELS", "SEGMENT_JOINTS", "scale_from_lengths", "signature"]
