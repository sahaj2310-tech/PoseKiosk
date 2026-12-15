"""Corrective cues: at most two stable, directional corrections per frame (docs/ARCHITECTURE.md section 9.4 item 7).

A cue says *which* element to fix and *which way* to move it, in the visitor's own terms. It is a machine-readable
key plus numbers; turning it into a phrase, an arrow or speech is the application's job.

**Candidates** (``cue_candidates``)

* *wrong facing* and *cannot see* nudges - they outrank everything else, because a form correction issued on bad
  evidence is the fastest way to lose a visitor's trust (research note R3 section 5);
* *active elements with the lowest closeness* and *constraints with the largest z* - ranked on one scale, the
  **score the visitor would gain by fixing the element**: the live achievement / compliance are re-evaluated with
  that element (and whatever hangs on it kinematically) set to perfect. A lagging arm among otherwise finished limbs
  therefore ranks high, and a constraint is cued when breaking it really costs score. A segment that is off by about
  the same angle as the segment it hangs on is *explained* by that one: a wrong upper arm speaks for its forearm and
  hand, and a leaning trunk speaks for the arms and the head it drags along - one cue for the root cause;
* *relations not met* (hands not together, hand not on the knee) on the same scale.

The runner asks for form candidates only once the visitor has stopped making forward progress: a correction is for
someone who has settled in the wrong place, not for someone who is still on the way.

**Direction of a segment correction** (``segment_corrections``). The matcher compares in the image, so the target and
the observed direction of a segment are rebuilt in the camera frame from its output: the unit predicted image
direction, rotated by the signed in-plane error ``seg_dphi`` for the observation; the out-of-plane tilts from the
foreshortening (``acos(|v| / m)``, observed tilt = target tilt + ``seg_dtheta``); the unobservable depth sign taken
from the target. Each of the two components (in-plane turn, tilt change) is discounted by the evidence the matcher
assigned to it - never cue what cannot be seen. The difference *target minus observed* is rotated to the world with
``CameraModel.r_wc`` and to the body frame with the fitted heading, and its dominant axis names the correction:

    +X left / -X right        +Y raise / -Y lower        +Z forward / -Z back        (the visitor's own left and right)

**Keys**

    segment.<segment name>.<raise|lower|left|right|forward|back>      e.g.  segment.l_upper_arm.raise
    relation.<relation name>.<closer|raise|lower|left|right|forward|back>   (name = label, or "<landmark a>-<landmark b>")
    facing.turn_left | facing.turn_right                                (turn toward the visitor's own left / right)
    visibility.cannot_see | visibility.lost                             (element = the active segment covered worst, if any)
    visibility.step_back | step_forward | step_left | step_right        (part of what the leg moves is outside the picture
    visibility.out_of_view                                               and a step of ``distance`` metres brings it back /
                                                                         no step of at most ``step_max_m`` does)

**Outside the picture** (``out_of_view_cue``). When the system cannot see well enough, it first asks *why*: an active
landmark that was not measured and whose predicted position (the personalised target at the fitted heading) - or whose
extrapolated observed position - lies outside the image is outside the picture, not hidden. The same nudge is given
while the grade is shown, when part of what the leg moves is outside the picture and the rest is graded
(``Grade.framed_out``: less of the movement is checked until the visitor steps). The camera model then says
which step brings every such landmark back into the picture: away from the camera (a hand above the top of the
picture), or sideways toward the middle of the image (a hand beyond its side); the direction is given in the
visitor's body frame like every other cue, so a visitor standing side-on is told to step to their own left or right. A camera looking down cannot
show a hand far above its own height at any reasonable distance: the cue then says ``out_of_view`` and names the
element, so the application can explain instead of asking for a step that would not help.

**Authored cue ids** (``CompiledExercise.cues``) are attached to a generated cue by name convention, most specific
match first, case-insensitive; ``<base>`` is the element without its ``l_`` / ``r_`` prefix, so one authored phrase
serves both sides of a mirrored exercise:

    <key>   <kind>.<element>   <element>.<verb>   <element>   <kind>.<base>.<verb>   <kind>.<base>   <base>.<verb>   <base>   <kind>

The matching id is returned in ``Cue.authored``; the application shows ``exercise.cues[cue.authored][language]`` when it
is set and its generic phrase for ``cue.key`` otherwise.

**Stability** (``CueSelector``). A candidate must lead for a short time before it is shown, a shown cue stays for a
minimum time, and it is displaced only by a clearly more important one; the verb of a shown cue has its own
hysteresis, and the order of the two slots changes only on a clear difference. No flicker by construction.
"""
from __future__ import annotations

import math
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np

from ..core.camera import CameraModel
from ..core.rot import rot_y
from ..core.skeleton_def import (
    LANDMARK_NAMES,
    NUM_SEGMENTS,
    SEGMENT_CHILD,
    SEGMENT_INDEX,
    SEGMENT_NAMES,
    SEGMENT_PARENT,
    SEGMENT_UPSTREAM,
)
from ..core.types import Observation, Relation
from .grade import Grade, GradeParams
from .matcher import GridMatch, TargetSpec

KIND_SEGMENT = "segment"
KIND_RELATION = "relation"
KIND_FACING = "facing"
KIND_VISIBILITY = "visibility"

#: Verb of a correction along each body axis: (positive direction, negative direction).
AXIS_VERBS: tuple[tuple[str, str], ...] = (("left", "right"), ("raise", "lower"), ("forward", "back"))
VERB_CLOSER = "closer"

_TINY = 1e-6
_ZERO3 = np.zeros(3, dtype=np.float32)
_ZERO3.setflags(write=False)


def _chain_depth(name: str) -> int:
    ups = SEGMENT_UPSTREAM.get(name, ())
    return 0 if not ups else 1 + max(_chain_depth(u) for u in ups)


#: Direct kinematic upstream segments of each segment (indices), from ``SEGMENT_UPSTREAM``.
_PARENTS: tuple[tuple[int, ...], ...] = tuple(
    tuple(SEGMENT_INDEX[u] for u in SEGMENT_UPSTREAM.get(name, ())) for name in SEGMENT_NAMES
)
#: Segments ordered so that every segment comes after its upstream segments.
_TOPO_ORDER: tuple[int, ...] = tuple(sorted(range(NUM_SEGMENTS), key=lambda s: _chain_depth(SEGMENT_NAMES[s])))


@dataclass(slots=True)
class CueParams:
    """Tunable constants of cue generation and of the temporal selection."""

    max_cues: int = 2  #: corrections shown at once
    # ---- candidates
    show_above: float = 0.15  #: priority (score the fix would gain, 0..1) a candidate needs to appear
    drop_below: float = 0.07  #: priority below which a shown cue is released once its minimum time is over
    min_angle_deg: float = 8.0  #: no directional segment cue for a smaller angular error
    min_evidence: float = 0.30  #: an element measured worse than this is never cued
    active_deficit: float = 0.12  #: an active element is a candidate when ``1 - closeness`` reaches this
    constraint_z: float = 1.0  #: a constraint is a candidate when its residual reaches this many tolerances
    absorb_ratio: float = 0.6  #: an upstream segment explains a downstream one when its angular error is this share of it
    absorb_z: float = 0.5  #: ... and it is itself beyond its dead-band by at least this many tolerances
    contact_offset: float = 0.05  #: a relation with an expected offset below this (stature fractions) is a contact
    vertical_bias: float = 1.2  #: raise / lower wins against a sideways or depth component up to this much larger
    facing_priority: float = 1.1  #: wrong facing outranks every form cue
    visibility_priority: float = 1.3  #: "cannot see you" outranks everything
    view_margin: float = 0.005  #: share of the image size along each border that already counts as outside the picture
    step_max_m: float = 1.0  #: longest step an "outside the picture" cue suggests
    step_inc_m: float = 0.25  #: step sizes tried, in increments of this
    # ---- stability
    lead_s: float = 0.8  #: a form candidate must lead for this long before it is shown
    urgent_lead_s: float = 0.3  #: the same for facing / visibility nudges
    min_show_s: float = 1.5  #: a shown cue stays at least this long
    replace_ratio: float = 1.4  #: a challenger must be this many times more important to displace a shown cue
    verb_ratio: float = 1.3  #: the dominant axis must beat the shown verb's axis by this factor to change the verb


@dataclass(slots=True)
class Cue:
    """One correction. ``direction`` is in the body frame: +X the visitor's left, +Y up, +Z the visitor's forward."""

    key: str  #: machine-readable id, e.g. ``segment.l_upper_arm.raise`` (grammar in the module docstring)
    kind: str  #: ``segment`` | ``relation`` | ``facing`` | ``visibility``
    element: str  #: segment name, relation name, or "" when the cue concerns the whole body
    direction: np.ndarray  #: float32[3] unit vector the element (a segment's child end) should move along; zeros if none
    magnitude_deg: float  #: segment: angular error (deg); facing: heading error (deg); otherwise 0
    priority: float  #: form cues: the score the fix would gain (0..1); nudges: fixed values above 1
    verb: str = ""  #: last component of the key
    distance: float = 0.0  #: relations: distance beyond the full-marks radius, in stature fractions
    authored: str = ""  #: authored cue id of the exercise attached by name convention ("" = use the generic phrase)
    since_s: float = 0.0  #: time the cue was first shown (set by ``CueSelector``)

    def to_dict(self) -> dict[str, object]:
        """Plain-data form for the engine protocol (``cues: [{key, element, dir, deg, priority, ...}]``)."""
        return {
            "key": self.key, "kind": self.kind, "element": self.element,
            "dir": [float(x) for x in self.direction], "deg": float(self.magnitude_deg),
            "priority": float(self.priority), "distance": float(self.distance), "authored": self.authored,
        }


# ------------------------------------------------------------------------------------------------------------- geometry
def body_from_camera(camera: CameraModel, heading: float) -> np.ndarray:
    """3x3 rotation taking camera-frame vectors to the body frame of a person with the given heading."""
    return (rot_y(float(heading)).T @ camera.r_wc).astype(np.float32)


def classify_direction(vec_b: np.ndarray, vertical_bias: float = 1.0) -> tuple[np.ndarray, str, int]:
    """Unit direction, verb and dominant axis of a body-frame correction vector (``(zeros, "", -1)`` for a null vector).

    ``vertical_bias`` > 1 favours raise / lower when the vertical component is nearly as large as the largest one:
    an arm that has to go "up and out" by equal amounts is told to go up, which is how a person would say it.
    """
    v = np.asarray(vec_b, dtype=np.float32)
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    n = math.sqrt(x * x + y * y + z * z)
    if n < _TINY:
        return _ZERO3, "", -1
    ax, ay, az = abs(x), abs(y) * vertical_bias, abs(z)
    axis = 1 if (ay >= ax and ay >= az) else (0 if ax >= az else 2)
    comp = (x, y, z)[axis]
    return (v / n).astype(np.float32), AXIS_VERBS[axis][0 if comp > 0.0 else 1], axis


def segment_corrections(
    grid: GridMatch,
    t: int,
    h: int,
    targets_b: np.ndarray,
    camera: CameraModel,
    heading: float,
    segments: Sequence[int] | np.ndarray | None = None,
    weigh_evidence: bool = True,
    depth_sign_tilt: float = 0.30,
) -> tuple[np.ndarray, np.ndarray]:
    """Body-frame correction of the child end of segments at grid cell ``(t, h)``.

    Args:
        grid: matcher output of the current frame.
        t, h: path sample and heading index of the graded cell.
        targets_b: float32[NUM_LANDMARKS, 3] personalised landmarks of path sample ``t`` (metric segment lengths).
        camera: the camera the grid was computed with.
        heading: the fitted heading (rad) of cell ``h``.
        segments: indices of the segments wanted (default: all).
        weigh_evidence: discount the in-plane and the tilt component by the evidence the matcher gave them.
        depth_sign_tilt: |sin(tilt)| of the *target* from which its depth sign is trusted in full. A target that
            lies almost in the image plane has no depth sign to lend to the observation, so the toward / away part
            of the correction is faded out below this value instead of being guessed.

    Returns:
        ``(correction float32[n, 3], angle float32[n])``: *target minus observed* unit direction of each segment in
        the body frame (the way its child end has to move; its length is the chord of the error, shrunk by the
        evidence), and the angle in radians between the two reconstructed directions.
    """
    idx = np.arange(NUM_SEGMENTS, dtype=np.intp) if segments is None else np.asarray(segments, dtype=np.intp)
    pi, ci = SEGMENT_PARENT[idx], SEGMENT_CHILD[idx]
    uv = grid.uv[t, h]
    depth = grid.depth[t, h]
    tb = np.asarray(targets_b, dtype=np.float32)
    v_hat = uv[ci] - uv[pi]  # [n, 2] predicted image vector
    n_hat = np.sqrt((v_hat * v_hat).sum(axis=1))
    seg = tb[ci] - tb[pi]
    seg_len = np.sqrt((seg * seg).sum(axis=1))  # metres
    z_seg = 0.5 * (depth[pi] + depth[ci])
    m = np.maximum(camera.f * seg_len / np.maximum(z_seg, grid.params.min_depth), _TINY)  # in-plane full length, px
    cos_hat = np.clip(n_hat / m, 0.0, 1.0)
    th_hat = np.arccos(cos_hat)
    th = np.clip(th_hat + grid.seg_dtheta[t, h, idx], 0.0, 0.5 * math.pi)
    u_hat = v_hat / np.maximum(n_hat, _TINY)[:, None]
    dphi = grid.seg_dphi[t, h, idx]
    c, s = np.cos(dphi), np.sin(dphi)
    u_obs = np.stack((c * u_hat[:, 0] - s * u_hat[:, 1], s * u_hat[:, 0] + c * u_hat[:, 1]), axis=1)
    sign = np.where(depth[ci] >= depth[pi], 1.0, -1.0).astype(np.float32)  # depth sign taken from the target
    sin_hat = np.sqrt(np.maximum(1.0 - cos_hat * cos_hat, 0.0))
    cos_obs, sin_obs = np.cos(th), np.sin(th)

    n = idx.shape[0]
    d_hat = np.empty((n, 3), dtype=np.float32)  # target direction, camera frame
    d_mid = np.empty((n, 3), dtype=np.float32)  # observed in-plane direction with the target's tilt
    d_obs = np.empty((n, 3), dtype=np.float32)  # observed direction
    d_hat[:, :2] = cos_hat[:, None] * u_hat
    d_hat[:, 2] = sign * sin_hat
    d_mid[:, :2] = cos_hat[:, None] * u_obs
    d_mid[:, 2] = d_hat[:, 2]
    d_obs[:, :2] = cos_obs[:, None] * u_obs
    d_obs[:, 2] = sign * sin_obs
    in_plane = d_hat - d_mid
    tilt = d_mid - d_obs
    tilt[:, 2] *= np.clip(sin_hat / max(depth_sign_tilt, _TINY), 0.0, 1.0)
    if weigh_evidence and grid.seg_k_phi is not None and grid.seg_k_theta is not None:
        in_plane = in_plane * np.sqrt(grid.seg_k_phi[t, h, idx])[:, None]
        tilt = tilt * np.sqrt(grid.seg_k_theta[t, h, idx])[:, None]
    corr_b = (in_plane + tilt) @ body_from_camera(camera, heading).T
    angle = np.arccos(np.clip((d_hat * d_obs).sum(axis=1), -1.0, 1.0))
    return corr_b.astype(np.float32), angle.astype(np.float32)


def relation_name(relation: Relation) -> str:
    """Name of a relation inside cue keys: its label (lower case, non-alphanumerics folded to ``_``) or ``a-b``."""
    label = re.sub(r"[^0-9a-z]+", "_", relation.label.strip().lower()).strip("_")
    return label or f"{LANDMARK_NAMES[relation.a]}-{LANDMARK_NAMES[relation.b]}"


# ------------------------------------------------------------------------------------------------------ authored ids
def authored_index(ids: Collection[str] | Mapping[str, object] | None) -> dict[str, str]:
    """Lower-case lookup table of an exercise's authored cue ids (``CompiledExercise.cues`` or its keys)."""
    return {str(i).strip().lower(): str(i) for i in (ids or ())}


def match_authored(cue: Cue, index: Mapping[str, str]) -> str:
    """The authored cue id attached to ``cue`` by the name convention of the module docstring ("" if none)."""
    if not index:
        return ""
    kind, element, verb = cue.kind, cue.element, cue.verb
    names = [cue.key]
    if element:
        names += [f"{kind}.{element}", f"{element}.{verb}", element]
        if element[:2] in ("l_", "r_"):
            base = element[2:]
            names += [f"{kind}.{base}.{verb}", f"{kind}.{base}", f"{base}.{verb}", base]
    names.append(kind)
    for name in names:
        hit = index.get(name.lower())
        if hit is not None:
            return hit
    return ""


# ---------------------------------------------------------------------------------------------------------- candidates
def lost_cue(params: CueParams | None = None) -> Cue:
    """The nudge for "there is no observation of this person at all"."""
    p = params or CueParams()
    return Cue(key=f"{KIND_VISIBILITY}.lost", kind=KIND_VISIBILITY, element="", direction=_ZERO3, magnitude_deg=0.0,
               priority=p.visibility_priority, verb="lost")


def facing_cue(facing_error: float, params: CueParams | None = None) -> Cue:
    """The nudge for a wrong facing. ``facing_error`` = recommended facing minus fitted heading (rad, signed)."""
    p = params or CueParams()
    left = facing_error > 0.0  # a larger heading means turned further toward the visitor's own left
    verb = "turn_left" if left else "turn_right"
    direction = np.array([1.0 if left else -1.0, 0.0, 0.0], dtype=np.float32)
    return Cue(key=f"{KIND_FACING}.{verb}", kind=KIND_FACING, element="", direction=direction,
               magnitude_deg=abs(math.degrees(facing_error)), priority=p.facing_priority, verb=verb)


def _constraints_missing(grade_: Grade, gp: GradeParams | None) -> bool:
    """The grade is withheld because constraints were not reported although what the leg moves was (a hidden leg
    while the arms move): name the constraint then."""
    gp = gp or GradeParams()
    return (grade_.con_lack is not None and grade_.con_measured < gp.see_constraints - 1e-6
            and grade_.measured >= gp.see_measured - 1e-6 and grade_.view_ok)


def _cannot_see_cue(grid: GridMatch, t: int, h: int, grade_: Grade, importance: np.ndarray | None, p: CueParams,
                    gp: GradeParams | None = None) -> Cue:
    element = ""
    gp_ = gp or GradeParams()
    if _constraints_missing(grade_, gp):
        element = SEGMENT_NAMES[int(np.argmax(grade_.con_lack))]
    elif (grade_.act_lack is not None and grade_.measured < gp_.see_measured - 1e-6
          and float(np.max(grade_.act_lack)) > 0.0):
        # Withheld because part of what the leg moves was not reported: name the most important unreported element.
        imp = np.ones(NUM_SEGMENTS, dtype=np.float32) if importance is None else np.asarray(importance, dtype=np.float32)
        element = SEGMENT_NAMES[int(np.argmax(np.where(grade_.act_lack > 0.0, grade_.act_lack * (0.5 + imp), -1.0)))]
    elif bool(grade_.active.any()):
        # The active element covered worst: not measured at all, or moving mostly along the line of sight.
        seen = grade_.cover if grade_.cover is not None else grid.seg_evidence[t, h] * grid.seg_vis[t, h]
        imp = np.ones(NUM_SEGMENTS, dtype=np.float32) if importance is None else np.asarray(importance, dtype=np.float32)
        missing = np.where(grade_.active, imp * (1.0 - np.clip(seen, 0.0, 1.0)), -1.0)
        element = SEGMENT_NAMES[int(np.argmax(missing))]
    return Cue(key=f"{KIND_VISIBILITY}.cannot_see", kind=KIND_VISIBILITY, element=element, direction=_ZERO3,
               magnitude_deg=0.0, priority=p.visibility_priority, verb="cannot_see")


def _inside(uv: np.ndarray, depth: np.ndarray, camera: CameraModel, margin: float, min_depth: float) -> np.ndarray:
    mx, my = margin * camera.width, margin * camera.height
    return ((uv[..., 0] >= mx) & (uv[..., 0] <= camera.width - mx) & (uv[..., 1] >= my)
            & (uv[..., 1] <= camera.height - my) & (depth > min_depth))


def out_of_view_cue(
    grid: GridMatch,
    t: int,
    h: int,
    grade_: Grade,
    spec: TargetSpec,
    targets_b: np.ndarray,
    camera: CameraModel,
    obs: Observation,
    heading: float,
    root_w: np.ndarray,
    importance: np.ndarray | None = None,
    params: CueParams | None = None,
    grade_params: GradeParams | None = None,
) -> Cue | None:
    """The nudge for "part of what this leg moves is outside the picture", or ``None`` when nothing active is.

    When the grade is withheld because constraints were not reported (``Grade.con_lack``), the unreported
    constraint landmarks are considered as well (feet below the picture of a visitor standing too close).

    An active landmark (an end of an active segment or of an active relation) counts as outside the picture when the
    observation did not measure it (confidence below the matcher's ``min_conf``) and either its predicted position at
    grid cell ``(t, h)`` or its reported (extrapolated) position lies outside the image. The cue names the most
    important active segment concerned and the shortest step (in ``step_inc_m`` increments up to ``step_max_m``) that
    brings every such landmark into the picture: away from the camera for an exit at the top or bottom, toward the
    middle of the image for an exit at a side (the other one is tried next). ``direction`` is that step in the
    visitor's body frame and ``distance`` its length in metres; when no step helps the key is
    ``visibility.out_of_view`` with a zero direction.
    """
    p = params or CueParams()
    active = np.asarray(grade_.active, dtype=bool)
    rel_active = np.asarray(grade_.rel_active, dtype=bool)
    if not (active.any() or rel_active.any()):
        return None
    imp = np.ones(NUM_SEGMENTS, dtype=np.float32) if importance is None else np.asarray(importance, dtype=np.float32)
    # Importance of every landmark = that of the most important active segment it ends (relations: their weight).
    lm_imp = np.zeros(len(LANDMARK_NAMES), dtype=np.float32)
    for s in np.flatnonzero(active):
        for lm in (SEGMENT_PARENT[s], SEGMENT_CHILD[s]):
            lm_imp[lm] = max(lm_imp[lm], float(imp[s]))
    for r in np.flatnonzero(rel_active):
        rel = spec.relations[r]
        for lm in (rel.a, rel.b):
            lm_imp[lm] = max(lm_imp[lm], float(rel.weight))
    con_seg = np.zeros(NUM_SEGMENTS, dtype=bool)
    if _constraints_missing(grade_, grade_params):
        con_seg = (~active) & (np.asarray(grade_.con_lack, dtype=np.float32) > 1e-3)
        for s in np.flatnonzero(con_seg):
            for lm in (SEGMENT_PARENT[s], SEGMENT_CHILD[s]):
                lm_imp[lm] = max(lm_imp[lm], 1e-3 * float(imp[s]))
    wanted = lm_imp > 0.0
    unmeasured = np.asarray(obs.conf, dtype=np.float32) < grid.params.min_conf
    margin = p.view_margin
    predicted_out = ~_inside(grid.uv[t, h], grid.depth[t, h], camera, margin, grid.params.min_depth)
    reported_out = ~_inside(np.asarray(obs.xy, dtype=np.float32), np.ones(len(LANDMARK_NAMES), dtype=np.float32), camera,
                            0.0, 0.0)
    out = wanted & unmeasured & (predicted_out | reported_out)
    if not out.any():
        return None
    out_idx = np.flatnonzero(out)
    # Name the most important active segment with an end outside the picture.
    hit = np.isin(SEGMENT_CHILD, out_idx) | np.isin(SEGMENT_PARENT, out_idx)
    seg_score = np.where(active & hit, imp + 0.01 * np.isin(SEGMENT_CHILD, out_idx), -1.0)
    if float(seg_score.max()) < 0.0 and con_seg.any():  # only constraints are outside: name the most important one
        seg_score = np.where(con_seg & hit, imp + 0.01 * np.isin(SEGMENT_CHILD, out_idx), -1.0)
    element = SEGMENT_NAMES[int(np.argmax(seg_score))] if float(seg_score.max()) >= 0.0 else ""
    if not element:  # only relation ends are outside: name the relation
        for r in np.flatnonzero(rel_active):
            rel = spec.relations[r]
            if out[rel.a] or out[rel.b]:
                element = relation_name(rel)
                break
    # Which step brings every one of them back into the picture? Out at the top or bottom: away from the camera first;
    # out at a side only: toward the middle of the picture first (a step back would help through perspective too,
    # but sideways is what a person would do).
    world = (np.asarray(targets_b, dtype=np.float32)[out_idx] @ rot_y(float(heading)).T
             + np.asarray(root_w, dtype=np.float32).reshape(1, 3))
    u_now, v_now = grid.uv[t, h, out_idx, 0], grid.uv[t, h, out_idx, 1]
    away = np.array([0.0, 0.0, -1.0], dtype=np.float32)  # +Z points toward the kiosk
    sideways = None
    if float(u_now.min()) < margin * camera.width:
        sideways = np.array([1.0, 0.0, 0.0], dtype=np.float32)  # image left edge: toward world +X
    elif float(u_now.max()) > (1.0 - margin) * camera.width:
        sideways = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
    vertical = float(v_now.min()) < margin * camera.height or float(v_now.max()) > (1.0 - margin) * camera.height
    options = [away] if sideways is None else ([away, sideways] if vertical else [sideways, away])
    steps = np.arange(1, int(math.floor(p.step_max_m / max(p.step_inc_m, 1e-3) + 1e-9)) + 1) * p.step_inc_m
    for way in options:
        for d in steps:
            uv, depth = camera.project(world + float(d) * way)
            if bool(_inside(uv, depth, camera, margin, grid.params.min_depth).all()):
                direction, verb, _ = classify_direction(rot_y(float(heading)).T @ way)
                verb = f"step_{verb}"
                return Cue(key=f"{KIND_VISIBILITY}.{verb}", kind=KIND_VISIBILITY, element=element, direction=direction,
                           magnitude_deg=0.0, priority=p.visibility_priority, verb=verb, distance=float(d))
    return Cue(key=f"{KIND_VISIBILITY}.out_of_view", kind=KIND_VISIBILITY, element=element, direction=_ZERO3,
               magnitude_deg=0.0, priority=p.visibility_priority, verb="out_of_view")


def cue_candidates(
    grid: GridMatch,
    t: int,
    h: int,
    grade_: Grade,
    spec: TargetSpec,
    targets_b: np.ndarray,
    camera: CameraModel,
    obs: Observation | None,
    heading: float,
    *,
    facing_error: float = 0.0,
    importance: np.ndarray | None = None,
    params: CueParams | None = None,
    grade_params: GradeParams | None = None,
    authored: Mapping[str, str] | None = None,
    form: bool = True,
    root_w: np.ndarray | None = None,
    view_limited: bool = False,
) -> list[Cue]:
    """Every correction worth considering in this frame, most important first (no temporal logic).

    Args:
        grid, t, h: matcher output and the graded cell (goal or overshoot sample, fitted heading).
        grade_: the grade of that cell.
        spec: the ``TargetSpec`` the grid was computed with.
        targets_b: float32[NUM_LANDMARKS, 3] personalised landmarks of sample ``t``.
        camera: the camera the grid was computed with.
        obs: the observation (needed for the direction of relation cues only).
        heading: fitted heading (rad) of cell ``h``.
        facing_error: recommended facing minus fitted heading (rad) when the facing is outside the acceptable
            range, 0 when it is fine.
        importance: float32[NUM_SEGMENTS] author-facing importance, used to name the element that is seen worst.
        params: thresholds; defaults to ``CueParams()``.
        grade_params: the ``GradeParams`` the grade was computed with (power-mean exponent, compliance floor).
        authored: lookup table from :func:`authored_index` for attaching authored cue ids.
        form: False restricts the result to the facing / visibility nudges (the runner does this while the visitor
            is still getting on with the movement: a correction is for someone who has settled in the wrong place).
        root_w: float32[3] floor point of the visitor; with it a visibility nudge says whether part of what the leg
            moves is outside the picture and which step brings it back (:func:`out_of_view_cue`).
        view_limited: the grade counts as seen but only the coverage gate holds the score down (the measured part is
            in the pose): say what cannot be seen, as when the gate is closed, instead of correcting form.
    """
    p = params or CueParams()
    gp = grade_params or GradeParams()
    out: list[Cue] = []
    if facing_error != 0.0:
        out.append(facing_cue(facing_error, p))
    if not grade_.can_see or view_limited:
        nudge = None
        if root_w is not None and obs is not None:
            nudge = out_of_view_cue(grid, t, h, grade_, spec, targets_b, camera, obs, heading, root_w, importance, p,
                                    gp)
        out.append(nudge if nudge is not None else _cannot_see_cue(grid, t, h, grade_, importance, p, gp))
        return _finish(out, authored)
    if (root_w is not None and obs is not None and grade_.framed_out is not None
            and bool(np.any(grade_.framed_out))):
        # Graded on what the picture shows, but part of what the leg moves is outside it: say which step brings it
        # back (less of the movement is checked meanwhile).
        nudge = out_of_view_cue(grid, t, h, grade_, spec, targets_b, camera, obs, heading, root_w, importance, p, gp)
        if nudge is not None:
            out.append(nudge)
    if not form:
        return _finish(out, authored)

    active = grade_.active
    w = grade_.weight
    z = grade_.z
    close = np.clip(grade_.closeness, 0.0, 1.0)
    r_count = len(spec.relations)
    r_active = grade_.rel_active
    r_w = grade_.rel_weight if grade_.rel_weight is not None else np.zeros(r_count, dtype=np.float32)
    r_close = np.clip(grade_.rel_closeness, 0.0, 1.0)
    r_z = grade_.rel_z

    # The live (un-gated) score, rebuilt from the grade so that "what would fixing X gain" can be asked of it:
    # achievement = (sum of w * closeness^p over active elements)^(1/p), compliance from the weighted z^2 of the rest.
    power = gp.power
    close_p = close**power
    lift = np.where(active, w * (1.0 - close_p), 0.0)  # what perfecting an active segment adds to the power sum
    drag = np.where(active, 0.0, w * z * z)  # what a constraint segment adds to the squared deviation
    s_act = float(np.where(active, w * close_p, 0.0).sum())
    d2 = float(drag.sum())
    if r_count:
        s_act += float((r_w * r_close**power)[r_active].sum())
        d2 += float((r_w * r_z * r_z)[~r_active].sum())
    has_active = bool(active.any()) or bool(r_count and r_active.any())
    span = 1.0 - gp.compliance_min

    def score_with(extra_lift: float, less_drag: float) -> float:
        a = min(max(s_act + extra_lift, 0.0), 1.0) ** (1.0 / power) if has_active else 1.0
        return a * (gp.compliance_min + span * math.exp(-0.5 * max(d2 - less_drag, 0.0)))

    now = score_with(0.0, 0.0)

    # ---- segments: what is visibly off, what explains what, and what fixing each root cause would gain ----------
    measured = (grid.seg_evidence[t, h] * grid.seg_vis[t, h]) >= p.min_evidence
    err_deg = np.degrees(grid.seg_err_eff[t, h])
    off = measured & (err_deg >= p.min_angle_deg)
    worth = off & np.where(active, (1.0 - close) >= p.active_deficit, z >= p.constraint_z)  # worth a cue on its own
    if bool(worth.any()):
        # A segment that is off by about the same angle as the segment it hangs on is explained by that one (an arm
        # on a leaning trunk): the root-most segment of such a chain speaks for all of it.
        root = np.full(NUM_SEGMENTS, -1, dtype=np.intp)
        for s in _TOPO_ORDER:
            if not off[s]:
                continue
            root[s] = s
            for up in _PARENTS[s]:
                if off[up] and z[up] >= p.absorb_z and err_deg[up] >= p.absorb_ratio * err_deg[s]:
                    root[s] = root[up]
                    break
        gains: list[tuple[float, int]] = []
        for r in np.unique(root[worth]):
            members = root == r
            gain = score_with(float(lift[members].sum()), float(drag[members].sum())) - now
            if gain >= p.drop_below:
                gains.append((gain, int(r)))
        gains.sort(key=lambda g: -g[0])
        gains = gains[: p.max_cues + 2]
        if gains:
            corr, _ = segment_corrections(grid, t, h, targets_b, camera, heading, [r for _, r in gains])
            for row, (gain, s) in enumerate(gains):
                direction, verb, _ = classify_direction(corr[row], p.vertical_bias)
                if not verb:
                    continue
                name = SEGMENT_NAMES[s]
                out.append(Cue(key=f"{KIND_SEGMENT}.{name}.{verb}", kind=KIND_SEGMENT, element=name, direction=direction,
                               magnitude_deg=float(err_deg[s]), priority=float(gain), verb=verb))

    # ---- relations not met ----------------------------------------------------------------------------------------
    if r_count:
        r_seen = grid.rel_evidence[t, h] * grid.rel_vis[t, h]
        r_bc = None
        for r, rel in enumerate(spec.relations):
            if float(r_seen[r]) < p.min_evidence:
                continue
            if bool(r_active[r]):
                if 1.0 - float(r_close[r]) < p.active_deficit:
                    continue
                gain = score_with(float(r_w[r]) * (1.0 - float(r_close[r]) ** power), 0.0) - now
            else:
                if float(r_z[r]) < p.constraint_z:
                    continue
                gain = score_with(0.0, float(r_w[r]) * float(r_z[r]) ** 2) - now
            if gain < p.drop_below:
                continue
            direction, verb = _ZERO3, VERB_CLOSER
            if obs is not None:
                # How landmark a has to move relative to landmark b, from the image offsets at the pair's depth.
                d_px = (grid.uv[t, h, rel.a] - grid.uv[t, h, rel.b]) - (obs.xy[rel.a] - obs.xy[rel.b])
                z_ab = 0.5 * float(grid.depth[t, h, rel.a] + grid.depth[t, h, rel.b])
                vec_c = np.array([d_px[0], d_px[1], 0.0], dtype=np.float32) * (z_ab / camera.f)
                if r_bc is None:
                    r_bc = body_from_camera(camera, heading)
                direction, way, _ = classify_direction(r_bc @ vec_c, p.vertical_bias)
                if float(np.linalg.norm(rel.offset_b)) > p.contact_offset and way:
                    verb = way  # a placement, not a contact: say which way
            name = relation_name(rel)
            out.append(Cue(key=f"{KIND_RELATION}.{name}.{verb}", kind=KIND_RELATION, element=name, direction=direction,
                           magnitude_deg=0.0, priority=float(gain), verb=verb, distance=float(grid.rel_resid[t, h, r])))
    return _finish(out, authored)


def _finish(cues: list[Cue], authored: Mapping[str, str] | None) -> list[Cue]:
    cues.sort(key=lambda c: -c.priority)
    if authored:
        for c in cues:
            c.authored = match_authored(c, authored)
    return cues


# ----------------------------------------------------------------------------------------------------------- selection
@dataclass(slots=True)
class _Shown:
    ident: tuple[str, str]
    cue: Cue
    t_shown: float


class CueSelector:
    """Temporal selection: turns each frame's candidates into at most ``max_cues`` stable cues.

    * a candidate is shown only after it has stayed above ``show_above`` for ``lead_s`` (``urgent_lead_s`` for facing
      and visibility nudges);
    * a shown cue stays for at least ``min_show_s``; afterwards it is released when its priority falls below
      ``drop_below``;
    * when both slots are taken, a challenger displaces the weaker cue only if it is ``replace_ratio`` times more
      important and that cue has had its minimum time (a nudge may pre-empt a form cue at once);
    * the verb of a shown cue changes only when another axis clearly dominates (``verb_ratio``);
    * the first cue of the returned list is the one to show when there is room for one only; the order changes only
      on a clear difference and not more often than every ``min_show_s``.
    """

    __slots__ = ("params", "_shown", "_since", "_t_order")

    def __init__(self, params: CueParams | None = None) -> None:
        self.params: CueParams = params or CueParams()
        self._shown: list[_Shown] = []
        self._since: dict[tuple[str, str], float] = {}
        self._t_order = -math.inf

    def reset(self, keep_nudges: bool = False) -> None:
        """Drop the shown cues and lead timers (the goal changed: old corrections are stale).

        With ``keep_nudges`` the facing / visibility nudges stay as they are: they do not depend on the goal, and a
        nudge that blinks at every leg change would be exactly the flicker this class exists to prevent.
        """
        if keep_nudges:
            self._shown = [s for s in self._shown if _urgent(s.cue)]
            self._since = {ident: t for ident, t in self._since.items() if ident[0] in (KIND_FACING, KIND_VISIBILITY)}
        else:
            self._shown.clear()
            self._since.clear()
        self._t_order = -math.inf

    @property
    def shown(self) -> list[Cue]:
        """The cues currently shown, in display order."""
        return [s.cue for s in self._shown]

    def select(self, candidates: Sequence[Cue], t_s: float) -> list[Cue]:
        """Advance to time ``t_s`` with this frame's candidates and return the cues to show (at most ``max_cues``)."""
        p = self.params
        t_s = float(t_s)
        best: dict[tuple[str, str], Cue] = {}
        for c in candidates:
            ident = (c.kind, c.element)
            cur = best.get(ident)
            if cur is None or c.priority > cur.priority:
                best[ident] = c

        # Lead timers: how long each candidate has been important without interruption.
        since = self._since
        for ident, c in best.items():
            if c.priority >= p.show_above:
                since.setdefault(ident, t_s)
        for ident in [i for i in since if i not in best or best[i].priority < p.drop_below]:
            del since[ident]

        # Refresh what is on screen; release what has had its time and is no longer needed.
        kept: list[_Shown] = []
        for slot in self._shown:
            slot.cue = self._refresh(slot.cue, best.get(slot.ident))
            if t_s - slot.t_shown < p.min_show_s or slot.cue.priority >= p.drop_below:
                kept.append(slot)
        self._shown = kept

        # Admit candidates that have led long enough.
        on_screen = {s.ident for s in kept}
        ready = [
            (ident, c) for ident, c in best.items()
            if ident not in on_screen and c.priority >= p.show_above
            and t_s - since.get(ident, t_s) >= (p.urgent_lead_s if _urgent(c) else p.lead_s) - 1e-9
        ]
        ready.sort(key=lambda item: -item[1].priority)
        for ident, c in ready:
            if len(self._shown) < p.max_cues:
                self._shown.append(_Shown(ident, replace(c, since_s=t_s), t_s))
                continue
            if not self._shown:
                break  # max_cues == 0
            pos = min(range(len(self._shown)), key=lambda i: self._shown[i].cue.priority)
            weakest = self._shown[pos]
            had_its_time = t_s - weakest.t_shown >= p.min_show_s
            pre_empt = _urgent(c) and not _urgent(weakest.cue)
            if (had_its_time or pre_empt) and c.priority >= p.replace_ratio * weakest.cue.priority:
                self._shown[pos] = _Shown(ident, replace(c, since_s=t_s), t_s)

        # Display order: most important first, changed only on a clear difference and not too often.
        if len(self._shown) >= 2 and t_s - self._t_order >= p.min_show_s:
            first, second = self._shown[0], self._shown[1]
            if second.cue.priority >= p.replace_ratio * first.cue.priority and second.cue.priority > first.cue.priority:
                self._shown[0], self._shown[1] = second, first
                self._t_order = t_s
        return [s.cue for s in self._shown]

    def _refresh(self, shown: Cue, new: Cue | None) -> Cue:
        """Update a shown cue from this frame's candidate, keeping its verb unless another axis clearly dominates."""
        if new is None:
            return replace(shown, priority=0.0)
        out = replace(new, since_s=shown.since_s)
        if new.verb == shown.verb or shown.kind in (KIND_FACING, KIND_VISIBILITY) or VERB_CLOSER in (new.verb, shown.verb):
            return out
        old_axis, old_sign = _verb_axis(shown.verb)
        new_axis, _ = _verb_axis(new.verb)
        if old_axis < 0 or new_axis < 0:
            return out
        still = float(new.direction[old_axis]) * old_sign  # how far the new correction still points the old way
        if abs(float(new.direction[new_axis])) >= self.params.verb_ratio * max(still, 0.0):
            return out
        return replace(out, key=shown.key, verb=shown.verb, authored=shown.authored)


def _urgent(cue: Cue) -> bool:
    return cue.kind in (KIND_FACING, KIND_VISIBILITY)


def _verb_axis(verb: str) -> tuple[int, float]:
    for axis, (pos, neg) in enumerate(AXIS_VERBS):
        if verb == pos:
            return axis, 1.0
        if verb == neg:
            return axis, -1.0
    return -1, 0.0


__all__ = [
    "KIND_SEGMENT", "KIND_RELATION", "KIND_FACING", "KIND_VISIBILITY", "AXIS_VERBS", "VERB_CLOSER", "CueParams", "Cue",
    "CueSelector", "body_from_camera", "classify_direction", "segment_corrections", "relation_name", "authored_index",
    "match_authored", "lost_cue", "facing_cue", "out_of_view_cue", "cue_candidates",
]
