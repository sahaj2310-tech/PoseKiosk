"""Personalised reprojection matcher (docs/ARCHITECTURE.md section 9.2).

Instead of lifting noisy 2D keypoints to 3D, the authored target is rebuilt with the visitor's own body scale, placed
where the visitor stands, viewed through the calibrated camera under a set of candidate headings, and compared with the
detected keypoints in image space - segment by segment, with every comparison weighted by how well a single camera can
observe it.

For one segment (image vectors: predicted ``v_hat``, observed ``v``; ``m`` = image length the segment would have if it
lay in the image plane at its depth):

* in-plane direction error      ``dphi   = angle(v_hat, v)``
* out-of-plane tilt             ``th_hat = acos(|v_hat| / m)``,  ``th = acos(|v| / m)``
* angular error, minimised over the unobservable depth sign
                                ``e = acos(cos th_hat * cos th * cos dphi + sin th_hat * sin th)``

Measurement noise is propagated into both components. A component the camera cannot resolve is shrunk toward zero
before it is judged ("never penalise what cannot be seen") and lowers the segment's evidence, so every score comes with
an explicit statement of how much of it was actually measured.

If a *baseline* pose is supplied (neutral standing, or the previous key pose of a movement), the same computation is
run on the baseline's own projection, giving each element's **observable excursion** - how far the camera can see the
element travel between baseline and target. Grading (``posekiosk.scoring.grade``) uses it so that a visitor who simply
stays in the baseline pose scores exactly zero.

Known limit (by design, see ``tests/scoring/test_matcher.py``): two segment directions that are mirror images through
the plane normal to the line of sight project identically, so the matcher cannot tell them apart and scores them the
same. The compiler's view planning keeps salient segments away from that configuration by choosing the facing, and an
optional learned depth cue (``Observation.z_rel``) breaks the tie where a pose network provides one.

Everything is vectorised over ``T`` samples of a movement path and ``H`` candidate headings.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..core.camera import CameraModel
from ..core.rot import rot_y
from ..core.skeleton_def import DERIVED_PAIRS, NUM_BASE_LANDMARKS, NUM_SEGMENTS, SEGMENT_CHILD, SEGMENT_PARENT
from ..core.types import MatchResult, Observation, Relation

_TINY = 1e-9


@dataclass(slots=True)
class MatchParams:
    """Tunable constants of the matcher. Angles in radians, lengths in pixels unless noted."""

    min_conf: float = 0.15  #: landmarks below this confidence are treated as not observed
    len_rel_sigma: float = 0.06  #: relative uncertainty of personalised segment length and depth
    sin_floor: float = 0.30  #: floor on sin(tilt) when converting foreshortening noise to tilt noise
    min_px: float = 2.0  #: floor on a projected segment length when computing direction noise
    min_reliability: float = 0.08  #: an element counts toward ``coverage`` above this reliability
    coverage_lo: float = 0.20  #: at or below this coverage the baseline-free score gain is ``coverage_min_gain``
    coverage_hi: float = 0.50  #: at or above this coverage the baseline-free score is not reduced
    coverage_min_gain: float = 0.35
    critical_cap: float = 0.50  #: score cap when a critical element clearly fails
    critical_fail_below: float = 0.35
    critical_min_reliability: float = 0.25
    heading_prior_sigma: float = math.radians(60.0)
    heading_prior_floor: float = 0.90
    depth_cue_gain: float = 0.6  #: 0..1 trust in a model-provided relative depth (``Observation.z_rel``) for the depth sign
    depth_cue_min_tilt: float = 0.25  #: |sin(tilt)| below which a depth difference is too small to carry a sign
    fit_share: float = 0.25  #: how much the plateau-free geometric fit influences heading / phase selection
    fit_sigma_scale: float = 0.5  #: width of the fit kernel as a fraction of each segment's tolerance scale
    min_depth: float = 0.2  #: metres; anything closer to the camera plane is treated as not projectable
    #: Share of the image width / height along each border inside which a landmark counts as possibly outside the
    #: picture (``GridMatch.seg_in_frame``): a pose network may drop a landmark at the edge, and the visitor's body
    #: differs a little from its personalised target. Nothing has to be reported there.
    frame_margin: float = 0.02


@dataclass(slots=True)
class TargetSpec:
    """Scoring parameters of one compiled target or movement path (arrays only).

    ``tol`` is the dead-band: an angular error inside it counts as perfect. ``falloff`` is the tolerance scale: how
    fast credit decays beyond the dead-band, and the yardstick against which measurement noise is judged.
    """

    weights: np.ndarray  #: float32[NUM_SEGMENTS] used by the baseline-free score (pose identification)
    tol: np.ndarray  #: float32[NUM_SEGMENTS] dead-band (rad)
    falloff: np.ndarray  #: float32[NUM_SEGMENTS] tolerance scale (rad)
    critical: np.ndarray  #: bool[NUM_SEGMENTS]
    relations: list[Relation] = field(default_factory=list)
    visibility: np.ndarray | None = None  #: float32[T or 1, Hv, NUM_LANDMARKS] predicted landmark visibility
    vis_headings: np.ndarray | None = None  #: float32[Hv] headings (rad) of the visibility grid
    expected_heading: float = 0.0  #: rad; the facing the exercise asks for

    @classmethod
    def uniform(cls, tol_deg: float = 12.0, falloff_deg: float = 15.0) -> "TargetSpec":
        """Equal weights on every segment - handy for tests and for pose identification."""
        return cls(
            weights=np.full(NUM_SEGMENTS, 1.0 / NUM_SEGMENTS, dtype=np.float32),
            tol=np.full(NUM_SEGMENTS, math.radians(tol_deg), dtype=np.float32),
            falloff=np.full(NUM_SEGMENTS, math.radians(falloff_deg), dtype=np.float32),
            critical=np.zeros(NUM_SEGMENTS, dtype=bool),
        )


@dataclass(slots=True)
class GridMatch:
    """Full result of one matcher evaluation over path samples (T) and headings (H)."""

    headings: np.ndarray  #: float32[H]
    raw: np.ndarray  #: float32[T, H] baseline-free evidence-weighted mean score
    coverage: np.ndarray  #: float32[T, H] share of ``TargetSpec.weights`` that was observable
    #: float32[T, H] graded score * heading prior * geometric-fit factor (what selection maximises), computed with
    #: weights that are the same for every candidate: the predicted visibility at the expected facing, never the
    #: candidate's own (a candidate must not gain by predicting the worst-fitting element hidden)
    objective: np.ndarray
    fit: np.ndarray  #: float32[T, H] plateau-free geometric fit in [0, 1] (peaked at the best heading / phase; same weights)
    critical_failed: np.ndarray  #: bool[T, H]
    seg_score: np.ndarray  #: float32[T, H, S] precision kernel exp(-z^2/2), z = max(0, err_eff - tol) / falloff
    seg_reliability: np.ndarray  #: float32[T, H, S] weight of the segment in the baseline-free mean
    seg_evidence: np.ndarray  #: float32[T, H, S] how well the segment was actually measured (0..1), excluding seg_vis
    seg_quality: np.ndarray  #: float32[T, H, S] measurement quality the view allows for a fully visible segment (0..1)
    seg_conf: np.ndarray  #: float32[S] sqrt of the product of the two endpoint confidences (0 = not observed)
    seg_vis: np.ndarray  #: float32[T, H, S] visibility the compiler predicted for the segment (1 when unknown)
    seg_err: np.ndarray  #: float32[T, H, S] angular error (rad)
    seg_err_eff: np.ndarray  #: float32[T, H, S] angular error after shrinking unobservable components (rad)
    seg_dphi: np.ndarray  #: float32[T, H, S] signed in-plane error (rad), + = observed is counter-clockwise of target in the image
    seg_dtheta: np.ndarray  #: float32[T, H, S] observed tilt minus target tilt (rad)
    seg_exc_eff: np.ndarray | None  #: float32[T, H, S] observable excursion baseline→target (rad); None without baseline
    rel_score: np.ndarray  #: float32[T, H, R]
    rel_reliability: np.ndarray  #: float32[T, H, R]
    rel_evidence: np.ndarray  #: float32[T, H, R]
    rel_quality: np.ndarray  #: float32[T, H, R] measurement quality for a fully visible relation (0..1)
    rel_conf: np.ndarray  #: float32[R] sqrt of the product of the two landmark confidences
    rel_vis: np.ndarray  #: float32[T, H, R]
    rel_resid: np.ndarray  #: float32[T, H, R] distance beyond the relation's radius, stature fractions (after shrink)
    rel_exc_resid: np.ndarray | None  #: float32[T, H, R] the same residual for the baseline pose; None without baseline
    uv: np.ndarray  #: float32[T, H, L, 2] projected personalised target
    depth: np.ndarray  #: float32[T, H, L]
    params: MatchParams
    #: float32[T, H, S] evidence (0..1) of the in-plane direction component / of the out-of-plane tilt component of
    #: each segment - the two factors the error shrink is built from. Exposed so that corrective cues can discount
    #: the component this view cannot resolve exactly as the score does (``posekiosk.scoring.cues``).
    seg_k_phi: np.ndarray | None = None
    seg_k_theta: np.ndarray | None = None
    #: bool[T, H, S] / [T, H, R]: both ends of the element's personalised target project inside the image, at least
    #: ``MatchParams.frame_margin`` from its borders. An element outside the picture is one the view cannot show (like
    #: a predicted self-occlusion): it need not be reported for the frame to be a measurement, and it still counts as
    #: unmeasured in the coverage - the gate decides whether what the picture shows is enough (the visitor is told
    #: which step brings it back).
    seg_in_frame: np.ndarray | None = None
    rel_in_frame: np.ndarray | None = None
    #: bool[S] / [R]: something was reported at each end of the element - the landmark itself, or for a derived
    #: midpoint at least one of its two parents. False = the element is missing altogether (hidden, not merely
    #: unmeasurable: a side view's far ear dropped by a pose network leaves ``ear_mid`` unreported but present).
    seg_present: np.ndarray | None = None
    rel_present: np.ndarray | None = None
    #: float32[T, H, S] / [T, H, R]: predicted visibility at the nearest grid heading *and* its two neighbours
    #: (smallest): an element in view from every heading near the fitted one, not at the edge of a self-occlusion -
    #: the elements a frame must report to count as a measurement (``GradeParams.clear_vis``)
    seg_vis_clear: np.ndarray | None = None
    rel_vis_clear: np.ndarray | None = None

    def best_heading(self, t: int) -> int:
        return int(np.argmax(self.objective[t]))

    def best(self) -> tuple[int, int]:
        """Indices ``(t, h)`` of the best path sample and heading."""
        t, h = np.unravel_index(int(np.argmax(self.objective)), self.objective.shape)
        return int(t), int(h)

    def score_at(self, t: int, h: int) -> float:
        """Baseline-free 0..1 score at one grid cell (coverage gain and critical cap applied, heading prior not)."""
        s = float(self.raw[t, h]) * float(_coverage_gain(self.coverage[t, h], self.params))
        if bool(self.critical_failed[t, h]):
            s = min(s, self.params.critical_cap)
        return s

    def result(self, t: int | None = None, h: int | None = None, phase: float = 0.0) -> MatchResult:
        if t is None and h is None:
            t, h = self.best()
        elif h is None:
            h = self.best_heading(int(t))  # type: ignore[arg-type]
        elif t is None:
            t = int(np.argmax(self.objective[:, h]))
        t, h = int(t), int(h)  # type: ignore[arg-type]
        return MatchResult(
            score=self.score_at(t, h),
            raw_score=float(self.raw[t, h]),
            coverage=float(self.coverage[t, h]),
            heading=float(self.headings[h]),
            seg_score=self.seg_score[t, h].copy(),
            seg_reliability=self.seg_reliability[t, h].copy(),
            seg_err=self.seg_err[t, h].copy(),
            rel_score=self.rel_score[t, h].copy(),
            rel_reliability=self.rel_reliability[t, h].copy(),
            target_xy=self.uv[t, h].copy(),
            target_depth=self.depth[t, h].copy(),
            critical_failed=bool(self.critical_failed[t, h]),
            phase=float(phase),
        )


def _coverage_gain(coverage: np.ndarray | float, p: MatchParams) -> np.ndarray:
    c = np.asarray(coverage, dtype=np.float32)
    x = np.clip((c - p.coverage_lo) / max(p.coverage_hi - p.coverage_lo, _TINY), 0.0, 1.0)
    return p.coverage_min_gain + (1.0 - p.coverage_min_gain) * x


def heading_prior(headings: np.ndarray, expected: float, p: MatchParams) -> np.ndarray:
    """Soft preference for the facing an exercise asks for: 1 at ``expected``, decaying to ``heading_prior_floor``."""
    d = np.arctan2(np.sin(headings - expected), np.cos(headings - expected))
    g = np.exp(-0.5 * (d / p.heading_prior_sigma) ** 2)
    return (p.heading_prior_floor + (1.0 - p.heading_prior_floor) * g).astype(np.float32)


def view_bearing(root_w: np.ndarray) -> float:
    """Heading (rad) at which a visitor standing at floor point ``root_w`` faces the camera (the camera is at the world
    origin's floor position, looking along -Z). On the camera's axis it is 0; a visitor standing to the side must turn
    toward the camera by this much to show it the view a visitor on the axis shows at heading 0. Visibility tables and
    planned facings are camera-relative (computed for a visitor on the axis): the camera-relative heading of a visitor
    at world heading ``psi`` is ``psi - view_bearing(root_w)``."""
    root = np.asarray(root_w, dtype=np.float64).reshape(-1)
    return float(math.atan2(-root[0], -root[2]))


def _uniform_circle(grid: np.ndarray) -> float | None:
    """The step (rad) of a grid of headings that covers the full circle in equal ascending steps, else None."""
    n = grid.shape[0]
    if n < 3:
        return None
    step = (2.0 * math.pi) / n
    d = np.diff(grid.astype(np.float64))
    return step if bool(np.all(np.abs(d - step) < 1e-4)) else None


def _lookup_visibility(spec: TargetSpec, headings: np.ndarray, t_count: int, robust: bool = False) -> np.ndarray | None:
    """Predicted landmark visibility ``[T, H, L]`` at the candidate (camera-relative) headings, or None.

    The tables sample a continuous function of the heading (silhouettes are soft, ``posekiosk.kinematics.body_volume``) on
    the compiler's grid; between grid headings it is interpolated linearly around the circle. (The nearest grid heading
    turned a smooth silhouette into a step half-way between two grid headings - where the planner's acceptable range
    ends - so a heading fit a few degrees off flipped an element from fully visible to hidden: ARCHITECTURE 9.2.)
    A grid that is not a uniform full circle falls back to the nearest grid heading.

    ``robust``: the smallest of the nearest grid heading and its two neighbours - a landmark that is in view from every
    heading near the fitted one (not at the edge of a self-occlusion)."""
    if spec.visibility is None or spec.vis_headings is None:
        return None
    grid = np.asarray(spec.vis_headings, dtype=np.float32)
    vis = np.asarray(spec.visibility, dtype=np.float32)
    if vis.ndim == 2:
        vis = vis[None]
    n = vis.shape[1]
    step = None if robust else _uniform_circle(grid)
    if step is not None:
        x = np.mod(headings.astype(np.float64) - float(grid[0]), 2.0 * math.pi) / step  # [H] in grid steps
        i0 = np.floor(x).astype(np.intp) % n
        frac = (x - np.floor(x)).astype(np.float32)[None, :, None]
        vis = (1.0 - frac) * vis[:, i0, :] + frac * vis[:, (i0 + 1) % n, :]
    else:
        d = np.arctan2(np.sin(headings[:, None] - grid[None, :]), np.cos(headings[:, None] - grid[None, :]))
        idx = np.argmin(np.abs(d), axis=1)  # [H]
        if robust and n >= 3:
            vis = np.minimum(np.minimum(vis[:, idx, :], vis[:, (idx - 1) % n, :]), vis[:, (idx + 1) % n, :])
        else:
            vis = vis[:, idx, :]  # [T or 1, H, L]
    if vis.shape[0] == 1 and t_count > 1:
        vis = np.broadcast_to(vis, (t_count,) + vis.shape[1:])
    return vis


@dataclass(slots=True)
class _SegmentCompare:
    err: np.ndarray
    err_eff: np.ndarray
    dphi_signed: np.ndarray
    dtheta: np.ndarray
    k_phi: np.ndarray
    k_th: np.ndarray


def _compare_segments(
    v_hat: np.ndarray,
    m: np.ndarray,
    v: np.ndarray,
    sig_pair: np.ndarray,
    scale2: np.ndarray,
    p: MatchParams,
    flip: np.ndarray | None = None,
) -> _SegmentCompare:
    """Observable angular error between predicted image vectors ``v_hat [T, H, S, 2]`` and vectors ``v`` (broadcastable).

    ``m [T, H, S]`` is the in-plane full length of each segment in pixels, ``sig_pair [S]`` the combined pixel noise of
    its two endpoints, ``scale2 [S]`` the squared tolerance scale. ``flip [T, H, S]`` (0..1) moves the error toward the
    opposite depth sign where a learned depth cue says so.
    """
    n_hat = np.linalg.norm(v_hat, axis=-1)
    n_obs = np.linalg.norm(v, axis=-1)
    cross = v_hat[..., 0] * v[..., 1] - v_hat[..., 1] * v[..., 0]
    dot = v_hat[..., 0] * v[..., 0] + v_hat[..., 1] * v[..., 1]
    dphi_signed = np.arctan2(cross, dot)
    dphi = np.abs(dphi_signed)
    rho_hat = np.clip(n_hat / m, 0.0, 1.0)
    rho = np.clip(n_obs / m, 0.0, 1.0)
    th_hat = np.arccos(rho_hat)
    th = np.arccos(rho)
    sin_hat = np.sqrt(np.maximum(1.0 - rho_hat * rho_hat, 0.0))
    sin_obs = np.sqrt(np.maximum(1.0 - rho * rho, 0.0))
    cos_dphi = np.cos(dphi)
    err = np.arccos(np.clip(rho_hat * rho * cos_dphi + sin_hat * sin_obs, -1.0, 1.0))
    dtheta = th - th_hat
    b_th = np.abs(dtheta)
    if flip is not None:
        err_flip = np.arccos(np.clip(rho_hat * rho * cos_dphi - sin_hat * sin_obs, -1.0, 1.0))
        err = (1.0 - flip) * err + flip * err_flip
        b_th = (1.0 - flip) * b_th + flip * (th + th_hat)

    # Propagate pixel noise and length/depth uncertainty into the two components.
    sig_phi = np.minimum(sig_pair / np.maximum(n_obs, p.min_px), math.pi)
    coupling = np.sqrt(rho_hat * rho)  # cos of the mean tilt: how much an in-plane turn moves the 3D direction
    b_phi = coupling * dphi
    sig_phi_eff = coupling * sig_phi
    sig_rho = np.sqrt((sig_pair / m) ** 2 + (rho * p.len_rel_sigma) ** 2)
    sig_th = sig_rho / np.maximum(np.sin(0.5 * (th + th_hat)), p.sin_floor)
    # Evidence of each component: noise is judged against the tolerance scale - noise much smaller than the
    # admissible variation costs nothing, noise equal to it halves the evidence.
    k_phi = scale2 / (scale2 + sig_phi_eff**2)
    k_th = scale2 / (scale2 + sig_th**2)
    num = k_phi * b_phi**2 + k_th * b_th**2
    den = b_phi**2 + b_th**2
    shrink = np.sqrt(np.where(den > 1e-12, num / np.maximum(den, 1e-12), 1.0))
    return _SegmentCompare(err=err, err_eff=err * shrink, dphi_signed=dphi_signed, dtheta=dtheta, k_phi=k_phi, k_th=k_th)


def match_grid(
    targets_b: np.ndarray,
    spec: TargetSpec,
    obs: Observation,
    camera: CameraModel,
    root_w: np.ndarray,
    headings: np.ndarray,
    stature_m: float,
    params: MatchParams | None = None,
    baseline_b: np.ndarray | None = None,
) -> GridMatch:
    """Compare personalised target landmarks with one observation over path samples and candidate headings.

    Args:
        targets_b: float32[T, NUM_LANDMARKS, 3] (or [NUM_LANDMARKS, 3]) grounded target landmarks in the body frame,
            already built with the visitor's body scale (``posekiosk.kinematics.fk.pose_landmarks``).
        spec: dead-bands, tolerance scales, relations and predicted visibility of the target.
        obs: the visitor's landmarks in the image (derived midpoints filled).
        camera: calibrated camera.
        root_w: float32[3] floor point below the visitor's pelvis in the world frame.
        headings: float32[H] candidate headings in radians.
        stature_m: the visitor's stature, used to normalise relation distances.
        baseline_b: optional float32[NUM_LANDMARKS, 3] personalised landmarks of the pose the leg starts from; when
            given, the observable excursion of every element from baseline to target is returned as well.
    """
    p = params or MatchParams()
    targets_b = np.asarray(targets_b, dtype=np.float32)
    if targets_b.ndim == 2:
        targets_b = targets_b[None]
    headings = np.atleast_1d(np.asarray(headings, dtype=np.float32))
    t_count = targets_b.shape[0]
    h_count = headings.shape[0]
    root_w = np.asarray(root_w, dtype=np.float32)

    # ---- place and project the target under every heading ----------------------------------------------------------
    rot = rot_y(headings)  # [H, 3, 3]
    world = np.einsum("hij,tlj->thli", rot, targets_b) + root_w  # [T, H, L, 3]
    uv, depth = camera.project(world)  # [T, H, L, 2], [T, H, L]
    projectable = depth > p.min_depth  # [T, H, L]
    mx, my = p.frame_margin * camera.width, p.frame_margin * camera.height
    in_image = (projectable & (uv[..., 0] >= mx) & (uv[..., 0] <= camera.width - mx) & (uv[..., 1] >= my)
                & (uv[..., 1] <= camera.height - my))  # [T, H, L] inside the picture, clear of its borders

    conf = np.where(obs.conf >= p.min_conf, obs.conf, 0.0).astype(np.float32)  # [L]
    sigma = np.asarray(obs.sigma_px, dtype=np.float32)
    # Present: the landmark was reported, or - a derived midpoint - at least one of its parents was.
    present = conf > 0.0
    if present.shape[0] > NUM_BASE_LANDMARKS:
        present = present.copy()
        present[NUM_BASE_LANDMARKS:] |= present[DERIVED_PAIRS[:, 0]] | present[DERIVED_PAIRS[:, 1]]
    # Predicted self-occlusion and the facing asked for are camera-relative: a visitor off the camera's axis shows the
    # camera the view of an on-axis visitor turned by the bearing.
    bearing = view_bearing(root_w)
    vis = _lookup_visibility(spec, headings - np.float32(bearing), t_count)  # [T, H, L] or None
    # Selection (``objective``, ``fit``) compares every candidate heading and path sample on the same elements, weighted
    # by what the view planned for the leg shows (the predicted visibility at the expected facing, averaged over the
    # path) - never by what each candidate itself predicts. A candidate-dependent weight lets every hypothesis choose its
    # own data: an element predicted hidden at a candidate drops out of that candidate's weighted mean, which replaces
    # its fit by the mean of the rest, so the headings at which the worst-fitting element is predicted hidden win.
    # The fit then drifted into exactly those headings: the knee-lift march's only moving part, the far thigh, was
    # predicted hidden 4-13 deg beyond the visitor's true heading and a correct visitor standing inside the acceptable
    # range was withheld (E4 re-run on scoring-v2-final: 33 % of correct goal trials; ARCHITECTURE 9.2). Grading still
    # uses the candidate's own prediction (what may be required and what must not be penalised at the chosen heading);
    # real occlusion lowers the pose network's own confidence, which the selection weights keep.
    vis_sel = _lookup_visibility(spec, np.array([spec.expected_heading], dtype=np.float32), t_count)  # [T, 1, L]
    if vis_sel is not None:
        vis_sel = np.mean(vis_sel, axis=0, keepdims=True)  # [1, 1, L]: the same weight for every path sample
    vis_clear = _lookup_visibility(spec, headings - np.float32(bearing), t_count, robust=True)
    if vis_clear is not None and vis_clear.shape[-1] > NUM_BASE_LANDMARKS:
        # A derived midpoint is reported only when both of its parents are (fk.fill_derived_observation): it must be
        # reported only where both parents are clearly in view (the far ear of a side view may be dropped).
        vis_clear = np.array(vis_clear, dtype=np.float32, copy=True)
        n = NUM_BASE_LANDMARKS
        vis_clear[..., n:] = np.minimum(vis_clear[..., n:], np.minimum(vis_clear[..., DERIVED_PAIRS[:, 0]],
                                                                       vis_clear[..., DERIVED_PAIRS[:, 1]]))

    # ---- segments ---------------------------------------------------------------------------------------------------
    pi, ci = SEGMENT_PARENT, SEGMENT_CHILD
    v_hat = uv[:, :, ci, :] - uv[:, :, pi, :]  # [T, H, S, 2]
    seg_len = np.linalg.norm(targets_b[:, ci, :] - targets_b[:, pi, :], axis=-1)  # [T, S] metres
    z_seg = 0.5 * (depth[:, :, pi] + depth[:, :, ci])  # [T, H, S]
    m = np.maximum(camera.f * seg_len[:, None, :] / np.maximum(z_seg, p.min_depth), _TINY)  # [T, H, S] px
    v = obs.xy[ci] - obs.xy[pi]  # [S, 2]
    sig_pair = np.sqrt(sigma[pi] ** 2 + sigma[ci] ** 2)  # [S] px
    tol = np.asarray(spec.tol, dtype=np.float32)
    falloff = np.maximum(np.asarray(spec.falloff, dtype=np.float32), 1e-4)
    scale2 = falloff * falloff

    # Optional learned depth cue: where the pose network says a segment tilts the other way in depth than the target
    # does, move from the benefit-of-the-doubt error toward the opposite-sign error.
    flip = None
    if obs.z_rel is not None and p.depth_cue_gain > 0.0:
        ell = np.maximum(seg_len, 1e-4)[:, None, :]  # [T, 1, S]
        s_obs = np.clip((obs.z_rel[ci] - obs.z_rel[pi]) / ell, -1.0, 1.0)  # signed sin(tilt) claimed by the model
        s_hat = np.clip((depth[:, :, ci] - depth[:, :, pi]) / ell, -1.0, 1.0)  # signed sin(tilt) of the target
        span = max(2.0 * p.depth_cue_min_tilt, 1e-3)
        strength = np.clip(np.abs(s_obs) / span, 0.0, 1.0) * np.clip(np.abs(s_hat) / span, 0.0, 1.0)
        disagree = (s_obs * s_hat < 0.0) & (np.abs(s_obs) > p.depth_cue_min_tilt) & (np.abs(s_hat) > p.depth_cue_min_tilt)
        flip = np.where(disagree, p.depth_cue_gain * strength, 0.0)

    cmp_obs = _compare_segments(v_hat, m, v, sig_pair, scale2, p, flip)
    err_eff = cmp_obs.err_eff
    over = np.maximum(err_eff - tol, 0.0)
    seg_score = np.exp(-0.5 * (over / falloff) ** 2).astype(np.float32)  # [T, H, S]

    seg_ok = projectable[:, :, pi] & projectable[:, :, ci]
    seg_in_frame = in_image[:, :, pi] & in_image[:, :, ci]
    seg_conf = conf[pi] * conf[ci]  # [S]
    seg_rel = seg_conf * 0.5 * (cmp_obs.k_phi + cmp_obs.k_th) * seg_ok
    # Quality the view allows: a segment counts as measurable when at least one of its two components is resolved.
    seg_quality = (np.sqrt(np.maximum(cmp_obs.k_phi, cmp_obs.k_th)) * seg_ok).astype(np.float32)
    seg_conf_root = np.sqrt(seg_conf).astype(np.float32)
    seg_evidence = (seg_conf_root * seg_quality).astype(np.float32)
    seg_sel = seg_rel if vis_sel is None else seg_rel * (vis_sel[:, :, pi] * vis_sel[:, :, ci])  # selection weight
    if vis is not None:
        seg_vis = (vis[:, :, pi] * vis[:, :, ci]).astype(np.float32)
        seg_rel = seg_rel * seg_vis
        seg_vis_clear = (vis_clear[:, :, pi] * vis_clear[:, :, ci]).astype(np.float32)
    else:
        seg_vis = np.ones((t_count, h_count, NUM_SEGMENTS), dtype=np.float32)
        seg_vis_clear = seg_vis
    seg_rel = seg_rel.astype(np.float32)

    # ---- baseline: the same observable-error computation on the baseline pose's own projection --------------------
    seg_exc_eff = None
    uv0 = None
    if baseline_b is not None:
        base = np.asarray(baseline_b, dtype=np.float32)
        world0 = np.einsum("hij,lj->hli", rot, base) + root_w  # [H, L, 3]
        uv0, _ = camera.project(world0)  # [H, L, 2]
        v0 = (uv0[:, ci, :] - uv0[:, pi, :])[None]  # [1, H, S, 2]
        seg_exc_eff = _compare_segments(v_hat, m, v0, sig_pair, scale2, p).err_eff.astype(np.float32)

    # ---- baseline-free aggregate over segments ---------------------------------------------------------------------
    w = np.asarray(spec.weights, dtype=np.float32)  # [S]
    seg_num = (w * seg_rel * seg_score).sum(axis=-1)  # [T, H]
    seg_den = (w * seg_rel).sum(axis=-1)
    seg_cov = (w * (seg_rel >= p.min_reliability)).sum(axis=-1)
    total_w = float(w.sum())
    # The same sums with the selection weights (see ``vis_sel`` above).
    sel_num = (w * seg_sel * seg_score).sum(axis=-1)
    sel_den = (w * seg_sel).sum(axis=-1)
    sel_cov = (w * (seg_sel >= p.min_reliability)).sum(axis=-1)
    # Plateau-free geometric fit: the dead-band makes ``seg_score`` flat near the optimum, which is right for grading
    # but useless for deciding *which* heading or phase explains the observation best. ``fit`` stays peaked.
    fit_sigma = np.maximum(p.fit_sigma_scale * falloff, math.radians(2.0))
    seg_fit = np.exp(-0.5 * (err_eff / fit_sigma) ** 2)
    fit = np.where(sel_den > 1e-6, (w * seg_sel * seg_fit).sum(axis=-1) / np.maximum(sel_den, 1e-6), 0.0)
    critical = np.asarray(spec.critical, dtype=bool)
    crit_fail = np.any(
        critical & (seg_rel >= p.critical_min_reliability) & (seg_score < p.critical_fail_below), axis=-1
    )  # [T, H]
    crit_sel = np.any(critical & (seg_sel >= p.critical_min_reliability) & (seg_score < p.critical_fail_below), axis=-1)

    # ---- relations (relative placement / contact constraints) ------------------------------------------------------
    r_count = len(spec.relations)
    rel_exc_resid = None
    if r_count:
        ra = np.array([r.a for r in spec.relations], dtype=np.int64)
        rb = np.array([r.b for r in spec.relations], dtype=np.int64)
        radius = np.array([r.radius for r in spec.relations], dtype=np.float32)
        r_fall = np.maximum(np.array([r.falloff for r in spec.relations], dtype=np.float32), 1e-4)
        r_w = np.array([r.weight for r in spec.relations], dtype=np.float32)
        r_crit = np.array([r.critical for r in spec.relations], dtype=bool)
        o_hat = uv[:, :, ra, :] - uv[:, :, rb, :]  # [T, H, R, 2]
        o = obs.xy[ra] - obs.xy[rb]  # [R, 2]
        z_ab = 0.5 * (depth[:, :, ra] + depth[:, :, rb])
        m_ref = np.maximum(camera.f * float(stature_m) / np.maximum(z_ab, p.min_depth), _TINY)  # px per stature
        sig_d = np.sqrt(sigma[ra] ** 2 + sigma[rb] ** 2) / m_ref
        fall2 = r_fall * r_fall
        k_rel = fall2 / (fall2 + sig_d**2)
        shrink_rel = np.sqrt(k_rel)
        dist = np.linalg.norm(o - o_hat, axis=-1) / m_ref  # stature fractions
        rel_resid = np.maximum(dist * shrink_rel - radius, 0.0).astype(np.float32)
        rel_score = np.exp(-0.5 * (rel_resid / r_fall) ** 2).astype(np.float32)
        rel_ok = projectable[:, :, ra] & projectable[:, :, rb]
        rel_in_frame = in_image[:, :, ra] & in_image[:, :, rb]
        rel_present = present[ra] & present[rb]
        rel_rel = conf[ra] * conf[rb] * k_rel * rel_ok
        rel_quality = (shrink_rel * rel_ok).astype(np.float32)
        rel_conf_root = np.sqrt(conf[ra] * conf[rb]).astype(np.float32)
        rel_evidence = (rel_conf_root * rel_quality).astype(np.float32)
        rel_sel = rel_rel if vis_sel is None else rel_rel * (vis_sel[:, :, ra] * vis_sel[:, :, rb])
        if vis is not None:
            rel_vis = (vis[:, :, ra] * vis[:, :, rb]).astype(np.float32)
            rel_rel = rel_rel * rel_vis
            rel_vis_clear = (vis_clear[:, :, ra] * vis_clear[:, :, rb]).astype(np.float32)
        else:
            rel_vis = np.ones((t_count, h_count, r_count), dtype=np.float32)
            rel_vis_clear = rel_vis
        rel_rel = rel_rel.astype(np.float32)
        if uv0 is not None:
            o0 = (uv0[:, ra, :] - uv0[:, rb, :])[None]  # [1, H, R, 2]
            dist0 = np.linalg.norm(o0 - o_hat, axis=-1) / m_ref
            rel_exc_resid = np.maximum(dist0 * shrink_rel - radius, 0.0).astype(np.float32)
        rel_num = (r_w * rel_rel * rel_score).sum(axis=-1)
        rel_den = (r_w * rel_rel).sum(axis=-1)
        rel_cov = (r_w * (rel_rel >= p.min_reliability)).sum(axis=-1)
        sel_num = sel_num + (r_w * rel_sel * rel_score).sum(axis=-1)
        sel_den = sel_den + (r_w * rel_sel).sum(axis=-1)
        sel_cov = sel_cov + (r_w * (rel_sel >= p.min_reliability)).sum(axis=-1)
        total_w += float(r_w.sum())
        crit_fail = crit_fail | np.any(
            r_crit & (rel_rel >= p.critical_min_reliability) & (rel_score < p.critical_fail_below), axis=-1
        )
        crit_sel = crit_sel | np.any(
            r_crit & (rel_sel >= p.critical_min_reliability) & (rel_score < p.critical_fail_below), axis=-1
        )
    else:
        empty = np.zeros((t_count, h_count, 0), dtype=np.float32)
        rel_score = rel_rel = rel_resid = rel_vis = rel_evidence = rel_quality = rel_vis_clear = empty
        rel_in_frame = np.zeros((t_count, h_count, 0), dtype=bool)
        rel_present = np.zeros(0, dtype=bool)
        rel_conf_root = np.zeros(0, dtype=np.float32)
        if uv0 is not None:
            rel_exc_resid = empty
        rel_num = rel_den = rel_cov = np.zeros((t_count, h_count), dtype=np.float32)

    # ---- aggregate -------------------------------------------------------------------------------------------------
    den_all = seg_den + rel_den
    raw = np.where(den_all > 1e-6, (seg_num + rel_num) / np.maximum(den_all, 1e-6), 0.0).astype(np.float32)
    coverage = ((seg_cov + rel_cov) / max(total_w, _TINY)).astype(np.float32)
    prior = heading_prior(headings, spec.expected_heading + bearing, p)  # [H] (world heading of the facing asked for)
    # Selection: the same score on the frame's fixed selection weights (``vis_sel``), so that no candidate gains by
    # predicting an element hidden.
    sel_raw = np.where(sel_den > 1e-6, sel_num / np.maximum(sel_den, 1e-6), 0.0)
    graded = sel_raw * _coverage_gain(sel_cov / max(total_w, _TINY), p)
    graded = np.where(crit_sel, np.minimum(graded, p.critical_cap), graded)
    objective = (graded * prior[None, :] * (1.0 - p.fit_share + p.fit_share * fit)).astype(np.float32)

    return GridMatch(
        headings=headings,
        raw=raw,
        coverage=coverage,
        objective=objective,
        fit=fit.astype(np.float32),
        critical_failed=crit_fail,
        seg_score=seg_score,
        seg_reliability=seg_rel,
        seg_evidence=seg_evidence,
        seg_quality=seg_quality,
        seg_conf=seg_conf_root,
        seg_vis=seg_vis,
        seg_err=cmp_obs.err.astype(np.float32),
        seg_err_eff=err_eff.astype(np.float32),
        seg_dphi=cmp_obs.dphi_signed.astype(np.float32),
        seg_dtheta=cmp_obs.dtheta.astype(np.float32),
        seg_exc_eff=seg_exc_eff,
        rel_score=rel_score,
        rel_reliability=rel_rel,
        rel_evidence=rel_evidence,
        rel_quality=rel_quality,
        rel_conf=rel_conf_root,
        rel_vis=rel_vis,
        rel_resid=rel_resid,
        rel_exc_resid=rel_exc_resid,
        uv=uv,
        depth=depth,
        params=p,
        seg_k_phi=cmp_obs.k_phi.astype(np.float32, copy=False),
        seg_k_theta=cmp_obs.k_th.astype(np.float32, copy=False),
        seg_in_frame=seg_in_frame,
        rel_in_frame=rel_in_frame,
        seg_present=present[pi] & present[ci],
        rel_present=rel_present,
        seg_vis_clear=seg_vis_clear,
        rel_vis_clear=rel_vis_clear,
    )


def match(
    target_b: np.ndarray,
    spec: TargetSpec,
    obs: Observation,
    camera: CameraModel,
    root_w: np.ndarray,
    headings: np.ndarray,
    stature_m: float,
    params: MatchParams | None = None,
) -> MatchResult:
    """Convenience wrapper: match one static target and return the best-heading baseline-free result."""
    grid = match_grid(target_b, spec, obs, camera, root_w, headings, stature_m, params)
    return grid.result()


def heading_grid(centre: float = 0.0, half_range_deg: float = 180.0, step_deg: float = 10.0) -> np.ndarray:
    """Candidate headings (rad) covering ``centre ± half_range`` with the given step; full circle when range >= 180."""
    if half_range_deg >= 180.0:
        n = max(int(round(360.0 / step_deg)), 1)
        return (centre + np.arange(n, dtype=np.float32) * math.radians(360.0 / n)).astype(np.float32)
    n = max(int(round(half_range_deg / step_deg)), 0)
    return (centre + np.arange(-n, n + 1, dtype=np.float32) * math.radians(step_deg)).astype(np.float32)


__all__ = ["MatchParams", "TargetSpec", "GridMatch", "match_grid", "match", "heading_grid", "heading_prior",
           "view_bearing"]
