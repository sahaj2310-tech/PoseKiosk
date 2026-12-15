"""Pose identification without training data (docs/ARCHITECTURE.md section 9.4, last paragraph).

Quiz mode and the pose-wall game ask "which of these poses is the visitor doing?". The observation is matched against
several compiled goal poses with the matcher's baseline-free score and the ranked list is returned - classification
from authored poses alone, no recorded examples.

A plain weighted mean over all segments cannot do this: most of the body is the same in every candidate, so a visitor
who merely stands there would agree with every pose to 80 %. The candidates therefore weigh each other, pair by pair.
For candidate ``k`` and a rival ``j`` (another candidate, or neutral standing) a segment counts in proportion to how
far the two poses differ there, in ``k``'s own tolerance units:

    r(k, j, s) = max(0, angle(dir_k(s), dir_j(s)) - dead_k(s)) / tau_k(s)        salience = r^2 / (1 + r^2)
    weight_kj(s) = importance_k(s) * salience(k, j, s)  +  a floor that gives the remaining segments ``floor_share``
                                                           of the pair's total weight (a sanity check on the rest)

``score(k vs j)`` is the matcher's baseline-free score with those weights: how well the observation agrees with ``k``
on exactly the segments that tell ``k`` from ``j``. The score of a candidate is its **worst pairing** - to be
identified, a pose has to be told apart from every rival, including "just standing there". Relations of a pose
(contacts, placements) count in each of its pairings with their compiled weight. One matcher call per candidate; the
pairings reuse its per-segment output.

**Reject option.** The top entry is accepted only if the visitor is measurable (coverage), its score is good enough,
and it beats the runner-up by a margin; otherwise the ranking comes back with ``accepted = False`` and the reason - a
quiz should say "I am not sure" rather than guess.
"""
from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from ..core.camera import CameraModel
from ..core.skeleton_def import SEGMENT_CHILD, SEGMENT_PARENT
from ..core.types import BodyScale, CompiledPose, Observation, Pose
from ..kinematics.fk import pose_landmarks
from .matcher import MatchParams, TargetSpec, match_grid

_LOG = logging.getLogger(__name__)

REASON_OK = "ok"
REASON_EMPTY = "empty"  #: no candidates, or no observation
REASON_CANNOT_SEE = "cannot_see"  #: too little of the best candidate was observable
REASON_NO_MATCH = "no_match"  #: nothing matches well
REASON_AMBIGUOUS = "ambiguous"  #: the top two are too close


@dataclass(slots=True)
class IdentifyParams:
    """Thresholds of the reject option and of the mutual weighting."""

    min_score: float = 0.60  #: reject when the best score is below this
    min_margin: float = 0.10  #: reject when the best beats the runner-up by less than this
    min_coverage: float = 0.30  #: reject when less than this share of the deciding weight was observable
    floor_share: float = 0.25  #: share of a pairing's weight given to the segments that do not tell the pair apart
    include_neutral: bool = True  #: treat neutral standing as an implicit rival (so that standing still is rejected)


class PoseScore(NamedTuple):
    """One entry of a ranking."""

    key: str  #: key of the candidate pose
    score: float  #: 0..1, the candidate's worst pairwise baseline-free score at its best heading
    margin: float  #: this score minus the best score among the other candidates (negative below the top)


class PoseRanking(list[PoseScore]):
    """Ranked list of ``(key, score, margin)``, best first, plus the accept / reject decision.

    Behaves as a plain list; ``accepted`` tells whether the top entry passed the reject test, ``reason`` why not,
    ``best`` is the accepted key (``None`` when rejected). ``heading`` and ``coverage`` map each key to the heading
    (rad) that explained it best and to the share of its deciding weight that was observable.
    """

    __slots__ = ("accepted", "reason", "heading", "coverage")

    def __init__(
        self,
        items: Sequence[PoseScore] = (),
        accepted: bool = False,
        reason: str = REASON_EMPTY,
        heading: Mapping[str, float] | None = None,
        coverage: Mapping[str, float] | None = None,
    ) -> None:
        super().__init__(items)
        self.accepted: bool = accepted
        self.reason: str = reason
        self.heading: dict[str, float] = dict(heading or {})
        self.coverage: dict[str, float] = dict(coverage or {})

    @property
    def best(self) -> str | None:
        """Key of the identified pose, or ``None`` when the ranking was rejected."""
        return self[0].key if (self.accepted and len(self) > 0) else None

    def to_dict(self) -> dict[str, object]:
        """Plain-data form (JSON-serialisable) for the engine protocol's ``identify_result`` event."""
        return {
            "best": self.best, "accepted": self.accepted, "reason": self.reason,
            "ranked": [{"key": e.key, "score": float(e.score), "margin": float(e.margin),
                        "heading": float(self.heading.get(e.key, 0.0)), "coverage": float(self.coverage.get(e.key, 0.0))}
                       for e in self],
        }


def _segment_directions(landmarks: np.ndarray) -> np.ndarray:
    """Unit segment directions ``[..., NUM_SEGMENTS, 3]`` of landmark sets ``[..., NUM_LANDMARKS, 3]``."""
    d = landmarks[..., SEGMENT_CHILD, :] - landmarks[..., SEGMENT_PARENT, :]
    return d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-9)


def discriminative_weights(
    targets_b: np.ndarray,
    importance: np.ndarray,
    dead: np.ndarray,
    tau: np.ndarray,
    neutral_b: np.ndarray | None = None,
    floor_share: float = 0.25,
) -> np.ndarray:
    """Pairwise segment weights ``float32[K, J, NUM_SEGMENTS]`` that tell ``K`` candidate poses apart.

    ``J = K`` rivals, plus one more (the last) for neutral standing when ``neutral_b`` is given. ``out[k, j]`` are
    the weights for judging candidate ``k`` against rival ``j``; each row sums to 1. ``out[k, k]`` is zero.

    Args:
        targets_b: float32[K, NUM_LANDMARKS, 3] landmarks of the candidates (same body scale).
        importance, dead, tau: float32[K, NUM_SEGMENTS] of each candidate (importance, dead-band, tolerance scale).
        neutral_b: optional float32[NUM_LANDMARKS, 3] landmarks of neutral standing.
        floor_share: share of each pairing's weight spread over the segments that do not distinguish the pair
            (in proportion to their importance). Two identical poses get plain importance weights.
    """
    dirs = _segment_directions(np.asarray(targets_b, dtype=np.float32))  # [K, S, 3]
    rivals = dirs if neutral_b is None else np.concatenate((dirs, _segment_directions(np.asarray(neutral_b, np.float32))[None]))
    k = dirs.shape[0]
    importance = np.asarray(importance, dtype=np.float32)
    angle = np.arccos(np.clip(np.einsum("ksc,jsc->kjs", dirs, rivals), -1.0, 1.0))  # [K, J, S]
    r = np.maximum(angle - np.asarray(dead, np.float32)[:, None, :], 0.0) / np.maximum(np.asarray(tau, np.float32)[:, None, :], 1e-4)
    sal = r * r / (1.0 + r * r)
    tell = importance[:, None, :] * sal  # what tells the pair apart
    rest = importance[:, None, :] * (1.0 - sal)  # everything else
    tell_sum = tell.sum(axis=-1, keepdims=True)
    rest_sum = np.maximum(rest.sum(axis=-1, keepdims=True), 1e-9)
    share = float(min(max(floor_share, 0.0), 0.95))
    lam = np.where(tell_sum > 1e-6, share / (1.0 - share) * tell_sum / rest_sum, 1.0)
    w = np.where(tell_sum > 1e-6, tell + lam * rest, importance[:, None, :])
    w = w / np.maximum(w.sum(axis=-1, keepdims=True), 1e-9)
    w[np.arange(k), np.arange(k), :] = 0.0  # a pose is not its own rival
    return w.astype(np.float32)


class PoseIdentifier:
    """Matches observations against a fixed set of compiled poses; caches everything that does not change per frame.

    Use this in per-frame loops (pose wall); :func:`identify_pose` is the one-shot convenience wrapper.
    """

    __slots__ = ("params", "match_params", "_keys", "_poses", "_scale", "_targets", "_specs", "_pair_w", "_vis_headings",
                 "_expected_heading")

    def __init__(
        self,
        candidates: Mapping[str, CompiledPose] | Sequence[CompiledPose],
        scale: BodyScale,
        params: IdentifyParams | None = None,
        match_params: MatchParams | None = None,
        vis_headings: np.ndarray | None = None,
        expected_heading: float = 0.0,
    ) -> None:
        """
        Args:
            candidates: compiled goal poses, as a ``{key: pose}`` mapping or a sequence (keys from ``pose.key``).
            scale: the visitor's body scale.
            params: thresholds of the reject option and of the mutual weighting.
            match_params: matcher constants.
            vis_headings: heading grid (rad) of the candidates' ``visibility`` tables (``CompiledExercise.vis_headings``);
                predicted visibility is ignored when omitted.
            expected_heading: the facing the application asks for (rad), a soft prior for the heading search.
        """
        self.params: IdentifyParams = params or IdentifyParams()
        self.match_params: MatchParams = match_params or MatchParams()
        items = list(candidates.items()) if isinstance(candidates, Mapping) else [(p.key, p) for p in candidates]
        self._keys: list[str] = [str(k) for k, _ in items]
        if len(set(self._keys)) != len(self._keys):
            raise ValueError("candidate keys must be unique")
        self._poses: list[CompiledPose] = [p for _, p in items]
        self._vis_headings = None if vis_headings is None else np.asarray(vis_headings, dtype=np.float32)
        self._expected_heading = float(expected_heading)
        self._scale: BodyScale = scale.copy()
        self._targets: np.ndarray = np.zeros((0, 0, 3), dtype=np.float32)
        self._specs: list[TargetSpec] = []
        self._pair_w: list[np.ndarray] = []
        self._rebuild()

    @property
    def keys(self) -> list[str]:
        """Keys of the candidates, in the order given."""
        return list(self._keys)

    def set_scale(self, scale: BodyScale) -> None:
        """Re-personalise the candidates for another body scale."""
        self._scale = scale.copy()
        self._rebuild()

    def _rebuild(self) -> None:
        poses = self._poses
        self._specs, self._pair_w = [], []
        if not poses:
            self._targets = np.zeros((0, 0, 3), dtype=np.float32)
            return
        p = self.params
        quats = np.stack([np.asarray(c.pose.quat, dtype=np.float32) for c in poses])
        self._targets, _ = pose_landmarks(quats, self._scale)  # [K, L, 3]
        neutral_b = pose_landmarks(Pose.rest().quat, self._scale)[0] if p.include_neutral else None
        importance = np.stack([np.asarray(c.importance, dtype=np.float32) for c in poses])
        dead = np.stack([np.asarray(c.dead, dtype=np.float32) for c in poses])
        tau = np.stack([np.asarray(c.tau, dtype=np.float32) for c in poses])
        pair = discriminative_weights(self._targets, importance, dead, tau, neutral_b, p.floor_share)  # [K, J, S]
        for i, c in enumerate(poses):
            rivals = np.delete(pair[i], i, axis=0)  # [J - 1, S]
            if rivals.shape[0] == 0:  # a single candidate and no neutral rival: plain importance weights
                rivals = (importance[i] / max(float(importance[i].sum()), 1e-9))[None]
            self._pair_w.append(np.ascontiguousarray(rivals, dtype=np.float32))
            has_vis = c.visibility is not None and self._vis_headings is not None
            self._specs.append(TargetSpec(
                weights=rivals.max(axis=0),  # for the heading search: everything that tells this pose from any rival
                tol=dead[i], falloff=tau[i], critical=np.asarray(c.critical, dtype=bool), relations=list(c.relations),
                visibility=np.asarray(c.visibility, dtype=np.float32)[None] if has_vis else None,
                vis_headings=self._vis_headings if has_vis else None,
                expected_heading=self._expected_heading,
            ))

    def identify(self, obs: Observation | None, camera: CameraModel, root_w: np.ndarray, headings: np.ndarray) -> PoseRanking:
        """Rank the candidates for one observation.

        Args:
            obs: the visitor's landmarks (derived midpoints filled); ``None`` gives an empty, rejected ranking.
            camera: calibrated camera.
            root_w: float32[3] floor point below the visitor's pelvis (world frame).
            headings: float32[H] candidate headings (rad), e.g. ``matcher.heading_grid(...)``.
        """
        if obs is None or not self._keys:
            return PoseRanking((), False, REASON_EMPTY)
        p, mp = self.params, self.match_params
        stature = self._scale.stature_m
        span = max(mp.coverage_hi - mp.coverage_lo, 1e-9)
        scores: list[float] = []
        heading: dict[str, float] = {}
        coverage: dict[str, float] = {}
        for i, key in enumerate(self._keys):
            spec = self._specs[i]
            grid = match_grid(self._targets[i], spec, obs, camera, root_w, headings, stature, mp)
            t, h = grid.best()
            rel = grid.seg_reliability[t, h]
            w = self._pair_w[i]  # [J - 1, S]
            num = w @ (rel * grid.seg_score[t, h])
            den = w @ rel
            seen = w @ (rel >= mp.min_reliability).astype(np.float32)
            total = w.sum(axis=1)
            if spec.relations:  # what the pose explicitly asks for counts in every pairing
                r_w = np.array([r.weight for r in spec.relations], dtype=np.float32)
                r_rel = grid.rel_reliability[t, h]
                num = num + float((r_w * r_rel * grid.rel_score[t, h]).sum())
                den = den + float((r_w * r_rel).sum())
                seen = seen + float((r_w * (r_rel >= mp.min_reliability)).sum())
                total = total + float(r_w.sum())
            raw = np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0)
            cov = seen / np.maximum(total, 1e-9)
            # The matcher's own coverage adjustment and critical cap (``GridMatch.score_at``), per pairing.
            gain = mp.coverage_min_gain + (1.0 - mp.coverage_min_gain) * np.clip((cov - mp.coverage_lo) / span, 0.0, 1.0)
            pair_scores = raw * gain
            if bool(grid.critical_failed[t, h]):
                pair_scores = np.minimum(pair_scores, mp.critical_cap)
            worst = int(np.argmin(pair_scores))
            scores.append(float(pair_scores[worst]))
            heading[key] = float(grid.headings[h])
            coverage[key] = float(cov[worst])
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        ranked: list[PoseScore] = []
        for i in order:
            others = [scores[j] for j in range(len(scores)) if j != i]
            ranked.append(PoseScore(self._keys[i], scores[i], scores[i] - max(others) if others else scores[i]))
        top = ranked[0]
        if coverage[top.key] < p.min_coverage:
            reason = REASON_CANNOT_SEE
        elif top.score < p.min_score:
            reason = REASON_NO_MATCH
        elif len(ranked) > 1 and top.margin < p.min_margin:
            reason = REASON_AMBIGUOUS
        else:
            reason = REASON_OK
        _LOG.debug("identify: top=%s score=%.3f margin=%.3f -> %s", top.key, top.score, top.margin, reason)
        return PoseRanking(ranked, reason == REASON_OK, reason, heading, coverage)


def identify_pose(
    obs: Observation | None,
    candidates: Mapping[str, CompiledPose] | Sequence[CompiledPose],
    camera: CameraModel,
    root_w: np.ndarray,
    headings: np.ndarray,
    scale: BodyScale,
    params: IdentifyParams | None = None,
    match_params: MatchParams | None = None,
    vis_headings: np.ndarray | None = None,
    expected_heading: float = 0.0,
) -> PoseRanking:
    """Rank compiled goal poses for one observation: a list of ``(key, score, margin)``, best first.

    The returned :class:`PoseRanking` is a list whose ``accepted`` flag is False (with ``reason``) when nothing
    matches well, when the top two are too close, or when the visitor cannot be measured; ``best`` is then ``None``.
    For repeated calls with the same candidates build a :class:`PoseIdentifier` once instead.
    """
    return PoseIdentifier(candidates, scale, params, match_params, vis_headings, expected_heading).identify(
        obs, camera, root_w, headings
    )


__all__ = [
    "REASON_OK", "REASON_EMPTY", "REASON_CANNOT_SEE", "REASON_NO_MATCH", "REASON_AMBIGUOUS", "IdentifyParams",
    "PoseScore", "PoseRanking", "discriminative_weights", "PoseIdentifier", "identify_pose",
]
