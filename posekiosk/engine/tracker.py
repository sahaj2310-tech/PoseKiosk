"""Multi-person tracking, floor localisation, engagement and player slots.

Tracking follows BlazePose's own design - the landmark model predicts the next frame's region of interest from two
auxiliary landmarks, so a track needs no re-detection while the person stays visible - extended to several people:

* every live track is processed each frame (concurrent requests on the device);
* tiled detection (``BlazePose.detect``) runs periodically and whenever fewer people are tracked than the current mode
  wants; detections that do not overlap an existing track start new tracks;
* tracks that drift onto the same person are merged (the younger one is dropped);
* a track that loses presence for a few frames is ended.

A new track is a *candidate* until it has looked like a person in ``confirm_hits`` consecutive frames (the admission
gate, :meth:`Tracker.plausible`): a body box of at least ``min_box_frac`` of the image's short side and at least
``min_human_frac`` of the smallest plausible visitor (``min_stature_m``) at the track's own distance and at
``far_factor`` x the far edge of the play zone, at least ``min_landmarks`` landmarks seen with confidence
``landmark_conf``, and a floor position of quality ``min_quality`` - and ``confirm_quality`` when it is confirmed
(the person-like phantoms of the live check flickered for 0.1-0.7 s at a smoothed quality of 0.04-0.05; a real
visitor has about 0.28 by the third frame). A floor position from body scale alone (the feet out of the picture:
method ``scale``) is less certain by nature - 0.13-0.24 for a real visitor - and is held to ``confirm_quality_scale``
instead. Whatever its quality, a candidate that has passed the per-frame gate in every frame for ``confirm_slow_s``
(longer than any phantom lived) is a person too, so a steady visitor with a poor floor position is listed after that
long rather than dropped and re-detected for ever. While the camera is being calibrated (``calibrating``, set by the
engine) the camera model is the thing in doubt: the gate then checks the body only (box size, landmarks), not the
floor position. Only confirmed tracks are people: the frame message,
the ``person_entered`` / ``person_left`` events, engagement, calibration samples and the status counts never see a
candidate. A candidate that is not confirmed within ``candidate_max_s`` is dropped. A confirmed track whose body box
collapses below the size floor counts that frame as a miss (a few pixels at the image edge are not a person); it ends
after ``max_misses`` such frames. Seen live: an empty room produced an intermittent 3 x 3 px track at the bottom edge
with no floor quality and no body evidence, which took the app from attract to approach.

``release_players`` (the app's "the visit is over") starts a cool-down of ``rejoin_cooldown_s`` for the released
people: their raised hand does not engage them again until it has passed, so that someone who stays in the zone after
the goodbye is not re-engaged at once.

Each track has a floor locator (``posekiosk.geometry.floor.PersonLocator``) and a body estimator, so the engine knows where
everyone stands, how tall they are and how their limbs are proportioned. Engagement is decided on the floor: people
inside the play zone who raise a hand above their head for ``join_hold_s`` become players; everyone else is a bystander.

The hand cursor points only with a raised hand: a wrist above the shoulder line plus ``cursor_raise`` shoulder widths
starts pointing, and it keeps pointing until the wrist sinks below ``cursor_drop`` widths (hysteresis; image y grows
downward). Hands resting on the hips (about two widths below the shoulders) or arms folded on the chest never point.
The app applies the same gate a second time with the same thresholds (``posekiosk.app.state.CURSOR_RAISE`` /
``CURSOR_DROP``). The hand raised to join is not a pointing hand: after a gesture join the cursor stays off until no
hand is raised any more, so the join cannot select a tile under the raised hand.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np

from ..core.camera import CameraModel
from ..core.skeleton_def import LANDMARK_INDEX
from ..core.types import Observation
from ..geometry.filters import OneEuroFilter
from ..geometry.floor import PersonLocation, PersonLocator
from ..perception.blazepose import BlazePose, PoseLandmarks, Roi
from ..perception.imaging import Frame
from ..perception.layouts import blazepose_observation
from .body import BodyEstimator, signature

log = logging.getLogger(__name__)
L = LANDMARK_INDEX


@dataclass(slots=True)
class Zone:
    """Floor rectangle where players stand, in metres (world frame: x across, distance = -z)."""

    x_min: float = -1.1
    x_max: float = 1.1
    d_min: float = 1.2
    d_max: float = 3.8

    def contains(self, root_w: np.ndarray) -> bool:
        d = -float(root_w[2])
        return self.x_min <= float(root_w[0]) <= self.x_max and self.d_min <= d <= self.d_max

    def to_dict(self) -> dict:
        return {"x_min": self.x_min, "x_max": self.x_max, "z_min": self.d_min, "z_max": self.d_max}


@dataclass(slots=True)
class TrackerParams:
    presence_threshold: float = 0.5
    max_misses: int = 6
    confirm_hits: int = 3
    detect_interval_s: float = 0.5  #: periodic detection while fewer than ``max_tracks`` people are tracked
    detect_interval_full_s: float = 2.0  #: periodic detection when the tracker is full (finds newcomers anyway)
    max_tracks: int = 4
    merge_distance: float = 0.30  #: ROI centres closer than this fraction of the ROI size are the same person
    join_hold_s: float = 0.8
    join_release_s: float = 0.3
    leave_grace_s: float = 4.0  #: an engaged player outside the zone / unseen for this long is released
    cursor_min_cutoff: float = 1.0  #: Hz at rest (steady pointing)
    cursor_beta: float = 2.0  #: Hz per (cursor widths / second): fast sweeps follow with little lag
    #: A wrist above the shoulder line plus this many shoulder widths starts pointing (= posekiosk.app.state.CURSOR_RAISE).
    cursor_raise: float = 0.6
    #: ... and keeps pointing until it sinks below this many widths (= posekiosk.app.state.CURSOR_DROP).
    cursor_drop: float = 0.95
    cursor_wrist_conf: float = 0.5  #: wrists below this confidence never point
    cursor_shoulder_conf: float = 0.4  #: shoulders below this confidence: no cursor (the gate cannot be measured)
    # --- admission gate (module docstring): what a new track must look like in ``confirm_hits`` consecutive frames
    min_box_frac: float = 0.05  #: body box (longer side) >= this fraction of the image's short side (54 px at 1080)
    min_stature_m: float = 0.9  #: the smallest visitor the kiosk expects
    #: the body box >= this fraction of the smallest visitor's full height at the track's distance (a person may be
    #: partly outside the picture, so well below 1)
    min_human_frac: float = 0.25
    far_factor: float = 2.0  #: ... and at this many times the far edge of the play zone (people walking up)
    min_landmarks: int = 8  #: landmarks seen with ``landmark_conf`` or more
    landmark_conf: float = 0.5
    min_quality: float = 0.03  #: floor-position quality (``PersonLocation.quality``; a real person: about 0.07 at once)
    #: ... and at least this much when the track is confirmed (the smoothed quality of a real visitor: about 0.28 by
    #: its third frame, 0.94 per frame from its second; the phantoms of the live check of 2026-11-16 - 15 to 20
    #: landmarks, boxes of 80-120 px, 4-5 m away beside the zone - stayed at 0.04-0.05). A track waits for it.
    confirm_quality: float = 0.15
    #: ... or this much when the floor position comes from body scale alone (feet out of the picture: a real visitor
    #: 0.13-0.24 in the replay stills shifted down by 14-26 %; the phantoms, also scale-only, 0.04-0.05)
    confirm_quality_scale: float = 0.10
    #: a candidate that passed the per-frame gate in every frame for this long is confirmed whatever its quality
    #: (the phantoms of the live check lived 0.1-0.7 s)
    confirm_slow_s: float = 1.0
    candidate_max_s: float = 2.0  #: a candidate not confirmed within this long is dropped
    #: after release_players, a released person's raised hand does not engage them again for this long
    rejoin_cooldown_s: float = 3.0


@dataclass(slots=True)
class Track:
    id: int
    roi: Roi
    born_t: float
    last_seen_t: float
    hits: int = 0
    misses: int = 0
    confirmed: bool = False  #: passed the admission gate: a person (only confirmed tracks reach the app)
    streak: int = 0  #: consecutive frames that passed the admission gate (candidates only)
    streak_since: float = math.nan  #: time of the first frame of the current streak
    no_join_until: float = -math.inf  #: released by release_players: no gesture join before this time
    landmarks: PoseLandmarks | None = None
    obs: Observation | None = None
    location: PersonLocation | None = None
    locator: PersonLocator = field(default_factory=PersonLocator)
    body: BodyEstimator = field(default_factory=BodyEstimator)
    slot: int = -1
    engaged: bool = False
    in_zone: bool = False
    raise_since: float = math.nan
    join_progress: float = 0.0
    away_since: float = math.nan
    cursor: np.ndarray = field(default_factory=lambda: np.array([0.5, 0.5], np.float32))
    cursor_active: bool = False
    cursor_armed: bool = True  #: False from a gesture join until no hand is raised any more
    cursor_filter: OneEuroFilter | None = None
    lm_filter: OneEuroFilter | None = None  #: display smoothing of the landmarks (scoring uses the raw ones)
    xy_s: np.ndarray | None = None  #: float32[L, 2] One-Euro smoothed landmarks for display
    vxy: np.ndarray | None = None  #: float32[L, 2] landmark velocity, px/s (for forward prediction at display time)

    @property
    def root_w(self) -> np.ndarray:
        if self.location is not None and self.location.valid:
            return self.location.root_w
        return np.array([0.0, 0.0, -2.5], dtype=np.float32)

    def to_dict(self) -> dict:
        loc = self.location
        bbox = self.obs.bbox.tolist() if self.obs is not None else [0, 0, 0, 0]
        return {
            "track_id": self.id, "slot": self.slot, "engaged": self.engaged, "in_zone": self.in_zone,
            "quality": round(float(loc.quality), 3) if loc is not None else 0.0,
            "heading": 0.0, "root_w": [round(float(v), 3) for v in self.root_w],
            "stature_m": round(float(loc.stature_m), 3) if (loc is not None and math.isfinite(loc.stature_m)) else None,
            "bbox": [round(float(v), 1) for v in bbox], "join": round(self.join_progress, 3),
            "hand_cursor": {"x": round(float(self.cursor[0]), 4), "y": round(float(self.cursor[1]), 4),
                            "active": bool(self.cursor_active)},
            "body_evidence": round(self.body.evidence, 3),
        }


class Tracker:
    """Owns all tracks; call :meth:`update` once per camera frame."""

    def __init__(self, pose: BlazePose, camera: CameraModel, params: TrackerParams | None = None,
                 zone: Zone | None = None) -> None:
        self.pose = pose
        self.camera = camera
        self.p = params or TrackerParams()
        self.zone = zone or Zone()
        self.tracks: list[Track] = []
        self._next_id = 1
        self._last_detect_t = -math.inf
        self._t = -math.inf  #: time of the last update (release_players dates its cool-down from it)
        self._returned_events = 0  #: len(events) when the last update returned (later ones go out with the next)
        #: running counts of the admission gate (diagnostics: the engine logs them once a minute when they moved):
        #: tracks started, confirmed as people, ended without ever being confirmed, frames with a degenerate body box
        self.gate_counts = {"started": 0, "confirmed": 0, "dropped": 0, "degenerate": 0}
        self.gate_reasons: dict[str, int] = {}  #: candidate frames that failed the gate, by first reason (implausible)
        self.wanted_players = 1
        #: the camera is being calibrated (the engine sets it): the admission gate checks the body only, since the
        #: floor positions come from the camera model under test (module docstring)
        self.calibrating = False
        self.events: list[tuple[str, int, dict]] = []  #: (kind, slot, data) raised during the last update

    # -------------------------------------------------------------------------------------------------- helpers
    def players(self) -> list[Track]:
        return sorted((t for t in self.tracks if t.engaged), key=lambda t: t.slot)

    def people(self) -> list[Track]:
        """The people seen in the last frame: confirmed tracks (past the admission gate) that were found in it."""
        return [t for t in self.tracks if t.confirmed and t.obs is not None and t.misses == 0]

    def track_by_slot(self, slot: int) -> Track | None:
        for t in self.tracks:
            if t.engaged and t.slot == slot:
                return t
        return None

    def release_players(self) -> None:
        """End every engagement (the app's visit is over). The released people cannot join again by raising a hand
        for ``rejoin_cooldown_s`` (module docstring)."""
        for t in self.tracks:
            if t.engaged:
                self.events.append(("player_left", t.slot, {"track_id": t.id, "reason": "released"}))
                t.no_join_until = self._t + self.p.rejoin_cooldown_s
            t.engaged = False
            t.slot = -1
            t.join_progress = 0.0
            t.raise_since = math.nan

    def set_camera(self, camera: CameraModel) -> None:
        self.camera = camera

    def _event(self, kind: str, slot: int = -1, **data: object) -> None:
        self.events.append((kind, slot, dict(data)))

    # --------------------------------------------------------------------------------------------------- update
    def update(self, frame: Frame, t_s: float, force_detect: bool = False) -> list[Track]:
        # Events raised between two frames (a touch ``engage``, ``release_players``) go out with this frame's.
        self.events = self.events[self._returned_events:]
        self._t = t_s
        live = [t for t in self.tracks]
        if live:
            results = self.pose.landmarks(frame, [t.roi for t in live])
            for tr, res in zip(live, results):
                self._apply(tr, res, frame, t_s)
        # end tracks that lost the person, and candidates that never looked like one
        for tr in [t for t in self.tracks if t.misses > self.p.max_misses]:
            self._end(tr, "lost")
        for tr in [t for t in self.tracks if not t.confirmed and t_s - t.born_t > self.p.candidate_max_s]:
            self._end(tr, "implausible")
        # periodic / needed detection (candidates do not count as people found)
        need = force_detect or sum(t.confirmed for t in self.tracks) < max(1, self.wanted_players)
        interval = self.p.detect_interval_s if len(self.tracks) < self.p.max_tracks else self.p.detect_interval_full_s
        if need or (t_s - self._last_detect_t) >= interval:
            self._detect(frame, t_s)
        self._merge_duplicates()
        self._engagement(t_s)
        self._returned_events = len(self.events)
        return self.tracks

    # ------------------------------------------------------------------------------------------- admission gate
    def _box_extent(self, obs: Observation) -> float:
        """Longer side of the body box (image pixels; 0 for an empty box)."""
        b = obs.bbox
        w, h = float(b[2] - b[0]), float(b[3] - b[1])
        return max(w, h) if math.isfinite(w) and math.isfinite(h) else 0.0

    def min_extent_px(self, width: int, height: int) -> float:
        """Smallest body box a person can have in a ``width`` x ``height`` image: ``min_box_frac`` of the short side,
        and ``min_human_frac`` of the smallest visitor's height at ``far_factor`` x the far edge of the play zone."""
        p = self.p
        far = max(p.far_factor * float(self.zone.d_max), 1.0)
        return max(p.min_box_frac * float(min(width, height)),
                   p.min_human_frac * float(self.camera.f) * p.min_stature_m / far)

    def plausible(self, tr: Track, width: int, height: int) -> bool:
        """This frame of ``tr`` looks like a person (module docstring, admission gate)."""
        return not self.implausible(tr, width, height)

    def implausible(self, tr: Track, width: int, height: int) -> str:
        """Why this frame of ``tr`` does not look like a person ("" when it does): ``no_floor``, ``low_quality``,
        ``few_landmarks``, ``small_box`` or ``small_for_distance``. While ``calibrating``: the body only (no floor
        position needed)."""
        p = self.p
        obs, loc = tr.obs, tr.location
        if obs is None:
            return "no_floor"
        if not self.calibrating:
            if loc is None or not loc.valid:
                return "no_floor"
            if not loc.quality >= p.min_quality:
                return "low_quality"
        if int(np.count_nonzero(obs.conf >= p.landmark_conf)) < p.min_landmarks:
            return "few_landmarks"
        extent = self._box_extent(obs)
        if extent < self.min_extent_px(width, height):
            return "small_box"
        if self.calibrating:
            return ""
        depth = float(loc.depth_m)
        if math.isfinite(depth) and depth > 0.0 and extent < p.min_human_frac * float(self.camera.f) * p.min_stature_m / depth:
            return "small_for_distance"
        return ""

    def describe_track(self, tr: Track) -> str:
        """Numbers of a track for the log (never an image): box, landmarks, floor position and quality."""
        obs, loc = tr.obs, tr.location
        if obs is None:
            return f"track {tr.id}: no observation"
        b = [float(v) for v in obs.bbox]
        seen = int(np.count_nonzero(obs.conf >= self.p.landmark_conf))
        floor = (f"floor x {float(loc.root_w[0]):+.2f} m, distance {-float(loc.root_w[2]):.2f} m, depth "
                 f"{float(loc.depth_m):.2f} m, quality {float(loc.quality):.2f} (this frame "
                 f"{float(loc.raw.quality):.2f}, {loc.method})"
                 if loc is not None and loc.valid else "no floor position")
        score = float(tr.landmarks.score) if tr.landmarks is not None else float("nan")
        return (f"track {tr.id}: box {b[2] - b[0]:.0f} x {b[3] - b[1]:.0f} px at ({b[0]:.0f}, {b[1]:.0f}), "
                f"{seen} landmarks >= {self.p.landmark_conf:g}, presence {score:.2f}, {floor}, "
                f"age {tr.hits + tr.misses} frames")

    def _apply(self, tr: Track, res: PoseLandmarks, frame: Frame, t_s: float) -> None:
        if res.score < self.p.presence_threshold:
            self._miss(tr)
            return
        obs = blazepose_observation(res, frame.width, frame.height, frame.frame_id, frame.t_capture_ns)
        floor = self.p.min_box_frac * float(min(frame.width, frame.height))
        if self._box_extent(obs) < (0.5 * floor if tr.confirmed else floor):
            # A body box of a few pixels (seen at the image edge in an empty room) is not a person: a missed frame,
            # with the region of interest left where it was.
            self.gate_counts["degenerate"] += 1
            self._miss(tr)
            return
        tr.landmarks = res
        tr.roi = res.next_roi
        tr.hits += 1
        tr.misses = 0
        tr.last_seen_t = t_s
        tr.obs = obs
        if tr.lm_filter is None:
            tr.lm_filter = OneEuroFilter((obs.xy.shape[0], 2), min_cutoff=1.5, beta=1.5, vector_speed=True)
        height_px = max(float(obs.bbox[3] - obs.bbox[1]), 50.0)
        tr.xy_s = np.array(tr.lm_filter.update(obs.xy, t_s, obs.conf, speed_scale=height_px), dtype=np.float32)
        tr.vxy = np.array(tr.lm_filter.velocity, dtype=np.float32)
        try:
            tr.location = tr.locator.update(obs, self.camera, tr.body.scale, t_s)
        except Exception as exc:  # noqa: BLE001 - localisation must never break tracking
            log.debug("locator failed: %s", exc)
        if tr.location is not None and tr.location.valid:
            tr.body.observe(obs, self.camera, tr.location.depth_m, tr.location.stature_m, root_w=tr.location.root_w,
                            t_s=t_s)
            if tr.body.person_changed:  # another person took over the track (identities swapped): its stature too
                tr.locator.reset()
            tr.in_zone = self.zone.contains(tr.location.root_w)
        if not tr.confirmed:
            why = self.implausible(tr, frame.width, frame.height)
            if why:
                tr.streak = 0
                self.gate_reasons[why] = self.gate_reasons.get(why, 0) + 1
            else:
                if tr.streak == 0:
                    tr.streak_since = t_s
                tr.streak += 1
            if tr.streak >= self.p.confirm_hits and not self._confirmable(tr, t_s):
                # looks like a person, but its floor position is not good enough yet (and not for long enough)
                self.gate_reasons["confirm_quality"] = self.gate_reasons.get("confirm_quality", 0) + 1
            elif tr.streak >= self.p.confirm_hits:
                tr.confirmed = True
                self.gate_counts["confirmed"] += 1
                log.info("person confirmed: %s", self.describe_track(tr))
                self._event("person_entered", -1, track_id=tr.id)
        self._update_cursor(tr, t_s)

    def _confirmable(self, tr: Track, t_s: float) -> bool:
        """A candidate with a full streak becomes a person (module docstring): its smoothed floor quality reaches
        ``confirm_quality`` (``confirm_quality_scale`` for a scale-only position), or its streak has lasted
        ``confirm_slow_s``, or the camera is being calibrated."""
        p, loc = self.p, tr.location
        if self.calibrating or t_s - tr.streak_since >= p.confirm_slow_s - 1e-6:
            return True
        if loc is None or not loc.valid:
            return False
        bar = p.confirm_quality_scale if loc.method == "scale" else p.confirm_quality
        return bool(loc.quality >= bar)

    def _miss(self, tr: Track) -> None:
        tr.misses += 1
        tr.streak = 0
        # Not among this frame's people: the app's own cursor gate starts over, so the engine's does too.
        tr.cursor_active = False

    def _detect(self, frame: Frame, t_s: float) -> None:
        self._last_detect_t = t_s
        if len(self.tracks) >= self.p.max_tracks:
            return
        dets = self.pose.detect(frame)
        fresh: list[Track] = []
        for det in dets:
            roi = self.pose.roi_from_detection(det)
            if any(self._same(roi, t.roi) for t in self.tracks + fresh):
                continue
            if len(self.tracks) + len(fresh) >= self.p.max_tracks:
                break
            fresh.append(Track(id=self._next_id, roi=roi, born_t=t_s, last_seen_t=t_s))
            self._next_id += 1
        if fresh:
            results = self.pose.landmarks(frame, [t.roi for t in fresh])
            for tr, res in zip(fresh, results):
                self._apply(tr, res, frame, t_s)
            started = [t for t in fresh if t.hits > 0]
            self.gate_counts["started"] += len(started)
            self.tracks.extend(started)

    def _same(self, a: Roi, b: Roi) -> bool:
        d = math.hypot(a.cx - b.cx, a.cy - b.cy)
        return d < self.p.merge_distance * min(a.size, b.size) and 0.6 < a.size / max(b.size, 1e-6) < 1.6

    def _merge_duplicates(self) -> None:
        keep: list[Track] = []
        for tr in sorted(self.tracks, key=lambda t: (-int(t.engaged), t.born_t)):
            if any(self._same(tr.roi, k.roi) for k in keep):
                if tr.engaged:  # never drop a player for a duplicate; drop the duplicate instead
                    keep = [k for k in keep if not self._same(tr.roi, k.roi)] + [tr]
                continue
            keep.append(tr)
        dropped = [t for t in self.tracks if t not in keep]
        self.tracks = keep
        for t in dropped:
            if t.confirmed and not any(k.id == t.id for k in keep):
                log.debug("merged duplicate track %d", t.id)

    def _end(self, tr: Track, reason: str) -> None:
        self.tracks = [t for t in self.tracks if t is not tr]
        if not tr.confirmed:
            self.gate_counts["dropped"] += 1
        if tr.engaged:
            self._event("player_left", tr.slot, track_id=tr.id, reason=reason)
        if tr.confirmed:
            log.info("person gone (%s): track %d after %.1f s", reason, tr.id, tr.last_seen_t - tr.born_t)
            self._event("person_left", -1, track_id=tr.id)

    # ----------------------------------------------------------------------------------------------- engagement
    def _hand_raised(self, obs: Observation) -> bool:
        nose = L["nose"]
        if obs.conf[nose] < 0.4:
            return False
        sh = 0.5 * (obs.xy[L["l_shoulder"]] + obs.xy[L["r_shoulder"]])
        head_to_shoulder = float(sh[1] - obs.xy[nose, 1])
        if head_to_shoulder <= 2.0:
            return False
        for w in (L["l_wrist"], L["r_wrist"]):
            if obs.conf[w] >= 0.5 and obs.xy[w, 1] < obs.xy[nose, 1] - 0.5 * head_to_shoulder:
                return True
        return False

    def _engagement(self, t_s: float) -> None:
        for tr in self.tracks:
            if not tr.confirmed or tr.obs is None:
                continue
            if tr.engaged:
                visible_in_zone = tr.in_zone and tr.misses == 0
                if visible_in_zone:
                    tr.away_since = math.nan
                elif math.isnan(tr.away_since):
                    tr.away_since = t_s
                elif t_s - tr.away_since > self.p.leave_grace_s:
                    self._event("player_left", tr.slot, track_id=tr.id, reason="left_zone")
                    tr.engaged = False
                    tr.slot = -1
                continue
            raised = tr.in_zone and self._hand_raised(tr.obs)
            if raised:
                if math.isnan(tr.raise_since):
                    tr.raise_since = t_s
                tr.join_progress = min(1.0, (t_s - tr.raise_since) / self.p.join_hold_s)
            else:
                tr.raise_since = math.nan
                tr.join_progress = max(0.0, tr.join_progress - 0.1)
            if t_s < tr.no_join_until:  # just released (release_players): no gesture join yet
                tr.raise_since = math.nan
                tr.join_progress = 0.0
            if tr.join_progress >= 1.0:
                self._engage(tr, gesture=True)

    def engage(self, track_id: int) -> bool:
        """Make a person a player without the gesture (touch / admin)."""
        for tr in self.tracks:
            if tr.id == track_id and tr.confirmed and not tr.engaged:
                self._engage(tr)
                return True
        return False

    def _engage(self, tr: Track, gesture: bool = False) -> None:
        used = {t.slot for t in self.tracks if t.engaged}
        capacity = max(1, self.wanted_players)
        if len(used) >= capacity:
            return
        tr.engaged = True
        tr.join_progress = 1.0
        if gesture:  # the hand raised to join is not pointing: no cursor until it has come down
            tr.cursor_armed = False
            tr.cursor_active = False
        # Slot 0 is the player who appears on the LEFT of the mirrored display = the larger camera x.
        slot = 0 if 0 not in used else 1
        tr.slot = slot
        players = [t for t in self.tracks if t.engaged]
        if len(players) == 2:
            a, b = sorted(players, key=lambda t: -float(t.obs.bbox[0] + t.obs.bbox[2]) if t.obs is not None else 0.0)
            a.slot, b.slot = 0, 1
        self._event("player_joined", tr.slot, track_id=tr.id, signature=signature(tr.body.scale).round(3).tolist())

    # --------------------------------------------------------------------------------------------------- cursor
    def _update_cursor(self, tr: Track, t_s: float) -> None:
        """Hand cursor in [0, 1]^2 of a shoulder-anchored reach box, mirrored for display (x = 0 is screen left).

        Active only for a raised hand (see the module docstring): the higher of the wrists above the gate line, which
        lies ``cursor_raise`` shoulder widths below the shoulder line to start pointing and ``cursor_drop`` widths
        below it to keep pointing - the geometry of the app's second gate (``posekiosk.app.state.PlayerState``).
        """
        obs = tr.obs
        if obs is None:
            tr.cursor_active = False
            return
        p = self.p
        ls, rs = L["l_shoulder"], L["r_shoulder"]
        if min(obs.conf[ls], obs.conf[rs]) < p.cursor_shoulder_conf:
            tr.cursor_active = False
            return
        sh = 0.5 * (obs.xy[ls] + obs.xy[rs])
        width = float(np.linalg.norm(obs.xy[ls] - obs.xy[rs]))
        if not math.isfinite(width) or width < 4.0:
            tr.cursor_active = False
            return
        line = float(sh[1]) + (p.cursor_drop if tr.cursor_active else p.cursor_raise) * width
        best = None
        for w in (L["l_wrist"], L["r_wrist"]):
            if obs.conf[w] < p.cursor_wrist_conf or not obs.xy[w, 1] <= line:
                continue
            if best is None or obs.xy[w, 1] < obs.xy[best, 1]:
                best = w
        if best is None:
            tr.cursor_active = False
            tr.cursor_armed = True  # no hand raised: the next raised hand points
            return
        if not tr.cursor_armed:  # still the hand that was raised to join
            tr.cursor_active = False
            return
        reach = 2.6 * width  # roughly one arm span around the shoulders
        top = sh[1] - 1.3 * width
        u = (obs.xy[best, 0] - (sh[0] - reach * 0.5)) / reach
        v = (obs.xy[best, 1] - top) / (1.6 * width)
        raw = np.array([1.0 - u, v], dtype=np.float32)  # mirrored: the visitor's right hand moves the cursor right
        raw = np.clip(raw, 0.0, 1.0)
        if tr.cursor_filter is None:
            tr.cursor_filter = OneEuroFilter((2,), min_cutoff=self.p.cursor_min_cutoff, beta=self.p.cursor_beta)
        tr.cursor = np.asarray(tr.cursor_filter.update(raw, t_s), dtype=np.float32).copy()
        tr.cursor_active = True


__all__ = ["Zone", "TrackerParams", "Track", "Tracker"]
