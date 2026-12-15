"""The tracker's admission gate and the release cool-down (posekiosk.engine.tracker).

Seen live on 2026-11-16 (research/results/live_camera/2026-11-16): in an empty room the engine produced an intermittent
track of 3 x 3 px at the bottom image edge with no floor quality and no body evidence; it reached the app's people list
and took the kiosk from attract to approach. Now a new track is a candidate until it has looked like a person in
``confirm_hits`` consecutive frames, and only confirmed tracks are people.

And the attract -> menu bounce of the 2026-11-15 stability run (defect 6): a player released by ``release_players`` is
not re-engaged by a raised hand for ``rejoin_cooldown_s``; the release event is not lost between frames.

The pose network is replaced by synthetic observations (as in test_tracker_identity.py); everything after it - the
tracker, the real floor locator and body estimator - is the engine's code.
"""
from __future__ import annotations

import types

import numpy as np

from posekiosk.core.skeleton_def import LANDMARK_INDEX as L
from posekiosk.core.types import Observation
from posekiosk.engine import tracker as tracker_mod
from posekiosk.engine.tracker import Tracker, TrackerParams, Zone
from posekiosk.perception.blazepose import Roi
from posekiosk.scoring.synth import world_landmarks
from tests.engine.test_body import body, kiosk, observe, sway

FPS = 30.0
ADULT = body(1.70)


def phantom(t: float) -> Observation:
    """What the camera produced in the empty room: a 3 x 3 px 'body' at the bottom edge, two landmarks."""
    obs = Observation.empty()
    obs.xy[:] = (1200.0, 1078.0)
    obs.xy[L["l_ankle"]] = (1201.0, 1077.0)
    obs.xy[L["r_ankle"]] = (1203.0, 1080.0)
    obs.conf[L["l_ankle"]] = obs.conf[L["r_ankle"]] = 0.6
    obs.bbox[:] = (1200.0, 1077.0, 1203.0, 1080.0)
    obs.t_capture_ns = int(round(t * 1e9))
    return obs


class FakePose:
    """Stands in for BlazePose: the detector finds whatever ``scene(t)`` holds; the landmark network returns it."""

    def __init__(self, scene) -> None:
        self.scene = scene  # t -> list[Observation]
        self.t = 0.0
        self.detections = 0

    def _now(self) -> list[Observation]:
        return list(self.scene(self.t))

    def detect(self, frame):
        self.detections += 1
        return [types.SimpleNamespace(obs=o) for o in self._now()]

    @staticmethod
    def roi_from_detection(det) -> Roi:
        b = det.obs.bbox
        return Roi(float(0.5 * (b[0] + b[2])), float(0.5 * (b[1] + b[3])), float(max(b[2] - b[0], b[3] - b[1], 1.0)),
                   0.0)

    def landmarks(self, frame, rois):
        out = []
        people = self._now()
        for roi in rois:
            near = [o for o in people
                    if abs(0.5 * (o.bbox[0] + o.bbox[2]) - roi.cx) < 0.5 * max(roi.size, 50.0)]
            if near:
                out.append(types.SimpleNamespace(score=1.0, next_roi=roi, obs=near[0]))
            else:
                out.append(types.SimpleNamespace(score=0.0, next_roi=roi, obs=None))
        return out


def rig(scene, monkeypatch, **params) -> tuple[Tracker, FakePose]:
    monkeypatch.setattr(tracker_mod, "blazepose_observation", lambda res, w, h, fid, t_ns: res.obs)
    cam = kiosk(15.0)
    pose = FakePose(scene)
    trk = Tracker(pose, cam, TrackerParams(**params), Zone())
    trk.wanted_players = 2  # what the app asks for in attract
    return trk, pose


def step(trk: Tracker, pose: FakePose, i: int) -> tuple[float, list, list]:
    t = i / FPS
    pose.t = t
    cam = trk.camera
    frame = types.SimpleNamespace(width=cam.width, height=cam.height, frame_id=i, t_capture_ns=int(t * 1e9))
    trk.update(frame, t)
    return t, trk.people(), list(trk.events)


def visitor(rng: np.random.Generator, root=(0.1, 0.0, -2.5)):
    root = np.asarray(root, np.float32)
    return lambda t: [observe(world_landmarks(sway(rng, 1.5), ADULT, root, 0.0), kiosk(15.0), rng, 2.0, t)]


def test_a_few_pixels_at_the_image_edge_never_become_a_person(monkeypatch):
    trk, pose = rig(lambda t: [phantom(t)], monkeypatch)
    events = []
    for i in range(int(20 * FPS)):
        _, people, ev = step(trk, pose, i)
        assert people == [], f"frame {i}: a phantom reached the people list"
        events += ev
    assert [e for e in events if e[0] in ("person_entered", "player_joined")] == []
    assert not any(t.confirmed for t in trk.tracks)


def test_the_phantom_also_fails_the_gate_when_it_lasts(monkeypatch):
    """Even a candidate fed a tiny box for every frame (the landmark network keeps it) stays out and is dropped."""
    trk, pose = rig(lambda t: [phantom(t)], monkeypatch)
    for i in range(int(5 * FPS)):
        step(trk, pose, i)
        assert all(not t.confirmed for t in trk.tracks)
    # degenerate boxes are misses: such a track never lives long
    assert all(t.hits == 0 for t in trk.tracks)


def test_a_real_visitor_is_a_person_after_three_frames(monkeypatch):
    rng = np.random.default_rng(1)
    trk, pose = rig(visitor(rng), monkeypatch)
    first = None
    entered = None
    for i in range(30):
        _, people, ev = step(trk, pose, i)
        if people and first is None:
            first = i
        if any(e[0] == "person_entered" for e in ev) and entered is None:
            entered = i
    assert first == TrackerParams().confirm_hits - 1  # listed in the 3rd frame it is seen in (100 ms at 30 fps)
    assert entered == first
    (person,) = trk.people()
    d = person.to_dict()
    assert d["quality"] > 0.0 and d["in_zone"]
    status_people = [t for t in trk.tracks if t.confirmed]
    assert len(status_people) == 1


def test_a_real_visitor_next_to_a_phantom(monkeypatch):
    rng = np.random.default_rng(2)
    real = visitor(rng)
    trk, pose = rig(lambda t: real(t) + [phantom(t)], monkeypatch)
    for i in range(60):
        _, people, _ = step(trk, pose, i)
    assert len(people) == 1 and people[0].obs.bbox[3] - people[0].obs.bbox[1] > 200


def _fixed_floor(monkeypatch, quality: float, method: str = "scale", valid: bool = True,
                 root=(3.2, 0.0, -4.2)) -> None:
    """Every floor position is ``quality`` by ``method`` (the default: what the phantoms had - valid, beside the zone,
    from the scale cue, no feet)."""
    from posekiosk.geometry.floor import FloorEstimate, PersonLocation, PersonLocator

    def fixed(self, obs, camera, scale=None, t_s=None):
        return PersonLocation(valid, t_s, np.array(root, np.float32), 5.06, 5.3, quality, method,
                              (False, False), float("nan"), float("nan"), FloorEstimate.invalid())

    monkeypatch.setattr(PersonLocator, "update", fixed)


def test_a_person_like_phantom_with_a_poor_floor_position_stays_out(monkeypatch):
    """The live check of 2026-11-16 (research/results/live_camera/2026-11-16/phantom_gate): in the empty room, boxes
    of 80-120 px with 15-20 landmarks flickered for 0.1-0.7 s beside the zone, 4-5 m away, at a smoothed floor quality
    of 0.04-0.05; three of 191 passed the first gate. A real visitor reaches about 0.28 by the third frame. Here: such
    a phantom, there for 0.7 s and gone for 0.4 s, again and again for 6 s."""
    _fixed_floor(monkeypatch, 0.045)
    rng = np.random.default_rng(6)
    real = visitor(rng)
    trk, pose = rig(lambda t: real(t) if (t % 1.1) < 0.7 else [], monkeypatch)
    for i in range(int(6 * FPS)):
        _, people, ev = step(trk, pose, i)
        assert people == [] and not [e for e in ev if e[0] == "person_entered"], i
    assert trk.gate_reasons.get("confirm_quality", 0) > 0


def test_a_steady_candidate_with_a_poor_floor_position_is_a_person_after_confirm_slow_s(monkeypatch):
    """Review of 2026-11-16: a real visitor with only head and torso in the picture has a scale-only floor quality as
    low as the phantoms' (0.02-0.04); before, they were dropped unconfirmed after 2 s and re-detected for ever. Who
    passes the per-frame gate in every frame for confirm_slow_s (longer than any phantom lived) is a person."""
    _fixed_floor(monkeypatch, 0.045)
    rng = np.random.default_rng(7)
    trk, pose = rig(visitor(rng), monkeypatch)
    first = None
    for i in range(int(3 * FPS)):
        t, people, _ = step(trk, pose, i)
        if people and first is None:
            first = t
    p = TrackerParams()
    assert first is not None and p.confirm_slow_s - 1e-6 <= first <= p.confirm_slow_s + 2.0 / FPS
    assert trk.gate_counts["dropped"] == 0


def test_a_scale_only_floor_position_has_its_own_bar(monkeypatch):
    """Feet out of the picture (method "scale"): a real visitor 0.13-0.24 in the shifted replay stills - listed in the
    third frame, not held back by the 0.15 bar of a position with feet."""
    _fixed_floor(monkeypatch, 0.12, root=(0.1, 0.0, -2.5))
    rng = np.random.default_rng(8)
    trk, pose = rig(visitor(rng), monkeypatch)
    firsts = [i for i in range(10) if step(trk, pose, i)[1]]
    assert firsts and firsts[0] == TrackerParams().confirm_hits - 1


def test_the_same_quality_with_feet_waits_for_the_feet_bar(monkeypatch):
    _fixed_floor(monkeypatch, 0.12, method="fused", root=(0.1, 0.0, -2.5))
    rng = np.random.default_rng(9)
    trk, pose = rig(visitor(rng), monkeypatch)
    firsts = [t for t, people, _ in (step(trk, pose, i) for i in range(int(2 * FPS))) if people]
    assert firsts and firsts[0] >= TrackerParams().confirm_slow_s - 1e-6  # only the slow path lets it in


def test_while_calibrating_the_gate_checks_the_body_only(monkeypatch):
    """Review of 2026-11-16: with a badly wrong camera model the floor position never forms (no_floor in every frame),
    so a real person was never confirmed and the calibration - which offers confirmed tracks only - got no samples."""
    _fixed_floor(monkeypatch, 0.0, method="none", valid=False)
    rng = np.random.default_rng(10)
    trk, pose = rig(visitor(rng), monkeypatch)
    for i in range(int(1.5 * FPS)):
        assert step(trk, pose, i)[1] == []
    assert trk.gate_reasons.get("no_floor", 0) > 0
    trk.calibrating = True
    firsts = [i for i in range(int(1.5 * FPS), int(1.5 * FPS) + 10) if step(trk, pose, i)[1]]
    assert firsts and firsts[0] - int(1.5 * FPS) <= TrackerParams().confirm_hits - 1


def test_the_size_floors():
    trk = Tracker(None, kiosk(15.0), TrackerParams(), Zone(d_max=3.5))
    # 5 % of the short side of a 1080p image; the smallest visitor at twice the zone's far edge is smaller still
    assert abs(trk.min_extent_px(1920, 1080) - 54.0) < 1e-6
    assert abs(trk.min_extent_px(1080, 1920) - 54.0) < 1e-6
    small = Tracker(None, kiosk(15.0).scaled(640, 360), TrackerParams(), Zone(d_max=3.5))
    assert small.min_extent_px(640, 360) >= 0.05 * 360


def test_a_candidate_that_never_looks_like_a_person_is_dropped(monkeypatch):
    """A big but landmark-poor blob (e.g. a coat on a chair): never confirmed, ended after candidate_max_s."""

    def blob(t):
        obs = Observation.empty()
        obs.xy[:] = (900.0, 600.0)
        obs.xy[L["nose"]] = (900.0, 400.0)
        obs.xy[L["l_hip"]] = (950.0, 800.0)
        obs.conf[L["nose"]] = obs.conf[L["l_hip"]] = 0.9
        obs.bbox[:] = (850.0, 400.0, 1000.0, 800.0)
        obs.t_capture_ns = int(round(t * 1e9))
        return [obs]

    trk, pose = rig(blob, monkeypatch)
    lifetimes = []
    for i in range(int(6 * FPS)):
        t, people, _ = step(trk, pose, i)
        assert people == []
        lifetimes += [t - tr.born_t for tr in trk.tracks]
    assert max(lifetimes) <= TrackerParams().candidate_max_s + 1.0 / FPS


def _raise_hand(obs: Observation) -> Observation:
    """Both wrists well above the head (the join gesture)."""
    nose = obs.xy[L["nose"]]
    sh = 0.5 * (obs.xy[L["l_shoulder"]] + obs.xy[L["r_shoulder"]])
    up = float(sh[1] - nose[1])
    for w in ("l_wrist", "r_wrist"):
        obs.xy[L[w]] = (obs.xy[L[w], 0], nose[1] - 1.5 * up)
        obs.conf[L[w]] = 0.95
    return obs


def test_a_released_player_cannot_rejoin_by_raising_a_hand_during_the_cool_down(monkeypatch):
    rng = np.random.default_rng(3)
    base = visitor(rng)
    trk, pose = rig(lambda t: [_raise_hand(o) for o in base(t)], monkeypatch)
    joined_at = None
    i = 0
    while joined_at is None and i < 90:
        t, _, ev = step(trk, pose, i)
        if any(e[0] == "player_joined" for e in ev):
            joined_at = t
        i += 1
    assert joined_at is not None and joined_at < 1.5  # the raised hand joins (0.8 s hold after confirmation)
    trk.release_players()  # the app: goodbye / menu idle time-out
    released_at = trk._t
    rejoined = None
    left_events = []
    for _ in range(int(6 * FPS)):
        t, _, ev = step(trk, pose, i)
        i += 1
        left_events += [e for e in ev if e[0] == "player_left"]
        if rejoined is None and any(e[0] == "player_joined" for e in ev):
            rejoined = t
    # The release goes out with the next frame (it used to be dropped by the next update) ...
    assert [(e[0], e[2]["reason"]) for e in left_events] == [("player_left", "released")]
    # ... and the hand that is still up rejoins only after the cool-down (plus the 0.8 s hold)
    p = TrackerParams()
    assert rejoined is not None
    assert rejoined - released_at >= p.rejoin_cooldown_s + p.join_hold_s - 1.0 / FPS


def test_a_touch_join_between_frames_reaches_the_next_frame(monkeypatch):
    rng = np.random.default_rng(4)
    trk, pose = rig(visitor(rng), monkeypatch)
    for i in range(10):
        step(trk, pose, i)
    (person,) = trk.people()
    assert trk.engage(person.id)
    _, _, ev = step(trk, pose, 10)
    assert [e[0] for e in ev].count("player_joined") == 1
    _, _, ev = step(trk, pose, 11)
    assert "player_joined" not in [e[0] for e in ev]  # sent once


def test_only_confirmed_tracks_can_be_engaged_by_touch(monkeypatch):
    rng = np.random.default_rng(5)
    trk, pose = rig(visitor(rng), monkeypatch)
    step(trk, pose, 0)
    (candidate,) = trk.tracks
    assert not candidate.confirmed and not trk.engage(candidate.id)
