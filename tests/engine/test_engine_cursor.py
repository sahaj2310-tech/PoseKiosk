"""The engine's hand cursor points only with a raised hand (posekiosk.engine.tracker), and the raise-hand join still works.

Synthetic observations of one person facing the camera: shoulders 100 px apart at y = 300, hips at y = 500 (image y
grows downward). The gate line lies 0.6 shoulder widths below the shoulder line to start pointing (y = 360) and 0.95
widths below it to keep pointing (y = 395) - the thresholds of the app's second gate (posekiosk.app.state).
"""
from __future__ import annotations

import types

import numpy as np

from posekiosk.core.camera import CameraModel
from posekiosk.core.skeleton_def import LANDMARK_INDEX as L
from posekiosk.core.types import Observation
from posekiosk.engine.tracker import Track, Tracker, TrackerParams, Zone
from posekiosk.perception.blazepose import Roi

FPS = 30.0
RAISE_LINE = 300.0 + 0.6 * 100.0
DROP_LINE = 300.0 + 0.95 * 100.0


def body(left_wrist_y: float, right_wrist_y: float = 500.0, wrist_conf: float = 0.95) -> Observation:
    obs = Observation.empty()
    for name, xy in (("nose", (510, 220)), ("l_eye", (520, 210)), ("r_eye", (500, 210)),
                     ("l_shoulder", (560, 300)), ("r_shoulder", (460, 300)), ("l_elbow", (590, 400)),
                     ("r_elbow", (430, 400)), ("l_hip", (545, 500)), ("r_hip", (475, 500)),
                     ("l_knee", (545, 650)), ("r_knee", (475, 650)), ("l_ankle", (545, 800)),
                     ("r_ankle", (475, 800))):
        obs.xy[L[name]] = xy
        obs.conf[L[name]] = 0.98
    obs.xy[L["l_wrist"]] = (610, left_wrist_y)
    obs.xy[L["r_wrist"]] = (410, right_wrist_y)
    obs.conf[L["l_wrist"]] = obs.conf[L["r_wrist"]] = wrist_conf
    obs.bbox[:] = (400, 200, 620, 820)
    return obs


def rig() -> tuple[Tracker, Track]:
    tracker = Tracker(None, CameraModel.from_fov(1920, 1080, 78.0, 1.9, 15.0), TrackerParams(), Zone())
    track = Track(id=1, roi=Roi(510.0, 500.0, 700.0, 0.0), born_t=0.0, last_seen_t=0.0, hits=10, confirmed=True,
                  in_zone=True)
    tracker.tracks = [track]
    return tracker, track


def run(tracker: Tracker, track: Track, wrist_ys, t0: float = 0.0, **kw) -> list[bool]:
    """Feed one frame per wrist height (cursor and engagement, as ``Tracker.update`` does); the cursor states."""
    states = []
    for k, y in enumerate(wrist_ys):
        t = t0 + k / FPS
        track.obs = body(y, **kw)
        tracker._update_cursor(track, t)
        tracker._engagement(t)
        states.append(track.to_dict()["hand_cursor"]["active"])
    return states


def transitions(states: list[bool]) -> int:
    return sum(a != b for a, b in zip(states, states[1:]))


def test_the_gate_uses_the_apps_thresholds():
    from posekiosk.app.state import CURSOR_DROP, CURSOR_RAISE

    p = TrackerParams()
    assert (p.cursor_raise, p.cursor_drop) == (CURSOR_RAISE, CURSOR_DROP)


def test_hands_resting_on_the_hips_never_point():
    tracker, track = rig()
    assert not any(run(tracker, track, [500.0] * 60))  # both wrists two shoulder widths below the shoulders
    assert not any(run(tracker, track, [430.0] * 30, t0=2.0))  # arms folded on the chest: below the drop line too


def test_a_hand_raised_to_shoulder_height_points():
    tracker, track = rig()
    states = run(tracker, track, [500.0] * 5 + [310.0] * 10)
    assert states[:5] == [False] * 5 and all(states[5:])
    cursor = track.to_dict()["hand_cursor"]
    assert 0.0 <= cursor["x"] <= 1.0 and 0.0 <= cursor["y"] <= 1.0
    assert cursor["x"] < 0.5  # the visitor's left hand (image right) points to the left of the mirrored screen


def test_jitter_at_the_thresholds_does_not_flicker():
    tracker, track = rig()
    rng = np.random.default_rng(3)
    # a wrist wandering across the start line: it starts pointing once and stays on (hysteresis)
    near_raise = list(RAISE_LINE + rng.uniform(-6.0, 6.0, 90))
    states = run(tracker, track, [500.0] * 3 + near_raise)
    assert transitions(states) == 1 and states[-1]
    # sinking to the stop line and wandering there: it stops once and stays off
    near_drop = [DROP_LINE + 6.0] + list(DROP_LINE + rng.uniform(-6.0, 6.0, 90))
    more = run(tracker, track, near_drop, t0=4.0)
    assert transitions([states[-1]] + more) == 1 and not more[-1]
    # between the two lines it stays as it is
    assert not any(run(tracker, track, [380.0] * 20, t0=8.0))


def test_an_unreliable_wrist_or_a_missed_frame_does_not_point():
    tracker, track = rig()
    assert not any(run(tracker, track, [310.0] * 10, wrist_conf=0.3))
    assert all(run(tracker, track, [310.0] * 10, t0=1.0))
    tracker._apply(track, types.SimpleNamespace(score=0.0), None, 2.0)  # the person was not found in this frame
    assert not track.cursor_active and track.misses == 1


def test_raising_a_hand_to_join_then_pointing():
    tracker, track = rig()
    above_head = 150.0  # higher than the nose by half the nose-to-shoulder distance: the join gesture
    joined_at = None
    for k in range(int(1.2 * FPS)):
        run(tracker, track, [above_head], t0=k / FPS)
        if track.engaged and joined_at is None:
            joined_at = k / FPS
    assert track.engaged and track.slot == 0 and 0.75 <= joined_at <= 0.9  # join_hold_s = 0.8
    assert [kind for kind, _, _ in tracker.events] == ["player_joined"]
    # the hand that joined is still up: it does not point (it must not select whatever lies under it)
    assert not any(run(tracker, track, [above_head] * 15, t0=2.0))
    assert not any(run(tracker, track, [330.0] * 5, t0=3.0))  # lowered to shoulder height but never below the line
    # hands down, then raised again: now it points; the player stays engaged throughout
    assert not any(run(tracker, track, [500.0] * 5, t0=4.0))
    states = run(tracker, track, [330.0] * 10, t0=5.0)
    assert all(states) and track.engaged


def test_a_touch_join_points_at_once():
    tracker, track = rig()
    assert tracker.engage(track.id) and track.engaged
    assert all(run(tracker, track, [310.0] * 5))
