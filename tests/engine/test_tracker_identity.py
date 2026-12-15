"""A tracker identity swap as the engine handles it (posekiosk.engine.tracker.Tracker._apply, posekiosk.engine.pipeline.
sync_runner_scale): another person takes over an engaged player's track.

The body estimator notices (``BodyEstimator.person_changed``, tests/engine/test_body.py tests it on its own); the
tracker then starts the floor locator over (its stature was the other person's), the player's exercise runner gets
the default 1.70 m scale at once and the new person's scale once it is learnt, and nothing else about the player
changes: same slot, still engaged, the hand cursor's gate as before (no event reaches the app - whether one should is
an open owner decision).

The pose network is replaced by synthetic observations of two known bodies (as in test_body.py); everything after it
- the tracker's ``_apply``, the real locator and estimator, the cursor gate - is the engine's code.
"""
from __future__ import annotations

import types

import numpy as np

from posekiosk.core.skeleton_def import LANDMARK_INDEX as L
from posekiosk.engine import tracker as tracker_mod
from posekiosk.engine.pipeline import sync_runner_scale
from posekiosk.engine.tracker import Track, Tracker, TrackerParams, Zone
from posekiosk.perception.blazepose import Roi
from posekiosk.scoring.synth import world_landmarks
from tests.engine.test_body import body, kiosk, observe, sway

FPS = 15.0
SWAP_T = 10.0


class _Runner:
    """What the pipeline hands a player's runner: every body scale it is given."""

    def __init__(self) -> None:
        self.scales: list[float] = []

    def set_scale(self, scale) -> None:
        self.scales.append(float(scale.stature_m))


def _raise_left_hand(obs):
    """The left wrist at shoulder height beside the shoulder: above the cursor's start line (a pointing hand)."""
    out = types.SimpleNamespace(**{k: getattr(obs, k) for k in ("xy", "conf")})
    xy = obs.xy.copy()
    sh = xy[L["l_shoulder"]]
    xy[L["l_wrist"]] = (sh[0] + 0.6 * abs(float(xy[L["l_shoulder"], 0] - xy[L["r_shoulder"], 0])), sh[1])
    out.xy = xy
    return out


def test_an_identity_swap_restarts_the_locator_and_rescales_the_runner_without_touching_the_player(monkeypatch):
    adult, child = body(1.80), body(1.20, legs=0.94, arms=0.94, skull=1.3, width=0.95)
    cam = kiosk(20.0)
    root = np.array([0.1, 0.0, -2.5], np.float32)
    rng = np.random.default_rng(2)
    monkeypatch.setattr(tracker_mod, "blazepose_observation", lambda res, w, h, fid, t_ns: res.obs)

    trk = Tracker(None, cam, TrackerParams(), Zone())
    tr = Track(id=7, roi=Roi(960.0, 540.0, 700.0, 0.0), born_t=0.0, last_seen_t=0.0, hits=10, confirmed=True)
    trk.tracks = [tr]
    assert trk.engage(tr.id) and tr.engaged and tr.slot == 0  # a touch join: the cursor is armed
    assert [e[0] for e in trk.events] == ["player_joined"]
    trk.events = []  # (Tracker.update starts every frame's list empty; _apply alone does not)
    resets: list[float] = []
    reset = tr.locator.reset
    monkeypatch.setattr(tr.locator, "reset", lambda *a, **k: (resets.append(t), reset(*a, **k))[1])

    runner = _Runner()
    runner._posekiosk_body_version = tr.body.version  # as _cmd_start_exercise leaves it
    swap_at = None
    t = 0.0
    for i in range(int(26 * FPS)):
        t = i / FPS
        scale = adult if t < SWAP_T else child
        obs = observe(world_landmarks(sway(rng, 1.5), scale, root, 0.0), cam, rng, 3.0, t)
        frame = types.SimpleNamespace(width=cam.width, height=cam.height, frame_id=i, t_capture_ns=int(t * 1e9))
        version = tr.body.version
        trk._apply(tr, types.SimpleNamespace(score=1.0, next_roi=tr.roi, obs=obs), frame, t)
        changed = sync_runner_scale(runner, tr)
        assert changed == (tr.body.version != version)
        if tr.body.person_changed:
            assert swap_at is None, "one swap, detected once"
            swap_at = t
            assert resets == [t]  # the locator starts over in the same frame
            assert changed and abs(runner.scales[-1] - 1.70) < 1e-6  # the default scale, at once
            assert tr.engaged and tr.slot == 0 and tr.cursor_armed and not tr.cursor_active
        if i == int(SWAP_T * FPS) - 1:
            assert runner.scales and abs(runner.scales[-1] - 1.80) < 0.05  # the adult was learnt and handed over
            assert resets == []
    assert swap_at is not None and SWAP_T < swap_at < SWAP_T + 6.0
    assert abs(runner.scales[-1] - 1.20) < 0.05  # ... and the child after the swap
    assert abs(tr.location.stature_m - 1.20) < 0.05  # the restarted locator found the child's stature
    assert [e for e in trk.events if e[0] in ("player_left", "player_joined")] == []
    assert tr.engaged and tr.slot == 0

    # The cursor gate after the swap: a raised hand points at once (the touch join's arming is kept), a missed frame
    # clears it, as before the swap.
    obs = observe(world_landmarks(sway(rng, 1.5), child, root, 0.0), cam, rng, 3.0, t + 1.0 / FPS)
    tr.obs = _raise_left_hand(obs)
    trk._update_cursor(tr, t + 1.0 / FPS)
    assert tr.cursor_active
    trk._apply(tr, types.SimpleNamespace(score=0.0), None, t + 2.0 / FPS)
    assert not tr.cursor_active and tr.misses == 1 and tr.engaged
