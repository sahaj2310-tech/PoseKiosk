"""The simulator speaks the engine's protocol for everything the packages use (docs/APP_CONTRACT.md 4, 6.4, 7, 7.1):
the real library in hello, smoothed landmarks plus velocity in every frame, capture-time stamps on the host clock
while serving, and an answer to every command - engage, inline start_exercise, preview_exercise, capture_pose (after
its window), start_identify / stop_identify with identify_result events from the visitor's pose."""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pytest

from posekiosk.app.sim import SimOptions, SimulatedEngine, build_library
from posekiosk.core import protocol
from posekiosk.core.skeleton_def import NUM_LANDMARKS

ROOT = Path(__file__).resolve().parents[3]
HAVE_LIBRARY = (ROOT / "library" / "neck_side_tilt.exercise.json").is_file()


def _sim(scenario: str = "course", **kw) -> SimulatedEngine:
    return SimulatedEngine(SimOptions(scenario=scenario, seed=4, use_ring=False, render=False, **kw))


def _ask(sim: SimulatedEngine, cmd: str, args: dict, msg_id: int = 1, arrays: dict | None = None) -> list[dict]:
    return [protocol.decode(b)[1] for b in sim.handle_command(protocol.command(cmd, args, msg_id, arrays=arrays))]


def _steps(sim: SimulatedEngine, n: int) -> list[tuple[str, dict, dict]]:
    out = []
    for _ in range(n):
        msgs, _ = sim.step()
        out += [protocol.decode(m) for m in msgs]
    return out


@pytest.mark.skipif(not HAVE_LIBRARY, reason="the built-in library is not there")
def test_hello_serves_the_real_library_with_courses_and_pools():
    sim = _sim()
    kind, hello, _ = protocol.decode(sim.hello())
    ids = {e["id"] for e in hello["exercises"]}
    assert "neck_side_tilt" in ids and len(ids) >= 13
    neck = next(e for e in hello["exercises"] if e["id"] == "neck_side_tilt")
    assert neck["poses"] and neck["legs"] and neck["demo"]["to"] and neck["region"] == "neck"
    assert {e["id"] for e in hello["library"]} == ids
    assert set(hello["course"]) <= ids and set(hello["duel"]) <= ids and set(hello["wall"]) <= ids
    assert hello["duel"] and hello["wall"]
    assert all(not ex.builtin_library for ex in build_library().values())


def test_frames_carry_smoothed_landmarks_and_velocity():
    sim = _sim("tour")
    frames = [f for k, f, a in _steps(sim, 150) if k == protocol.MSG_FRAME]
    sim2 = _sim("tour")
    moving = []
    for _ in range(150):
        msgs, _ = sim2.step()
        kind, fields, arrays = protocol.decode(msgs[0])
        p = len(fields["people"])
        assert arrays["xy_s"].shape == (p, NUM_LANDMARKS, 2) and arrays["vxy"].shape == (p, NUM_LANDMARKS, 2)
        if p:
            moving.append(float(np.abs(arrays["vxy"]).max()))
            assert np.allclose(arrays["xy_s"][0, :33], arrays["xy"][0, :33], atol=8.0)  # the same person, unnoised
    assert frames and max(moving) > 10.0  # a visitor walking in moves several pixels per second
    # stepping by hand keeps virtual capture stamps (deterministic) ...
    assert frames[10]["t_capture_ns"] == int(10 * sim.dt * 1e9)
    # ... serving stamps frames with the host's monotonic clock, like a camera's arrival time
    sim3 = _sim("tour")
    sim3._wallclock = True
    msgs, _ = sim3.step()
    stamp = protocol.decode(msgs[0])[1]["t_capture_ns"]
    assert abs(time.monotonic_ns() - stamp) < 2e9


def test_every_command_is_answered():
    sim = _sim("course")
    _steps(sim, 3)
    lib = sim.library
    ex_id = next(iter(lib))
    args = {
        "ping": {}, "shutdown": {}, "set_mode": {"mode": "play", "screen": "course"},
        "start_exercise": {"slot": 0, "exercise_id": ex_id}, "stop_exercise": {"slot": None},
        "start_identify": {"slot": 0, "candidates": [ex_id]}, "stop_identify": {"slot": None},
        "set_players": {"count": 1}, "release_players": {}, "engage": {"track_id": 999},
        "calibrate_camera": {"action": "cancel"}, "set_camera": {}, "set_zone": {"x_min": -1, "x_max": 1, "z_min": -3.5,
                                                                                "z_max": -1.5},
        "reload_library": {}, "capture_pose": {"seconds": 0.3}, "set_config": {"path": "a.b", "value": 1},
        "get_status": {}, "record": {"action": "status"},
        "preview_exercise": {"exercise": {"schema": "posekiosk.exercise/1", "id": "try_me", "name": {"ko": "t", "en": "t"},
                                          "keyframes": {"up": {"pose": {"l_shoulder": {"abduction": 160}}}},
                                          "timeline": [{"move": ["~rest", "up"], "seconds": 2}]}},
        "pose_from_image": {"mirror": False},  # without its image: refused at once (tested with one below)
    }
    assert set(args) == set(protocol.COMMANDS)
    deferred = []
    for i, cmd in enumerate(sorted(protocol.COMMANDS), start=10):
        if cmd in ("release_players", "shutdown"):
            continue
        replies = _ask(sim, cmd, args[cmd], i)
        if cmd == "capture_pose" and not replies:
            deferred.append(i)
            continue
        assert len(replies) == 1 and replies[0]["id"] == i, cmd
    later = [f for k, f, a in _steps(sim, 30) if k == protocol.MSG_REPLY]
    assert {r["id"] for r in later} >= set(deferred)


def test_pose_from_image_answers_like_the_engine():
    """The studio's photo import in --sim mode: the reply of the engine's layout after a moment (a library key pose
    chosen by the picture, the same photo giving the same pose), nobody in a blank picture, mirror for a selfie."""
    sim = _sim("course")
    _steps(sim, 2)
    rng = np.random.default_rng(5)
    photo = rng.integers(0, 255, size=(480, 360, 3), dtype=np.uint8)
    blank = np.full((480, 360, 3), 128, dtype=np.uint8)

    def ask(image, msg_id, mirror=False):
        assert _ask(sim, "pose_from_image", {"mirror": mirror}, msg_id, {"image": image}) == []  # answered later
        replies = [f for k, f, a in _steps(sim, 40) if k == protocol.MSG_REPLY and f["id"] == msg_id]
        assert len(replies) == 1
        return replies[0]

    first, again, mirrored = ask(photo, 21), ask(photo, 22), ask(photo, 23, mirror=True)
    data = first["data"]
    assert first["ok"] and data["pose"] and data["people"] == 1 and 0.0 < data["quality"] <= 1.0
    assert set(data) >= {"pose", "residual", "quality", "warnings", "people", "box", "ms"}
    assert again["data"]["pose"] == data["pose"]
    from posekiosk.kinematics.anatomy import pose_from_spec
    from posekiosk.kinematics.poseops import mirror_pose

    expect = mirror_pose(pose_from_spec(data["pose"])).quat
    got = pose_from_spec(mirrored["data"]["pose"]).quat
    assert np.allclose(np.abs(np.sum(expect * got, axis=-1)), 1.0, atol=1e-4)
    nobody = ask(blank, 24)
    assert nobody["ok"] and nobody["data"]["pose"] is None and nobody["data"]["people"] == 0
    assert [w["code"] for w in nobody["data"]["warnings"]] == ["no_person"]
    refused = _ask(sim, "pose_from_image", {}, 25, {"image": np.zeros((20, 20), np.uint8)})
    assert len(refused) == 1 and not refused[0]["ok"]


def test_preview_and_inline_start_exercise():
    sim = _sim("course")
    _steps(sim, 3)
    doc = {"schema": "posekiosk.exercise/1", "id": "arm_lift", "name": {"ko": "팔", "en": "Arm"},
           "keyframes": {"neutral": {"pose": {}}, "up": {"pose": {"l_shoulder": {"abduction": 150}}}},
           "timeline": [{"move": ["neutral", "up"], "seconds": 2}, {"hold": "up", "seconds": 3}]}
    preview = _ask(sim, "preview_exercise", {"exercise": doc})[0]
    assert preview["ok"] and preview["data"]["compiled"]["id"] == "arm_lift" and preview["data"]["compiled"]["legs"]
    started = _ask(sim, "start_exercise", {"slot": 0, "exercise": doc}, 2)[0]
    assert started["ok"]
    runners = [f["runners"] for k, f, a in _steps(sim, 20) if k == protocol.MSG_FRAME]
    assert runners[-1] and runners[-1][0]["exercise_id"] == "arm_lift"


V2_ROW_KEYS = {"kind", "side", "start", "goal", "seconds", "returning", "facing_deg", "facing_range_deg"}
V2_RUNNER_KEYS = {"facing_target", "turning", "hold_rate", "view_limited", "leg_time_s", "leg_timeout_s"}


@pytest.mark.parametrize("demo", [False, True])
def test_runner_v2_fields_and_the_leg_plan_reply(demo, monkeypatch):
    """Scoring v2 as the simulator plays it (APP_CONTRACT 7.F): start_exercise answers the leg plan as rows with each
    leg's planned facing (and the old count as leg_count); every runner carries facing_target, turning, hold_rate,
    view_limited and the leg clock. The demonstration (POSEKIOSK_SIM_V2_DEMO) stages a turn at a side change, a limited
    view with visibility cues that name the part and a distance, and summaries without per-side results."""
    from posekiosk.app import sim as simmod

    monkeypatch.setenv(simmod.SIM_V2_DEMO_ENV, "1" if demo else "0")
    sim = _sim("course")
    _steps(sim, 3)
    ex_id = "neck_side_tilt" if "neck_side_tilt" in sim.library else next(
        i for i, e in sim.library.items() if any(c[4] in ("left", "right") for c in e.cycle))
    reply = _ask(sim, "start_exercise", {"slot": 0, "exercise_id": ex_id}, 5)[0]
    assert reply["ok"]
    rows, count = reply["data"]["legs"], reply["data"]["leg_count"]
    assert isinstance(rows, list) and len(rows) == count == len(sim.library[ex_id].cycle)
    assert all(set(r) == V2_ROW_KEYS for r in rows)
    sides = {r["side"]: r["facing_deg"] for r in rows if r["side"] in ("left", "right")}
    assert (sides["left"] != sides["right"]) == demo  # the demo plans a turn between the sides
    seen: list[dict] = []
    events: list[dict] = []
    for k, f, a in _steps(sim, 30 * 60):
        if k == protocol.MSG_FRAME and f["runners"]:
            seen.append(f["runners"][0])
        elif k == protocol.MSG_EVENT:
            events.append(f)
        if any(e["kind"] == "exercise_complete" for e in events):
            break
    assert seen and all(V2_RUNNER_KEYS <= set(r) for r in seen)
    assert all(isinstance(r["turning"], bool) and isinstance(r["view_limited"], bool) for r in seen)
    assert max(r["leg_time_s"] for r in seen) > 1.0 and all(r["leg_timeout_s"] > 0 for r in seen)
    turning = [r for r in seen if r["turning"]]
    limited = [r for r in seen if r["view_limited"]]
    if not demo:
        assert not turning and not limited
        return
    # About 1.7 s of turning at the side change, with the turn cue and the leg clock standing still.
    assert 1.2 <= len(turning) / 30.0 <= 2.3, len(turning)
    assert all(r["cues"][0]["key"] in ("facing.turn_left", "facing.turn_right") and r["hold_rate"] == 0.0
               for r in turning)
    clocks = [r["leg_time_s"] for r in turning]
    assert max(clocks) - min(clocks) < 0.2
    keys = {r["cues"][0]["key"] for r in limited if r.get("cues")}
    assert {"visibility.step_back", "visibility.step_left"} <= keys
    step = next(r["cues"][0] for r in limited if r["cues"][0]["key"] == "visibility.step_back")
    assert step["element"] and step["distance"] > 0
    done = next(e for e in events if e["kind"] == "exercise_complete")["data"]["summary"]
    assert done["asymmetry"] is None and done["sides_distinguishable"] is False and done["side_scores"] == {}


@pytest.mark.parametrize("demo", [False, True])
def test_the_plan_reply_is_the_engines_with_the_demo_staged_on_top(demo, monkeypatch):
    """The simulator answers start_exercise with the engine's own builder (protocol.exercise_plan_fields); the v2
    demonstration only moves the sided legs' facing apart (and reports the sides as not distinguishable) on top of it,
    so the demo and the real plan cannot drift apart again (the integration merge had to pick one or the other)."""
    from posekiosk.app import sim as simmod

    monkeypatch.setenv(simmod.SIM_V2_DEMO_ENV, "1" if demo else "0")
    sim = _sim("course")
    _steps(sim, 3)
    ex_id = "neck_side_tilt" if "neck_side_tilt" in sim.library else next(
        i for i, e in sim.library.items() if any(c[4] in ("left", "right") for c in e.cycle))
    data = _ask(sim, "start_exercise", {"slot": 0, "exercise_id": ex_id, "options": {"hold_scale": 0.5}}, 6)[0]["data"]
    engine = protocol.exercise_plan_fields(sim.library[ex_id].compiled, 0.5)
    if not demo:
        assert {k: data[k] for k in engine} == engine
        return
    half = round(math.degrees(simmod.SIM_TURN_RAD / 2), 1)
    for got, want in zip(data["legs"], engine["legs"], strict=True):
        assert {k: got[k] for k in got if not k.startswith("facing")} == {k: want[k] for k in want
                                                                          if not k.startswith("facing")}
        sign = {"left": 1.0, "right": -1.0}.get(got["side"], 0.0)
        assert got["facing_deg"] == pytest.approx(want["facing_deg"] + sign * half, abs=0.11)
    first = next(r for r in data["legs"] if r["side"] in ("left", "right"))
    assert data["facing_deg"] == first["facing_deg"] and data["sides_distinguishable"] is False
    assert data["leg_count"] == engine["leg_count"] and data["seconds"] == engine["seconds"]


def test_capture_pose_answers_after_its_window():
    sim = _sim("course")
    _steps(sim, 3)
    assert _ask(sim, "capture_pose", {"slot": 0, "seconds": 0.5}, 7) == []
    replies = [f for k, f, a in _steps(sim, 25) if k == protocol.MSG_REPLY]
    assert len(replies) == 1 and replies[0]["id"] == 7 and replies[0]["ok"]
    assert isinstance(replies[0]["data"]["pose"], dict) and replies[0]["data"]["frames"] >= 1


def test_engage_makes_a_person_in_view_a_player():
    sim = _sim("attract")
    sim._director.update = lambda t: None
    v = sim.spawn(0.0, -2.5)
    events = _steps(sim, 3)
    assert any(f["kind"] == "person_entered" for k, f, a in events if k == protocol.MSG_EVENT)
    reply = _ask(sim, "engage", {"track_id": v.track_id})[0]
    assert reply["ok"] and reply["data"]["ok"]
    events = [f for k, f, a in _steps(sim, 2) if k == protocol.MSG_EVENT]
    assert any(e["kind"] == "player_joined" and e["slot"] == 0 for e in events)
    frame = next(f for k, f, a in _steps(sim, 1) if k == protocol.MSG_FRAME)
    assert frame["people"][0]["engaged"] and "hand_cursor" in frame["people"][0]


def test_identify_results_from_the_visitors_pose():
    sim = _sim("course")
    _steps(sim, 3)
    pool = sim.pool("wall")[:2]
    reply = _ask(sim, "start_identify", {"slot": 0, "candidates": pool})[0]
    assert reply["ok"] and reply["data"]["candidates"]
    keys = set(reply["data"]["candidates"])
    results = [f["data"] for k, f, a in _steps(sim, 150) if k == protocol.MSG_EVENT and f["kind"] == "identify_result"]
    assert len(results) > 20
    assert all({e["key"] for e in r["ranked"]} == keys for r in results)
    # the virtual visitor answers by striking one of the poses: it is identified in the end
    assert any(r["accepted"] and r["best"] in keys for r in results[-30:])
    assert _ask(sim, "stop_identify", {"slot": 0}, 3)[0]["ok"]
    after = [f for k, f, a in _steps(sim, 10) if k == protocol.MSG_EVENT and f["kind"] == "identify_result"]
    assert after == []
    assert not _ask(sim, "start_identify", {"slot": 1, "candidates": pool}, 4)[0]["ok"]  # nobody in slot 1
