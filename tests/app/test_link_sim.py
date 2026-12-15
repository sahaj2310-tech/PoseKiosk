"""SimulatedEngine (determinism, protocol validity, commands) and EngineLink (simulator path, reconnect)."""
from __future__ import annotations

import multiprocessing.connection as mpc
import os
import threading
import time

import numpy as np
import pytest

from posekiosk.app.link import BACKOFF_MAX_S, backoff_delay
from posekiosk.app.sim import SCENARIOS, SimOptions, SimulatedEngine, build_library, menu_tile_centre
from posekiosk.core import protocol
from posekiosk.core.skeleton_def import NUM_LANDMARKS, NUM_SEGMENTS

from . import qt_app, spin

PEOPLE_KEYS = {"track_id", "slot", "engaged", "in_zone", "quality", "heading", "root_w", "stature_m", "bbox"}
RUNNER_KEYS = {"slot", "exercise_id", "leg", "leg_count", "kind", "side", "phase", "score", "achievement",
               "compliance", "coverage", "can_see", "hold_s", "hold_need_s", "reps", "reps_total", "heading",
               "facing_ok", "done", "cues"}


def _run(sim: SimulatedEngine, steps: int, commands: dict[int, tuple[str, dict]] | None = None) -> list[bytes]:
    out = [sim.hello()]
    for i in range(steps):
        if commands and i in commands:
            out += sim.handle_command(protocol.command(*commands[i], msg_id=i))
        msgs, frame = sim.step()
        out += msgs
        if frame is not None:
            out.append(frame.tobytes())
    return out


# ------------------------------------------------------------------------------------------------------- simulator
def test_simulator_is_deterministic_for_a_seed():
    cmds = {5: ("set_mode", {"mode": "play", "screen": "course"}),
            8: ("start_exercise", {"slot": 0, "exercise_id": "neck_side_tilt"})}
    a = _run(SimulatedEngine(SimOptions(scenario="course", seed=7, use_ring=False)), 60, cmds)
    b = _run(SimulatedEngine(SimOptions(scenario="course", seed=7, use_ring=False)), 60, cmds)
    c = _run(SimulatedEngine(SimOptions(scenario="course", seed=8, use_ring=False)), 60, cmds)
    assert a == b
    assert a != c


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_every_message_is_valid_protocol(scenario):
    sim = SimulatedEngine(SimOptions(scenario=scenario, seed=1, use_ring=False, speed=3.0))
    kind, hello, _ = protocol.decode(sim.hello())
    assert kind == protocol.MSG_HELLO and hello["protocol"] == protocol.PROTOCOL_VERSION
    assert hello["landmarks"][0] == "nose" and len(hello["segments"]) == NUM_SEGMENTS
    ids = {e["id"] for e in hello["exercises"]}
    assert set(hello["course"]) <= ids and set(hello["duel"]) <= ids and set(hello["wall"]) <= ids
    w, h = hello["frames"]["image_width"], hello["frames"]["image_height"]
    started = False
    seen_types = set()
    for i in range(90):
        msgs, frame = sim.step()
        assert frame is not None and frame.shape == (h * 3 // 2, w) and frame.dtype == np.uint8
        for blob in msgs:
            kind, fields, arrays = protocol.decode(blob)
            seen_types.add(kind)
            assert kind in protocol.ENGINE_TO_APP
            if kind == protocol.MSG_FRAME:
                assert set(fields) >= {"frame_id", "t_capture_ns", "t_done_ns", "mode", "people", "runners"}
                p, r = len(fields["people"]), len(fields["runners"])
                assert arrays["xy"].shape == (p, NUM_LANDMARKS, 2) and arrays["xy"].dtype == np.float32
                assert arrays["conf"].shape == (p, NUM_LANDMARKS)
                assert arrays["ghost_xy"].shape == (r, NUM_LANDMARKS, 2)
                assert arrays["seg_closeness"].shape == (r, NUM_SEGMENTS)
                assert arrays["seg_active"].shape == (r, NUM_SEGMENTS) and arrays["seg_active"].dtype == np.uint8
                for person in fields["people"]:
                    assert PEOPLE_KEYS <= set(person)
                for runner in fields["runners"]:
                    assert RUNNER_KEYS <= set(runner)
            elif kind == protocol.MSG_EVENT:
                assert fields["kind"] in protocol.EVENTS
        if not started and scenario in ("course", "duel", "wall"):
            for v in sim.visitors:
                if v.engaged:
                    ex = hello[scenario if scenario != "course" else "course"][0]
                    rep = protocol.decode(sim.handle_command(protocol.command(
                        "start_exercise", {"slot": v.slot, "exercise_id": ex}, 1))[0])[1]
                    assert rep["ok"], rep
                    started = True
    assert protocol.MSG_FRAME in seen_types and protocol.MSG_STATUS in seen_types


def test_commands_are_answered_and_bad_ones_refused():
    sim = SimulatedEngine(SimOptions(scenario="duel", seed=0, use_ring=False, render=False))
    sim.step()
    duel_ex = sim.pool("duel")[0]

    def ask(cmd, args, i):
        return protocol.decode(sim.handle_command(protocol.command(cmd, args, i))[0])[1]

    assert ask("ping", {}, 1) == {"id": 1, "ok": True, "data": {"t_ns": int(sim.t * 1e9)}}
    assert ask("set_players", {"count": 2}, 2)["ok"]
    assert ask("start_exercise", {"slot": 0, "exercise_id": duel_ex}, 3)["ok"]
    assert not ask("start_exercise", {"slot": 0, "exercise_id": "no_such_exercise"}, 4)["ok"]
    assert not ask("start_exercise", {"slot": 1, "exercise_id": "nope"}, 5)["ok"]
    for _ in range(10):
        msgs, _ = sim.step()
    runners = protocol.decode(msgs[0])[1]["runners"]
    assert [r["slot"] for r in runners] == [0] and runners[0]["exercise_id"] == duel_ex
    stop = ask("stop_exercise", {"slot": None}, 6)
    assert stop["ok"] and "0" in stop["data"]["summary"]
    assert ask("release_players", {}, 7)["ok"]
    assert not any(v.engaged for v in sim.visitors)


def test_join_gesture_menu_pointing_and_the_real_runner():
    sim = SimulatedEngine(SimOptions(scenario="join", seed=3, use_ring=False, render=False))
    sim.handle_command(protocol.command("set_mode", {"mode": "attract", "screen": "join"}, 1))
    events = []
    for _ in range(int(12 * 30)):
        msgs, _ = sim.step()
        events += [protocol.decode(m)[1]["kind"] for m in msgs if protocol.decode(m)[0] == protocol.MSG_EVENT]
        if "player_joined" in events:
            break
    assert "person_entered" in events and "player_joined" in events
    v = next(v for v in sim.visitors if v.engaged)
    # pointing: the engine's cursor for the right hand lands where the visitor aims (scenario script muted)
    sim._director.update = lambda t: None
    v.point(menu_tile_centre("duel"))
    for _ in range(45):
        msgs, _ = sim.step()
    person = next(p for p in protocol.decode(msgs[0])[1]["people"] if p["engaged"])
    u, vv, active = person["hand_cursor"]["r"]
    assert active and abs(u - 0.5) < 0.08 and abs(vv - menu_tile_centre("duel")[1]) < 0.08
    lib = build_library()
    assert all(ex.compiled is not None for ex in lib.values())  # the real ExerciseRunner path is in use


# ------------------------------------------------------------------------------------------------------- the link
def test_backoff_schedule():
    assert [backoff_delay(i) for i in range(6)] == [0.25, 0.5, 1.0, 2.0, 2.0, 2.0]
    assert max(backoff_delay(i) for i in range(50)) == BACKOFF_MAX_S


def test_link_with_simulator_delivers_frames_and_pixels():
    qt_app()
    from posekiosk.app.link import EngineLink

    link = EngineLink()
    sim = SimulatedEngine(SimOptions(scenario="course", seed=2, speed=2.0))
    got = {"hello": None, "frames": 0, "pixels": 0, "connected": [], "replies": []}

    def on_frame(fields, arrays):
        got["frames"] += 1
        px = link.frame_pixels(fields["frame_id"])
        if px is not None:
            assert px.shape == (540 * 3 // 2, 960)
            got["pixels"] += 1

    link.helloReceived.connect(lambda f: got.__setitem__("hello", f))
    link.frameReceived.connect(on_frame)
    link.connectedChanged.connect(lambda up: got["connected"].append(up))
    link.replyReceived.connect(lambda r: got["replies"].append(r))
    try:
        link.use_simulator(sim)
        assert spin(5.0, lambda: got["frames"] >= 20)
        assert got["hello"]["frames"]["name"]  # a real shared-memory ring
        msg_id = link.send("ping", {})
        assert msg_id > 0
        assert spin(3.0, lambda: any(r["id"] == msg_id for r in got["replies"]))
        assert got["pixels"] >= 15  # the frame a message describes is fetched by its id
        assert link.send("not_a_command", {}) == -1
    finally:
        link.stop()
    spin(0.3)
    assert got["connected"][0] is True and got["connected"][-1] is False
    assert link.stats["bad"] == 0


def test_link_reconnects_with_backoff_and_goes_offline_without_engine():
    qt_app()
    from posekiosk.app.link import EngineLink
    from posekiosk.app.state import Kiosk

    address = rf"\\.\pipe\posekiosk-test-{os.getpid()}-{time.monotonic_ns()}"
    key = b"test-key"
    served = []
    listener = mpc.Listener(address, authkey=key)

    def serve():
        for n in range(2):
            conn = listener.accept()
            conn.send_bytes(protocol.encode(protocol.MSG_HELLO, {"protocol": 1, "engine": f"fake{n}",
                                                                 "frames": {"name": None}}))
            served.append(n)
            time.sleep(0.3)
            conn.close()  # engine "crashes"; the second time it stays down

    t = threading.Thread(target=serve, daemon=True)
    t.start()
    link = EngineLink()
    kiosk = Kiosk(link, speed=1.0)
    events = []
    link.connectedChanged.connect(lambda up: events.append((round(time.monotonic(), 3), up)))
    hellos = []
    link.helloReceived.connect(lambda f: hellos.append(f["engine"]))
    try:
        link.connect_to(address, key)
        assert spin(8.0, lambda: len(hellos) == 2 and len(events) >= 4)
        assert [up for _, up in events[:4]] == [True, False, True, False]
        assert hellos == ["fake0", "fake1"]
        # after the second loss nobody listens: the kiosk shows "offline" after 2 s
        listener.close()
        assert spin(4.0, lambda: kiosk.mode == "offline")
        assert time.monotonic() - events[-1][0] >= 1.9
    finally:
        link.stop()
        kiosk.shutdown()
    t.join(2.0)
