"""Kiosk state: frame handling in lock-step, players / runners / people, the visitor flow, cursor dwell, offline."""
from __future__ import annotations

import numpy as np
import pytest

from posekiosk.core.skeleton_def import LANDMARK_INDEX, NUM_LANDMARKS, NUM_SEGMENTS

from . import qt_app, spin

W, H = 64, 48


@pytest.fixture(scope="module")
def app():
    return qt_app()


def _make_fakes():
    from PySide6.QtCore import QObject, Signal

    class FakeLink(QObject):
        helloReceived = Signal(object)
        frameReceived = Signal(object, object)
        eventReceived = Signal(object)
        statusReceived = Signal(object)
        replyReceived = Signal(object)
        connectedChanged = Signal(bool)
        simulated = True
        pixel_format = "nv12"

        def __init__(self):
            super().__init__()
            self.sent: list[tuple[str, dict]] = []
            self.pixels: dict[int, np.ndarray] = {}
            self.order: list[str] = []

        def send(self, cmd, args):
            self.sent.append((cmd, args))
            return len(self.sent)

        def frame_pixels(self, frame_id):
            self.order.append(f"pixels:{frame_id}")
            return self.pixels.get(frame_id)

    class FakeFeed(QObject):
        def __init__(self, order):
            super().__init__()
            self.got = []
            self.order = order

        def push_frame(self, pixels, fmt, width, height, frame_id=-1):
            self.order.append(f"video:{frame_id}")
            self.got.append((fmt, width, height, frame_id, pixels.shape))
            return True

    class FakeSkeleton(QObject):
        def __init__(self, order, name):
            super().__init__()
            self.poses = []
            self.order = order
            self.name = name

        def set_pose(self, xy, conf, closeness=None, active=None):
            self.order.append(f"{self.name}")
            self.poses.append((np.array(xy), np.array(conf), closeness, active))

    return FakeLink, FakeFeed, FakeSkeleton


def _person(track, slot, engaged=True, in_zone=True, x=0.0, z=-2.5, cursor=None):
    p = {"track_id": track, "slot": slot, "engaged": engaged, "in_zone": in_zone, "quality": 0.9, "heading": 0.0,
         "root_w": [x, 0.0, z], "stature_m": 1.7, "bbox": [10, 5, 40, 45], "join_progress": 0.0}
    if cursor is not None:
        p["hand_cursor"] = {"l": [0.5, 0.9, False], "r": [cursor[0], cursor[1], True]}
    return p


def _frame(fid, people, runners=()):
    p, r = len(people), len(runners)
    xy = np.random.default_rng(fid).uniform(0, 40, size=(p, NUM_LANDMARKS, 2)).astype(np.float32)
    arrays = {
        "xy": xy, "conf": np.ones((p, NUM_LANDMARKS), np.float32),
        "ghost_xy": np.full((r, NUM_LANDMARKS, 2), 7.0, np.float32), "ghost_depth": np.ones((r, NUM_LANDMARKS), np.float32),
        "seg_closeness": np.full((r, NUM_SEGMENTS), 0.5, np.float32), "seg_active": np.ones((r, NUM_SEGMENTS), np.uint8),
        "seg_z": np.zeros((r, NUM_SEGMENTS), np.float32),
    }
    return {"frame_id": fid, "t_capture_ns": fid, "t_done_ns": fid, "mode": "play", "people": list(people),
            "runners": list(runners)}, arrays


def _runner(slot, score=0.8, cue="segment.l_upper_arm.raise", done=False, kind="hold"):
    return {"slot": slot, "exercise_id": "neck_side_tilt", "leg": 1, "leg_count": 6, "kind": kind, "side": "left",
            "phase": 0.6, "score": score, "score_abs": score, "achievement": score, "compliance": 1.0, "coverage": 0.9,
            "can_see": True, "hold_s": 1.0, "hold_need_s": 3.0, "reps": 0, "reps_total": 1, "heading": 0.1,
            "facing_ok": True, "done": done,
            "cues": [{"key": cue, "element": "l_upper_arm", "dir": [0.0, 1.0, 0.0], "deg": 12.0, "priority": 0.3}]
            if cue else []}


def _hello():
    return {"protocol": 1, "engine": "fake", "simulated": True,
            "frames": {"name": None, "format": "nv12", "image_width": W, "image_height": H},
            "exercises": [{"id": "neck_side_tilt", "name": {"ko": "목", "en": "Neck"}, "region": "neck",
                           "roles": ["course"], "poses": {}, "legs": []},
                          {"id": "pose_t", "name": {"ko": "T", "en": "T"}, "region": "shoulders",
                           "roles": ["duel", "wall"], "poses": {}, "legs": []}],
            "course": ["neck_side_tilt"], "duel": ["pose_t"], "wall": ["pose_t"],
            "zone": {"x_min": -1.0, "x_max": 1.0, "z_min": -3.5, "z_max": -1.5}}


@pytest.fixture
def kiosk(app, tmp_path, monkeypatch):
    """A kiosk with the visitor flow (posekiosk.app.session) attached, a fake engine link and no exercise files (the
    library comes from the fake hello), recording nothing."""
    from posekiosk.app.i18n import I18n
    from posekiosk.app.session.service import Session
    from posekiosk.app.state import Kiosk

    monkeypatch.setenv("POSEKIOSK_LIBRARY_DIRS", str(tmp_path / "no_library"))
    FakeLink, FakeFeed, FakeSkeleton = _make_fakes()
    link = FakeLink()
    i18n = I18n("ko")
    k = Kiosk(link, i18n, None, None, initial_mode="attract", speed=20.0)
    session = Session(k, link, i18n, None, None, record=False)
    spin(0.2, lambda: not session._loader.is_alive())
    link.connectedChanged.emit(True)
    link.helloReceived.emit(_hello())
    k._test = (link, FakeFeed, FakeSkeleton)
    yield k
    k.shutdown()


def test_frame_updates_video_players_runners_and_skeletons_in_lock_step(kiosk):
    link, FakeFeed, FakeSkeleton = kiosk._test
    feed = FakeFeed(link.order)
    live, ghost, person = FakeSkeleton(link.order, "live"), FakeSkeleton(link.order, "ghost"), FakeSkeleton(link.order, "person")
    kiosk.registerVideoFeed(feed)
    kiosk.registerSkeleton(live, 0, "live")
    kiosk.registerSkeleton(ghost, 0, "ghost")
    kiosk.registerSkeleton(person, 1, "person")
    advanced = []
    kiosk.frameAdvanced.connect(lambda: advanced.append(list(link.order)))
    link.pixels[11] = np.zeros((H * 3 // 2, W), np.uint8)
    fields, arrays = _frame(11, [_person(5, 0), _person(9, -1, engaged=False)], [_runner(0)])
    link.frameReceived.emit(fields, arrays)

    assert feed.got == [("nv12", W, H, 11, (H * 3 // 2, W))]
    assert advanced and advanced[0][:2] == ["pixels:11", "video:11"]  # video first, overlays, then the signal
    assert set(advanced[0][2:]) == {"live", "ghost", "person"}
    assert kiosk.frameId == 11 and kiosk.sourceWidth == W and kiosk.sourceHeight == H
    assert kiosk.playerCount == 1 and kiosk.players[0].slot == 0 and kiosk.players[0].trackId == 5
    assert kiosk.players[0].nickname and kiosk.players[0].color == "#E2C285"
    r = kiosk.runners[0]
    assert r.exerciseId == "neck_side_tilt" and r.kind == "hold" and r.holdNeedS == 3.0 and r.score == pytest.approx(0.8)
    assert r.cueKey == "segment.l_upper_arm.raise" and r.cueDir.y() == pytest.approx(1.0)
    assert np.allclose(live.poses[0][0], arrays["xy"][0]) and live.poses[0][2] is not None
    assert np.allclose(ghost.poses[0][0], 7.0) and ghost.poses[0][3].dtype == bool
    assert np.allclose(person.poses[0][0], arrays["xy"][1])
    people = kiosk.people
    assert len(people) == 2 and people[0]["trackId"] == 5 and people[0]["z"] == pytest.approx(-2.5)
    assert people[0]["bw"] == pytest.approx(30.0) and people[0]["hr"] > 0
    # a player who leaves is cleared; runner list follows the players
    link.frameReceived.emit(*_frame(12, [_person(9, -1, engaged=False)]))
    assert kiosk.playerCount == 0 and kiosk.runners == [] and not kiosk.player0.present
    assert live.poses[-1][1].sum() == 0  # nobody to draw: zero confidence


def test_head_box_falls_back_to_the_ears_and_nose_without_a_crown(kiosk):
    """The real engine gives head_top (and may give ear_mid) no confidence: Kiosk.people still has a head circle (from
    the ears and the nose, taking in the crown above them), so MirrorMap.headRect is not empty against the engine."""
    link, _FakeFeed, _FakeSkeleton = kiosk._test
    fields, arrays = _frame(21, [_person(5, 0)])
    L = LANDMARK_INDEX
    xy, conf = arrays["xy"], arrays["conf"]
    conf[0, L["head_top"]] = 0.0
    conf[0, L["ear_mid"]] = 0.0
    xy[0, L["l_ear"]] = (20.0, 10.0)
    xy[0, L["r_ear"]] = (30.0, 10.0)
    xy[0, L["nose"]] = (25.0, 13.0)
    link.frameReceived.emit(fields, arrays)
    p = kiosk.people[0]
    assert p["hx"] == pytest.approx(25.0)
    assert p["hr"] == pytest.approx(1.35 * 6.0)  # 0.6 x the ear distance (10) > 0.9 x ear-to-nose (3)
    assert p["hy"] < 10.0  # centred above the ears (the crown)


def test_skeletons_over_the_video_are_drawn_from_the_frame_on_screen_and_only_others_predicted(kiosk):
    """Lock-step (UI_DESIGN 4): a skeleton drawn over the video (registered=True, the default) gets xy_s of exactly the
    frame shown - never predicted ahead of the picture by the camera delay. A view without video (registered=False)
    is latency-compensated: xy_s + vxy * (frame age + hello.camera_delay_ms), capped at 150 ms."""
    import time

    from posekiosk.app.state import PREDICT_MAX_S, prediction_s

    assert prediction_s(30_000_000) == pytest.approx(0.030)
    assert prediction_s(30_000_000, 0.080) == pytest.approx(0.110)
    assert prediction_s(30_000_000, 0.5) == PREDICT_MAX_S and prediction_s(-5, 0.0) == 0.0
    link, _FakeFeed, FakeSkeleton = kiosk._test
    live = FakeSkeleton(link.order, "live")
    blind = FakeSkeleton(link.order, "blind")
    person = FakeSkeleton(link.order, "person")
    kiosk.registerSkeleton(live, 0, "live")  # 3 arguments: registered=True
    kiosk.registerSkeleton(blind, 0, "live", False)
    kiosk.registerSkeleton(person, 0, "person", True)

    def drawn(delay_ms, age_ms=30.0):
        hello = _hello()
        if delay_ms is not None:
            hello["camera_delay_ms"] = delay_ms
        link.helloReceived.emit(hello)
        fields, arrays = _frame(40, [_person(5, 0)])
        arrays["xy_s"] = np.full((1, NUM_LANDMARKS, 2), 3.0, np.float32)
        arrays["vxy"] = np.full((1, NUM_LANDMARKS, 2), 100.0, np.float32)  # 100 px/s
        fields["t_capture_ns"] = time.monotonic_ns() - int(age_ms * 1e6)
        link.frameReceived.emit(fields, arrays)
        return arrays

    arrays = drawn(110.0)  # a camera delay of 110 ms and a frame aged 30 ms
    assert np.array_equal(live.poses[-1][0], arrays["xy_s"][0])  # exactly the frame's smoothed landmarks
    assert np.array_equal(person.poses[-1][0], arrays["xy_s"][0])
    ahead = (float(blind.poses[-1][0][0, 0]) - 3.0) / 100.0
    assert ahead == pytest.approx(0.140, abs=0.006)  # 0.03 + 0.11, plus the few ms the test itself takes
    drawn(None, 20.0)  # the simulator sends no delay: only the frame's age
    assert 0.019 < (float(blind.poses[-1][0][0, 0]) - 3.0) / 100.0 < 0.05
    assert np.allclose(live.poses[-1][0], 3.0)
    drawn(400.0)
    assert (float(blind.poses[-1][0][0, 0]) - 3.0) / 100.0 == pytest.approx(PREDICT_MAX_S, abs=1e-4)  # capped
    # an engine without xy_s: the raw landmarks of the frame
    fields, arrays = _frame(41, [_person(5, 0)])
    link.frameReceived.emit(fields, arrays)
    assert np.array_equal(live.poses[-1][0], arrays["xy"][0])


def test_runner_v2_fields_parse_and_fall_back_to_their_defaults(kiosk):
    """Every runner field of APP_CONTRACT 7.F is parsed (facing_target, turning, hold_rate, view_limited, leg times,
    the cue's distance / deg, the active side and the ghost box); a field the engine omits takes its default."""
    from PySide6.QtCore import QRectF

    link = kiosk._test[0]
    r = _runner(0, cue="visibility.step_back")
    r["cues"][0].update(element="l_forearm", distance=0.8, deg=0.0)
    r.update(facing_target=-1.05, turning=True, hold_rate=0.4, view_limited=True, leg_time_s=2.5, leg_timeout_s=30.0)
    fields, arrays = _frame(1, [_person(1, 0)], [r])
    active = np.zeros((1, NUM_SEGMENTS), np.uint8)
    from posekiosk.core.skeleton_def import SEGMENT_INDEX
    active[0, SEGMENT_INDEX["l_upper_arm"]] = 1
    active[0, SEGMENT_INDEX["trunk"]] = 1
    arrays["seg_active"] = active
    arrays["ghost_xy"][0, :, 0] = np.linspace(10.2, 50.7, NUM_LANDMARKS)
    arrays["ghost_xy"][0, :, 1] = np.linspace(5.0, 44.0, NUM_LANDMARKS)
    arrays["ghost_depth"][0, -1] = 0.0  # an unseen ghost landmark does not count
    link.frameReceived.emit(fields, arrays)
    run = kiosk.runner0
    assert run.facingTarget == pytest.approx(-1.05) and run.hasFacingTarget and run.turning
    assert run.holdRate == pytest.approx(0.4) and run.viewLimited
    assert run.legTimeS == pytest.approx(2.5) and run.legTimeoutS == pytest.approx(30.0)
    assert run.cueKey == "visibility.step_back" and run.cueElement == "l_forearm"
    assert run.cueDistance == pytest.approx(0.8) and run.cueDeg == 0.0
    assert run.activeSide == "left"
    box = run.ghostBox
    assert isinstance(box, QRectF) and box.x() == 10.0 and box.y() == 5.0
    assert box.right() < 51.0 and box.bottom() < 44.0  # the last landmark (unseen) is left out
    # an older engine: none of the v2 fields
    spin(0.2)
    link.frameReceived.emit(*_frame(2, [_person(1, 0)], [_runner(0)]))
    assert not run.turning and run.holdRate == 1.0 and not run.viewLimited and not run.hasFacingTarget
    assert run.activeSide == "both" and run.cueDistance == 0.0


def test_properties_notify_only_when_their_value_changes(kiosk):
    """One notify signal per property, emitted only on change: 100 frames with a constant nickname emit
    nicknameChanged 0 times (and the score's own signal does not wake the bindings on the nickname)."""
    link = kiosk._test[0]
    link.frameReceived.emit(*_frame(1, [_person(4, 0)], [_runner(0, score=0.5)]))
    counts = {"nickname": 0, "score": 0, "bbox": 0, "cueKey": 0}
    kiosk.player0.nicknameChanged.connect(lambda: counts.__setitem__("nickname", counts["nickname"] + 1))
    kiosk.player0.bboxChanged.connect(lambda: counts.__setitem__("bbox", counts["bbox"] + 1))
    kiosk.runner0.scoreChanged.connect(lambda: counts.__setitem__("score", counts["score"] + 1))
    kiosk.runner0.cueKeyChanged.connect(lambda: counts.__setitem__("cueKey", counts["cueKey"] + 1))
    for fid in range(2, 102):
        link.frameReceived.emit(*_frame(fid, [_person(4, 0)], [_runner(0, score=0.5 + fid / 1000)]))
    assert counts["nickname"] == 0 and counts["bbox"] == 0 and counts["cueKey"] == 0
    assert counts["score"] == 100


def test_cue_stays_at_least_its_minimum_time(kiosk):
    link = kiosk._test[0]
    link.frameReceived.emit(*_frame(1, [_person(1, 0)], [_runner(0, cue="segment.l_upper_arm.raise")]))
    link.frameReceived.emit(*_frame(2, [_person(1, 0)], [_runner(0, cue="segment.trunk.left")]))
    assert kiosk.runner0.cueKey == "segment.l_upper_arm.raise"  # too early to replace
    spin(0.2)  # 0.2 s at speed 20 = 4 s of flow time
    link.frameReceived.emit(*_frame(3, [_person(1, 0)], [_runner(0, cue="segment.trunk.left")]))
    assert kiosk.runner0.cueKey == "segment.trunk.left"


def test_flow_attract_join_menu_course_with_dwell(kiosk):
    link = kiosk._test[0]
    sent = link.sent
    assert ("set_players", {"count": 2}) in sent
    link.frameReceived.emit(*_frame(1, [_person(1, -1, engaged=False, in_zone=True)]))
    assert spin(1.0, lambda: kiosk.mode == "join")
    link.frameReceived.emit(*_frame(2, [_person(1, 0)]))
    link.eventReceived.emit({"kind": "player_joined", "slot": 0, "t_ns": 0, "data": {}})
    assert spin(1.0, lambda: kiosk.mode == "menu")
    assert ("set_mode", {"mode": "menu", "screen": "menu"}) in sent
    # hand-cursor dwell on a registered target selects it (the Python path used by fallback tiles)
    kiosk.setTargets([{"name": "course", "x": 0.0, "y": 0.0, "w": 1.0, "h": 0.3}])
    chosen = []
    kiosk.targetChosen.connect(chosen.append)
    fid = 3
    for _ in range(40):
        link.frameReceived.emit(*_frame(fid, [_person(1, 0, cursor=(0.5, 0.15))]))
        fid += 1
        spin(0.012)
        if chosen:
            break
    assert chosen == ["course"] and kiosk.mode == "notice"
    assert kiosk.session.pendingMode == "course"
    # the notice runs out, the course starts and asks the engine for the first exercise
    def tick():
        nonlocal fid
        link.frameReceived.emit(*_frame(fid, [_person(1, 0)]))
        fid += 1
        return any(c == "start_exercise" for c, _ in sent)
    assert spin(2.0, tick)
    assert kiosk.mode == "course"
    args = next(a for c, a in sent if c == "start_exercise")
    assert args["slot"] == 0 and args["exercise_id"] == "neck_side_tilt"
    # exercise complete -> result stage -> results screen with a course summary
    link.eventReceived.emit({"kind": "exercise_complete", "slot": 0, "t_ns": 0,
                             "data": {"summary": {"score": 0.9, "side_scores": {"left": 0.95, "right": 0.85}}}})
    assert spin(2.0, lambda: (tick(), kiosk.mode == "results")[1])
    res = kiosk.session.results
    assert res["kind"] == "course" and res["stars"] == 3 and res["total"] == pytest.approx(0.9)
    assert res["balance"] == "right"


def test_choose_duel_alone_waits_for_a_friend(kiosk):
    link = kiosk._test[0]
    link.frameReceived.emit(*_frame(1, [_person(1, 0)]))
    kiosk.go("menu")
    kiosk.choose("duel")
    assert kiosk.mode == "menu" and kiosk.session.waitFriend == 10
    link.frameReceived.emit(*_frame(2, [_person(1, 0), _person(2, 1, x=0.4)]))
    assert spin(1.0, lambda: kiosk.mode == "notice")
    assert kiosk.session.pendingMode == "duel"


def test_language_switch_renames_players(kiosk):
    link = kiosk._test[0]
    link.frameReceived.emit(*_frame(1, [_person(3, 0)]))
    ko = kiosk.player0.nickname
    kiosk.choose("language")
    assert kiosk.language == "en" and kiosk.player0.nickname != ko and kiosk.player0.nickname.isascii()


def test_offline_after_two_seconds_without_engine(app):
    from posekiosk.app.state import Kiosk

    FakeLink, _, _ = _make_fakes()
    link = FakeLink()
    k = Kiosk(link, None, None, None, speed=10.0)  # 2 s of flow time = 0.2 s here
    try:
        assert spin(1.0, lambda: k.mode == "offline")
        link.connectedChanged.emit(True)
        assert k.mode == "attract" and k.engineConnected
        link.connectedChanged.emit(False)
        assert k.mode == "attract"  # not at once ...
        assert spin(1.0, lambda: k.mode == "offline")  # ... but after the grace time
    finally:
        k.shutdown()


def test_an_engine_restart_does_not_leave_stale_players_behind(kiosk):
    """Once the engine has been away long enough for "offline" it may have restarted: what it said about people and
    runners is forgotten, so the reconnected kiosk waits at attract for the new engine's frames. (Seen against the
    real engine: after a restart the flow went attract -> menu at once, with nobody engaged.) A short blip keeps
    everything, and an engine that kept its players engaged brings them back with its first frame."""
    link = kiosk._test[0]
    link.frameReceived.emit(*_frame(1, [_person(1, 0), _person(2, 1, x=0.4)], [_runner(0), _runner(1)]))
    assert kiosk.playerCount == 2 and len(kiosk.runners) == 2
    link.connectedChanged.emit(False)
    spin(0.03)  # a blip (0.6 s of flow time): nothing is forgotten
    assert kiosk.playerCount == 2 and kiosk.mode != "offline"
    assert spin(1.0, lambda: kiosk.mode == "offline")
    assert kiosk.playerCount == 0 and kiosk.runners == [] and kiosk.people == []
    assert not kiosk.player0.present and not kiosk.runner0.active and not kiosk.cursorActive
    link.connectedChanged.emit(True)
    link.helloReceived.emit(_hello())
    spin(0.2)
    assert kiosk.mode == "attract" and kiosk.playerCount == 0  # a restarted engine has nobody engaged yet
    link.frameReceived.emit(*_frame(5, [_person(7, 0)]))  # an engine that kept a player engaged says so at once
    assert kiosk.playerCount == 1 and kiosk.player0.trackId == 7


def test_head_landmarks_are_known():
    assert {"head_top", "ear_mid", "nose"} <= set(LANDMARK_INDEX)


def test_session_fields_notify_individually(app):
    """The 20 Hz stage clock must not re-notify maps and lists (QML would see new objects and restart animations)."""
    from posekiosk.app.state import SessionState

    s = SessionState()
    fired: list[str] = []
    s.stageTimeChanged.connect(lambda: fired.append("stageTime"))
    s.exerciseChanged.connect(lambda: fired.append("exercise"))
    s.changed.connect(lambda: fired.append("any"))
    s.set(stageTime=1.25)
    assert fired == ["stageTime", "any"]
    fired.clear()
    s.set(exercise={"id": "x"}, stageTime=1.25)  # the clock did not move: only the exercise notifies
    assert fired == ["exercise", "any"] and s.exercise == {"id": "x"}
    fired.clear()
    s.set(exercise={"id": "x"})  # an equal value notifies nothing
    assert fired == []
    s.reset()
    assert s.exercise == {} and s.wins == [0, 0] and s.get("wins") is not SessionState().get("wins")


def test_best_moment_is_kept_and_frozen_into_best_items(kiosk):
    link, _, FakeSkeleton = kiosk._test
    best = FakeSkeleton(link.order, "best")
    kiosk.registerSkeleton(best, 0, "best")
    kiosk.best_reset()
    kiosk.best_capture()  # the flow starts capturing when an exercise goes live
    frames = []
    for fid, score in ((1, 0.4), (2, 0.9), (3, 0.6)):
        fields, arrays = _frame(fid, [_person(1, 0)], [_runner(0, score=score)])
        frames.append(arrays["xy"][0].copy())
        link.frameReceived.emit(fields, arrays)
    assert best.poses == []  # frozen items are not updated frame by frame
    kiosk.best_freeze()
    assert len(best.poses) == 1 and np.allclose(best.poses[0][0], frames[1])  # the 0.9 frame
    box = kiosk.session.bestBox
    assert len(box) == 4 and box[2] > 0 and box[3] > 0 and kiosk.session.bestScore == pytest.approx(0.9)
    # an item that registers after the result gets the same frozen pose at once
    late = FakeSkeleton(link.order, "late")
    kiosk.registerSkeleton(late, 0, "best")
    assert len(late.poses) == 1 and np.allclose(late.poses[0][0], frames[1])
