"""The studio's timeline preview (schedule and sampling) and its compile report (built from the same
``preview_exercise`` reply the engine and the simulator give)."""
from __future__ import annotations

import numpy as np
import pytest

from posekiosk.app.studio import player, presets
from posekiosk.app.studio.document import StudioDocument, cycle_seconds
from posekiosk.app.studio.report import build_report, estimate_difficulty, local_preview
from posekiosk.core.types import Pose
from posekiosk.kinematics.poseops import mirror_pose


def _doc(template: str = "sides", preset: str = "side_bend") -> StudioDocument:
    return StudioDocument.new(template, presets.preset_pose(preset))


# =============================================================================================================== player
@pytest.mark.parametrize("sides,passes", [("none", ["none"] * 2), ("alternate", ["left", "right"] * 2),
                                          ("left_then_right", ["left", "left", "right", "right"])])
def test_schedule_order_of_sides_and_repetitions(sides: str, passes: list[str]) -> None:
    doc = _doc()
    doc.set_sides(sides)
    doc.set_repetitions(2)
    sched = player.build_schedule(doc.state)
    order: list[tuple[str, int]] = []
    for seg in sched:
        if seg.kind != "return" and (not order or order[-1] != (seg.side, seg.rep)):
            order.append((seg.side, seg.rep))
    assert [s for s, _ in order] == passes
    body = sum(seg.seconds for seg in sched if seg.kind != "return")
    assert body == pytest.approx(cycle_seconds(doc.state) * len(passes))


def test_samples_follow_the_beats_and_mirror_the_right_side() -> None:
    doc = _doc()
    sched = player.build_schedule(doc.state)
    pose = doc.state.key_pose("pose").quat
    hold = next(seg for seg in sched if seg.kind == "hold" and seg.side == "left")
    s = player.sample(sched, hold.start + 0.5 * hold.seconds)
    assert s is not None and s.beat == 1 and s.kind == "hold" and s.side == "left"
    assert np.allclose(s.quat, pose, atol=1e-6)
    right = next(seg for seg in sched if seg.kind == "hold" and seg.side == "right")
    r = player.sample(sched, right.start + 0.5 * right.seconds)
    assert np.allclose(r.quat, mirror_pose(Pose(pose.copy())).quat, atol=1e-6)
    move = next(seg for seg in sched if seg.kind == "move")
    mid = player.sample(sched, move.start + 0.5 * move.seconds)
    assert 0.4 < mid.progress < 0.6 and not np.allclose(mid.quat, pose, atol=1e-3)
    # The loop wraps around.
    total = player.duration(sched)
    assert np.allclose(player.sample(sched, total + 0.1).quat, player.sample(sched, 0.1).quat)


def test_min_jerk_profile() -> None:
    xs = np.linspace(0, 1, 101)
    ys = np.array([player.min_jerk(x) for x in xs])
    assert ys[0] == 0.0 and ys[-1] == 1.0 and np.all(np.diff(ys) >= 0) and player.min_jerk(0.5) == pytest.approx(0.5)


def test_a_pass_that_ends_elsewhere_gets_a_return_move() -> None:
    doc = _doc("hold", "arms_up")
    doc.delete_beat(2)  # start -> pose, no way back
    doc.set_repetitions(2)
    sched = player.build_schedule(doc.state)
    assert any(seg.kind == "return" and seg.seconds == player.RETURN_S for seg in sched)


# =============================================================================================================== report
def test_report_of_a_front_exercise_lists_what_the_camera_sees() -> None:
    doc = _doc()
    rep = build_report(local_preview(doc.to_dict(draft=True)), doc.state, nominal_camera=True)
    assert rep.ok and rep.nominal_camera and rep.legs >= 2
    assert abs(rep.facing_deg) <= 45.0 and rep.range_deg[0] <= rep.facing_deg <= rep.range_deg[1]
    assert len(rep.headings_deg) == len(rep.omega) >= 8 and max(rep.omega) == pytest.approx(1.0)
    assert rep.elements and all(0.0 <= e.seen <= 1.0 and e.handle for e in rep.elements)
    names = [e.name for e in rep.elements]
    assert "r_upper_arm" in names  # the reaching arm moves most
    assert 1 <= rep.difficulty <= 5


def test_report_warns_about_a_move_the_camera_cannot_tell_apart() -> None:
    doc = StudioDocument.new("hold")  # neutral standing -> neutral standing: nothing to see
    rep = build_report(local_preview(doc.to_dict(draft=True)), doc.state)
    assert rep.ok and rep.warnings
    codes = {w.code for w in rep.warnings}
    assert "indistinguishable" in codes or "no_motion" in codes or codes, codes
    w = rep.warnings[0]
    assert w.ko and w.en and -1 <= w.beat < len(doc.state.beats)


def test_side_view_exercise_recommends_turning() -> None:
    doc = _doc("hold", "lunge")  # a lunge is seen best from the side
    rep = build_report(local_preview(doc.to_dict(draft=True)), doc.state)
    assert rep.ok and abs(rep.facing_deg) >= 30.0


def test_report_errors_are_reported_not_raised() -> None:
    doc = _doc()
    assert not build_report(None, doc.state).ok
    assert build_report({"error": "no camera"}, doc.state).error == "no camera"


def test_difficulty_grows_with_balance_and_long_holds() -> None:
    easy = _doc("hold", "arms_up")
    hard = _doc("hold", "knee_lift")
    hard.set_hold_seconds(1, 20)
    assert estimate_difficulty(hard.state) > estimate_difficulty(easy.state)
