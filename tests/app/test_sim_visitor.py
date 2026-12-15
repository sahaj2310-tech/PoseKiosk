"""The simulator's virtual visitor performs exercises faithfully (posekiosk.app.sim), so --sim demos show realistic scores.

A careful visitor - the compiled key poses at the coached tempo, facing the planned heading, like the library checks'
``Follower`` (research/library_check/common.py) - scores at least 0.8 on the exercises the simulator used to get wrong
(0.16-0.42 before: a visitor with a lagging arm and short reach, a landmark uncertainty claimed for a 1080p image on
the simulator's 960 x 540 one, and a landmark confidence that closed the coverage gate of a lunge's second side).
"""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from posekiosk.app.sim import SimOptions, SimulatedEngine, _planned_heading
from posekiosk.core import protocol

ROOT = Path(__file__).resolve().parents[2]
HAVE_LIBRARY = (ROOT / "library" / "side_lunge.exercise.json").is_file()
FORMERLY_LOW = ("cross_body_shoulder", "neck_extension_flexion", "side_lunge", "wide_squat_shoulder_twist",
                "forward_lunge_hold")


def perform(ex_id: str, seed: int = 0, limit_s: float = 150.0) -> tuple[float, float]:
    """``(exercise score, simulated seconds)`` of one visitor doing one repetition of ``ex_id``."""
    sim = SimulatedEngine(SimOptions(scenario="course", seed=seed, render=False, use_ring=False))
    sim.step()  # the scenario's director brings the visitor, already joined
    reply = sim.handle_command(protocol.command("start_exercise", {"slot": 0, "exercise_id": ex_id,
                                                                   "options": {"repetitions": 1}}, 1))
    assert protocol.decode(reply[0])[1]["ok"]
    for _ in range(int(limit_s * sim.opt.fps)):
        msgs, _ = sim.step()
        for m in msgs:
            kind, fields, _arrays = protocol.decode(m)
            if kind == protocol.MSG_EVENT and fields.get("kind") == "exercise_complete":
                return float(fields["data"]["summary"]["score"]), sim.t
    return -1.0, sim.t


@pytest.mark.skipif(not HAVE_LIBRARY, reason="the built-in library is not there")
@pytest.mark.parametrize("ex_id", FORMERLY_LOW)
def test_a_careful_virtual_visitor_scores_like_one(ex_id):
    score, seconds = perform(ex_id)
    assert score >= 0.8, f"{ex_id}: {score:.2f} after {seconds:.0f} s"


@pytest.mark.skipif(not HAVE_LIBRARY, reason="the built-in library is not there")
def test_the_visitor_turns_to_the_planned_heading():
    sim = SimulatedEngine(SimOptions(scenario="course", seed=1, render=False, use_ring=False))
    sim.step()
    ex = sim.library["hands_behind_back_opener"]
    assert abs(math.degrees(ex.facing)) > 30
    sim.handle_command(protocol.command("start_exercise", {"slot": 0, "exercise_id": ex.id}, 1))
    for _ in range(90):
        sim.step()
    v = sim._player(0)
    assert abs(math.degrees(v.heading - ex.facing)) < 3.0
    # a compiled plan with a heading per leg (scoring v2's turn at a side change) is followed leg by leg
    from dataclasses import replace

    legs = [replace(leg, facing=-ex.facing) for leg in ex.compiled.cycle]
    turned = replace(ex, compiled=replace(ex.compiled, cycle=legs))
    assert _planned_heading(turned, 0) == pytest.approx(-ex.facing) and _planned_heading(ex, 0) is None
