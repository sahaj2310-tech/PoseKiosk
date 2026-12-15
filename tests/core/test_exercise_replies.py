"""The plan fields of the ``start_exercise`` reply are built by one function for the engine and the app's simulators
(docs/APP_CONTRACT.md 7.F), and derived midpoints carry the confidence the compiler's visibility model assumes."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

from posekiosk.core import protocol
from posekiosk.core.skeleton_def import DERIVED_PAIRS, LANDMARK_INDEX, NUM_BASE_LANDMARKS, NUM_LANDMARKS
from posekiosk.core.types import LegPlan, Observation
from posekiosk.kinematics.fk import fill_derived_observation


def _exercise():
    left, right = (math.radians(60.0), math.radians(-60.0))
    cycle = [LegPlan("move", "wide", "left", 3.0, "left", 1.0, False, left, (left - 0.2, left + 0.2)),
             LegPlan("hold", "wide", "left", 10.0, "left", 1.0, False, left, (left - 0.2, left + 0.2)),
             LegPlan("move", "left", "wide", 2.5, "left", 0.5, True, left, (left - 0.2, left + 0.2)),
             LegPlan("move", "wide", "right", 3.0, "right", 1.0, False, right, (right - 0.2, right + 0.2))]
    return SimpleNamespace(cycle=cycle, repetitions=2, facing=left, facing_range=(left - 0.2, left + 0.2),
                           sides_distinguishable=True)


def test_the_plan_fields_list_every_leg_with_its_facing():
    fields = protocol.exercise_plan_fields(_exercise(), hold_scale=0.5)
    assert fields["leg_count"] == 4 and isinstance(fields["legs"], list) and len(fields["legs"]) == 4
    assert [row["facing_deg"] for row in fields["legs"]] == [60.0, 60.0, 60.0, -60.0]
    assert fields["legs"][1]["seconds"] == 5.0 and fields["legs"][2]["returning"] is True
    assert fields["seconds"] == (3.0 + 5.0 + 2.5 + 3.0) * 2 and fields["reps"] == 2 and fields["hold_scale"] == 0.5
    assert fields["facing_deg"] == 60.0 and fields["sides_distinguishable"] is True


def test_the_changed_reply_is_announced_by_the_protocol_version():
    """``legs`` changed type (count -> rows): a consumer of protocol 1 would break on it, so hello announces protocol 2
    (the engine and the simulator send ``PROTOCOL_VERSION``)."""
    assert protocol.PROTOCOL_VERSION >= 2
    assert "'legs': [{" in protocol.COMMANDS["start_exercise"] and "'leg_count'" in protocol.COMMANDS["start_exercise"]
    from posekiosk.app.sim import SimOptions, SimulatedEngine

    sim = SimulatedEngine(SimOptions(scenario="course", seed=1, use_ring=False, render=False))
    assert protocol.decode(sim.hello())[1]["protocol"] == protocol.PROTOCOL_VERSION


def _obs(conf: dict[str, float]) -> Observation:
    obs = Observation(xy=np.zeros((NUM_LANDMARKS, 2), dtype=np.float32), conf=np.full(NUM_LANDMARKS, 0.9, np.float32),
                      sigma_px=np.full(NUM_LANDMARKS, 2.0, np.float32), bbox=np.zeros(4, dtype=np.float32))
    for name, value in conf.items():
        obs.conf[LANDMARK_INDEX[name]] = value
    return fill_derived_observation(obs)


def test_a_midpoint_of_two_reported_landmarks_takes_the_larger_confidence():
    """The far shoulder of a side view comes with a low confidence while the region between the shoulders is in view
    (the compiler counts the trunk as seen there): the midpoint takes the larger confidence. With a parent not reported
    at all (below the matcher's min_conf, e.g. outside the picture) its position is unknown: the smaller one."""
    k = next(i for i, (a, b) in enumerate(DERIVED_PAIRS)
             if {a, b} == {LANDMARK_INDEX["l_shoulder"], LANDMARK_INDEX["r_shoulder"]})
    side = _obs({"l_shoulder": 0.3, "r_shoulder": 0.95})
    assert side.conf[NUM_BASE_LANDMARKS + k] == np.float32(0.95)
    gone = _obs({"l_shoulder": 0.1, "r_shoulder": 0.95})
    assert gone.conf[NUM_BASE_LANDMARKS + k] == np.float32(0.1)
