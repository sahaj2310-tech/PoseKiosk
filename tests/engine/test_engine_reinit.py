"""A camera re-initialisation at the same frame size (posekiosk.engine.pipeline ``Engine._ensure_frame_size``).

In a3c57bb the ring's name for the log line was set only when the ring was recreated, so a re-init that kept the ring -
a rotation 0 <-> 180 through ``set_camera`` / ``set_config``, or a camera switch at the same size - raised NameError
in the next frame.
"""
from __future__ import annotations

import time
import types

from tests.engine.test_engine_npu import make_engine  # noqa: F401 - the fixture
from tests.perception.fake_ov import nv12_frame

W, H = 640, 360


def _frame(fid: int):
    f = nv12_frame(W, H)
    f.frame_id, f.t_capture_ns = fid, time.monotonic_ns()
    return f


def test_a_rotation_by_180_degrees_keeps_the_ring_and_processes_the_next_frame(make_engine):
    eng, _core, _events, _health = make_engine()
    eng.source.cfg = types.SimpleNamespace(rotation_deg=0)
    eng.process(_frame(1))
    ring = eng.ring
    eng._cmd_set_camera({"rotation_deg": 180, "persist": False})
    assert eng._camera_reinit
    out = eng.process(_frame(2))  # a3c57bb: NameError: name 'name' is not defined
    assert out["frame_id"] == 2 and eng.ring is ring and not eng._camera_reinit
    assert eng.process(_frame(3))["frame_id"] == 3
