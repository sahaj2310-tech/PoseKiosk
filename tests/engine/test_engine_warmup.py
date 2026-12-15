"""Start-up frames are flagged (``warmup``) so the latency KPI can leave them out (docs/KPI_PROTOCOL.md section 3).

The 2026-11-16 re-soak saw one frame of about 2.9 s after every engine start: captured while the engine prepared the
models for the frame size (start-up self-test). The engine marks the frames captured before its first frame was done;
the app does not count them as presentation latency (tests/app/test_present_latency.py).
"""
from __future__ import annotations

import time

from tests.engine.test_engine_npu import make_engine  # noqa: F401 - the fixture
from tests.perception.fake_ov import nv12_frame

W, H = 640, 360


def _frame(fid: int, t_ns: int):
    f = nv12_frame(W, H)
    f.frame_id, f.t_capture_ns = fid, t_ns
    return f


def test_frames_captured_before_the_first_frame_was_done_are_flagged(make_engine):
    eng, _core, _events, _health = make_engine()
    before = time.monotonic_ns()
    first = eng.process(_frame(1, before))
    assert first.get("warmup") is True  # its processing included preparing the models
    late = eng.process(_frame(2, before + 1))  # captured while the first frame was being processed
    assert late.get("warmup") is True
    now = eng.process(_frame(3, time.monotonic_ns()))
    assert "warmup" not in now
    later = eng.process(_frame(4, time.monotonic_ns()))
    assert "warmup" not in later
