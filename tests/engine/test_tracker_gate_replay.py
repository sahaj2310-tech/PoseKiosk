"""The admission gate (posekiosk.engine.tracker) with the real pose networks on the local replay frames.

Review of 2026-11-16: the confirmation bar of floor quality 0.15 held back - or never let in - real people whose feet
are out of the picture (the floor position then comes from body scale alone, quality 0.13-0.24), and with a badly wrong
camera model a real person was never confirmed, so the calibration that exists for that case got no samples. The
replay stills are shifted down in memory so that the feet leave the bottom of the image (nothing is written).

Needs the models and the local replay frames (never copied into the repository: ``POSEKIOSK_REPLAY_DIR`` or
``research/tmp/replay``). The networks run on the CPU, so the test does not depend on the NPU.
"""
from __future__ import annotations

import os
import pathlib
import secrets

import numpy as np
import pytest

from posekiosk.core.config import Config
from posekiosk.engine.pipeline import Engine, EngineConfig
from posekiosk.engine.tracker import TrackerParams
from posekiosk.perception.imaging import Frame

ROOT = pathlib.Path(__file__).resolve().parents[2]
REPLAY = pathlib.Path(os.environ.get("POSEKIOSK_REPLAY_DIR") or ROOT / "research" / "tmp" / "replay")
W, H = 1920, 1080
FPS = 30.0

pytestmark = pytest.mark.skipif(
    not (REPLAY / "one_person_reach.npy").exists() or not (ROOT / "models" / "ov" / "blazepose_detector.xml").exists(),
    reason="needs the replay frames and the models")


class NullSource:
    cfg = type("Cfg", (), {"delay_ms": 0.0, "rotation_deg": 0})()

    def describe(self) -> dict:
        return {"ok": True, "device": "test", "mode": "test", "fps": FPS}


def _still(name: str) -> np.ndarray:
    return np.ascontiguousarray(np.load(REPLAY / f"{name}.npy").reshape(-1), dtype=np.uint8)


def _shift_down(nv: np.ndarray, frac: float) -> np.ndarray:
    """The picture moved down by ``frac`` of its height: the bottom (the feet) leaves the image."""
    k = int(round(H * frac)) // 2 * 2
    y, uv = nv[: W * H].reshape(H, W), nv[W * H:].reshape(H // 2, W)
    y2, uv2 = np.full_like(y, 115), np.full_like(uv, 128)
    y2[k:] = y[: H - k]
    uv2[k // 2:] = uv[: H // 2 - k // 2]
    return np.concatenate((y2.reshape(-1), uv2.reshape(-1)))


@pytest.fixture()
def engine(tmp_path):
    made = []

    def make(**camera) -> Engine:
        cfg = EngineConfig(address=rf"\\.\pipe\posekiosk-gate-replay-{os.getpid()}-{secrets.token_hex(4)}",
                           authkey=secrets.token_bytes(8), data_dir=tmp_path / f"e{len(made)}",
                           landmark_device="CPU", detector_device="CPU", settings=Config(cli={}), **camera)
        eng = Engine(cfg, source=NullSource())
        eng.wanted_players = 2  # what the app asks for in attract
        made.append(eng)
        return eng

    yield make
    for eng in made:
        eng.server.close()
        if eng.ring is not None:
            eng.ring.close()


def _run(eng: Engine, image: np.ndarray, frames: int, t0_ns: int = 10**12) -> list[int]:
    """Feed ``image`` for ``frames`` frames; the number of people in each frame message."""
    counts = []
    for i in range(frames):
        f = eng.process(Frame("nv12", image, W, H, frame_id=i + 1, t_capture_ns=t0_ns + int(i * 1e9 / FPS)))
        counts.append(len(f["people"]))
    return counts


def _first(counts: list[int], n: int = 1) -> int | None:
    return next((i + 1 for i, c in enumerate(counts) if c >= n), None)


def test_people_with_their_feet_out_of_the_picture_are_listed(engine):
    eng = engine()
    # 24 %: the person's lower legs leave the image; scale-only floor quality about 0.15 (was listed at frame 30)
    counts = _run(eng, _shift_down(_still("one_person_reach"), 0.24), 45)
    first = _first(counts)
    assert first is not None and first <= 12, counts
    assert all(c == 1 for c in counts[first - 1:])
    assert all(t.location.method == "scale" for t in eng.tracker.people())


def test_a_steady_person_with_a_poor_floor_position_is_listed_after_confirm_slow_s(engine):
    """Head and torso only (30 %): scale-only quality 0.02-0.04, as low as the phantoms'. Before, such a person was
    never listed - dropped unconfirmed after 2 s and re-detected for ever; now after confirm_slow_s of clean frames."""
    eng = engine()
    counts = _run(eng, _shift_down(_still("one_person"), 0.30), 90)
    first = _first(counts)
    slow = TrackerParams().confirm_slow_s
    assert first is not None and first / FPS <= slow + 0.5, counts
    assert all(c == 1 for c in counts[first - 1:])
    assert eng.tracker.gate_counts["dropped"] == 0


def test_with_a_badly_wrong_camera_model_calibration_still_gets_samples(engine):
    """hfov 90, height 1.4 m, pitch 15 (the review's model): the floor position never forms, so outside calibration
    the person is not confirmed - but during calibration the gate checks the body only and the samples arrive."""
    eng = engine(hfov_deg=90.0, camera_height_m=1.4, camera_pitch_deg=15.0)
    still = _still("one_person")
    # the premise: with this model the person has no floor position and is not a person outside calibration
    assert _run(eng, still, 45) == [0] * 45
    assert eng.tracker.gate_reasons.get("no_floor", 0) > 0
    eng._cmd_release_players({})
    eng.tracker.tracks = []  # (a fresh start: the candidate of the premise would be dropped and re-detected anyway)
    eng._cmd_calibrate_camera({"action": "start"})
    offered: list[int] = []
    real_offer = eng._calib.offer

    def offer(obs, person_id=0, t_s=None, stature_m=None):
        offered.append(int(person_id))
        return real_offer(obs, person_id, t_s, stature_m)

    eng._calib.offer = offer
    counts = _run(eng, still, 30, t0_ns=2 * 10**12)
    first = _first(counts)
    assert first is not None and first <= 4, counts
    # every frame from the confirmation on is offered to the calibration (the stills show nobody standing upright
    # enough for the accumulator to keep a sample, so its own count is not the measure here)
    assert len(offered) >= 30 - first
    # after calibration the gate wants a floor position again (the track already confirmed stays a person)
    eng._cmd_calibrate_camera({"action": "cancel"})
    _run(eng, still, 2, t0_ns=3 * 10**12)
    assert eng.tracker.calibrating is False
