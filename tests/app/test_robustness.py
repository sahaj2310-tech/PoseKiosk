"""A newer engine never breaks the app (posekiosk.app.state, posekiosk.app.i18n, the visitor flow).

Scoring v2 adds runner fields and cue kinds (a planned facing per leg and a turn instruction at a side change,
out-of-view and visibility cues, an asymmetry of None when the sides cannot be told apart). Until the app wires them,
it must take them in its stride: unknown fields are ignored, malformed values read as empty, unknown events pass, and
every cue - whatever its kind - shows a phrase in both languages: never blank, never a raw catalogue key.
"""
from __future__ import annotations

import logging
import time

import numpy as np
import pytest

from . import qt_app
from posekiosk.app.i18n import LANGUAGES, Catalogues
from posekiosk.core.skeleton_def import NUM_LANDMARKS, NUM_SEGMENTS

#: Cue keys a newer engine might send: kinds and details nobody wrote a phrase for (yet).
NEW_CUES = (
    "facing.turn_around", "facing.turn_left.side_change", "facing.plan", "turn.left", "turn_right",
    "side_change.turn_right", "visibility.out_of_view", "visibility.out_of_view.left", "visibility.step_back",
    "visibility.occluded", "out_of_view.left", "view.hidden", "occlusion.l_upper_arm", "segment.new_segment.twist",
    "relation.l_wrist-r_wrist.align", "relation.mystery-thing.closer", "brand_new_kind", "x", ".", "a..b",
)


@pytest.mark.parametrize("language", LANGUAGES)
def test_every_cue_kind_has_a_phrase(language):
    cat = Catalogues()
    for key in NEW_CUES:
        text = cat.cue(language, key)
        assert text.strip(), key
        assert "{" not in text and not text.startswith(("cue.", "visibility.", "facing.")) and text != key, (key, text)
    # known keys keep their own phrases
    assert cat.cue("en", "facing.turn_left") == "Turn a little to your left"
    assert cat.cue("en", "turn.left") == "Turn a little to your left"  # a turn to the left, whatever its kind
    assert cat.cue("en", "visibility.step_back") == "Please take a step back"
    assert cat.cue("en", "visibility.out_of_view.left") == "Step back into the picture"


def _kiosk():
    qt_app()
    from posekiosk.app.i18n import I18n
    from posekiosk.app.state import Kiosk

    i18n = I18n("ko")
    return Kiosk(link=None, i18n=i18n), i18n


def test_a_frame_from_a_newer_engine(caplog):
    kiosk, i18n = _kiosk()
    try:
        kiosk._on_hello({"protocol": 2, "brand_new": {"a": 1}, "frame_ring": "not a mapping", "exercises": None,
                         "library": None, "camera_delay_ms": "110"})
        assert kiosk.hello["brand_new"] == {"a": 1}
        frame = {
            "frame_id": 7, "t_capture_ns": time.monotonic_ns(), "future_field": [1, 2, 3],
            "people": [
                {"track_id": 3, "slot": 0, "engaged": True, "in_zone": True, "quality": 0.9, "stature_m": None,
                 "bbox": [300, 80, 500, 480], "root_w": [0.1, 0.0, -2.5], "body_evidence": 0.7, "posture": "upright",
                 "hand_cursor": {"x": 0.4, "y": 0.5, "active": False, "hand": "r", "speed": 3}},
                "not a person",
                {"track_id": None, "slot": None, "engaged": None, "bbox": {"x": 1}, "root_w": None},
            ],
            "runners": [
                {"slot": 0, "exercise_id": "new_move", "leg": "2", "leg_count": None, "kind": "hold", "side": None,
                 "score": "0.8", "score_abs": None, "planned_facing_deg": 45.0, "turn": {"to": "left"},
                 "asymmetry": None, "phase": float("nan"),
                 "cues": [{"kind": "out_of_view", "side": "left", "priority": 2, "dir": "up"},
                          {"key": "segment.l_upper_arm.raise"}]},
                {"slot": None},
                "junk",
            ],
        }
        arrays = {"xy": np.zeros((3, NUM_LANDMARKS, 2), np.float32), "conf": np.ones((3, NUM_LANDMARKS), np.float32),
                  "seg_closeness": np.zeros((1, NUM_SEGMENTS), np.float32), "brand_new_array": np.zeros(3)}
        with caplog.at_level(logging.WARNING):
            kiosk._on_frame(frame, arrays)
            kiosk._on_event({"kind": "turn_instruction", "slot": 0, "data": {"to": "left", "deg": 90}})
            kiosk._on_event({"kind": "exercise_complete", "slot": None, "data": None})
            kiosk._on_event({"kind": None, "slot": "left", "data": [1, 2, 3]})  # not even a mapping of data
            kiosk._on_status({"fps_camera": None, "ms": "fast", "camera": [], "devices": None, "new": 1})
        assert not [r for r in caplog.records if r.levelno >= logging.ERROR], caplog.text
        p = kiosk._players[0]
        assert p.present and p.trackId == 3 and p.bodyEvidence == pytest.approx(0.7) and p.statureM == 0.0
        assert [e["trackId"] for e in kiosk.people] == [3, -1, -1]
        assert kiosk.people[0]["bodyEvidence"] == pytest.approx(0.7) and kiosk.people[1]["bodyEvidence"] == -1.0
        r = kiosk._runners[0]
        assert r.active and r.exerciseId == "new_move" and r.leg == 2 and r.side == "none"
        assert r.score == pytest.approx(0.8) and r.scoreAbs == pytest.approx(0.8) and r.phase == 0.0
        assert r.cueKey == "out_of_view.left" and r.cueDir.isNull()
        for language in LANGUAGES:
            i18n.setLanguage(language)
            text = i18n.cue(r.cueKey)
            assert text.strip() and not text.startswith("cue.") and text != r.cueKey
        assert kiosk._camera_delay_s == pytest.approx(0.110)
    finally:
        kiosk.shutdown()


def test_cue_lists_in_other_shapes():
    from posekiosk.app.state import _first_cue, cue_key_of

    assert cue_key_of({"key": "  "}) == "" and cue_key_of({"kind": "turn", "to": "right"}) == "turn.right"
    assert cue_key_of("text") == "" and cue_key_of({"kind": "view", "side": 3}) == "view"
    assert _first_cue({"key": "facing.turn_left"}) == {"key": "facing.turn_left"}  # one cue instead of a list
    assert _first_cue([{"priority": 1}, "x", {"key": "a.b"}]) == {"key": "a.b"}
    assert _first_cue("nonsense") is None and _first_cue(None) is None and _first_cue([]) is None


def test_a_summary_without_side_scores_or_asymmetry():
    """Sides the engine cannot tell apart come as None; the course row and the balance note leave them out."""
    from .session.test_flow import World

    w = World()
    w.to_menu()
    w.flow.choose("course")
    assert w.run(15, lambda: w.stage == "live")
    summary = {"exercise_id": w.flow.ex.exercise_id, "score": None, "score_abs": 0.8, "reps_total": 1,
               "alternating": True, "asymmetry": None, "side_scores": {"left": None, "right": 0.8}, "reps": None,
               "new_thing": {"x": 1}}
    w.event("exercise_complete", 0, **summary)
    assert w.run(3, lambda: w.stage == "result")
    assert w.run(10, lambda: bool(w.flow.course.scores))  # the result card ends: the course row is written
    row = w.flow.course.scores[-1]
    assert row["sides"] == {"right": 0.8}
    attempt = w.rec.of("attempt")[-1]
    assert attempt[1] == summary["exercise_id"] and attempt[4]["stars"] == 1
