"""Standby parity limits per landmark-network variant (posekiosk.perception.blazepose.standby_limits).

The CPU-f32 accuracy gate (PARITY_LIMITS) is the same for every variant; only the distance to the f16 GPU standby,
which bounds the jump at a watchdog switch-over, is wider for the deeper heavy network (measured 2026-12-14).
"""
from __future__ import annotations

from posekiosk.perception import blazepose as B


def test_full_and_lite_keep_the_standby_limits() -> None:
    for variant in ("lite", "full"):
        assert B.standby_limits("pose", variant) == B.PARITY_LIMITS_STANDBY


def test_heavy_has_wider_standby_limits_only_where_measured() -> None:
    heavy = B.standby_limits("pose", "heavy")
    assert set(heavy) == set(B.PARITY_LIMITS_STANDBY)
    assert heavy["world_p95_m"] > B.PARITY_LIMITS_STANDBY["world_p95_m"]
    assert heavy["visibility_max"] > B.PARITY_LIMITS_STANDBY["visibility_max"]
    for key in ("px_p95_frac", "presence_max", "score_diff", "raw_rel_err"):
        assert heavy[key] == B.PARITY_LIMITS_STANDBY[key]
    # the measured heavy distances (probe frame, kiosk PC) fit with margin
    assert 0.0514 * 1.5 <= heavy["world_p95_m"] and 0.128 * 1.5 <= heavy["visibility_max"]


def test_the_detector_never_uses_variant_limits() -> None:
    assert B.standby_limits("detector", "heavy") == B.PARITY_LIMITS_STANDBY


def test_the_cpu_accuracy_gate_is_variant_independent() -> None:
    assert B.PARITY_LIMITS == {"px_p95_frac": 0.0075, "world_p95_m": 0.025, "visibility_max": 0.05,
                               "presence_max": 0.05, "score_diff": 0.05, "raw_rel_err": 0.03}
