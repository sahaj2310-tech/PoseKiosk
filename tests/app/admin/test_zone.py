"""Play zone editing: dragging edges, corners and the whole zone, presets, limits, conversions."""
from __future__ import annotations

import pytest

from posekiosk.app.admin.zone import (MIN_DEPTH_M, MIN_WIDTH_M, PRESETS, Zone, ZoneEditor, issues, people_on_floor, snap,
                                  warnings)
from posekiosk.core.config import Config


def test_conversions_between_config_engine_and_kiosk():
    z = Zone(-0.8, 1.2, 1.6, 3.2)
    assert z.to_config() == {"zone.x_min": -0.8, "zone.x_max": 1.2, "zone.distance_min": 1.6, "zone.distance_max": 3.2}
    # the engine (posekiosk.engine.tracker.Zone) takes z_min / z_max as distances from the kiosk
    assert z.to_engine() == {"x_min": -0.8, "x_max": 1.2, "z_min": 1.6, "z_max": 3.2}
    assert z.to_kiosk() == {"xMin": -0.8, "xMax": 1.2, "zMin": -3.2, "zMax": -1.6}
    assert Zone.from_engine(z.to_engine()) == z and Zone.from_kiosk(z.to_kiosk()) == z
    # the older world-z spelling (negative in front of the kiosk) is still read correctly
    assert Zone.from_engine({"x_min": -0.8, "x_max": 1.2, "z_min": -3.2, "z_max": -1.6}) == z
    config = Config()
    config.update(z.to_config(), persist=False)
    assert Zone.from_config(config.get) == z
    q = z.to_qml()
    assert q["dMin"] == pytest.approx(1.6) and q["dMax"] == pytest.approx(3.2)
    assert q["width"] == pytest.approx(2.0) and q["depth"] == pytest.approx(1.6)


def test_set_zone_arguments_mean_the_same_zone_to_the_engine():
    """Seam check against the real engine: ``set_zone`` builds ``tracker.Zone(x_min, x_max, z_min, z_max)`` (distances)
    and ``hello.zone`` is its ``to_dict()``; a visitor in the middle of the admin's zone must count as inside."""
    import numpy as np

    from posekiosk.engine.tracker import Zone as EngineZone

    z = Zone(-0.7, 0.7, 1.6, 3.0)
    args = z.to_engine()
    engine_zone = EngineZone(float(args["x_min"]), float(args["x_max"]), float(args["z_min"]), float(args["z_max"]))
    assert engine_zone.contains(np.array([0.0, 0.0, -2.3]))  # world z is negative in front of the kiosk
    assert not engine_zone.contains(np.array([0.0, 0.0, -4.0]))
    assert Zone.from_engine(engine_zone.to_dict()) == z


def test_dragging_edges_corners_and_body():
    ed = ZoneEditor(Zone(-1.0, 1.0, 1.5, 3.5))
    start = ed.draft
    # the visitor's left edge is x_max
    assert ed.drag("left", 0.31, 0.0, start) == Zone(-1.0, 1.3, 1.5, 3.5)
    assert ed.drag("right", -0.2, 0.0, start) == Zone(-1.2, 1.0, 1.5, 3.5)
    assert ed.drag("near", 0.0, 0.42, start) == Zone(-1.0, 1.0, 1.9, 3.5)  # snapped to 5 cm
    assert ed.drag("far_left", 0.1, -0.5, start) == Zone(-1.0, 1.1, 1.5, 3.0)
    assert ed.drag("body", 0.5, 1.0, start) == Zone(-0.5, 1.5, 2.5, 4.5)
    assert ed.dirty
    # edges never cross: they stop the minimum size short of the opposite edge
    narrow = ed.drag("left", -5.0, 0.0, start)
    assert narrow.width == pytest.approx(MIN_WIDTH_M)
    shallow = ed.drag("far", 0.0, -9.0, start)
    assert shallow.depth == pytest.approx(MIN_DEPTH_M)
    # the body stops at the limits without changing size
    far = ed.drag("body", 0.0, 20.0, start)
    assert far.d_max == pytest.approx(10.0) and far.depth == pytest.approx(2.0)
    side = ed.drag("body", -20.0, 0.0, start)
    assert side.x_min == pytest.approx(-5.0) and side.width == pytest.approx(2.0)
    ed.revert()
    assert not ed.dirty and ed.draft == start


def test_set_orders_clamps_and_snaps():
    ed = ZoneEditor()
    z = ed.set(1.23, -0.98, 3.61, 1.49)
    assert z == Zone(-1.0, 1.25, 1.5, 3.6)
    assert ed.set(-9, 9, 0.0, 99) == Zone(-5.0, 5.0, 0.3, 10.0)
    assert snap(1.234) == 1.25 and snap(-0.024) == -0.0


def test_presets_and_commit():
    ed = ZoneEditor(Zone())
    assert ed.preset("two") and ed.draft == PRESETS["two"] and ed.dirty
    assert not ed.preset("nope")
    ed.commit()
    assert not ed.dirty and ed.saved == PRESETS["two"]
    assert issues(PRESETS["one"]) == [] and issues(PRESETS["two"]) == []


def test_issues_and_warnings():
    assert issues(Zone(-1, 1, 1.5, 3.5)) == []
    assert "too_narrow" in issues(Zone(0.0, 0.3, 1.5, 3.5))
    assert "too_shallow" in issues(Zone(-1, 1, 2.0, 2.2))
    assert "x_limit" in issues(Zone(-6, 1, 1.5, 3.5))
    assert "d_limit" in issues(Zone(-1, 1, 0.1, 3.5))
    assert issues(Zone(float("nan"), 1, 1.5, 3.5)) == ["invalid"]
    # at 75 deg the view is 1.53 m wide either side at 2 m: a zone 2 m wide at 1 m leaves the view
    assert "outside_view" in warnings(Zone(-1.0, 1.0, 1.0, 3.0), hfov_deg=75)
    assert "outside_view" not in warnings(Zone(-0.7, 0.7, 1.6, 3.0), hfov_deg=75)
    assert "too_near" in warnings(Zone(-0.3, 0.3, 0.6, 2.0))
    assert "very_wide" in warnings(Zone(-2.0, 2.0, 2.0, 4.0))


def test_people_on_the_map():
    dots = people_on_floor([{"x": 0.2, "z": -2.0, "inZone": True, "slot": 0, "engaged": True},
                            {"x": 2.5, "z": -4.0, "inZone": False, "slot": -1, "engaged": False},
                            {"x": "bad"}], Zone(-1, 1, 1.5, 3.5))
    assert len(dots) == 2
    assert dots[0] == {"x": 0.2, "d": 2.0, "inZone": True, "inDraft": True, "slot": 0, "engaged": True}
    assert dots[1]["inDraft"] is False and dots[1]["d"] == 4.0
