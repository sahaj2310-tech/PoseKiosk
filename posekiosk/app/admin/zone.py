"""Play zone editing (UI_DESIGN section 7 "Play zone"): pure Python, no Qt.

The zone is the floor rectangle in which a person counts as a participant. Three spellings of it exist:

* configuration (``zone.*``): ``x_min``, ``x_max`` (metres from the camera axis, +x = the visitor's left) and
  ``distance_min``, ``distance_max`` (metres from the kiosk, positive);
* engine (``set_zone``) and ``hello.zone``: ``x_min``, ``x_max``, ``z_min``, ``z_max`` where ``z_min`` / ``z_max`` are
  the **distances** from the kiosk (positive, ``posekiosk.engine.tracker.Zone``: ``z_min = distance_min``). Readers also
  accept the older spelling with world z negative in front of the kiosk (``z_min = -distance_max``), which the
  simulator used before 2026-11-15;
* ``Kiosk.zone`` in QML: ``{xMin, xMax, zMin, zMax}`` in world z (negative in front of the kiosk).

:class:`ZoneEditor` holds a draft in the configuration's terms (lateral x, positive distance d) and offers what the
map needs: dragging an edge, a corner or the whole rectangle, snapping, the one- and two-player presets, validation
against the configuration schema's limits plus a few practical minimums, and the conversions above.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

#: Limits of the configuration schema (posekiosk/core/config.py zone.*).
X_LIMIT = 5.0
D_MIN_LIMIT = 0.3
D_MAX_LIMIT = 10.0
#: Practical minimums: one person needs about this much floor to stretch without leaving the zone.
MIN_WIDTH_M = 0.6
MIN_DEPTH_M = 0.5
SNAP_M = 0.05
HANDLES: tuple[str, ...] = ("left", "right", "near", "far", "near_left", "near_right", "far_left", "far_right", "body")


@dataclass(frozen=True, slots=True)
class Zone:
    """A play zone: lateral edges ``x_min < x_max`` and distances ``d_min < d_max`` (metres)."""

    x_min: float = -1.0
    x_max: float = 1.0
    d_min: float = 1.5
    d_max: float = 3.5

    @property
    def width(self) -> float:
        return self.x_max - self.x_min

    @property
    def depth(self) -> float:
        return self.d_max - self.d_min

    def contains(self, x: float, d: float) -> bool:
        return self.x_min <= x <= self.x_max and self.d_min <= d <= self.d_max

    # ------------------------------------------------------------------ conversions
    def to_config(self) -> dict[str, float]:
        return {"zone.x_min": self.x_min, "zone.x_max": self.x_max, "zone.distance_min": self.d_min,
                "zone.distance_max": self.d_max}

    def to_engine(self) -> dict[str, float]:
        """``set_zone`` arguments: the engine takes ``z_min`` / ``z_max`` as distances from the kiosk."""
        return {"x_min": self.x_min, "x_max": self.x_max, "z_min": self.d_min, "z_max": self.d_max}

    def to_kiosk(self) -> dict[str, float]:
        return {"xMin": self.x_min, "xMax": self.x_max, "zMin": -self.d_max, "zMax": -self.d_min}

    def to_qml(self) -> dict[str, float]:
        return {"xMin": self.x_min, "xMax": self.x_max, "dMin": self.d_min, "dMax": self.d_max,
                "width": round(self.width, 3), "depth": round(self.depth, 3)}

    @classmethod
    def from_config(cls, get: Any) -> Zone:
        """``get(key)`` returns a configuration value (``Config.get``)."""
        return cls(float(get("zone.x_min")), float(get("zone.x_max")), float(get("zone.distance_min")),
                   float(get("zone.distance_max")))

    @classmethod
    def from_kiosk(cls, zone: dict[str, Any]) -> Zone:
        z0, z1 = float(zone.get("zMin", -3.5)), float(zone.get("zMax", -1.5))
        return cls(float(zone.get("xMin", -1.0)), float(zone.get("xMax", 1.0)), min(-z0, -z1), max(-z0, -z1))

    @classmethod
    def from_engine(cls, zone: dict[str, Any]) -> Zone:
        """``hello.zone`` / ``set_zone`` values: distances (positive, the engine) or world z (negative, older)."""
        z0, z1 = float(zone.get("z_min", 1.5)), float(zone.get("z_max", 3.5))
        if z0 < 0 and z1 < 0:  # world z in front of the kiosk
            z0, z1 = -z0, -z1
        return cls(float(zone.get("x_min", -1.0)), float(zone.get("x_max", 1.0)), min(z0, z1), max(z0, z1))


#: Presets: one player (a single stretcher needs arm span plus a step) and two players side by side (duel).
PRESETS: dict[str, Zone] = {
    "one": Zone(-0.7, 0.7, 1.6, 3.0),
    "two": Zone(-1.3, 1.3, 1.8, 3.4),
}


def snap(value: float, step: float = SNAP_M) -> float:
    return round(round(value / step) * step, 4)


def issues(zone: Zone) -> list[str]:
    """Problems of a zone as catalogue keys (``admin.zone.issue.<code>``); empty when it can be applied."""
    out: list[str] = []
    values = (zone.x_min, zone.x_max, zone.d_min, zone.d_max)
    if not all(math.isfinite(v) for v in values):
        return ["invalid"]
    if not (-X_LIMIT <= zone.x_min <= X_LIMIT and -X_LIMIT <= zone.x_max <= X_LIMIT):
        out.append("x_limit")
    if not (D_MIN_LIMIT <= zone.d_min <= D_MAX_LIMIT and D_MIN_LIMIT <= zone.d_max <= D_MAX_LIMIT):
        out.append("d_limit")
    if zone.width < MIN_WIDTH_M - 1e-9:
        out.append("too_narrow")
    if zone.depth < MIN_DEPTH_M - 1e-9:
        out.append("too_shallow")
    return out


def warnings(zone: Zone, hfov_deg: float | None = None) -> list[str]:
    """Advice that does not block applying (``admin.zone.warn.<code>``): the zone leaves the camera's view, or it is
    so near that a whole body cannot be in the picture."""
    out: list[str] = []
    if hfov_deg is not None and math.isfinite(hfov_deg) and 10.0 < hfov_deg < 179.0:
        half = math.tan(math.radians(hfov_deg) / 2.0)
        # the near corners are the first to leave the view
        if max(abs(zone.x_min), abs(zone.x_max)) > half * zone.d_min + 1e-6:
            out.append("outside_view")
    if zone.d_min < 1.0:
        out.append("too_near")
    if zone.width > 3.0:
        out.append("very_wide")
    return out


class ZoneEditor:
    """A draft zone with the editing operations of the map. ``saved`` is the zone in force."""

    def __init__(self, saved: Zone | None = None) -> None:
        self.saved = saved or Zone()
        self.draft = self.saved

    @property
    def dirty(self) -> bool:
        return self.draft != self.saved

    def reset(self, saved: Zone) -> None:
        self.saved = saved
        self.draft = saved

    def revert(self) -> None:
        self.draft = self.saved

    def preset(self, name: str) -> bool:
        zone = PRESETS.get(name)
        if zone is None:
            return False
        self.draft = zone
        return True

    def set(self, x_min: float, x_max: float, d_min: float, d_max: float, *, snap_to: float = SNAP_M) -> Zone:
        """Set the draft from four values (ordering and limits enforced, then snapped)."""
        x0, x1 = sorted((float(x_min), float(x_max)))
        d0, d1 = sorted((float(d_min), float(d_max)))
        z = Zone(_clamp(x0, -X_LIMIT, X_LIMIT), _clamp(x1, -X_LIMIT, X_LIMIT),
                 _clamp(d0, D_MIN_LIMIT, D_MAX_LIMIT), _clamp(d1, D_MIN_LIMIT, D_MAX_LIMIT))
        if snap_to > 0:
            z = Zone(snap(z.x_min, snap_to), snap(z.x_max, snap_to), snap(z.d_min, snap_to), snap(z.d_max, snap_to))
        self.draft = z
        return z

    def drag(self, handle: str, dx: float, dd: float, start: Zone | None = None, *, snap_to: float = SNAP_M) -> Zone:
        """Move ``handle`` by ``dx`` (lateral metres) and ``dd`` (metres of distance) from ``start`` (default: the
        draft). Edges never cross: an edge stops ``MIN_WIDTH_M`` / ``MIN_DEPTH_M`` short of the opposite one; the body
        moves as a whole and stops at the limits without changing size."""
        z = start or self.draft
        x0, x1, d0, d1 = z.x_min, z.x_max, z.d_min, z.d_max
        if handle == "body":
            w, h = x1 - x0, d1 - d0
            nx0 = _clamp(x0 + dx, -X_LIMIT, X_LIMIT - w)
            nd0 = _clamp(d0 + dd, D_MIN_LIMIT, D_MAX_LIMIT - h)
            if snap_to > 0:
                nx0, nd0 = snap(nx0, snap_to), snap(nd0, snap_to)
            self.draft = Zone(nx0, nx0 + w, nd0, nd0 + h)
            return self.draft
        if "left" in handle:  # the visitor's left is +x
            x1 = _clamp(x1 + dx, x0 + MIN_WIDTH_M, X_LIMIT)
        if "right" in handle:
            x0 = _clamp(x0 + dx, -X_LIMIT, x1 - MIN_WIDTH_M)
        if "near" in handle:
            d0 = _clamp(d0 + dd, D_MIN_LIMIT, d1 - MIN_DEPTH_M)
        if "far" in handle:
            d1 = _clamp(d1 + dd, d0 + MIN_DEPTH_M, D_MAX_LIMIT)
        if snap_to > 0:
            x0, x1, d0, d1 = snap(x0, snap_to), snap(x1, snap_to), snap(d0, snap_to), snap(d1, snap_to)
        self.draft = Zone(x0, x1, d0, d1)
        return self.draft

    def commit(self) -> Zone:
        """Make the draft the zone in force (after it was saved and sent)."""
        self.saved = self.draft
        return self.saved


def people_on_floor(people: list[dict[str, Any]], zone: Zone) -> list[dict[str, Any]]:
    """``Kiosk.people`` entries as map dots: ``{x, d, inZone, inDraft, slot, engaged}`` (d = distance, positive)."""
    out = []
    for p in people or []:
        try:
            x = float(p.get("x", 0.0))
            d = abs(float(p.get("z", 0.0)))
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(x) and math.isfinite(d)):
            continue
        out.append({"x": round(x, 3), "d": round(d, 3), "inZone": bool(p.get("inZone", False)),
                    "inDraft": zone.contains(x, d), "slot": int(p.get("slot", -1)),
                    "engaged": bool(p.get("engaged", False))})
    return out


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


__all__ = ["Zone", "ZoneEditor", "PRESETS", "HANDLES", "issues", "warnings", "snap", "people_on_floor",
           "MIN_WIDTH_M", "MIN_DEPTH_M", "X_LIMIT", "D_MIN_LIMIT", "D_MAX_LIMIT"]
