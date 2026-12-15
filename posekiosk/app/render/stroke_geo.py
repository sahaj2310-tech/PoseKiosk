"""Triangle geometry for skeleton strokes, ghost strokes and glyph rings (pure NumPy, no Qt).

Everything here produces one **non-indexed triangle list** in the exact memory layout of
``QSGGeometry.defaultAttributes_ColoredPoint2D()``: per vertex ``float32 x, float32 y, uint8 r, g, b, a`` (12 bytes),
colours **premultiplied** by alpha, as ``QSGVertexColorMaterial`` expects. The array returned is a C-contiguous
``float32[N, 3]`` whose third column carries the four colour bytes; ``SkeletonItem.updatePaintNode`` copies it with one
``memmove``. :func:`as_records` and :func:`colours` give structured / byte views of the same memory for tests.

Antialiasing without multisampling: every shape is drawn as an opaque core plus a feather band about one device
pixel wide whose outer edge has alpha 0, so the GPU's colour interpolation produces the edge ramp.

Shapes
------
* **capsule** - a stroke between two points with round caps: two half-disc fans, a rectangle and a feather ring.
  A zero-length capsule is a disc, so joints use the same code path.
* **ring** - an annulus (handles, hover rings), feathered on both edges.

Coordinates are item coordinates (x right, y down), the units the caller chooses (usually canvas units); the
``feather`` argument says how many of those units make one device pixel.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from functools import lru_cache

import numpy as np

from ...core.skeleton_def import (
    LANDMARK_INDEX,
    NUM_LANDMARKS,
    NUM_SEGMENTS,
    SEGMENT_CHILD,
    SEGMENT_INDEX,
    SEGMENT_NAMES,
    SEGMENT_PARENT,
)

#: Structured dtype of one vertex (matches QSGGeometry::ColoredPoint2D).
VERTEX_DTYPE = np.dtype([("x", "<f4"), ("y", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1"), ("a", "u1")])
VERTEX_BYTES = 12
assert VERTEX_DTYPE.itemsize == VERTEX_BYTES

RGBA = tuple[float, float, float, float]


def hex_rgba(code: str, alpha: float = 1.0) -> RGBA:
    """``"#RRGGBB"`` -> straight-alpha floats."""
    code = code.lstrip("#")
    return (int(code[0:2], 16) / 255.0, int(code[2:4], 16) / 255.0, int(code[4:6], 16) / 255.0, float(alpha))


# Palette of docs/UI_DESIGN.md section 3 ("Aurora Night"; the names are Theme.qml's: AQUA = the cyan primary accent,
# CORAL = the pink player-2 accent, VIOLET = the lavender ghost / target colour).
TEXT = hex_rgba("#FFFFFF")
MUTED = hex_rgba("#C9C3FF")
AQUA = hex_rgba("#E2C285")
AMBER = hex_rgba("#D08A55")
VIOLET = hex_rgba("#C8B6F2")
CORAL = hex_rgba("#E7A0B0")


# ---------------------------------------------------------------------------------------------------------- buffers
def empty_vertices() -> np.ndarray:
    """A zero-length vertex buffer of the right type."""
    return np.zeros((0, 3), dtype=np.float32)


def as_records(vertices: np.ndarray) -> np.ndarray:
    """Structured view (fields x, y, r, g, b, a) of a ``float32[N, 3]`` vertex buffer (no copy)."""
    return np.ascontiguousarray(vertices).view(VERTEX_DTYPE).reshape(-1)


def colours(vertices: np.ndarray) -> np.ndarray:
    """``uint8[N, 4]`` premultiplied RGBA view of a ``float32[N, 3]`` vertex buffer (no copy)."""
    return np.ascontiguousarray(vertices).view(np.uint8).reshape(-1, VERTEX_BYTES)[:, 8:12]


def pack(xy: np.ndarray, rgba_premul_u8: np.ndarray) -> np.ndarray:
    """Interleave positions ``[N, 2]`` and premultiplied colour bytes ``[N, 4]`` into a vertex buffer."""
    n = xy.shape[0]
    out = np.empty((n, 3), dtype=np.float32)
    out[:, :2] = xy
    out.view(np.uint8).reshape(n, VERTEX_BYTES)[:, 8:12] = rgba_premul_u8
    return out


def premultiply_u8(rgba: np.ndarray) -> np.ndarray:
    """Straight-alpha float colours ``[..., 4]`` in 0..1 -> premultiplied ``uint8[..., 4]``."""
    rgba = np.clip(rgba, 0.0, 1.0)
    out = np.empty(rgba.shape, dtype=np.float32)
    out[..., :3] = rgba[..., :3] * rgba[..., 3:4]
    out[..., 3] = rgba[..., 3]
    return (out * 255.0 + 0.5).astype(np.uint8)


def concat(parts: list[np.ndarray]) -> np.ndarray:
    """Concatenate vertex buffers (draw order = list order)."""
    parts = [p for p in parts if p.shape[0]]
    if not parts:
        return empty_vertices()
    if len(parts) == 1:
        return np.ascontiguousarray(parts[0])
    return np.concatenate(parts, axis=0)


# --------------------------------------------------------------------------------------------------------- templates
@dataclass(frozen=True, slots=True)
class _Template:
    """Unique-vertex description of one shape plus the triangle list that references it."""

    end: np.ndarray  #: float32[V] 0 = first end point, 1 = second end point
    cos: np.ndarray  #: float32[V] offset direction along the segment
    sin: np.ndarray  #: float32[V] offset direction across the segment (normal)
    kind: np.ndarray  #: int8[V] 0 centre, 1 inner radius, 2 outer radius
    alpha: np.ndarray  #: float32[V] coverage at the vertex (0 on the feather's outer edge)
    tris: np.ndarray  #: intp[T * 3] vertex indices, three per triangle


@lru_cache(maxsize=32)
def capsule_template(k: int) -> _Template:
    """Capsule with ``k`` arc steps per round cap: centre fans + rectangle + one feather ring.

    Unique vertices: 2 centres, an inner outline loop of ``2k + 2`` points and an outer loop of the same size.
    Triangles: ``2k + 2`` interior and ``2 (2k + 2)`` feather, i.e. ``6k + 6`` triangles = ``18k + 18`` vertices.
    """
    k = max(int(k), 1)
    theta_a = math.pi / 2 + np.arange(k + 1) * math.pi / k  # +n -> -d -> -n around end A
    theta_b = -math.pi / 2 + np.arange(k + 1) * math.pi / k  # -n -> +d -> +n around end B
    theta = np.concatenate((theta_a, theta_b))
    loop_end = np.concatenate((np.zeros(k + 1), np.ones(k + 1)))
    m = 2 * k + 2
    end = np.concatenate(([0.0, 1.0], loop_end, loop_end)).astype(np.float32)
    cos = np.concatenate(([0.0, 0.0], np.cos(theta), np.cos(theta))).astype(np.float32)
    sin = np.concatenate(([0.0, 0.0], np.sin(theta), np.sin(theta))).astype(np.float32)
    kind = np.concatenate(([0, 0], np.ones(m), np.full(m, 2))).astype(np.int8)
    alpha = np.concatenate(([1.0, 1.0], np.ones(m), np.zeros(m))).astype(np.float32)
    inner = 2 + np.arange(m)
    outer = 2 + m + np.arange(m)
    tris: list[tuple[int, int, int]] = []
    for j in range(k):
        tris.append((0, inner[j], inner[j + 1]))
        tris.append((1, inner[k + 1 + j], inner[k + 2 + j]))
    tris.append((inner[k], inner[k + 1], inner[2 * k + 1]))
    tris.append((inner[k], inner[2 * k + 1], inner[0]))
    for i in range(m):
        i2 = (i + 1) % m
        tris.append((inner[i], inner[i2], outer[i2]))
        tris.append((inner[i], outer[i2], outer[i]))
    return _Template(end, cos, sin, kind, alpha, np.asarray(tris, dtype=np.intp).reshape(-1))


@lru_cache(maxsize=32)
def ring_template(m: int) -> _Template:
    """Annulus with ``m`` spokes: four loops (outer feather, outer edge, inner edge, inner feather), 6m triangles."""
    m = max(int(m), 3)
    theta = np.arange(m) * (2.0 * math.pi / m)
    c, s = np.cos(theta), np.sin(theta)
    # kind 1 = inner radius, 2 = outer radius; feather loops carry the *other* coverage via ``alpha`` and the radii
    # passed to the builder: loops are [inner-feather (r_in - f), inner (r_in), outer (r_out), outer-feather (r_out + f)].
    end = np.zeros(4 * m, dtype=np.float32)
    cos = np.tile(c, 4).astype(np.float32)
    sin = np.tile(s, 4).astype(np.float32)
    kind = np.repeat(np.array([3, 1, 2, 4], dtype=np.int8), m)
    alpha = np.repeat(np.array([0.0, 1.0, 1.0, 0.0], dtype=np.float32), m)
    tris: list[tuple[int, int, int]] = []
    for band in range(3):
        a0, a1 = band * m, (band + 1) * m
        for i in range(m):
            i2 = (i + 1) % m
            tris.append((a0 + i, a0 + i2, a1 + i2))
            tris.append((a0 + i, a1 + i2, a1 + i))
    return _Template(end, cos, sin, kind, alpha, np.asarray(tris, dtype=np.intp).reshape(-1))


def arc_steps(radius_px: float, max_error_px: float = 0.25) -> int:
    """Arc subdivisions per half circle so a round cap of ``radius_px`` device pixels deviates from the true circle
    by at most ``max_error_px`` (chord sagitta ``r (1 - cos(pi / 2k))``)."""
    if not math.isfinite(radius_px) or radius_px <= max_error_px:
        return 3
    k = math.pi / (2.0 * math.acos(1.0 - max_error_px / radius_px))
    return int(min(max(math.ceil(k), 3), 14))


# ------------------------------------------------------------------------------------------------------- primitives
def capsules(
    p0: np.ndarray,
    p1: np.ndarray,
    radius: np.ndarray | float,
    rgba: np.ndarray,
    feather: np.ndarray | float = 1.0,
    k: int = 6,
    *,
    edge_alpha: np.ndarray | float | None = None,
) -> np.ndarray:
    """Antialiased round-capped strokes from ``p0[i]`` to ``p1[i]``.

    Args:
        p0, p1: ``float[N, 2]`` end points (item coordinates).
        radius: half stroke width per capsule (scalar or ``[N]``); the visible edge sits at this radius.
        rgba: ``float[N, 4]`` straight-alpha colours (0..1) or one ``[4]`` colour for all.
        feather: width of the alpha ramp (one device pixel in item units); a wide feather makes a glow.
        k: arc steps per round cap (see :func:`arc_steps`).
        edge_alpha: optional coverage multiplier at the *inner* edge of the feather (default 1); with a wide feather
            and ``edge_alpha < 1`` the capsule becomes a soft glow band.

    Returns:
        ``float32[N * (18k + 18), 3]`` vertex buffer, draw order = input order.
    """
    p0 = np.asarray(p0, dtype=np.float32).reshape(-1, 2)
    p1 = np.asarray(p1, dtype=np.float32).reshape(-1, 2)
    n = p0.shape[0]
    if n == 0:
        return empty_vertices()
    radius = np.broadcast_to(np.asarray(radius, dtype=np.float32), (n,))
    feather = np.broadcast_to(np.asarray(feather, dtype=np.float32), (n,))
    rgba = np.broadcast_to(np.asarray(rgba, dtype=np.float32), (n, 4))
    ea = None if edge_alpha is None else np.broadcast_to(np.asarray(edge_alpha, dtype=np.float32), (n,))
    return _capsules_raw(p0, p1, radius, rgba, feather, ea, k)


def _capsules_raw(p0: np.ndarray, p1: np.ndarray, radius: np.ndarray, rgba: np.ndarray, feather: np.ndarray,
                  edge_alpha: np.ndarray | None, k: int) -> np.ndarray:
    """:func:`capsules` without argument normalisation (all float32, already shaped ``[n, ...]``)."""
    n = p0.shape[0]
    tpl = capsule_template(k)
    d = p1 - p0
    length = np.sqrt(np.einsum("ij,ij->i", d, d))
    ok = length > 1e-6
    safe = np.where(ok, length, 1.0)
    dx = np.where(ok, d[:, 0] / safe, 1.0)
    dy = np.where(ok, d[:, 1] / safe, 0.0)
    # The feather straddles the nominal edge; strokes thinner than the feather lose coverage instead of growing.
    r_in = np.maximum(radius - 0.5 * feather, 0.0)
    r_out = r_in + feather
    thin = np.where(radius < 0.5 * feather, np.clip(2.0 * radius / np.maximum(feather, 1e-6), 0.0, 1.0), 1.0)

    v = tpl.end.shape[0]
    rad = np.where(tpl.kind == 1, r_in[:, None], np.where(tpl.kind == 2, r_out[:, None], np.float32(0.0)))
    uniq = np.empty((n, v, 3), dtype=np.float32)
    uniq[:, :, 0] = p0[:, 0:1] + tpl.end * d[:, 0:1] + rad * (tpl.cos * dx[:, None] - tpl.sin * dy[:, None])
    uniq[:, :, 1] = p0[:, 1:2] + tpl.end * d[:, 1:2] + rad * (tpl.cos * dy[:, None] + tpl.sin * dx[:, None])

    if edge_alpha is None:
        cov = np.broadcast_to(tpl.alpha, (n, v))
    else:
        cov = tpl.alpha * np.where(tpl.kind == 2, np.float32(1.0), edge_alpha[:, None])
    _write_colours(uniq, cov * (rgba[:, 3] * thin)[:, None], rgba)
    return uniq[:, tpl.tris, :].reshape(-1, 3)


def _write_colours(uniq: np.ndarray, alpha: np.ndarray, rgba: np.ndarray) -> None:
    """Store premultiplied colour bytes for per-shape colours ``rgba [n, 4]`` and per-vertex alpha ``[n, v]``."""
    n, v = alpha.shape
    a = np.clip(alpha, 0.0, 1.0) * np.float32(255.0)
    rgb = np.clip(rgba[:, :3], 0.0, 1.0).astype(np.float32)
    col = uniq.view(np.uint8).reshape(n, v, VERTEX_BYTES)
    col[:, :, 8:11] = (rgb[:, None, :] * a[:, :, None] + np.float32(0.5)).astype(np.uint8)
    col[:, :, 11] = (a + np.float32(0.5)).astype(np.uint8)


def rings(
    centres: np.ndarray,
    radius: np.ndarray | float,
    thickness: np.ndarray | float,
    rgba: np.ndarray,
    feather: float = 1.0,
    m: int = 32,
) -> np.ndarray:
    """Antialiased annuli (handle rings). ``radius`` is the centre line of the ring. Returns ``float32[N * 18m, 3]``."""
    c = np.asarray(centres, dtype=np.float32).reshape(-1, 2)
    n = c.shape[0]
    if n == 0:
        return empty_vertices()
    tpl = ring_template(m)
    radius = np.broadcast_to(np.asarray(radius, dtype=np.float32), (n,))
    half = 0.5 * np.broadcast_to(np.asarray(thickness, dtype=np.float32), (n,))
    rgba = np.broadcast_to(np.asarray(rgba, dtype=np.float32), (n, 4))
    f = float(feather)
    r_in = np.maximum(radius - half + 0.5 * f, 0.0)
    r_out = np.maximum(radius + half - 0.5 * f, r_in)
    table = np.stack((np.zeros(n), r_in, r_out, np.maximum(r_in - f, 0.0), r_out + f), axis=1).astype(np.float32)
    rad = table[:, tpl.kind]
    v = tpl.end.shape[0]
    uniq = np.empty((n, v, 3), dtype=np.float32)
    uniq[:, :, 0] = c[:, 0:1] + rad * tpl.cos
    uniq[:, :, 1] = c[:, 1:2] + rad * tpl.sin
    _write_colours(uniq, tpl.alpha[None, :] * rgba[:, 3:4], rgba)
    return uniq[:, tpl.tris, :].reshape(-1, 3)


# ------------------------------------------------------------------------------------------------------- mapping
def map_points(
    xy: np.ndarray,
    source_rect: tuple[float, float, float, float],
    size: tuple[float, float],
    mirrored: bool = False,
) -> np.ndarray:
    """Image pixels -> item coordinates.

    ``source_rect = (x, y, w, h)`` is the part of the (unmirrored) camera image shown on the item, ``size = (W, H)`` the
    item size. With ``mirrored`` the item shows the image flipped left-right (``VideoOutput.mirrored``): an image
    point at the left edge of ``source_rect`` lands at the item's right edge. Non-finite inputs stay non-finite.
    """
    pts = np.asarray(xy, dtype=np.float32)
    sx, sy, sw, sh = (float(v) for v in source_rect)
    w, h = float(size[0]), float(size[1])
    kx = w / sw if sw > 0 else 0.0
    ky = h / sh if sh > 0 else 0.0
    out = np.empty(pts.shape, dtype=np.float32)
    out[..., 0] = (pts[..., 0] - sx) * kx
    out[..., 1] = (pts[..., 1] - sy) * ky
    if mirrored:
        out[..., 0] = w - out[..., 0]
    return out


# ---------------------------------------------------------------------------------------------------------- styles
#: Segments drawn by default: every canonical segment except the insteps (they duplicate the foot stroke).
DEFAULT_SEGMENTS: np.ndarray = np.array([n not in ("l_instep", "r_instep") for n in SEGMENT_NAMES], dtype=bool)
#: Landmarks that get a joint dot (limb joints only; head and feet details would clutter at kiosk scale).
JOINT_LANDMARKS: np.ndarray = np.array(
    [LANDMARK_INDEX[n] for side in ("l", "r") for n in (f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist",
                                                         f"{side}_hip", f"{side}_knee", f"{side}_ankle")],
    dtype=np.intp,
)


def _joint_adjacency() -> np.ndarray:
    adj = np.zeros((JOINT_LANDMARKS.shape[0], NUM_SEGMENTS), dtype=np.float32)
    for i, lm in enumerate(JOINT_LANDMARKS):
        adj[i] = (SEGMENT_PARENT == lm) | (SEGMENT_CHILD == lm)
    return adj


_JOINT_ADJ = _joint_adjacency()


@dataclass(slots=True)
class StrokeStyle:
    """How one skeleton is drawn. Lengths are item units (canvas units) unless named ``*_scale``."""

    kind: str = "live"  #: "live" | "ghost" | "silhouette"
    width: float = 6.0  #: stroke width of an active segment
    feather: float = 1.0  #: item units per device pixel (antialiasing ramp width)
    base: RGBA = TEXT  #: neutral colour (live: inactive / unscored; ghost: the ghost colour; silhouette: the line)
    good: RGBA = AQUA  #: closeness 1
    warn: RGBA = AMBER  #: closeness 0
    opacity: float = 1.0  #: multiplies every alpha
    inactive_scale: float = 0.55  #: width of inactive segments relative to ``width``
    inactive_alpha: float = 0.5
    joint_scale: float = 1.3  #: joint dot diameter relative to ``width``
    joint_white: float = 0.45  #: joint dots are the stroke colour mixed this much toward white
    glow_scale: float = 1.4  #: extra glow radius relative to ``width`` (0 = no glow)
    glow_alpha: float = 0.28  #: glow coverage at the stroke edge
    conf_lo: float = 0.2  #: below: segment not drawn
    conf_hi: float = 0.5  #: below (and >= conf_lo): dashed and faded
    dash_period_scale: float = 3.2  #: dash period relative to ``width``
    ramp_lo: float = 0.25  #: closeness that maps fully to ``warn``
    ramp_hi: float = 0.9  #: closeness that maps fully to ``good``
    min_alpha: float = 0.03  #: ghost segments fainter than this are skipped
    #: ghost only: alpha of the inactive goal segments (the faint "context body" the active limbs hang on); 0 = none
    context_alpha: float = 0.0
    context_scale: float = 0.5  #: width of the context segments relative to ``width``
    #: "circle": the head as a circle outline (centre between the ears, radius from the ear distance) instead of the
    #: ear line and the face stroke, which together with the neck read as an "H"; "line": the strokes
    head: str = "circle"
    segments: np.ndarray = field(default_factory=lambda: DEFAULT_SEGMENTS.copy())  #: bool[NUM_SEGMENTS] drawable set

    @classmethod
    def live(cls, width: float = 6.0, **kw: object) -> "StrokeStyle":
        return cls(kind="live", width=width, **kw)  # type: ignore[arg-type]

    @classmethod
    def ghost(cls, width: float = 6.0, **kw: object) -> "StrokeStyle":
        params: dict[str, object] = {"base": VIOLET, "glow_scale": 1.6, "glow_alpha": 0.38, "joint_scale": 1.1,
                                     "joint_white": 0.25}
        params.update(kw)
        return cls(kind="ghost", width=width * 1.35, **params)  # type: ignore[arg-type]

    @classmethod
    def silhouette(cls, width: float = 6.0, **kw: object) -> "StrokeStyle":
        params: dict[str, object] = {"base": MUTED, "glow_scale": 2.2, "glow_alpha": 0.22, "joint_scale": 1.0,
                                     "opacity": 0.6}
        params.update(kw)
        return cls(kind="silhouette", width=width, **params)  # type: ignore[arg-type]

    def with_(self, **kw: object) -> "StrokeStyle":
        return replace(self, **kw)  # type: ignore[arg-type]


_ONES_L = np.ones(NUM_LANDMARKS, dtype=np.float32)
_ONES_S = np.ones(NUM_SEGMENTS, dtype=bool)
_ONES_L.flags.writeable = False
_ONES_S.flags.writeable = False


def closeness_colour(closeness: np.ndarray, style: StrokeStyle) -> np.ndarray:
    """Warn -> good colour ramp (straight alpha floats ``[S, 4]``), smoothstep between ``ramp_lo`` and ``ramp_hi``."""
    return _ramp(np.nan_to_num(np.asarray(closeness, dtype=np.float32), nan=0.0), style)


def _ramp(c: np.ndarray, style: StrokeStyle) -> np.ndarray:
    span = max(style.ramp_hi - style.ramp_lo, 1e-6)
    t = np.clip((c - style.ramp_lo) / span, 0.0, 1.0)
    t = t * t * (3.0 - 2.0 * t)
    warn = np.asarray(style.warn, dtype=np.float32)
    good = np.asarray(style.good, dtype=np.float32)
    return warn[None, :] + t[:, None] * (good - warn)[None, :]


# -------------------------------------------------------------------------------------------------------- skeleton
def _dash(p0: np.ndarray, p1: np.ndarray, radius: np.ndarray, period: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split segments into round dashes. Returns (start, end, owner index) of every dash."""
    d = p1 - p0
    length = np.sqrt(np.einsum("ij,ij->i", d, d))
    count = np.maximum(np.floor(length / np.maximum(period, 1e-6)), 1).astype(np.intp)
    owner = np.repeat(np.arange(p0.shape[0]), count)
    k = np.arange(owner.shape[0]) - np.repeat(np.cumsum(count) - count, count)
    n = count[owner].astype(np.float32)
    piece = length[owner] / n
    # Visible dash = core + two round caps; keep about half of each period empty.
    core = np.maximum(0.5 * piece - 2.0 * radius[owner], 0.0)
    mid = (k.astype(np.float32) + 0.5) / n
    unit = np.where(length[owner, None] > 1e-6, d[owner] / np.maximum(length[owner, None], 1e-6), 0.0)
    centre = p0[owner] + d[owner] * mid[:, None]
    half = 0.5 * core[:, None] * unit
    return centre - half, centre + half, owner


def build_skeleton(
    xy: np.ndarray,
    conf: np.ndarray | None = None,
    closeness: np.ndarray | None = None,
    active: np.ndarray | None = None,
    style: StrokeStyle | None = None,
    bounds: tuple[float, float] | None = None,
) -> np.ndarray:
    """Vertex buffer for one person's skeleton in item coordinates.

    Args:
        xy: ``float[NUM_LANDMARKS, 2]`` landmark positions already mapped to the item (see :func:`map_points`).
        conf: ``float[NUM_LANDMARKS]`` confidences (None = all 1). A segment's confidence is the minimum of its ends.
        closeness: ``float[NUM_SEGMENTS]`` 0..1 per segment (None = not scored: neutral colour).
        active: ``bool[NUM_SEGMENTS]`` segments that belong to the current exercise (None = all).
        style: drawing style (default :meth:`StrokeStyle.live`).
        bounds: item ``(width, height)``; segments entirely outside it (plus the stroke radius) are culled.

    Draw order: glow band, inactive strokes, active strokes (worst match on top), joint dots.
    Degenerate input is tolerated: non-finite points and low-confidence segments are dropped, zero-length segments
    become dots.
    """
    st = style or StrokeStyle()
    pts = np.asarray(xy, dtype=np.float32)
    if pts.shape != (NUM_LANDMARKS, 2):
        raise ValueError(f"xy must be float[{NUM_LANDMARKS}, 2], got {pts.shape}")
    # NaN confidences need no cleaning: every comparison with NaN is False, so such segments are simply not drawn.
    cf = _ONES_L if conf is None else np.asarray(conf, dtype=np.float32)
    act = _ONES_S if active is None else np.asarray(active, dtype=bool)
    if closeness is None:
        cl = None
    else:
        c = np.asarray(closeness, dtype=np.float32)
        cl = np.where(c > 0.0, np.minimum(c, 1.0), np.float32(0.0))  # NaN -> 0

    a_pts = pts[SEGMENT_PARENT]
    b_pts = pts[SEGMENT_CHILD]
    seg_conf = np.minimum(cf[SEGMENT_PARENT], cf[SEGMENT_CHILD])
    finite = np.isfinite(a_pts).all(axis=1) & np.isfinite(b_pts).all(axis=1)
    draw = st.segments & finite & (seg_conf >= st.conf_lo)
    ghost = st.kind == "ghost"
    context = np.zeros(NUM_SEGMENTS, dtype=bool)
    if ghost:
        if st.context_alpha > 0.0:
            context = draw & ~act
        draw &= act | context

    width = np.full(NUM_SEGMENTS, st.width, dtype=np.float32)
    if st.kind == "live":
        rgba = np.tile(np.asarray(st.base, dtype=np.float32), (NUM_SEGMENTS, 1))
        if cl is not None:
            rgba[act] = _ramp(cl[act], st)
        inactive = ~act
        width[inactive] *= st.inactive_scale
        rgba[inactive, 3] *= st.inactive_alpha
    elif ghost:
        rgba = np.tile(np.asarray(st.base, dtype=np.float32), (NUM_SEGMENTS, 1))
        if cl is not None:
            rgba[act, 3] *= 1.0 - cl[act]
        # the context body: faint and thin, never faded by closeness (it is the body the active limbs hang on)
        rgba[context, 3] = np.float32(st.context_alpha) * float(st.base[3])
        width[context] *= st.context_scale
        draw &= (rgba[:, 3] >= st.min_alpha) | context
    else:  # silhouette
        rgba = np.tile(np.asarray(st.base, dtype=np.float32), (NUM_SEGMENTS, 1))
    rgba[:, 3] *= st.opacity
    dashed = draw & (seg_conf < st.conf_hi) & ~context
    rgba[dashed, 3] *= 0.7

    # The head as a circle outline (in the colour, width and alpha its ear line would have had); the neck ends at
    # the circle instead of running into its centre.
    head = None
    if st.head == "circle":
        e, f = _SEG_EAR, _SEG_FACE
        if draw[e] or draw[f]:
            hs = e if draw[e] else f
            geo = _head_geometry(pts, cf, st, float(width[hs]))
            if geo is not None:
                centre, radius = geo
                head = _head_ring(centre, radius, st, rgba[hs].copy(), float(width[hs]), bounds)
                n = _SEG_NECK
                if draw[n]:
                    d = centre - a_pts[n]
                    length = float(np.hypot(d[0], d[1]))
                    if length > radius + 1e-3:
                        b_pts = b_pts.copy()
                        b_pts[n] = centre - d / length * radius
                    else:
                        draw[n] = False
        draw[e] = draw[f] = False

    radius = 0.5 * width
    glow = st.glow_scale * st.width if st.glow_scale > 0 else 0.0
    if bounds is not None:
        margin = radius + glow + st.feather
        lo = np.minimum(a_pts, b_pts) - margin[:, None]
        hi = np.maximum(a_pts, b_pts) + margin[:, None]
        inside = (hi[:, 0] >= 0) & (hi[:, 1] >= 0) & (lo[:, 0] <= bounds[0]) & (lo[:, 1] <= bounds[1])
        draw &= inside

    idx = np.flatnonzero(draw)
    if idx.size == 0:
        return head if head is not None else empty_vertices()
    jr = 0.5 * st.joint_scale * st.width
    k = arc_steps(max(float(st.width) * 0.5, jr) / max(st.feather, 1e-6))
    # Every shape of the skeleton is a capsule: collect them all and build them in one vectorised call.
    p0s: list[np.ndarray] = []
    p1s: list[np.ndarray] = []
    rads: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    groups: list[tuple[int, float, float]] = []  # (count, feather, edge alpha) per group

    def add(p0: np.ndarray, p1: np.ndarray, r: np.ndarray, c: np.ndarray, f: float, e: float) -> None:
        p0s.append(p0)
        p1s.append(p1)
        rads.append(r)
        cols.append(c)
        groups.append((p0.shape[0], f, e))

    # Glow band under the strokes (only for scored/active segments in live style; never for the ghost's context).
    if glow > 0.0:
        g_idx = idx if st.kind != "live" else idx[act[idx]]
        g_idx = g_idx[~context[g_idx]]
        if g_idx.size:
            add(a_pts[g_idx], b_pts[g_idx], radius[g_idx] + glow, rgba[g_idx], glow + st.feather, st.glow_alpha)

    # Strokes: solid ones as capsules, uncertain ones as round dashes. Inactive first, then worst match on top.
    if st.kind == "live":
        key = np.where(act[idx], 1.0 + (1.0 - (cl[idx] if cl is not None else 0.0)), 0.0)
        idx = idx[np.argsort(key, kind="stable")]
    elif ghost and np.any(context):
        idx = idx[np.argsort(~context[idx], kind="stable")]  # the context body under the active limbs
    solid = idx[~dashed[idx]]
    soft = idx[dashed[idx]]
    if solid.size:
        add(a_pts[solid], b_pts[solid], radius[solid], rgba[solid], st.feather, 1.0)
    if soft.size:
        d0, d1, owner = _dash(a_pts[soft], b_pts[soft], radius[soft], st.dash_period_scale * width[soft])
        add(d0, d1, radius[soft][owner], rgba[soft][owner], st.feather, 1.0)

    # Joint dots at limb joints that touch a drawn, confident segment.
    if st.joint_scale > 0.0:
        drawn = np.zeros(NUM_SEGMENTS, dtype=np.float32)
        drawn[idx] = 1.0
        drawn[dashed] = 0.0
        w = _JOINT_ADJ * (drawn * np.maximum(rgba[:, 3], 1e-3))[None, :]
        wsum = w.sum(axis=1)
        jsel = (wsum > 0) & (cf[JOINT_LANDMARKS] >= st.conf_hi)
        if np.any(jsel):
            jc = (w[jsel] @ rgba[:, :3]) / wsum[jsel, None]
            jc = jc + (1.0 - jc) * st.joint_white
            ja = (_JOINT_ADJ[jsel] * (drawn * rgba[:, 3])[None, :]).max(axis=1)
            jp = pts[JOINT_LANDMARKS[jsel]]
            add(jp, jp, np.full(jp.shape[0], jr, dtype=np.float32), np.concatenate((jc, ja[:, None]), axis=1),
                st.feather, 1.0)

    if not p0s:
        return head if head is not None else empty_vertices()
    counts = [g[0] for g in groups]
    strokes = _capsules_raw(
        np.concatenate(p0s), np.concatenate(p1s), np.concatenate(rads).astype(np.float32, copy=False),
        np.concatenate(cols).astype(np.float32, copy=False),
        np.repeat(np.array([g[1] for g in groups], dtype=np.float32), counts),
        np.repeat(np.array([g[2] for g in groups], dtype=np.float32), counts), k,
    )
    return strokes if head is None else concat([strokes, head])


_SEG_EAR = SEGMENT_INDEX["ear_line"]
_SEG_FACE = SEGMENT_INDEX["face"]
_SEG_NECK = SEGMENT_INDEX["neck"]
_LM_L_EAR, _LM_R_EAR = LANDMARK_INDEX["l_ear"], LANDMARK_INDEX["r_ear"]
_LM_EAR_MID, _LM_NOSE = LANDMARK_INDEX["ear_mid"], LANDMARK_INDEX["nose"]


def _head_geometry(pts: np.ndarray, conf: np.ndarray, st: StrokeStyle, width: float) -> tuple[np.ndarray, float] | None:
    """Centre and radius of the head circle: centred between the ears (``ear_mid``), radius 0.6 x the ear distance -
    in profile, where the ears overlap, at least 0.9 x the ear-to-nose distance - never under 1.5 stroke widths."""
    l_ear, r_ear, mid, nose = pts[_LM_L_EAR], pts[_LM_R_EAR], pts[_LM_EAR_MID], pts[_LM_NOSE]
    if not np.all(np.isfinite(mid)):
        return None
    radius = 0.0
    if np.all(np.isfinite(l_ear)) and np.all(np.isfinite(r_ear)) and min(conf[_LM_L_EAR], conf[_LM_R_EAR]) >= st.conf_lo:
        radius = 0.6 * float(np.hypot(*(l_ear - r_ear)))
    if np.all(np.isfinite(nose)) and conf[_LM_NOSE] >= st.conf_lo:
        radius = max(radius, 0.9 * float(np.hypot(*(nose - mid))))
    radius = max(radius, 1.5 * width)
    return (np.asarray(mid, dtype=np.float32), radius) if math.isfinite(radius) else None


def _head_ring(mid: np.ndarray, radius: float, st: StrokeStyle, rgba: np.ndarray, width: float,
               bounds: tuple[float, float] | None = None) -> np.ndarray | None:
    """The head circle's vertices (None when it lies outside ``bounds``)."""
    if bounds is not None:
        reach = radius + width + st.feather
        if (mid[0] + reach < 0 or mid[1] + reach < 0 or mid[0] - reach > bounds[0] or mid[1] - reach > bounds[1]):
            return None
    px = radius / max(st.feather, 1e-6)
    m = 2 * int(min(max(round(math.pi * px / 14.0), 10), 24))  # even: a mirrored head is the same ring
    return rings(mid.reshape(1, 2), radius, width, rgba.reshape(1, 4), st.feather, m)


def build_from_image(
    xy_image: np.ndarray,
    source_rect: tuple[float, float, float, float],
    size: tuple[float, float],
    mirrored: bool,
    conf: np.ndarray | None = None,
    closeness: np.ndarray | None = None,
    active: np.ndarray | None = None,
    style: StrokeStyle | None = None,
) -> np.ndarray:
    """:func:`map_points` followed by :func:`build_skeleton` with culling to the item rectangle."""
    pts = map_points(xy_image, source_rect, size, mirrored)
    return build_skeleton(pts, conf, closeness, active, style, bounds=(float(size[0]), float(size[1])))


def segment_mask(names: list[str] | tuple[str, ...]) -> np.ndarray:
    """``bool[NUM_SEGMENTS]`` mask from segment names (unknown names are ignored)."""
    m = np.zeros(NUM_SEGMENTS, dtype=bool)
    for n in names:
        i = SEGMENT_INDEX.get(n)
        if i is not None:
            m[i] = True
    return m


__all__ = [
    "VERTEX_DTYPE", "VERTEX_BYTES", "RGBA", "hex_rgba", "TEXT", "MUTED", "AQUA", "AMBER", "VIOLET", "CORAL",
    "empty_vertices", "as_records", "colours", "pack", "premultiply_u8", "concat", "capsule_template",
    "ring_template", "arc_steps", "capsules", "rings", "map_points", "DEFAULT_SEGMENTS", "JOINT_LANDMARKS",
    "StrokeStyle", "closeness_colour", "build_skeleton", "build_from_image", "segment_mask",
]
