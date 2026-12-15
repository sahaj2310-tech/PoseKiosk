"""Geometry of the Pose Wall (pure NumPy, no Qt): a glowing glass slab with body-shaped openings.

The opening is the silhouette of the goal pose in the player's own proportions: the engine's ghost landmarks (the
personalised goal pose projected into the camera image) are dressed with the body-volume capsules of a person - head,
neck, trunk, pelvis, limbs, hands and feet, radii proportional to the ghost's stature - and the wall is everything
outside their union.

* :func:`body_capsules` - the capsules of one ghost (item coordinates);
* :func:`signed_distance` - distance to the union of capsules on a grid (negative inside an opening);
* :func:`contour` - marching squares at distance 0, sub-cell accurate: the outline of the openings as segments;
* :func:`build` - the full vertex buffer (``QSGGeometry::ColoredPoint2D``, see :mod:`posekiosk.app.render.stroke_geo`):
  the slab on a grid whose coverage fades to zero inside the openings, brick courses that stop at the openings,
  a crisp rim with a soft glow in each player's colour, the pass glow and the crash cracks.

The mesh is built in the wall's *arrival* frame (the opening sits exactly on the player); the screen scales the item
about the players for the approach, so the shape only needs rebuilding when the ghost moves.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from ...core.skeleton_def import LANDMARK_INDEX
from ..render import stroke_geo as sg

_L = LANDMARK_INDEX

#: Body capsules: (landmark a, landmark b, radius as a fraction of stature). Generous on purpose: an opening to fit
#: through, not a tight costume.
_BODY: tuple[tuple[str, str, float], ...] = (
    ("shoulder_mid", "hip_mid", 0.100), ("l_shoulder", "l_hip", 0.062), ("r_shoulder", "r_hip", 0.062),
    ("l_shoulder", "r_shoulder", 0.056), ("l_hip", "r_hip", 0.068), ("shoulder_mid", "ear_mid", 0.044),
    ("ear_mid", "head_top", 0.074),
    ("l_shoulder", "l_elbow", 0.047), ("r_shoulder", "r_elbow", 0.047), ("l_elbow", "l_wrist", 0.040),
    ("r_elbow", "r_wrist", 0.040), ("l_wrist", "l_hand", 0.038), ("r_wrist", "r_hand", 0.038),
    ("l_hip", "l_knee", 0.068), ("r_hip", "r_knee", 0.068), ("l_knee", "l_ankle", 0.052), ("r_knee", "r_ankle", 0.052),
    ("l_heel", "l_big_toe", 0.034), ("r_heel", "r_big_toe", 0.034),
)
_A = np.array([_L[a] for a, _, _ in _BODY], dtype=np.intp)
_B = np.array([_L[b] for _, b, _ in _BODY], dtype=np.intp)
_R = np.array([r for _, _, r in _BODY], dtype=np.float32)
#: Segments whose 2D length gives a lower bound of the stature (fraction of stature in the canonical skeleton):
#: a projected length can only be shorter than the true one, so the largest estimate wins.
_SCALE_SEGS: tuple[tuple[str, str, float], ...] = (
    ("shoulder_mid", "hip_mid", 0.288), ("l_hip", "l_knee", 0.245), ("r_hip", "r_knee", 0.245),
    ("l_knee", "l_ankle", 0.246), ("r_knee", "r_ankle", 0.246), ("l_shoulder", "l_elbow", 0.186),
    ("r_shoulder", "r_elbow", 0.186), ("ear_mid", "head_top", 0.072),
)
_SA = np.array([_L[a] for a, _, _ in _SCALE_SEGS], dtype=np.intp)
_SB = np.array([_L[b] for _, b, _ in _SCALE_SEGS], dtype=np.intp)
_SF = np.array([f for _, _, f in _SCALE_SEGS], dtype=np.float32)


def stature_px(xy: np.ndarray, conf: np.ndarray | None = None) -> float:
    """Stature of a ghost in its own units, from the longest segment estimate (0 when nothing is usable)."""
    pts = np.asarray(xy, dtype=np.float32)
    ok = np.isfinite(pts[_SA]).all(axis=1) & np.isfinite(pts[_SB]).all(axis=1)
    if conf is not None:
        c = np.asarray(conf, dtype=np.float32)
        ok &= (c[_SA] > 0.05) & (c[_SB] > 0.05)
    if not np.any(ok):
        return 0.0
    d = np.sqrt(((pts[_SA] - pts[_SB]) ** 2).sum(axis=1)) / _SF
    return float(np.max(d[ok]))


def body_capsules(xy: np.ndarray, conf: np.ndarray | None = None, margin: float = 1.0) -> tuple[np.ndarray, ...]:
    """Capsules ``(a [C, 2], b [C, 2], r [C])`` of one ghost; segments with unseen ends are left out."""
    pts = np.asarray(xy, dtype=np.float32)
    h = stature_px(pts, conf)
    if h <= 1.0:
        z = np.zeros((0, 2), np.float32)
        return z, z, np.zeros(0, np.float32)
    ok = np.isfinite(pts[_A]).all(axis=1) & np.isfinite(pts[_B]).all(axis=1)
    if conf is not None:
        c = np.asarray(conf, dtype=np.float32)
        ok &= (c[_A] > 0.05) & (c[_B] > 0.05)
    return pts[_A][ok], pts[_B][ok], (_R[ok] * h * float(margin)).astype(np.float32)


def signed_distance(px: np.ndarray, py: np.ndarray, a: np.ndarray, b: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Distance from points ``(px, py)`` (any equal shapes) to the union of capsules ``a -> b`` with radii ``r``:
    negative inside. Points with no capsule get +inf."""
    shape = np.broadcast_shapes(np.shape(px), np.shape(py))
    if a.shape[0] == 0:
        return np.full(shape, np.inf, dtype=np.float32)
    x = np.asarray(px, dtype=np.float32).reshape(-1, 1)
    y = np.asarray(py, dtype=np.float32).reshape(-1, 1)
    dx = (b[:, 0] - a[:, 0])[None, :]
    dy = (b[:, 1] - a[:, 1])[None, :]
    ll = np.maximum(dx * dx + dy * dy, 1e-6)
    t = np.clip(((x - a[:, 0]) * dx + (y - a[:, 1]) * dy) / ll, 0.0, 1.0)
    ex = x - (a[:, 0] + t * dx)
    ey = y - (a[:, 1] + t * dy)
    d = np.sqrt(ex * ex + ey * ey) - r[None, :]
    return d.min(axis=1).reshape(shape).astype(np.float32)


def contour(d: np.ndarray, xs: np.ndarray, ys: np.ndarray, level: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Marching squares: segments ``(p [S, 2], q [S, 2])`` of the ``level`` line of a grid ``d [ny, nx]`` sampled at
    ``xs [nx]`` x ``ys [ny]``. Crossing points are interpolated linearly along the cell edges; the two ambiguous cases
    pair the crossings so that the openings stay separate."""
    v = np.where(np.isfinite(d), d - level, 1e6).astype(np.float32)
    inside = v < 0.0
    c00, c10 = inside[:-1, :-1], inside[:-1, 1:]
    c01, c11 = inside[1:, :-1], inside[1:, 1:]
    code = c00.astype(np.int8) | (c10.astype(np.int8) << 1) | (c11.astype(np.int8) << 2) | (c01.astype(np.int8) << 3)
    cells = (code != 0) & (code != 15)
    j, i = np.nonzero(cells)  # row, column of each crossing cell
    if j.size == 0:
        z = np.zeros((0, 2), np.float32)
        return z, z
    x0, x1 = xs[i], xs[i + 1]
    y0, y1 = ys[j], ys[j + 1]
    v00, v10, v01, v11 = v[j, i], v[j, i + 1], v[j + 1, i], v[j + 1, i + 1]

    def lerp(va: np.ndarray, vb: np.ndarray) -> np.ndarray:
        den = va - vb
        return np.clip(np.where(np.abs(den) > 1e-9, va / np.where(np.abs(den) > 1e-9, den, 1.0), 0.5), 0.0, 1.0)

    # Edge crossing points: top (00-10), right (10-11), bottom (01-11), left (00-01).
    top = np.stack((x0 + (x1 - x0) * lerp(v00, v10), y0), axis=1)
    right = np.stack((x1, y0 + (y1 - y0) * lerp(v10, v11)), axis=1)
    bottom = np.stack((x0 + (x1 - x0) * lerp(v01, v11), y1), axis=1)
    left = np.stack((x0, y0 + (y1 - y0) * lerp(v00, v01)), axis=1)
    edges = np.stack((top, right, bottom, left), axis=1)  # [K, 4, 2]
    cut = np.stack(((v00 < 0) != (v10 < 0), (v10 < 0) != (v11 < 0), (v01 < 0) != (v11 < 0), (v00 < 0) != (v01 < 0)),
                   axis=1)  # [K, 4]
    c = code[j, i]
    two = cut.sum(axis=1) == 2
    k2 = np.flatnonzero(two)
    idx = np.argsort(~cut[k2], axis=1, kind="stable")[:, :2]  # the two cut edges of each simple cell
    p = edges[k2, idx[:, 0]]
    q = edges[k2, idx[:, 1]]
    k4 = np.flatnonzero(~two)
    if k4.size:
        # Saddles (codes 5 and 10, two diagonal corners inside): the centre value decides whether the inside corners
        # connect. Pairing A cuts off the top-left and bottom-right corners: (top, left) + (right, bottom); pairing B
        # the top-right and bottom-left ones: (top, right) + (left, bottom).
        centre_in = (v00[k4] + v10[k4] + v01[k4] + v11[k4]) < 0.0
        code4 = c[k4]
        a_pairs = (((code4 == 5) & ~centre_in) | ((code4 == 10) & centre_in))[:, None]
        e = edges[k4]
        p = np.concatenate((p, e[:, 0], np.where(a_pairs, e[:, 1], e[:, 3])))
        q = np.concatenate((q, np.where(a_pairs, e[:, 3], e[:, 1]), e[:, 2]))
    return p.astype(np.float32), q.astype(np.float32)




@dataclass(slots=True)
class WallLook:
    """Appearance of the wall (sRGB floats 0..1, alphas 0..1, lengths in item units)."""

    tint: tuple[float, float, float] = (0.478, 0.392, 0.690)  #: amethyst glass (Theme.grape #7A64B0)
    deep: tuple[float, float, float] = (0.11, 0.07, 0.35)  #: the slab's colour away from the light (Theme.sky)
    alpha_top: float = 0.62
    alpha_bottom: float = 0.80
    course: float = 120.0  #: brick course height
    brick: float = 260.0  #: brick length
    rim_width: float = 9.0
    rim_glow: float = 34.0
    rims: Sequence[tuple[float, float, float]] = field(default_factory=lambda: [(0.933, 0.922, 1.0)] * 2)
    glow_colour: tuple[float, float, float] = (0.886, 0.761, 0.522)  #: the pass flash (Theme.aqua #E2C285)
    glow_width: float = 120.0
    crash_colour: tuple[float, float, float] = (0.816, 0.541, 0.333)  #: Theme.amber #D08A55
    crack_seed: int = 0
    feather: float = 1.0
    opacity: float = 1.0


@dataclass(slots=True)
class OpeningField:
    """Distances to the openings on the slab grid and their outline: computed once per ghost, shared by every part."""

    width: float
    height: float
    xs: np.ndarray  #: float32[nx] grid columns (item units)
    ys: np.ndarray  #: float32[ny] grid rows
    d: np.ndarray  #: float32[ny, nx] distance to the nearest opening (negative inside; +inf far away)
    p: np.ndarray  #: float32[S, 2] outline segments (start)
    q: np.ndarray  #: float32[S, 2] outline segments (end)
    owner: np.ndarray  #: intp[S] opening (player) each outline segment belongs to
    centre: np.ndarray  #: float32[2] centre of the openings (impact point of the cracks)
    count: int = 0  #: openings with at least one capsule

    def dist_at(self, pts: np.ndarray) -> np.ndarray:
        """Bilinear distance lookup at item points ``pts [n, 2]`` (large far from every opening)."""
        nx, ny = self.xs.shape[0], self.ys.shape[0]
        u = np.clip(pts[:, 0] / max(self.width, 1.0) * (nx - 1), 0.0, nx - 1.001)
        w = np.clip(pts[:, 1] / max(self.height, 1.0) * (ny - 1), 0.0, ny - 1.001)
        i0, j0 = u.astype(np.intp), w.astype(np.intp)
        fu, fw = u - i0, w - j0
        dd = np.where(np.isfinite(self.d), self.d, 1e6)
        return ((dd[j0, i0] * (1 - fu) + dd[j0, i0 + 1] * fu) * (1 - fw)
                + (dd[j0 + 1, i0] * (1 - fu) + dd[j0 + 1, i0 + 1] * fu) * fw)


def _grid(width: float, height: float, cell: float) -> tuple[np.ndarray, np.ndarray]:
    nx = max(2, int(math.ceil(width / cell)) + 1)
    ny = max(2, int(math.ceil(height / cell)) + 1)
    return np.linspace(0.0, width, nx, dtype=np.float32), np.linspace(0.0, height, ny, dtype=np.float32)


def _grid_tris(nx: int, ny: int) -> np.ndarray:
    i = np.arange(nx - 1)
    j = np.arange(ny - 1)
    v00 = (j[:, None] * nx + i[None, :]).reshape(-1)
    v10, v01, v11 = v00 + 1, v00 + nx, v00 + nx + 1
    return np.stack((v00, v10, v11, v00, v11, v01), axis=1).reshape(-1)


def opening_field(width: float, height: float, openings: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
                  cell: float = 30.0) -> OpeningField:
    """The distance grid and the outline of ``openings`` (per player ``(a, b, r)`` capsules, item coordinates)."""
    width, height = max(float(width), 2.0), max(float(height), 2.0)
    xs, ys = _grid(width, height, cell)
    nx, ny = xs.shape[0], ys.shape[0]
    d = np.full((ny, nx), np.inf, dtype=np.float32)
    caps = [(i, o) for i, o in enumerate(openings) if o[0].shape[0]]
    centre = np.array([0.5 * width, 0.45 * height], np.float32)
    z2 = np.zeros((0, 2), np.float32)
    if not caps:
        return OpeningField(width, height, xs, ys, d, z2, z2, np.zeros(0, np.intp), centre, 0)
    a = np.concatenate([o[0] for _, o in caps])
    b = np.concatenate([o[1] for _, o in caps])
    r = np.concatenate([o[2] for _, o in caps])
    centre = (0.5 * (a + b)).mean(axis=0).astype(np.float32)
    # Only the grid near the openings needs distances; the rest of the slab is solid.
    lo = np.minimum(a, b).min(axis=0) - r.max() - 2 * cell
    hi = np.maximum(a, b).max(axis=0) + r.max() + 2 * cell
    ci = np.flatnonzero((xs >= lo[0]) & (xs <= hi[0]))
    cj = np.flatnonzero((ys >= lo[1]) & (ys <= hi[1]))
    per: list[np.ndarray] = []
    if ci.size and cj.size:
        sub_x, sub_y = np.meshgrid(xs[ci], ys[cj])
        per = [signed_distance(sub_x, sub_y, o[0], o[1], o[2]) for _, o in caps]
        d[np.ix_(cj, ci)] = np.minimum.reduce(per) if len(per) > 1 else per[0]
    p, q = contour(d, xs, ys)
    owner = np.zeros(p.shape[0], dtype=np.intp)
    if len(caps) > 1 and p.shape[0]:
        mid = 0.5 * (p + q)
        dd = np.stack([signed_distance(mid[:, 0], mid[:, 1], o[0], o[1], o[2]) for _, o in caps])
        owner = np.asarray([caps[k][0] for k in np.argmin(dd, axis=0)], dtype=np.intp)
    elif caps:
        owner[:] = caps[0][0]
    return OpeningField(width, height, xs, ys, d, p, q, owner, centre, len(caps))


@lru_cache(maxsize=8)
def _bricks(width: float, height: float, cell: float, course: float, brick: float) -> tuple[np.ndarray, np.ndarray]:
    """Brick courses (split into short pieces so they can fade near the openings) and staggered joints."""
    seg_a, seg_b = [], []
    n_courses = int(height // course)
    for k in range(1, n_courses + 1):
        y = k * course
        if y >= height - 4:
            break
        x = np.linspace(0.0, width, max(2, int(width // (2.0 * cell)) + 1), dtype=np.float32)
        seg_a.append(np.stack((x[:-1], np.full(x.shape[0] - 1, y, np.float32)), axis=1))
        seg_b.append(np.stack((x[1:], np.full(x.shape[0] - 1, y, np.float32)), axis=1))
    for k in range(n_courses + 1):
        y0, y1 = k * course, min((k + 1) * course, height)
        off = 0.5 * brick if k % 2 else 0.0
        jx = np.arange(off + brick, width - 8, brick, dtype=np.float32)
        if jx.size and y1 - y0 > 8:
            seg_a.append(np.stack((jx, np.full(jx.shape, y0 + 3, np.float32)), axis=1))
            seg_b.append(np.stack((jx, np.full(jx.shape, y1 - 3, np.float32)), axis=1))
    if not seg_a:
        z = np.zeros((0, 2), np.float32)
        return z, z
    return np.concatenate(seg_a), np.concatenate(seg_b)


def slab_vertices(f: OpeningField, look: WallLook | None = None) -> np.ndarray:
    """The glass slab: vertical gradient, darker away from the key light; coverage fades to 0 inside the openings over
    one grid cell (the rim covers that soft edge); brick courses and staggered joints that stop at the openings."""
    lk = look or WallLook()
    xs, ys = f.xs, f.ys
    nx, ny = xs.shape[0], ys.shape[0]
    cell = float(xs[1] - xs[0]) if nx > 1 else 30.0
    gx, gy = np.meshgrid(xs, ys)
    tint = np.asarray(lk.tint, dtype=np.float32)
    deep = np.asarray(lk.deep, dtype=np.float32)
    fy = (gy / f.height).reshape(-1)
    fx = (gx / f.width).reshape(-1)
    light = np.clip(0.55 + 0.45 * (1.0 - fy) - 0.18 * np.abs(fx - 0.35), 0.0, 1.0)
    rgb = deep[None, :] + (tint - deep)[None, :] * (0.35 + 0.45 * light)[:, None]
    cover = np.clip(f.d.reshape(-1) / cell, 0.0, 1.0)
    cover = cover * cover * (3.0 - 2.0 * cover)
    alpha = (lk.alpha_top + (lk.alpha_bottom - lk.alpha_top) * fy) * cover * lk.opacity
    uniq = np.empty((nx * ny, 3), dtype=np.float32)
    uniq[:, 0] = gx.reshape(-1)
    uniq[:, 1] = gy.reshape(-1)
    a8 = np.clip(alpha, 0.0, 1.0) * 255.0
    col = uniq.view(np.uint8).reshape(-1, sg.VERTEX_BYTES)
    col[:, 8:11] = (np.clip(rgb, 0.0, 1.0) * a8[:, None] + 0.5).astype(np.uint8)
    col[:, 11] = (a8 + 0.5).astype(np.uint8)
    parts = [uniq[_grid_tris(nx, ny)]]
    pa, pb = _bricks(round(f.width, 1), round(f.height, 1), round(cell, 2), float(lk.course), float(lk.brick))
    if pa.shape[0]:
        fade = np.clip(np.minimum(f.dist_at(pa), f.dist_at(pb)) / (2.0 * cell), 0.0, 1.0)
        keep = fade > 0.02
        if np.any(keep):
            line = np.concatenate((np.broadcast_to(tint * 0.55 + 0.45, (int(keep.sum()), 3)),
                                   (0.16 * lk.opacity * fade[keep])[:, None]), axis=1).astype(np.float32)
            parts.append(sg.capsules(pa[keep], pb[keep], 1.1 * lk.feather, line, feather=lk.feather, k=1))
    return sg.concat(parts)


def rim_vertices(f: OpeningField, look: WallLook | None = None) -> np.ndarray:
    """The outline of every opening: a soft glow and a crisp line, in its player's colour (``look.rims``)."""
    lk = look or WallLook()
    n = f.p.shape[0]
    if n == 0:
        return sg.empty_vertices()
    rims = np.asarray([lk.rims[min(i, len(lk.rims) - 1)] for i in range(max(int(f.owner.max()) + 1, 1))],
                      dtype=np.float32)
    rgb = rims[f.owner]
    glow = np.concatenate((rgb, np.full((n, 1), 0.30 * lk.opacity, np.float32)), axis=1)
    core = np.concatenate((rgb, np.full((n, 1), 0.95 * lk.opacity, np.float32)), axis=1)
    return sg.concat([
        sg.capsules(f.p, f.q, 0.5 * lk.rim_glow, glow, feather=lk.rim_glow * 0.9, k=1, edge_alpha=0.0),
        sg.capsules(f.p, f.q, 0.5 * lk.rim_width, core, feather=1.5 * lk.feather, k=1),
    ])


def glow_vertices(f: OpeningField, look: WallLook | None = None) -> np.ndarray:
    """A wide luminous band along the outline (the pass flash; the screen animates its opacity and scale)."""
    lk = look or WallLook()
    n = f.p.shape[0]
    if n == 0:
        return sg.empty_vertices()
    rgb = np.broadcast_to(np.asarray(lk.glow_colour, np.float32), (n, 3))
    wide = np.concatenate((rgb, np.full((n, 1), 0.55 * lk.opacity, np.float32)), axis=1)
    core = np.concatenate((np.minimum(rgb + 0.35, 1.0), np.full((n, 1), lk.opacity, np.float32)), axis=1)
    return sg.concat([
        sg.capsules(f.p, f.q, 0.5 * lk.glow_width, wide, feather=0.8 * lk.glow_width, k=1, edge_alpha=0.0),
        sg.capsules(f.p, f.q, 0.75 * lk.rim_width, core, feather=2.0 * lk.feather, k=1),
    ])


def _cracks(centre: np.ndarray, size: float, rng: np.random.Generator, n: int = 9, heading: float | None = None,
            spread: float = 2.0 * math.pi) -> tuple[np.ndarray, np.ndarray]:
    """Jagged crack polylines radiating from ``centre`` (segments ``a, b``): all around, or in a fan of ``spread``
    radians about ``heading``."""
    a_list, b_list = [], []
    for k in range(n):
        if heading is None:
            ang = 2.0 * math.pi * (k + rng.uniform(-0.3, 0.3)) / n
        else:
            ang = heading + spread * ((k + 0.5) / n - 0.5) + rng.uniform(-0.15, 0.15) * spread / n
        length = size * rng.uniform(0.45, 1.0)
        steps = int(rng.integers(3, 6))
        p = centre.astype(np.float64).copy()
        for s in range(steps):
            ang_s = ang + rng.uniform(-0.45, 0.45)
            step = length / steps * rng.uniform(0.7, 1.2)
            q = p + step * np.array([math.cos(ang_s), math.sin(ang_s)])
            a_list.append(p.copy())
            b_list.append(q)
            p = q
            if s == 1 and rng.random() < 0.6:  # a side branch
                ang_b = ang_s + rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 1.0)
                a_list.append(p.copy())
                b_list.append(p + 0.5 * step * np.array([math.cos(ang_b), math.sin(ang_b)]))
    return np.asarray(a_list, np.float32), np.asarray(b_list, np.float32)


def crack_points(f: OpeningField, seed: int, n: int = 3) -> np.ndarray:
    """Where the wall hit the players: ``n`` points on the openings' outline (seeded), spread around it."""
    if f.p.shape[0] == 0:
        return np.asarray([f.centre], np.float32)
    rng = np.random.default_rng(seed)
    mid = 0.5 * (f.p + f.q)
    ang = np.arctan2(mid[:, 1] - f.centre[1], mid[:, 0] - f.centre[0])
    out = []
    base = rng.uniform(0.0, 2.0 * math.pi)
    for k in range(n):
        want = base + 2.0 * math.pi * k / n + rng.uniform(-0.4, 0.4)
        diff = np.abs((ang - want + math.pi) % (2.0 * math.pi) - math.pi)
        out.append(mid[int(np.argmin(diff))])
    return np.asarray(out, np.float32)


def crack_vertices(f: OpeningField, look: WallLook | None = None, impact: np.ndarray | None = None) -> np.ndarray:
    """Cracks in the slab where the players hit it: fans of fractures spreading outward from points on the openings'
    outline (``impact`` - one point or ``[n, 2]`` - overrides them). A fracture is a dark split with a light lower
    edge and a faint warm glow; only the parts on the slab are drawn (the openings are empty)."""
    lk = look or WallLook()
    centres = (np.atleast_2d(np.asarray(impact, np.float32)) if impact is not None
               else crack_points(f, lk.crack_seed))
    rng = np.random.default_rng(lk.crack_seed + 7919)
    size = 0.30 * max(f.width, f.height)
    seg_a, seg_b = [], []
    for c in centres:
        out = c - f.centre
        heading = math.atan2(float(out[1]), float(out[0])) if float(np.hypot(*out)) > 1.0 else None
        a, b = _cracks(c, size, rng, n=4 if heading is not None else 7, heading=heading, spread=1.9)
        seg_a.append(a)
        seg_b.append(b)
    ca, cb = np.concatenate(seg_a), np.concatenate(seg_b)
    keep = (f.dist_at(ca) > -2.0) & (f.dist_at(cb) > -2.0)
    if not np.any(keep):
        return sg.empty_vertices()
    ca, cb = ca[keep], cb[keep]
    m = ca.shape[0]
    warm = np.asarray(lk.crash_colour, np.float32)
    split = 0.18 * warm + 0.82 * np.asarray(lk.deep, np.float32) * 0.5
    def rgba(rgb: np.ndarray, alpha: float) -> np.ndarray:
        return np.concatenate((np.broadcast_to(rgb, (m, 3)), np.full((m, 1), alpha * lk.opacity, np.float32)), axis=1)
    edge = np.asarray([0.0, 2.6], np.float32)  # the light catches the lower lip of the split
    return sg.concat([
        sg.capsules(ca, cb, 12.0, rgba(warm, 0.22), feather=16.0, k=1, edge_alpha=0.0),
        sg.capsules(ca + edge, cb + edge, 2.2, rgba(np.minimum(warm * 0.4 + 0.62, 1.0), 0.70),
                    feather=1.5 * lk.feather, k=1),
        sg.capsules(ca, cb, 3.6, rgba(split, 0.92), feather=1.5 * lk.feather, k=1),
    ])


#: The parts of the wall a ``PoseWallItem`` can draw.
PARTS: dict[str, object] = {"slab": slab_vertices, "rim": rim_vertices, "glow": glow_vertices, "cracks": crack_vertices}


def build(width: float, height: float, openings: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
          look: WallLook | None = None, cell: float = 30.0) -> np.ndarray:
    """Slab and rim in one buffer (tests, previews)."""
    f = opening_field(width, height, openings, cell)
    return sg.concat([slab_vertices(f, look), rim_vertices(f, look)])


__all__ = ["stature_px", "body_capsules", "signed_distance", "contour", "WallLook", "OpeningField", "opening_field",
           "slab_vertices", "rim_vertices", "glow_vertices", "crack_points", "crack_vertices", "PARTS", "build"]
