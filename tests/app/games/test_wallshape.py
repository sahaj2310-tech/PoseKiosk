"""Pose Wall geometry (posekiosk.app.games.wallshape), pure NumPy: the body capsules of a ghost, the signed distance and
its outline, one or two openings, and every vertex buffer the wall draws (finite triangles in the shared vertex
layout, built quickly enough for a ghost update)."""
from __future__ import annotations

import time

import numpy as np
import pytest

from posekiosk.app.games import wallshape as ws
from posekiosk.app.render import stroke_geo as sg
from posekiosk.kinematics.anatomy import pose_from_spec
from posekiosk.kinematics.fk import pose_landmarks

W, H = 1217.0, 2060.0


def ghost(spec: dict | None = None, x0: float = 600.0, height_px: float = 1300.0) -> np.ndarray:
    """2D landmarks of a pose seen from the front: canonical landmarks (stature 1, y up) to item pixels."""
    lm, _ = pose_landmarks(pose_from_spec(dict(spec or {})).quat)
    xy = np.stack((x0 + height_px * lm[:, 0], 1800.0 - height_px * lm[:, 1]), axis=1)
    return xy.astype(np.float32)


STAR = {"l_shoulder": {"abduction": 130}, "r_shoulder": {"abduction": 130},
        "l_hip": {"abduction": 25}, "r_hip": {"abduction": 25}}


def test_stature_and_capsules_follow_the_ghost():
    xy = ghost()
    h = ws.stature_px(xy)
    assert 0.85 * 1300 < h < 1.1 * 1300
    a, b, r = ws.body_capsules(xy)
    assert a.shape == b.shape == (len(ws._BODY), 2) and r.shape == (len(ws._BODY),)
    assert np.all(r > 0.02 * h) and np.all(r < 0.12 * h)
    conf = np.ones(xy.shape[0], np.float32)
    conf[ws._L["l_wrist"]] = 0.0  # an unseen landmark drops the segments it ends
    a2, _, _ = ws.body_capsules(xy, conf)
    assert a2.shape[0] == a.shape[0] - 2
    nothing = ws.body_capsules(np.full_like(xy, np.nan))
    assert nothing[0].shape == (0, 2)


def test_signed_distance_is_negative_inside_the_body():
    xy = ghost()
    a, b, r = ws.body_capsules(xy)
    pelvis = xy[ws._L["hip_mid"]]
    far = np.array([pelvis[0] + 600, pelvis[1]], np.float32)
    d = ws.signed_distance(np.array([pelvis[0], far[0]]), np.array([pelvis[1], far[1]]), a, b, r)
    assert d[0] < -20 and d[1] > 300
    assert np.isinf(ws.signed_distance(np.zeros(3), np.zeros(3), a[:0], b[:0], r[:0])).all()


def test_the_outline_lies_on_the_distance_zero_line():
    xy = ghost(STAR)
    caps = ws.body_capsules(xy)
    f = ws.opening_field(W, H, [caps], cell=30.0)
    assert f.count == 1 and f.p.shape[0] > 100 and f.p.shape == f.q.shape
    mid = 0.5 * (f.p + f.q)
    d = ws.signed_distance(mid[:, 0], mid[:, 1], *caps)
    assert np.percentile(np.abs(d), 95) < 0.25 * 30.0
    # The outline is closed: every end point is shared by two segments.
    pts = np.round(np.concatenate((f.p, f.q)), 3)
    _, counts = np.unique(pts, axis=0, return_counts=True)
    assert np.mean(counts == 2) > 0.98
    # The field answers "on the slab?" for any point.
    pelvis = xy[ws._L["hip_mid"]][None, :]
    assert f.dist_at(pelvis)[0] < 0 and f.dist_at(np.array([[5.0, 5.0]], np.float32))[0] > 0


def test_two_players_get_separate_openings_with_their_own_rims():
    left = ws.body_capsules(ghost(x0=330.0, height_px=1100.0))
    right = ws.body_capsules(ghost(STAR, x0=880.0, height_px=1150.0))
    f = ws.opening_field(W, H, [left, right], cell=30.0)
    assert f.count == 2 and set(np.unique(f.owner)) == {0, 1}
    mid = 0.5 * (f.p + f.q)
    assert np.all(mid[f.owner == 0, 0] < mid[f.owner == 1, 0].max())
    look = ws.WallLook(rims=[(0.1, 0.9, 0.8), (1.0, 0.4, 0.5)])
    rim = ws.rim_vertices(f, look)
    assert rim.shape[0] > 0


@pytest.mark.parametrize("part", sorted(ws.PARTS))
def test_every_part_builds_finite_triangles(part):
    caps = ws.body_capsules(ghost(STAR))
    f = ws.opening_field(W, H, [caps])
    v = ws.PARTS[part](f, ws.WallLook(crack_seed=3))
    assert v.dtype == np.float32 and v.ndim == 2 and v.shape[1] * 4 == sg.VERTEX_BYTES
    assert v.shape[0] > 0 and v.shape[0] % 3 == 0
    xyz = v[:, :2]
    assert np.isfinite(xyz).all()
    assert xyz[:, 0].min() > -200 and xyz[:, 0].max() < W + 200 and xyz[:, 1].min() > -200 and xyz[:, 1].max() < H + 200


def test_no_opening_draws_a_whole_slab_and_no_rim():
    f = ws.opening_field(W, H, [])
    assert f.count == 0
    assert ws.slab_vertices(f).shape[0] > 0
    assert ws.rim_vertices(f).shape[0] == 0 and ws.glow_vertices(f).shape[0] == 0


def test_cracks_start_on_the_outline_and_change_with_the_seed():
    caps = ws.body_capsules(ghost(STAR))
    f = ws.opening_field(W, H, [caps])
    pts = ws.crack_points(f, seed=5, n=3)
    assert pts.shape == (3, 2)
    d = ws.signed_distance(pts[:, 0], pts[:, 1], *caps)
    assert np.all(np.abs(d) < 30.0)
    a = ws.crack_vertices(f, ws.WallLook(crack_seed=1))
    b = ws.crack_vertices(f, ws.WallLook(crack_seed=2))
    assert a.shape[0] > 0 and b.shape[0] > 0
    assert a.shape != b.shape or not np.allclose(a, b)


def test_a_ghost_update_rebuilds_quickly():
    caps = ws.body_capsules(ghost(STAR))
    ws.opening_field(W, H, [caps])  # warm caches
    best = 1e9
    for _ in range(5):
        t0 = time.perf_counter()
        f = ws.opening_field(W, H, [caps])
        ws.slab_vertices(f)
        ws.rim_vertices(f)
        best = min(best, time.perf_counter() - t0)
    assert best < 0.030, f"{best * 1000:.1f} ms"
