"""Unit tests of posekiosk.app.render.stroke_geo (pure NumPy: no Qt, no GPU)."""
from __future__ import annotations

import time

import numpy as np
import pytest

from posekiosk.app.render import stroke_geo as sg
from posekiosk.core.camera import CameraModel
from posekiosk.core.skeleton_def import LANDMARK_INDEX, NUM_LANDMARKS, NUM_SEGMENTS, SEGMENT_INDEX
from posekiosk.core.types import BodyScale, Pose
from posekiosk.scoring.synth import synth_observation

W, H = 1217.0, 1000.0
SRC = (100.0, 0.0, 1080.0, 1080.0)  # a centred square crop of a 1280 x 1080 image


def _person() -> tuple[np.ndarray, np.ndarray]:
    cam = CameraModel.from_fov(1280, 1080, hfov_deg=78.0, height_m=1.75, pitch_deg=14.0)
    obs = synth_observation(Pose.rest().quat, BodyScale.default(1.7), cam, np.array([0.0, 0.0, -2.6]), 0.0)
    return obs.xy.copy(), obs.conf.copy()


def _item_xy(mirrored: bool = True) -> tuple[np.ndarray, np.ndarray]:
    xy, conf = _person()
    return sg.map_points(xy, SRC, (W, H), mirrored), conf


def _premul_ok(v: np.ndarray) -> bool:
    c = sg.colours(v).astype(np.int32)
    return bool(np.all(c[:, :3] <= c[:, 3:4] + 1))


# --------------------------------------------------------------------------------------------------------- layout
def test_vertex_layout_matches_colored_point_2d():
    assert sg.VERTEX_DTYPE.itemsize == 12
    assert [n for n in sg.VERTEX_DTYPE.names] == ["x", "y", "r", "g", "b", "a"]
    xy, conf = _item_xy()
    v = sg.build_skeleton(xy, conf)
    assert v.dtype == np.float32 and v.ndim == 2 and v.shape[1] == 3 and v.flags.c_contiguous
    assert v.shape[0] % 3 == 0  # a plain triangle list
    rec = sg.as_records(v)
    assert rec.shape == (v.shape[0],)
    assert np.array_equal(rec["x"], v[:, 0]) and np.array_equal(rec["y"], v[:, 1])
    assert np.all(np.isfinite(v[:, :2]))


@pytest.mark.parametrize("k", [3, 6, 10])
def test_capsule_and_ring_vertex_counts(k):
    p0 = np.array([[0.0, 0.0], [10.0, 10.0], [5.0, 5.0]], np.float32)
    p1 = np.array([[30.0, 0.0], [10.0, 40.0], [5.0, 5.0]], np.float32)
    v = sg.capsules(p0, p1, 3.0, np.array([1.0, 1.0, 1.0, 1.0]), feather=1.0, k=k)
    assert v.shape == (3 * (18 * k + 18), 3)
    r = sg.rings(p0, 12.0, 2.0, np.array([0.1, 0.9, 0.8, 1.0]), feather=1.0, m=20)
    assert r.shape == (3 * 18 * 20, 3)


def test_capsule_geometry_bounds_and_feather():
    v = sg.capsules(np.array([[100.0, 50.0]]), np.array([[200.0, 50.0]]), 5.0, np.array([1.0, 0.5, 0.0, 1.0]),
                    feather=1.0, k=8)
    x, y = v[:, 0], v[:, 1]
    # Round caps: the outline reaches radius + half a feather beyond the end points, no further.
    assert x.min() == pytest.approx(100.0 - 5.5, abs=1e-3) and x.max() == pytest.approx(200.0 + 5.5, abs=1e-3)
    assert y.min() == pytest.approx(50.0 - 5.5, abs=1e-3) and y.max() == pytest.approx(50.0 + 5.5, abs=1e-3)
    a = sg.colours(v)[:, 3]
    outer = np.abs(np.hypot(np.maximum(np.maximum(100 - x, x - 200), 0), y - 50) - 5.5) < 1e-3
    assert np.all(a[outer] == 0)  # the feather's outer edge is fully transparent
    assert a.max() == 255
    assert _premul_ok(v)


# -------------------------------------------------------------------------------------------------------- mapping
def test_map_points_source_rect_and_mirroring():
    pts = np.array([[100.0, 0.0], [1180.0, 1080.0], [640.0, 540.0]], np.float32)
    plain = sg.map_points(pts, SRC, (W, H), mirrored=False)
    assert np.allclose(plain[0], [0.0, 0.0]) and np.allclose(plain[1], [W, H])
    assert np.allclose(plain[2], [W * 0.5, H * 0.5])
    mir = sg.map_points(pts, SRC, (W, H), mirrored=True)
    assert np.allclose(mir[:, 0], W - plain[:, 0]) and np.allclose(mir[:, 1], plain[:, 1])
    # The person's left shoulder is on the image right (unmirrored) and on the screen left in the mirror.
    xy, _ = _person()
    m = sg.map_points(xy, SRC, (W, H), mirrored=True)
    assert m[LANDMARK_INDEX["l_shoulder"], 0] < m[LANDMARK_INDEX["r_shoulder"], 0]
    nan = sg.map_points(np.array([[np.nan, 3.0]]), SRC, (W, H))
    assert np.isnan(nan[0, 0])


def test_mirrored_skeleton_is_the_reflection():
    xy_img, conf = _person()
    a = sg.build_from_image(xy_img, SRC, (W, H), False, conf)
    b = sg.build_from_image(xy_img, SRC, (W, H), True, conf)
    assert a.shape == b.shape
    # Same set of distinct vertices, reflected (multiplicities in a triangle fan are not mirror-invariant).
    ra = {(round(float(W - x), 2), round(float(y), 2)) for x, y in a[:, :2]}
    rb = {(round(float(x), 2), round(float(y), 2)) for x, y in b[:, :2]}
    assert len(ra ^ rb) <= 0.01 * len(ra)  # allow rare float rounding at the 0.005 boundary


def test_bounds_of_the_whole_skeleton():
    xy, conf = _item_xy()
    st = sg.StrokeStyle.live(6.0)
    v = sg.build_skeleton(xy, conf, style=st)
    reach = 0.5 * st.width * st.joint_scale + st.glow_scale * st.width + st.feather + 0.5 * st.width
    lo = np.nanmin(xy, axis=0) - reach
    hi = np.nanmax(xy, axis=0) + reach
    assert np.all(v[:, 0] >= lo[0]) and np.all(v[:, 0] <= hi[0])
    assert np.all(v[:, 1] >= lo[1]) and np.all(v[:, 1] <= hi[1])


# ---------------------------------------------------------------------------------------------------------- colour
def test_colour_ramp_endpoints_and_monotonic():
    st = sg.StrokeStyle.live()
    c = sg.closeness_colour(np.linspace(0.0, 1.0, 21), st)
    assert np.allclose(c[0], st.warn) and np.allclose(c[-1], st.good)
    # warn -> good: every channel moves monotonically from the warn colour toward the good colour.
    d = np.diff(c[:, :3], axis=0) * np.sign(np.asarray(st.good[:3]) - np.asarray(st.warn[:3]))
    assert np.all(d >= -1e-6)
    assert np.allclose(sg.closeness_colour(np.array([np.nan]), st)[0], st.warn)


def test_segment_colour_follows_closeness_and_is_premultiplied():
    xy, conf = _item_xy()
    st = sg.StrokeStyle.live(6.0, glow_scale=0.0, joint_scale=0.0)
    only = np.zeros(NUM_SEGMENTS, bool)
    only[SEGMENT_INDEX["l_upper_arm"]] = True
    st.segments = only
    good = sg.colours(sg.build_skeleton(xy, conf, np.ones(NUM_SEGMENTS, np.float32), style=st))
    bad = sg.colours(sg.build_skeleton(xy, conf, np.zeros(NUM_SEGMENTS, np.float32), style=st))
    opaque_g = good[good[:, 3] == 255][0]
    opaque_b = bad[bad[:, 3] == 255][0]
    assert tuple(opaque_g[:3]) == tuple(int(round(v * 255)) for v in st.good[:3])
    assert tuple(opaque_b[:3]) == tuple(int(round(v * 255)) for v in st.warn[:3])
    assert _premul_ok(sg.build_skeleton(xy, conf, np.linspace(0, 1, NUM_SEGMENTS)))


def test_inactive_segments_are_thinner_and_neutral():
    xy, conf = _item_xy()
    seg = SEGMENT_INDEX["r_thigh"]
    only = np.zeros(NUM_SEGMENTS, bool)
    only[seg] = True
    st = sg.StrokeStyle.live(10.0, glow_scale=0.0, joint_scale=0.0, segments=only)
    closeness = np.ones(NUM_SEGMENTS, np.float32)
    act = np.ones(NUM_SEGMENTS, bool)
    v_on = sg.build_skeleton(xy, conf, closeness, act, st)
    act[seg] = False
    v_off = sg.build_skeleton(xy, conf, closeness, act, st)
    width_on = np.ptp(v_on[:, 0])
    width_off = np.ptp(v_off[:, 0])
    assert width_off < width_on  # the thigh is nearly vertical: its x extent is its width
    c_off = sg.colours(v_off)
    top = c_off[c_off[:, 3] == c_off[:, 3].max()][0]
    assert top[3] < 255 * 0.6  # faded
    assert abs(int(top[0]) - int(top[2])) < 12  # neutral (base colour is near white), not aqua


def test_low_confidence_segments_are_dashed_and_faded():
    xy, conf = _item_xy()
    seg = SEGMENT_INDEX["l_shin"]
    only = np.zeros(NUM_SEGMENTS, bool)
    only[seg] = True
    st = sg.StrokeStyle.live(6.0, glow_scale=0.0, joint_scale=0.0, segments=only)
    k = sg.arc_steps(3.0 / st.feather)
    solid = sg.build_skeleton(xy, conf, style=st)
    conf2 = conf.copy()
    conf2[LANDMARK_INDEX["l_ankle"]] = 0.35  # between conf_lo and conf_hi
    dashed = sg.build_skeleton(xy, conf2, style=st)
    per_capsule = 18 * k + 18
    assert solid.shape[0] == per_capsule
    assert dashed.shape[0] > 2 * per_capsule and dashed.shape[0] % per_capsule == 0
    assert sg.colours(dashed)[:, 3].max() < sg.colours(solid)[:, 3].max()
    conf2[LANDMARK_INDEX["l_ankle"]] = 0.05  # below conf_lo: not drawn at all
    assert sg.build_skeleton(xy, conf2, style=st).shape[0] == 0


def test_ghost_draws_only_active_segments_faded_by_closeness():
    xy, _ = _item_xy()
    st = sg.StrokeStyle.ghost(6.0, glow_scale=0.0, joint_scale=0.0)
    act = np.zeros(NUM_SEGMENTS, bool)
    act[SEGMENT_INDEX["l_forearm"]] = act[SEGMENT_INDEX["r_forearm"]] = True
    k = sg.arc_steps(0.5 * st.width / st.feather)
    per = 18 * k + 18
    close = np.zeros(NUM_SEGMENTS, np.float32)
    v = sg.build_skeleton(xy, None, close, act, st)
    assert v.shape[0] == 2 * per
    close[SEGMENT_INDEX["l_forearm"]] = 0.75
    v2 = sg.build_skeleton(xy, None, close, act, st)
    a = sg.colours(v2)[:, 3].reshape(2, per).max(axis=1)
    assert sorted(a.tolist()) == [round(0.25 * 255), 255]  # alpha = 1 - closeness
    close[:] = 1.0  # everything already matches: nothing left to do
    assert sg.build_skeleton(xy, None, close, act, st).shape[0] == 0


def test_ghost_glow_band_is_wider_and_softer():
    xy, _ = _item_xy()
    act = np.zeros(NUM_SEGMENTS, bool)
    act[SEGMENT_INDEX["trunk"]] = True
    plain = sg.build_skeleton(xy, None, None, act, sg.StrokeStyle.ghost(6.0, glow_scale=0.0, joint_scale=0.0))
    glow = sg.build_skeleton(xy, None, None, act, sg.StrokeStyle.ghost(6.0, joint_scale=0.0))
    assert np.ptp(glow[:, 0]) > np.ptp(plain[:, 0]) + 10
    a = sg.colours(glow)[:, 3]
    assert np.any((a > 0) & (a < 0.5 * 255))  # a translucent band exists


# ----------------------------------------------------------------------------------------------------- degenerate
def test_degenerate_inputs():
    xy, conf = _item_xy()
    st = sg.StrokeStyle.live(6.0, glow_scale=0.0, joint_scale=0.0)
    full = sg.build_skeleton(xy, conf, style=st)
    # Zero-length segment -> a dot (still one capsule's worth of vertices, finite, round).
    z = xy.copy()
    z[LANDMARK_INDEX["l_wrist"]] = z[LANDMARK_INDEX["l_elbow"]]
    vz = sg.build_skeleton(z, conf, style=st)
    assert vz.shape == full.shape and np.all(np.isfinite(vz[:, :2]))
    # NaN landmark -> its segments are dropped, nothing non-finite reaches the GPU.
    n = xy.copy()
    n[LANDMARK_INDEX["l_wrist"]] = np.nan
    vn = sg.build_skeleton(n, conf, style=st)
    assert 0 < vn.shape[0] < full.shape[0] and np.all(np.isfinite(vn[:, :2]))
    inf = xy.copy()
    inf[LANDMARK_INDEX["r_knee"]] = np.inf
    assert np.all(np.isfinite(sg.build_skeleton(inf, conf, style=st)[:, :2]))
    # Off-screen segments are culled when bounds are given.
    off = xy + np.array([5000.0, 0.0], np.float32)
    assert sg.build_skeleton(off, conf, style=st, bounds=(W, H)).shape[0] == 0
    half = xy.copy()
    for name in ("l_knee", "l_ankle", "l_heel", "l_big_toe", "l_small_toe"):  # shin and foot leave the screen
        half[LANDMARK_INDEX[name]] += 4000.0  # (the thigh still crosses the screen and must stay)
    vh = sg.build_skeleton(half, conf, style=st, bounds=(W, H))
    assert 0 < vh.shape[0] < full.shape[0]
    # Nobody there.
    assert sg.build_skeleton(np.zeros((NUM_LANDMARKS, 2), np.float32), np.zeros(NUM_LANDMARKS, np.float32)).shape[0] == 0
    with pytest.raises(ValueError):
        sg.build_skeleton(np.zeros((5, 2), np.float32))


def test_opacity_scale_and_style_switch():
    xy, conf = _item_xy()
    full = sg.colours(sg.build_skeleton(xy, conf, style=sg.StrokeStyle.live(opacity=1.0)))[:, 3].max()
    half = sg.colours(sg.build_skeleton(xy, conf, style=sg.StrokeStyle.live(opacity=0.5)))[:, 3].max()
    assert half == pytest.approx(full * 0.5, abs=2)
    sil = sg.build_skeleton(xy, conf, style=sg.StrokeStyle.silhouette())
    assert sil.shape[0] > 0 and sg.colours(sil)[:, 3].max() < 200


# ---------------------------------------------------------------------------------------------------- performance
def test_two_skeletons_and_a_ghost_well_under_a_millisecond():
    xy_img, conf = _person()
    rng = np.random.default_rng(3)
    close = rng.random(NUM_SEGMENTS).astype(np.float32)
    act = rng.random(NUM_SEGMENTS) > 0.4
    live = sg.StrokeStyle.live(8.0, feather=0.8)
    ghost = sg.StrokeStyle.ghost(8.0, feather=0.8)

    def frame() -> int:
        a = sg.build_from_image(xy_img, SRC, (W, H), True, conf, close, act, live)
        b = sg.build_from_image(xy_img + 40.0, SRC, (W, H), True, conf, close, act, live)
        c = sg.build_from_image(xy_img, SRC, (W, H), True, None, close, act, ghost)
        return a.shape[0] + b.shape[0] + c.shape[0]

    for _ in range(20):
        frame()
    batches = []
    for _ in range(5):  # best of five batches: robust against other processes on the machine
        t = []
        for _ in range(60):
            t0 = time.perf_counter()
            frame()
            t.append(time.perf_counter() - t0)
        batches.append(float(np.median(t)) * 1000.0)
    best = min(batches)
    print(f"2 live + 1 ghost: best-batch median {best:.3f} ms, all batches {['%.3f' % b for b in batches]}")
    assert best < 1.0


# ------------------------------------------------------------------------------------------- ghost and head (S3)
def test_ghost_draws_its_active_limbs_on_a_faint_context_body():
    """A goal-pose ghost with context: the active segments solid, every other drawable segment thin and faint (the
    body the active limbs hang on); without context only the active ones (the old look)."""
    xy, conf = _item_xy()
    act = np.zeros(NUM_SEGMENTS, bool)
    act[SEGMENT_INDEX["l_upper_arm"]] = act[SEGMENT_INDEX["l_forearm"]] = True
    bare = sg.build_skeleton(xy, conf, None, act, sg.StrokeStyle.ghost(20.0, head="line"))
    body = sg.build_skeleton(xy, conf, None, act, sg.StrokeStyle.ghost(20.0, head="line", context_alpha=0.15))
    assert body.shape[0] > bare.shape[0]
    a_bare, a_body = sg.colours(bare)[:, 3], sg.colours(body)[:, 3]
    # the context strokes are faint: their coverage peaks near 0.15 x 255, the active limbs reach full alpha
    faint = a_body[(a_body > 0) & (a_body <= 0.16 * 255 + 1)]
    assert faint.size > 0 and a_body.max() == a_bare.max() == 255
    # the context body lies under the active limbs (drawn first)
    first_full = int(np.argmax(a_body == 255))
    assert np.any((a_body[:first_full] > 0) & (a_body[:first_full] <= 0.16 * 255 + 1))
    # a matched active limb fades out, the context stays
    close = np.zeros(NUM_SEGMENTS, np.float32)
    close[act] = 1.0
    matched = sg.build_skeleton(xy, conf, close, act, sg.StrokeStyle.ghost(20.0, head="line", context_alpha=0.15))
    assert matched.shape[0] > 0 and sg.colours(matched)[:, 3].max() <= 0.16 * 255 + 1


def test_head_is_a_circle_outline_not_an_h():
    """'circle' (the default) draws the head as a ring around ear_mid instead of the ear line and the face stroke,
    and the neck stops at the ring; 'line' keeps the strokes."""
    xy, conf = _item_xy()
    style = sg.StrokeStyle.live(8.0)
    assert style.head == "circle"
    circle = sg.build_skeleton(xy, conf, style=style)
    line = sg.build_skeleton(xy, conf, style=style.with_(head="line"))
    rec = sg.as_records(circle)
    centre = xy[LANDMARK_INDEX["ear_mid"]]
    ear = 0.6 * float(np.hypot(*(xy[LANDMARK_INDEX["l_ear"]] - xy[LANDMARK_INDEX["r_ear"]])))
    radius = max(ear, 0.9 * float(np.hypot(*(xy[LANDMARK_INDEX["nose"]] - centre))), 12.0)
    d = np.hypot(rec["x"] - centre[0], rec["y"] - centre[1])
    on_ring = np.abs(d - radius) <= 4.0 + 1.0
    assert on_ring.sum() >= 24 * 6  # a full ring of vertices around the head
    inside = d < radius - 4.0 - 1.5
    # no stroke inside the head circle (only the neck's soft glow may reach in)
    assert not np.any(inside & (sg.colours(circle)[:, 3] > 0.4 * 255)), "no stroke inside the head circle"
    assert circle.shape[0] != line.shape[0]
