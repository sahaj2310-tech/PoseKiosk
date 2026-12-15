"""Unit tests of posekiosk.app.render.mannequin_geo (pure NumPy: no Qt, no GPU)."""
from __future__ import annotations

import time

import numpy as np
import pytest

from posekiosk.app.render import mannequin_geo as mg
from posekiosk.app.render import stroke_geo as sg
from posekiosk.core.rot import q_from_two_vectors
from posekiosk.core.skeleton_def import JOINT_INDEX
from posekiosk.core.types import BodyScale
from posekiosk.kinematics.anatomy import pose_from_spec
from posekiosk.kinematics.fk import grounded_joints


def figure(spec: dict | None = None, quat: np.ndarray | None = None, scale: BodyScale | None = None):
    q = pose_from_spec(spec or {}).quat if quat is None else quat
    j, _, lm = grounded_joints(q, scale)
    return np.asarray(j, np.float32), np.asarray(lm, np.float32)


def topmost_colour(verts: np.ndarray, x: float, y: float) -> np.ndarray | None:
    """Straight RGB (0..255) of the last opaque triangle drawn over (x, y): what the painter's algorithm shows."""
    tri = verts[:, :2].reshape(-1, 3, 2).astype(np.float64)
    col = sg.colours(verts).reshape(-1, 3, 4)
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]

    def cross(o: np.ndarray, p: np.ndarray) -> np.ndarray:
        return (p[:, 0] - o[:, 0]) * (y - o[:, 1]) - (p[:, 1] - o[:, 1]) * (x - o[:, 0])

    d1, d2, d3 = cross(a, b), cross(b, c), cross(c, a)
    inside = ((d1 >= 0) & (d2 >= 0) & (d3 >= 0)) | ((d1 <= 0) & (d2 <= 0) & (d3 <= 0))
    opaque = col[:, :, 3].min(axis=1) == 255
    hits = np.flatnonzero(inside & opaque)
    if hits.size == 0:
        return None
    return col[hits[-1], 0, :3].astype(np.float64)


#: A marker style for the sorting tests: the figure's left side tinted red (the highlight is only a rim and a halo
#: now, and no longer tints a surface), no rim light. The friendly character has warm skin and colourful clothes, so
#: every surface colour is set to one cool blue here: only the tinted left side reads as warm.
_COOL = (0.42, 0.52, 0.86)
_LEFT_WARM = mg.MannequinStyle.coach(
    accent=(1.0, 0.1, 0.1), side_tint=1.0, rim_strength=0.0, floor=False, body=_COOL, torso=_COOL, shirt_top=_COOL,
    shorts=_COOL, hair=_COOL, shoe=_COOL, shoe_accent=_COOL, sock=_COOL, eye=_COOL, rim2=_COOL)


def is_warm(rgb: np.ndarray | None) -> bool:
    """The marked (left) parts are tinted red: clearly more red than blue."""
    return rgb is not None and rgb[0] - rgb[2] > 25


# ------------------------------------------------------------------------------------------------------- projection
def test_projection_conventions():
    v = mg.View(width=400, height=800, yaw_deg=0, pitch_deg=0)
    target = np.array(v.target) * v.stature
    xy, depth = mg.project(target, v)
    assert np.allclose(xy, [200, 400], atol=1e-3) and depth > 0
    # Facing the figure, its left (+X) is on the screen's right; up is up; its front (+Z) is nearer.
    left, _ = mg.project(target + [0.2, 0, 0], v)
    up, _ = mg.project(target + [0, 0.2, 0], v)
    _, d_front = mg.project(target + [0, 0, 0.2], v)
    assert left[0] > 200 and up[1] < 400 and d_front < depth
    # Mirrored: the same point lands on the screen's left.
    mleft, _ = mg.project(target + [0.2, 0, 0], mg.View(width=400, height=800, mirrored=True, pitch_deg=0))
    assert mleft[0] == pytest.approx(400 - left[0], abs=1e-3)
    # yaw = 90 looks at the figure's left side: its front points to the screen's left.
    side = mg.View(width=400, height=800, yaw_deg=90, pitch_deg=0)
    front, _ = mg.project(target + [0, 0, 0.2], side)
    assert front[0] < 200
    # pitch > 0 looks down: a point on the floor in front of the figure is lower on screen than the target.
    high = mg.View(width=400, height=800, pitch_deg=30)
    floor_front, _ = mg.project(np.array([0.0, 0.0, 0.3]), high)
    assert floor_front[1] > 400


def test_orthographic_has_no_foreshortening_and_zoom_scales():
    v = mg.View(width=400, height=800, orthographic=True)
    p = np.array([[0.1, 0.5, 0.0], [0.1, 0.5, 0.5]])
    xy, depth = mg.project(p, v)
    assert depth[1] < depth[0] and xy[0, 0] == pytest.approx(xy[1, 0], abs=1e-3)
    v2 = mg.View(width=400, height=800, orthographic=True, zoom=2.0)
    xy2, _ = mg.project(p, v2)
    assert (xy2[0, 0] - 200) == pytest.approx(2 * (xy[0, 0] - 200), rel=1e-4)
    persp, _ = mg.project(p, mg.View(width=400, height=800))
    assert abs(persp[1, 0] - 200) > abs(persp[0, 0] - 200)  # nearer -> farther from the centre


@pytest.mark.parametrize("ortho", [False, True])
@pytest.mark.parametrize("mirrored", [False, True])
def test_ray_passes_through_the_projected_point(ortho, mirrored):
    v = mg.View(width=500, height=900, yaw_deg=35, pitch_deg=12, orthographic=ortho, mirrored=mirrored, zoom=1.3)
    pts = np.array([[0.1, 0.9, 0.05], [-0.2, 0.3, 0.2], [0.0, 0.0, -0.1]], np.float32)
    xy, _ = mg.project(pts, v)
    for p, s in zip(pts, xy, strict=True):
        o, d = mg.ray(s, v)
        assert np.linalg.norm(d) == pytest.approx(1.0, abs=1e-5)
        dist = np.linalg.norm(np.cross(p - o, d))
        assert dist < 1e-4


# ------------------------------------------------------------------------------------------------------------ pick
def test_pick_nearest_front_most_and_misses():
    xy = np.array([[100, 100], [108, 100], [300, 300], [np.nan, np.nan]], np.float32)
    assert mg.pick((101, 100), xy, 10) == 0
    assert mg.pick((107, 100), xy, 10) == 1
    assert mg.pick((104, 100), xy, 10, depth=np.array([2.0, 1.0, 1.0, 0.5])) == 1  # front-most wins
    assert mg.pick((104, 100), xy, 10, depth=np.array([1.0, 2.0, 1.0, 0.5])) == 0
    assert mg.pick((200, 200), xy, 10) == -1
    assert mg.pick((300, 315), xy, np.array([5, 5, 20, 5])) == 2  # per-handle radii
    assert mg.pick((0, 0), np.zeros((0, 2)), 10) == -1


def test_pick_handles_of_a_built_mesh():
    j, lm = figure({"l_shoulder": {"abduction": 80}})
    v = mg.View(width=600, height=900, yaw_deg=0)
    mesh = mg.build(j, lm, v, mg.MannequinStyle.studio())
    i = mesh.handle_names.index("l_wrist")
    xy, _ = mg.project(j[JOINT_INDEX["l_wrist"]], v)
    assert np.allclose(mesh.handle_xy[i], xy, atol=1e-3)
    assert mg.pick(xy + 3, mesh.handle_xy, mesh.handle_radius, mesh.handle_depth) == i
    # The ray through the handle passes through the wrist (what the studio drags along).
    o, d = mg.ray(xy, v)
    assert np.linalg.norm(np.cross(j[JOINT_INDEX["l_wrist"]] - o, d)) < 1e-4


# ---------------------------------------------------------------------------------------------------------- sorting
def test_crossed_legs_sort_by_depth():
    """Left leg crossed in front of the right (E08): seen from the front the left shin is on top at the crossing,
    seen from behind the right shin is. Exercises capsule splitting (the legs only overlap mid-shin)."""
    j, lm = figure({"l_hip": {"abduction": -22, "flexion": 12}})
    style = _LEFT_WARM
    for yaw, left_on_top in ((0.0, True), (180.0, False)):
        v = mg.View(width=600, height=900, yaw_deg=yaw, pitch_deg=0)
        mesh = mg.build(j, lm, v, style)
        a, _ = mg.project(np.stack((j[JOINT_INDEX["l_knee"]], j[JOINT_INDEX["l_ankle"]])), v)
        b, _ = mg.project(np.stack((j[JOINT_INDEX["r_knee"]], j[JOINT_INDEX["r_ankle"]])), v)
        # Intersection of the two projected shins.
        da, db = a[1] - a[0], b[1] - b[0]
        t, u = np.linalg.solve(np.array([da, -db]).T, b[0] - a[0])
        assert 0.0 < t < 1.0 and 0.0 < u < 1.0, "the shins must cross on screen"
        p = a[0] + t * da
        assert is_warm(topmost_colour(mesh.vertices, *p)) == left_on_top, f"yaw {yaw}"


def test_arm_in_front_of_and_behind_the_torso():
    # Forearm across the belly (hand toward the navel): in front of the torso from the front, hidden from behind.
    j, lm = figure({"l_shoulder": {"flexion": 25, "rotation": -70}, "l_elbow": {"flexion": 95}})
    style = _LEFT_WARM
    for yaw, front in ((0.0, True), (180.0, False)):
        v = mg.View(width=600, height=900, yaw_deg=yaw, pitch_deg=5)
        mesh = mg.build(j, lm, v, style)
        hand = 0.5 * (j[JOINT_INDEX["l_wrist"]] + j[JOINT_INDEX["l_elbow"]])
        p, _ = mg.project(hand, v)
        top = topmost_colour(mesh.vertices, *p)
        assert top is not None and is_warm(top) == front, f"yaw {yaw}"


def test_long_capsules_are_split_into_pieces():
    j, lm = figure({"l_hip": {"flexion": 90}})  # left thigh points at a front camera
    v = mg.View(width=600, height=900)
    cam = mg.camera(v)
    sol = mg.solids(j, lm)
    ca, cb = mg.to_view(sol.tube_a, cam), mg.to_view(sol.tube_b, cam)
    pa, ka = mg._plane(ca, cam)
    pb, kb = mg._plane(cb, cam)
    strips, caps, vis = mg._tubes(ca, cb, pa, pb, sol.tube_ra * ka, sol.tube_rb * kb, 1.0, 8)
    assert strips.tris.shape[0] == int(vis.sum()) * mg._PIECES
    thigh = mg.PART_INDEX["l_thigh"]
    depths = strips.depth[np.repeat(np.flatnonzero(vis), mg._PIECES) == thigh]
    assert depths.shape == (mg._PIECES,) and np.all(np.diff(depths) < 0)  # hip far -> knee near


# ------------------------------------------------------------------------------------------------------- mirroring
def test_mirrored_mesh_is_the_horizontal_reflection():
    j, lm = figure({"r_shoulder": {"abduction": 120}, "l_knee": {"flexion": 40}})
    st = mg.MannequinStyle.coach()  # (halos are built in item space; their fans are mirrored, not reordered)
    a = mg.build(j, lm, mg.View(width=500, height=900, yaw_deg=20), st).vertices
    b = mg.build(j, lm, mg.View(width=500, height=900, yaw_deg=20, mirrored=True), st).vertices
    assert a.shape == b.shape
    assert np.allclose(b[:, 0], 500 - a[:, 0], atol=1e-3) and np.allclose(b[:, 1], a[:, 1], atol=1e-3)
    # The key light stays on the screen's upper left: colours of mirrored vertices are those of a mirrored light,
    # so the left-lit side of the mirrored figure is its other side. Totals stay comparable.
    ca, cb = sg.colours(a).astype(int), sg.colours(b).astype(int)
    assert np.array_equal(ca[:, 3], cb[:, 3])
    assert abs(ca[:, :3].mean() - cb[:, :3].mean()) < 6


def test_mirror_pose_equals_mirrored_view_of_the_mirrored_pose():
    """Mirroring the picture of a pose looks like the mirror-image pose (up to the side tint)."""
    spec = {"l_shoulder": {"abduction": 120}, "spine": {"lateral": 15}}
    from posekiosk.kinematics.anatomy import mirror_spec

    j, lm = figure(spec)
    jm, lmm = figure(mirror_spec(spec))
    v = mg.View(width=500, height=900, yaw_deg=0)
    xa, _ = mg.project(j, mg.View(width=500, height=900, yaw_deg=0, mirrored=True))
    xb, _ = mg.project(jm, v)
    from posekiosk.core.skeleton_def import JOINT_MIRROR

    assert np.allclose(xa, xb[list(JOINT_MIRROR)], atol=1e-2)


# ---------------------------------------------------------------------------------------------------------- content
def test_mesh_contract_and_sanity():
    j, lm = figure()
    v = mg.View(width=600, height=900)
    verts, cols = mg.build_mesh(j, lm, v, mg.MannequinStyle.coach())
    assert verts.dtype == np.float32 and verts.shape[1] == 3 and verts.shape[0] % 3 == 0
    assert cols.dtype == np.uint8 and cols.shape == (verts.shape[0], 4)
    assert np.shares_memory(verts, cols)
    assert np.all(np.isfinite(verts[:, :2]))
    assert np.all(cols[:, :3].astype(int) <= cols[:, 3:4].astype(int) + 1)  # premultiplied
    # The figure is framed inside the item: the body (opaque) stays within it.
    opaque = cols[:, 3] == 255
    assert verts[opaque, 0].min() > 0 and verts[opaque, 0].max() < 600
    assert verts[opaque, 1].min() > 0 and verts[opaque, 1].max() < 900


def test_stature_does_not_change_the_framing():
    q = pose_from_spec({"l_shoulder": {"abduction": 90}}).quat
    a = mg.build(*figure(quat=q), mg.View(width=400, height=800)).vertices
    b = mg.build(*figure(quat=q, scale=BodyScale.default(1.72)), mg.View(width=400, height=800)).vertices
    assert a.shape == b.shape and np.allclose(a[:, :2], b[:, :2], atol=0.05)


def test_highlight_mask_names_and_aliases():
    m = mg.highlight_mask(["l_thigh"])
    assert m[mg.PART_INDEX["l_thigh"]] and m.sum() == 1
    m = mg.highlight_mask(["hamstrings"])
    assert m[mg.PART_INDEX["l_thigh"]] and m[mg.PART_INDEX["r_thigh"]]
    m = mg.highlight_mask(["trunk"])
    assert m[mg.PART_INDEX["chest"]] and m[mg.PART_INDEX["abdomen"]] and not m[mg.PART_INDEX["pelvis"]]
    assert not mg.highlight_mask(["no_such_part"]).any()


def test_handles_floor_grid_and_camera_marker_add_geometry():
    j, lm = figure()
    v = mg.View(width=600, height=900, yaw_deg=30)
    base = mg.build(j, lm, v, mg.MannequinStyle.coach(floor=False)).vertices.shape[0]
    studio = mg.build(j, lm, v, mg.MannequinStyle.studio(camera_marker=True))
    assert studio.vertices.shape[0] > base
    assert studio.handle_names == mg.HANDLE_JOINTS and studio.handle_xy.shape == (len(mg.HANDLE_JOINTS), 2)
    hover = mg.build(j, lm, v, mg.MannequinStyle.studio(hover="l_wrist", active="r_wrist"))
    assert hover.vertices.shape[0] == mg.build(j, lm, v, mg.MannequinStyle.studio()).vertices.shape[0]


def test_degenerate_pose_is_safe():
    """A capsule pointing straight at the camera (small end hidden in the big one) and extreme views stay finite."""
    tip = q_from_two_vectors(np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    q = pose_from_spec({}).quat.copy()
    q[JOINT_INDEX["l_shoulder"]] = tip
    j, lm = figure(quat=q)
    for view in (mg.View(width=300, height=300, pitch_deg=0), mg.View(width=300, height=300, pitch_deg=89),
                 mg.View(width=300, height=300, orthographic=True, yaw_deg=-90)):
        mesh = mg.build(j, lm, view, mg.MannequinStyle.studio())
        assert mesh.vertices.shape[0] > 0 and np.all(np.isfinite(mesh.vertices[:, :2]))


# ----------------------------------------------------------------------------------------------------- performance
def test_full_figure_mesh_performance():
    j, lm = figure({"l_shoulder": {"flexion": 150}, "r_knee": {"flexion": 40}})
    view = mg.View(width=600, height=900, yaw_deg=30, pitch_deg=8)
    style = mg.MannequinStyle.coach(highlight=mg.highlight_mask(["trunk"]))
    thumb_view = mg.View(width=200, height=200, yaw_deg=25)
    thumb_style = mg.MannequinStyle.thumbnail()
    for _ in range(15):
        mg.build(j, lm, view, style)

    def best_median(fn, batches: int = 5, n: int = 40) -> float:
        out = []
        for _ in range(batches):
            t = []
            for _ in range(n):
                t0 = time.perf_counter()
                fn()
                t.append(time.perf_counter() - t0)
            out.append(float(np.median(t)) * 1000.0)
        return min(out)

    coach = best_median(lambda: mg.build(j, lm, view, style))
    thumb = best_median(lambda: mg.build(j, lm, thumb_view, thumb_style))
    n = mg.build(j, lm, view, style).vertices.shape[0]
    print(f"mannequin 600x900 coach: {coach:.2f} ms ({n} vertices); 200 px thumbnail: {thumb:.2f} ms")
    # The friendly character (face, hair, clothing; 2026-12-14) measures about 2.6 ms on the kiosk PC: at most one
    # coach-sized figure is on screen at a time, well inside a 33 ms frame.
    assert coach < 3.0
    assert thumb < 1.5


def test_a_highlight_glows_at_the_edges_and_keeps_the_surface_colour():
    """S10: a stretched part glows - an emissive rim and a halo in the highlight colour (Theme.stretch) - and keeps
    its own surface colour (the old warm tint made a highlighted chest look like bare skin)."""
    j, lm = figure({})
    v = mg.View(width=600, height=900, yaw_deg=0, pitch_deg=0)
    plain = mg.build(j, lm, v, mg.MannequinStyle.coach(floor=False))
    lit = mg.build(j, lm, v, mg.MannequinStyle.coach(highlight=mg.highlight_mask(["trunk"]), floor=False))
    assert mg.MannequinStyle().highlight_colour == pytest.approx((1.0, 0x7A / 255, 0x3D / 255))
    centre = 0.5 * (j[JOINT_INDEX["chest"]] + j[JOINT_INDEX["spine"]])
    p, _ = mg.project(centre, v)
    a, b = topmost_colour(plain.vertices, *p), topmost_colour(lit.vertices, *p)
    assert a is not None and b is not None
    assert np.abs(a - b).max() <= 16, (a, b)  # the surface keeps its colour
    assert lit.vertices.shape[0] > plain.vertices.shape[0]  # + the halo behind the trunk
    rgb = sg.colours(lit.vertices)[:, :3].astype(int)
    warm = (rgb[:, 0] - rgb[:, 2] > 60).sum()
    assert warm > 50  # the rim and the halo are warm


def test_friendly_character_parts_and_defaults():
    """The friendly character (2026-12-14): shoulders and hips keep their own parts, the figure is not side-marked by
    default (side_tint 0), and it wears distinct clothing and hair colours over a skin tone."""
    for name in ("l_shoulder", "r_shoulder", "l_hip", "r_hip", "l_eye", "r_eye"):
        assert name in mg.PART_INDEX
    st = mg.MannequinStyle()
    assert st.side_tint == pytest.approx(0.0)
    skin = np.asarray(st.body, np.float32)
    for other in (st.torso, st.shorts, st.hair, st.shoe):
        assert np.abs(np.asarray(other, np.float32) - skin).max() > 0.15
    j, lm = figure({})
    big = mg.build(j, lm, mg.View(width=1200, height=1800), mg.MannequinStyle.coach(floor=False))
    small = mg.build(j, lm, mg.View(width=600, height=900), mg.MannequinStyle.coach(floor=False))
    assert big.vertices.shape[0] > small.vertices.shape[0]  # a tall figure gets rounder ends
