"""The coach / studio figure as shaded, depth-sorted 2D triangles (pure NumPy, no Qt, no 3D module).

Input is the canonical skeleton in the body frame B (``posekiosk.kinematics.fk.grounded_joints``: joints ``[24, 3]`` and
landmarks ``[32, 3]``, metres, +X = the figure's left, +Y up, +Z forward, feet on the floor). The figure is a friendly,
generic, sporty cartoon character (no real person, no brand) built from four kinds of solids:

* **lofts** - closed surfaces swept through superelliptic cross-sections: one seamless **torso** from the crotch to
  the base of the neck (hips, waist, ribcage and chest flow into each other; its stations ride on blended pelvis /
  spine / chest frames, so side bends, twists and folds curve it smoothly), the **head** (chin, jaw, cheeks, cranium;
  drawn a little larger than the skeleton's head), a rounded **hair cap** (an *open* loft whose rim is the hairline:
  high on the forehead, over the tops of the ears, low at the nape), mitten **hands** and sneaker **feet** with a
  flat sole and a raised instep. They are tessellated as true 3D meshes with back faces culled and thin alpha *fins*
  along the silhouette edges (and along the hair's rim) for antialiasing, so they look right from any direction (a
  forward fold seen head-on, the studio's top view);
* **tapered capsules** for the limbs, the neck, the thumbs, a button nose and a small tuft of hair: a cylinder-shaded
  strip between the outer tangents of the two end circles, split into pieces along its length, plus sphere-shaded
  caps. Caps at internal joints sort *behind* the neighbouring limb: a straight elbow or knee shows no seam at all and
  a bent one fills the outer wedge like a real joint. **Clothing** on the limbs - the T-shirt's short sleeves, the
  legs of the shorts, the socks - are slightly larger capsules that sort right after the piece of the limb they are
  worn over and have open (flat) hems, so the hems stay crisp from every side;
* small **ellipsoids** for the ears and flat **face decals** lying on the head's surface: eyes (white, iris, pupil,
  two highlights and a soft lid line), brows, an open smile and rosy cheeks. Decals are drawn over the head while
  they face the viewer and fade out as they turn toward its outline; their detail follows the on-screen size (tiny
  figures keep two dark eyes, quiz cards the eyes, brows and smile);
* a soft **light pool** and **contact shadows** on the floor, an optional perspective **floor grid** and **camera
  marker**;
* optional **highlight glow** (halo behind the part + warm emissive rim, pulse via ``highlight_strength``) for the
  muscles an exercise stretches; optional **joint handles** for the Pose Studio.

**Colour follows the body parts.** Every vertex carries a static *material*: a colour region (skin, hair, the
T-shirt - a cyan-to-violet gradient up the torso and cyan sleeves -, deep-indigo shorts and collar, lime socks, white
sneakers with pink soles, eye white, iris, ...) paired with the body part it belongs to, which decides the highlight
glow and the optional side tint. Regions change along a part at the garment's edge: the sleeve hem on the upper arm,
the shirt's hem over the shorts' waistband, the sock line above the shoe.

Shading is Gouraud: a soft key light, fill light, hemispheric ambient, a little specular (strongest on the hair and
sneakers) and two rim lights - the accent colour on one side, pink on the other - that lift the silhouette off a dark
background; evaluated per vertex from view-space normals (analytic for capsules and ellipsoids, from the loft grid for
lofts, from the head's surface for decals). Primitives are sorted back to front (painter's algorithm); capsules and the
torso are split into pieces so crossing limbs sort correctly.

Output vertices use the ``QSGGeometry::ColoredPoint2D`` layout of :mod:`.stroke_geo` (item coordinates, y down).

Conventions
-----------
``View.yaw_deg = 0`` looks at the figure's front (camera on the figure's +Z side), ``yaw = 90`` looks at its left side.
``pitch_deg > 0`` raises the camera so it looks down. Without ``mirrored`` the figure's left appears on the screen's
right (as when facing a person); ``mirrored`` flips the picture horizontally (mirror image, like the visitor's video).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from functools import lru_cache

import numpy as np

from ...core.skeleton_def import JOINT_INDEX, LANDMARK_INDEX, NUM_JOINTS
from . import stroke_geo as sg

_J = JOINT_INDEX
_L = LANDMARK_INDEX
_EPS = 1e-9


# ============================================================================================================== camera
@dataclass(slots=True)
class View:
    """Orbit camera looking at the figure. Lengths are body-frame metres of a unit-stature figure times ``stature``."""

    width: float = 400.0  #: item width (px or canvas units)
    height: float = 800.0  #: item height
    yaw_deg: float = 0.0
    pitch_deg: float = 6.0
    zoom: float = 1.0
    orthographic: bool = False
    mirrored: bool = False
    fov_deg: float = 26.0  #: vertical field of view for the perspective camera
    stature: float = 1.0  #: body height the framing is designed for
    target: tuple[float, float, float] = (0.0, 0.53, 0.0)  #: look-at point in units of stature
    frame: tuple[float, float] = (1.0, 1.16)  #: (width, height) in units of stature visible at zoom 1
    pan: tuple[float, float] = (0.0, 0.0)  #: screen offset of the look-at point (item units, y down)


@dataclass(slots=True, frozen=True)
class Camera:
    """Resolved camera: body-frame eye position and axes, plus the screen mapping."""

    eye: np.ndarray  #: float64[3]
    rot: np.ndarray  #: float64[3, 3] rows = right, up, forward (into the scene)
    focal: float  #: perspective: pixels per unit at depth 1; orthographic: pixels per unit
    orthographic: bool
    cx: float
    cy: float
    mirrored: bool
    target_depth: float
    scale: float  #: pixels per unit at the look-at point


def camera(view: View) -> Camera:
    """Resolve a :class:`View` into a :class:`Camera`."""
    s = float(view.stature)
    yaw = math.radians(view.yaw_deg)
    pitch = math.radians(max(min(view.pitch_deg, 89.0), -89.0))
    target = np.asarray(view.target, dtype=np.float64) * s
    back = np.array([math.sin(yaw) * math.cos(pitch), math.sin(pitch), math.cos(yaw) * math.cos(pitch)])
    half_fov = math.radians(max(min(view.fov_deg, 120.0), 1.0)) * 0.5
    dist = 0.5 * view.frame[1] * s / math.tan(half_fov) + 0.25 * s
    eye = target + dist * back
    fwd = -back
    right = _cross(fwd, np.array([0.0, 1.0, 0.0]))
    nr = np.linalg.norm(right)
    right = right / nr if nr > 1e-9 else np.array([1.0, 0.0, 0.0])
    up = _cross(right, fwd)
    scale = min(view.width / (view.frame[0] * s), view.height / (view.frame[1] * s)) * max(view.zoom, 1e-3)
    focal = scale if view.orthographic else scale * dist
    cx = 0.5 * view.width + view.pan[0]
    cy = 0.5 * view.height + view.pan[1]
    return Camera(eye, np.stack((right, up, fwd)), float(focal), bool(view.orthographic), cx, cy, bool(view.mirrored),
                  float(dist), float(scale))


def to_view(points_b: np.ndarray, cam: Camera) -> np.ndarray:
    """Body-frame points ``[..., 3]`` -> camera coordinates ``[..., 3]`` (x right, y up, z depth into the scene)."""
    p = np.asarray(points_b, dtype=np.float64) - cam.eye
    return (p @ cam.rot.T).astype(np.float32)


def _plane(pc: np.ndarray, cam: Camera) -> tuple[np.ndarray, np.ndarray]:
    """Camera coordinates -> view-plane coordinates (pixels from the screen centre, y up) and per-point scale."""
    if cam.orthographic:
        k = np.full(pc.shape[:-1], cam.focal, dtype=np.float32)
    else:
        k = (cam.focal / np.maximum(pc[..., 2], 1e-4)).astype(np.float32)
    return (pc[..., :2] * k[..., None]).astype(np.float32), k


def _to_item(xy_plane: np.ndarray, cam: Camera) -> np.ndarray:
    out = np.empty(xy_plane.shape, dtype=np.float32)
    out[..., 0] = cam.cx - xy_plane[..., 0] if cam.mirrored else cam.cx + xy_plane[..., 0]
    out[..., 1] = cam.cy - xy_plane[..., 1]
    return out


def project(points_b: np.ndarray, view: View | Camera) -> tuple[np.ndarray, np.ndarray]:
    """Project body-frame points ``[..., 3]`` to item coordinates.

    Returns ``(xy [..., 2] item units with y down, depth [...] along the viewing direction)``. Points behind a
    perspective camera have ``depth <= 0`` and meaningless ``xy``.
    """
    cam = view if isinstance(view, Camera) else camera(view)
    pc = to_view(points_b, cam)
    xy, _ = _plane(pc, cam)
    return _to_item(xy, cam), pc[..., 2]


def ray(xy: tuple[float, float] | np.ndarray, view: View | Camera) -> tuple[np.ndarray, np.ndarray]:
    """Ray through an item-coordinate pointer position, in the body frame: ``(origin [3], unit direction [3])``."""
    cam = view if isinstance(view, Camera) else camera(view)
    x = float(xy[0]) - cam.cx
    if cam.mirrored:
        x = -x
    y = cam.cy - float(xy[1])
    right, up, fwd = cam.rot
    if cam.orthographic:
        origin = cam.eye + right * (x / cam.focal) + up * (y / cam.focal)
        return origin.astype(np.float32), fwd.astype(np.float32)
    d = right * (x / cam.focal) + up * (y / cam.focal) + fwd
    d = d / np.linalg.norm(d)
    return cam.eye.astype(np.float32), d.astype(np.float32)


def pick(
    xy_pointer: tuple[float, float] | np.ndarray,
    joints_xy: np.ndarray,
    radii: np.ndarray | float,
    depth: np.ndarray | None = None,
) -> int:
    """Index of the handle under the pointer, or -1.

    A handle is hit when the pointer lies within its radius (item units). Among several hits the front-most one wins
    (smallest ``depth``) when depths are given, otherwise the nearest. Non-finite handle positions never hit.
    """
    pts = np.asarray(joints_xy, dtype=np.float32).reshape(-1, 2)
    if pts.shape[0] == 0:
        return -1
    p = np.asarray(xy_pointer, dtype=np.float32).reshape(2)
    dist = np.sqrt(((pts - p) ** 2).sum(axis=1))
    r = np.broadcast_to(np.asarray(radii, dtype=np.float32), dist.shape)
    hit = np.isfinite(dist) & (dist <= r)
    if not np.any(hit):
        return -1
    cand = np.flatnonzero(hit)
    if depth is not None:
        d = np.asarray(depth, dtype=np.float32).reshape(-1)[cand]
        d = np.where(np.isfinite(d), d, np.inf)
        cand = cand[d <= d.min() + 1e-6]
    return int(cand[np.argmin(dist[cand])])


# ============================================================================================================ the body
# Frames derived from joint positions (exact for the rigid canonical skeleton): 0 = identity (no local offset),
# 1 = pelvis, 2 = spine (X blended from pelvis and chest; the lumbar joint has a single child), 3 = chest, 4 = head.
_F_NONE, _F_PELVIS, _F_SPINE, _F_CHEST, _F_HEAD = range(5)
_FRAME_ORIGIN = ("pelvis", "pelvis", "spine", "chest", "head")

# An end point: joint i0 (lerp toward joint i1 by t) + frame-local offset (unit stature).
_P = tuple[str, str, float, int, tuple[float, float, float]]

#: The head - with its hair, face, ears and nose - is drawn this much larger than the skeleton's head (about the head
#: joint): a slightly big head reads friendlier and keeps the face legible on small figures.
_HEAD_SCALE = 1.10


def _jp(name: str) -> _P:
    return (name, name, 0.0, _F_NONE, (0.0, 0.0, 0.0))


def _fp(frame: int, local: tuple[float, float, float]) -> _P:
    o = _FRAME_ORIGIN[frame]
    return (o, o, 0.0, frame, local)


def _hp(local: tuple[float, float, float]) -> _P:
    """A point of the (enlarged) head, given in skeleton-head units."""
    return _fp(_F_HEAD, (local[0] * _HEAD_SCALE, local[1] * _HEAD_SCALE, local[2] * _HEAD_SCALE))


def _lerp(a: str, b: str, t: float) -> _P:
    return (a, b, t, _F_NONE, (0.0, 0.0, 0.0))


# ------------------------------------------------------------------------------------------------------------ parts
#: Body parts: identity of every primitive for the highlight (by name or by its tags, the canonical segment names it
#: represents) and the side tint. Names and order are part of the API (``highlight_mask`` returns one flag per part).
_PART_DEFS: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("neck", ("neck",), "c"),
    *(p for s in "lr" for p in (
        # The shoulder is the T-shirt's sleeve now (shoulder round + top of the upper arm): it glows with both.
        (f"{s}_shoulder", ("shoulder_line", f"{s}_upper_arm"), s),
        (f"{s}_upper_arm", (f"{s}_upper_arm",), s),
        (f"{s}_forearm", (f"{s}_forearm",), s),
        (f"{s}_thigh", (f"{s}_thigh",), s),
        (f"{s}_hip", ("pelvis_line",), s),
        (f"{s}_shin", (f"{s}_shin",), s),
    )),
    ("nose", ("face",), "c"),
    ("l_thumb", ("l_hand",), "l"), ("r_thumb", ("r_hand",), "r"),
    ("pelvis", ("pelvis_line",), "c"), ("abdomen", ("trunk",), "c"), ("chest", ("trunk", "shoulder_line"), "c"),
    ("head", ("face", "ear_line"), "c"), ("l_hand", ("l_hand",), "l"), ("r_hand", ("r_hand",), "r"),
    ("l_foot", ("l_foot", "l_instep"), "l"), ("r_foot", ("r_foot", "r_instep"), "r"),
    ("l_eye", (), "c"), ("r_eye", (), "c"), ("l_ear", ("ear_line",), "c"), ("r_ear", ("ear_line",), "c"),
    # Torso transitions (half of each region they join; never selected by name).
    ("pelvis_abdomen", (), "c"), ("abdomen_chest", (), "c"),
)
PART_NAMES: tuple[str, ...] = tuple(p[0] for p in _PART_DEFS)
PART_INDEX: dict[str, int] = {n: i for i, n in enumerate(PART_NAMES)}
_PART_TAGS: tuple[tuple[str, ...], ...] = tuple(p[1] for p in _PART_DEFS)
_PART_SIDE = np.array([p[2] for p in _PART_DEFS])
_LOFT_PARTS: tuple[str, ...] = ("pelvis", "abdomen", "chest", "head", "l_hand", "r_hand", "l_foot", "r_foot")
#: Torso transition parts: their highlight is the mean of the two regions they join.
_TRANSITIONS: dict[str, tuple[str, str]] = {"pelvis_abdomen": ("pelvis", "abdomen"),
                                             "abdomen_chest": ("abdomen", "chest")}
_TRANSITION_ROWS = np.array([[PART_INDEX[t], PART_INDEX[a], PART_INDEX[b]] for t, (a, b) in _TRANSITIONS.items()],
                            dtype=np.intp)
_FACE_PARTS = np.array([PART_INDEX[n] for n in ("nose", "l_eye", "r_eye")], dtype=np.intp)

# ---------------------------------------------------------------------------------------------------------- lofts
#: Torso stations: rest height (unit stature), half-width, front depth, back depth, forward offset of the centre.
#: Hips (glutes behind), a gentle waist, the ribcage widening to the chest, then the trapezius slope up to the neck.
#: The first and last stations have zero size: the surface is closed (the neck and the thighs hide the tips). The two
#: stations at 0.575 / 0.579 are the shorts' waistband and the T-shirt's hem, which stands a little proud of it.
_TORSO_ST = np.array([
    (0.450, 0.000, 0.000, 0.000, -0.002),
    (0.459, 0.036, 0.028, 0.034, -0.002),
    (0.474, 0.056, 0.042, 0.050, -0.004),
    (0.497, 0.072, 0.052, 0.060, -0.006),
    (0.528, 0.082, 0.058, 0.065, -0.007),
    (0.563, 0.083, 0.057, 0.061, -0.006),
    (0.575, 0.0820, 0.0563, 0.0589, -0.0053),
    (0.579, 0.0842, 0.0577, 0.0601, -0.0050),
    (0.598, 0.081, 0.0555, 0.0558, -0.004),
    (0.632, 0.077, 0.054, 0.051, -0.001),
    (0.666, 0.079, 0.057, 0.052, 0.002),
    (0.702, 0.083, 0.061, 0.054, 0.004),
    (0.739, 0.086, 0.064, 0.056, 0.005),
    (0.772, 0.090, 0.061, 0.056, 0.004),
    (0.800, 0.098, 0.052, 0.054, 0.000),
    (0.822, 0.096, 0.042, 0.050, -0.004),
    (0.840, 0.070, 0.034, 0.043, -0.006),
    (0.854, 0.040, 0.027, 0.032, -0.006),
    (0.862, 0.000, 0.000, 0.000, -0.006),
], dtype=np.float32)
#: Garment of each torso station: the shorts below the shirt's hem, the T-shirt, its collar around the neck.
_TORSO_KIND = tuple("shorts" if h < 0.577 else ("collar" if h >= 0.850 else "shirt") for h in _TORSO_ST[:, 0])
#: The T-shirt shades from ``MannequinStyle.torso`` at the hem to ``shirt_top`` over the chest (smoothstep in height).
_SHIRT_RAMP = (0.585, 0.800)
#: Rest height of the frame origins the torso stations blend between (pelvis, spine, chest joints).
_TORSO_REST_Y = np.array([0.530, 0.600, 0.700], dtype=np.float32)
#: Head stations in the head frame (origin at the head joint, Y toward the crown, Z forward): height, half-width,
#: front depth, back depth, forward offset; skeleton-head units (the drawn head is ``_HEAD_SCALE`` larger). Chin and
#: jaw sit forward, the cranium is round and a little generous.
_HEAD_ST = np.array([
    (-0.024, 0.000, 0.000, 0.000, 0.034),
    (-0.020, 0.020, 0.013, 0.016, 0.034),
    (-0.010, 0.035, 0.022, 0.032, 0.029),
    (0.006, 0.045, 0.034, 0.046, 0.019),
    (0.026, 0.051, 0.046, 0.056, 0.011),
    (0.048, 0.054, 0.050, 0.063, 0.005),
    (0.070, 0.055, 0.047, 0.064, 0.001),
    (0.090, 0.050, 0.040, 0.058, -0.003),
    (0.104, 0.039, 0.029, 0.045, -0.006),
    (0.113, 0.022, 0.016, 0.026, -0.008),
    (0.117, 0.000, 0.000, 0.000, -0.008),
], dtype=np.float32)
#: Hair cap stations (head frame, skeleton-head units): each cross-section is a tilted ellipse through a point on the
#: front profile (y, z) and one on the back profile, with a half-width. The first one is the open rim - the hairline:
#: on the forehead, over the tops of the ears and down at the nape; the cap stands a little proud of the cranium and
#: rises above it for a soft, rounded volume; the last one closes it at the crown.
_HAIR_FB = (
    ((0.0805, 0.0475), (0.0150, -0.0445), 0.0600),
    ((0.0915, 0.0478), (0.0420, -0.0690), 0.0640),
    ((0.1050, 0.0400), (0.0730, -0.0765), 0.0655),
    ((0.1190, 0.0255), (0.1020, -0.0680), 0.0600),
    ((0.1295, 0.0085), (0.1210, -0.0480), 0.0470),
    ((0.1345, -0.0045), (0.1320, -0.0260), 0.0250),
    ((0.1360, -0.0150), (0.1360, -0.0150), 0.0000),
)


def _hair_stations() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(centre [n, 3] head-local, unit depth axis [n, 3] head-local, dims [n, 3]) of the hair stations, scaled."""
    f = np.array([fb[0] for fb in _HAIR_FB], dtype=np.float64)
    b = np.array([fb[1] for fb in _HAIR_FB], dtype=np.float64)
    a = np.array([fb[2] for fb in _HAIR_FB], dtype=np.float64)
    mid = 0.5 * (f + b)
    d = f - b
    half = 0.5 * np.sqrt((d * d).sum(axis=1))
    # Depth axis in the tilted plane (pointing to the front point); the closing tip keeps the previous one's tilt.
    zdir = np.zeros((len(a), 3))
    ok = half > 1e-9
    zdir[ok, 1:] = d[ok] / (2.0 * half[ok, None])
    for i in range(1, len(a)):
        if not ok[i]:
            zdir[i] = zdir[i - 1]
    centre = np.stack((np.zeros(len(a)), mid[:, 0], mid[:, 1]), axis=1) * _HEAD_SCALE
    dims = np.stack((a, half, half), axis=1) * _HEAD_SCALE
    return centre.astype(np.float32), zdir.astype(np.float32), dims.astype(np.float32)


_HAIR_LOCAL, _HAIR_ZDIR, _HAIR_DIMS = _hair_stations()
_N_HAIR = len(_HAIR_FB)
#: Hand stations along wrist -> hand tip (fraction of that length): half-width, palm-side depth, back depth,
#: offset toward the palm. A mitten: wide palm, slimmer fingers, a rounded tip (the thumb is a capsule).
_HAND_ST = np.array([
    (-0.07, 0.000, 0.000, 0.000, 0.000),
    (0.02, 0.0180, 0.0120, 0.0120, 0.000),
    (0.16, 0.0225, 0.0130, 0.0130, 0.000),
    (0.36, 0.0265, 0.0140, 0.0120, 0.001),
    (0.54, 0.0265, 0.0120, 0.0100, 0.001),
    (0.76, 0.0225, 0.0100, 0.0082, 0.0015),
    (0.93, 0.0158, 0.0074, 0.0064, 0.002),
    (1.00, 0.000, 0.000, 0.000, 0.002),
], dtype=np.float32)
#: Sneaker stations along heel -> toes (fraction of that length): half-width, height above / depth below the centre,
#: centre height above the sole plane. Flat sole, raised instep under the ankle, a rounded toe box.
_FOOT_ST = np.array([
    (-0.07, 0.000, 0.000, 0.000, 0.0185),
    (0.00, 0.0195, 0.0175, 0.0160, 0.0160),
    (0.10, 0.0255, 0.0260, 0.0185, 0.0190),
    (0.28, 0.0275, 0.0345, 0.0215, 0.0220),
    (0.50, 0.0305, 0.0265, 0.0180, 0.0182),
    (0.70, 0.0330, 0.0185, 0.0150, 0.0152),
    (0.88, 0.0310, 0.0145, 0.0120, 0.0122),
    (1.00, 0.0225, 0.0110, 0.0098, 0.0100),
    (1.06, 0.000, 0.000, 0.000, 0.0096),
], dtype=np.float32)
#: Ring samples of a sneaker below this sine of their angle (toward the sole plane) are the sole.
_SOLE_SIN = -0.30


@dataclass(frozen=True, slots=True)
class _LoftDef:
    name: str
    n: int  #: stations
    exponent: float  #: superellipse exponent of the cross-sections (2 = ellipse, larger = boxier)
    parts: tuple[str, ...]  #: part name per station (highlight)
    regions: tuple[str, ...]  #: colour region per station
    pieces: tuple[int, ...]  #: first band of each depth-sort piece
    bias: tuple[float, ...]  #: per piece: its key moves toward the viewer by this share of its extent along the view
    open_start: bool = False  #: the first station is an open rim (no closing tip; antialiasing fins along it)
    sole: bool = False  #: the lower part of every ring is the sole (sneakers)


def _torso_part(h: float) -> str:
    """Torso region of a station; the stations between two regions get a transition part (half of each), so a
    highlight on one region fades over a band instead of ending in a hard line."""
    if h < 0.580:
        return "pelvis"
    if h < 0.615:
        return "pelvis_abdomen"
    if h < 0.650:
        return "abdomen"
    return "abdomen_chest" if h < 0.685 else "chest"


_LOFTS: tuple[_LoftDef, ...] = (
    # Torso pieces: the hips cover the tops of the thighs; the chest lets arms hanging at the sides pass in front of
    # it (as they do on a person seen from the front); the shoulder yoke covers the base of the neck.
    _LoftDef("torso", len(_TORSO_ST), 2.3, tuple(_torso_part(float(h)) for h in _TORSO_ST[:, 0]),
             tuple(f"torso{i}" for i in range(len(_TORSO_ST))), (0, 4, 10, 15), (0.6, -0.1, -0.3, 0.35)),
    _LoftDef("head", len(_HEAD_ST), 2.0, ("head",) * len(_HEAD_ST), ("skin",) * len(_HEAD_ST), (0,), (0.9,)),
    # The hair cap sorts just in front of the head (``_K_HAIR``): its own key is never used.
    _LoftDef("hair", _N_HAIR, 2.0, ("head",) * _N_HAIR, ("hair",) * _N_HAIR, (0,), (0.9,), open_start=True),
    _LoftDef("l_hand", len(_HAND_ST), 2.6, ("l_hand",) * len(_HAND_ST), ("skin",) * len(_HAND_ST), (0,), (0.3,)),
    _LoftDef("r_hand", len(_HAND_ST), 2.6, ("r_hand",) * len(_HAND_ST), ("skin",) * len(_HAND_ST), (0,), (0.3,)),
    _LoftDef("l_foot", len(_FOOT_ST), 2.2, ("l_foot",) * len(_FOOT_ST), ("shoe",) * len(_FOOT_ST), (0,), (0.3,),
             sole=True),
    _LoftDef("r_foot", len(_FOOT_ST), 2.2, ("r_foot",) * len(_FOOT_ST), ("shoe",) * len(_FOOT_ST), (0,), (0.3,),
             sole=True),
)

#: Centre of the head in the head frame (the studio's head handle).
_HEAD_CENTRE = (0.0, 0.050, 0.008)

# ------------------------------------------------------------------------------------------------------- materials
#: Colour regions. ``torso<i>`` is the garment colour of torso station ``i`` (shorts, the shirt's gradient, collar).
_REGIONS: tuple[str, ...] = (
    "skin", "hair", "brow", "sleeve", "shorts", "sock", "shoe", "sole", "eye_white", "iris", "pupil", "shine", "lid",
    "mouth", "tongue", "cheek",
) + tuple(f"torso{i}" for i in range(len(_TORSO_ST)))
_REGION_INDEX: dict[str, int] = {n: i for i, n in enumerate(_REGIONS)}
#: Per region: share of the colour that ignores the lighting (eye whites, highlights stay bright), specular scale.
_REGION_LIGHT: dict[str, tuple[float, float]] = {
    "skin": (0.0, 0.45), "hair": (0.0, 1.35), "brow": (0.15, 0.0), "sleeve": (0.0, 0.40), "shorts": (0.0, 0.55),
    "sock": (0.05, 0.25), "shoe": (0.10, 0.80), "sole": (0.0, 0.50), "eye_white": (0.60, 0.0), "iris": (0.20, 0.0),
    "pupil": (0.10, 0.0), "shine": (1.0, 0.0), "lid": (0.20, 0.0), "mouth": (0.25, 0.0), "tongue": (0.20, 0.25),
    "cheek": (0.35, 0.0),
}
_EYE_WHITE = (0.98, 0.98, 1.0)
_PUPIL = (0.07, 0.05, 0.10)
_LID = (0.36, 0.20, 0.17)
_MOUTH = (0.42, 0.11, 0.20)
_TONGUE = (1.0, 0.50, 0.60)
_CHEEK = (1.0, 0.45, 0.55)

#: Materials = (colour region, part) pairs; every vertex carries one (static per primitive). Registered at import.
_COMBOS: dict[tuple[int, int], int] = {}


def _combo(region: str, part: str) -> int:
    key = (_REGION_INDEX[region], PART_INDEX[part])
    return _COMBOS.setdefault(key, len(_COMBOS))


# ---------------------------------------------------------------------------------------------------------- tubes
@dataclass(frozen=True, slots=True)
class _Cap:
    name: str
    a: _P
    b: _P
    ra: float
    rb: float
    part: str  #: body part (highlight, side tint)
    region: str = "skin"  #: colour region
    behind_a: bool = True  #: the round end at A sits inside a neighbouring part (a joint): it sorts behind it
    behind_b: bool = True
    cap_a: bool = True  #: draw the round end at A (an open hem has none)
    cap_b: bool = True
    over: tuple[str, int] | None = None  #: clothing: (tube worn over, its piece under the garment): sorts right after
    halo: bool = True  #: draws the highlight halo of its part


def _limb(side: str) -> list[_Cap]:
    s = side
    sh, el, wr = f"{s}_shoulder", f"{s}_elbow", f"{s}_wrist"
    hip, kn, an = f"{s}_hip", f"{s}_knee", f"{s}_ankle"
    return [
        # T-shirt sleeve: the round of the shoulder (it sorts behind the torso's shoulder yoke, so only the round shows
        # without a seam) down to a flat hem on the upper arm, worn over the arm's first piece.
        _Cap(f"{s}_shoulder", _jp(sh), _lerp(sh, el, 0.42), 0.0415, 0.0370, f"{s}_shoulder", "sleeve", True, True,
             True, False, over=(f"{s}_upper_arm", 0)),
        # Bare arm from inside the sleeve to the elbow (no round end inside the sleeve).
        _Cap(f"{s}_upper_arm", _lerp(sh, el, 0.38), _jp(el), 0.0320, 0.0275, f"{s}_upper_arm", cap_a=False),
        _Cap(f"{s}_forearm", _jp(el), _jp(wr), 0.0285, 0.0200, f"{s}_forearm"),
        # Bare thigh from inside the shorts to the knee.
        _Cap(f"{s}_thigh", _lerp(hip, kn, 0.36), _jp(kn), 0.0525, 0.0395, f"{s}_thigh", cap_a=False),
        # Hip joint: a ball at the hip (in the shorts' colour); it sorts behind the thigh and the pelvis, so only its
        # round shows at the side.
        _Cap(f"{s}_hip", _jp(hip), _lerp(hip, kn, 0.06), 0.056, 0.054, f"{s}_hip", "shorts"),
        # Bare shin from the knee into the sock.
        _Cap(f"{s}_shin", _jp(kn), _lerp(kn, an, 0.84), 0.0395, 0.0265, f"{s}_shin", cap_b=False),
    ]


def _clothes(side: str) -> list[_Cap]:
    s = side
    hip, kn, an = f"{s}_hip", f"{s}_knee", f"{s}_ankle"
    return [
        # A leg of the shorts: from inside the hips to a flat hem above the knee, over the thigh's first piece.
        _Cap(f"{s}_shorts", _lerp(hip, "pelvis", 0.08), _lerp(hip, kn, 0.42), 0.0640, 0.0585, f"{s}_thigh", "shorts",
             True, True, False, False, over=(f"{s}_thigh", 0)),
        # Sock: a flat cuff above the ankle, into the sneaker; over the shin's last piece.
        _Cap(f"{s}_sock", _lerp(kn, an, 0.80), _jp(an), 0.0300, 0.0272, f"{s}_shin", "sock", True, True, False, True,
             over=(f"{s}_shin", 2)),
    ]


#: Capsules from the tables. The first 14 (and the two thumbs after them) keep the order of ``PART_NAMES``: tube
#: ``i < 16`` belongs to part ``i``. Clothing and the hair tuft follow.
_CAPS_MAIN: tuple[_Cap, ...] = tuple(
    [_Cap("neck", _fp(_F_CHEST, (0.0, 0.135, -0.010)), _fp(_F_HEAD, (0.0, 0.012, -0.010)), 0.031, 0.029, "neck")]
    + _limb("l") + _limb("r")
    # A small button nose between the eyes and the smile: it gives the profile a face.
    + [_Cap("nose", _hp((0.0, 0.0315, 0.0535)), _hp((0.0, 0.0265, 0.0575)), 0.0052 * _HEAD_SCALE,
            0.0060 * _HEAD_SCALE, "nose", "skin", False, False)]
)
_CAPS_EXTRA: tuple[_Cap, ...] = tuple(
    _clothes("l") + _clothes("r")
    # A little tuft of hair at the front of the crown; it sorts with the hair (``_K_TUFT``) while it faces the viewer.
    + [_Cap("tuft", _hp((0.004, 0.1250, 0.0150)), _hp((0.010, 0.1470, 0.0250)), 0.0098 * _HEAD_SCALE,
            0.0062 * _HEAD_SCALE, "head", "hair", False, False, True, False, halo=False),
       _Cap("tuft_tip", _hp((0.010, 0.1470, 0.0250)), _hp((0.003, 0.1580, 0.0120)), 0.0062 * _HEAD_SCALE,
            0.0022 * _HEAD_SCALE, "head", "hair", False, False, True, True, halo=False)]
)
_TABLE_CAPS = _CAPS_MAIN + _CAPS_EXTRA
_N_MAIN = len(_CAPS_MAIN)
#: Thumbs are capsules too, placed from the hand frames (see ``_hands``).
_THUMBS: tuple[str, ...] = ("l_thumb", "r_thumb")
_THUMB_R = (0.0105, 0.0088)
#: Tube order: main capsules, thumbs, clothing and the tuft.
_TUBE_NAMES: tuple[str, ...] = (tuple(c.name for c in _CAPS_MAIN) + _THUMBS + tuple(c.name for c in _CAPS_EXTRA))
_TUBE_INDEX = {n: i for i, n in enumerate(_TUBE_NAMES)}
_N_TUBES = len(_TUBE_NAMES)
_TUBE_CAPS: tuple[_Cap | None, ...] = _CAPS_MAIN + (None, None) + _CAPS_EXTRA
_NOSE_TUBE = _TUBE_INDEX["nose"]
_TUFT_TUBES = np.array([_TUBE_INDEX["tuft"], _TUBE_INDEX["tuft_tip"]], dtype=np.intp)
_TUBE_PART = np.array([PART_INDEX[c.part] if c else PART_INDEX[n] for c, n in zip(_TUBE_CAPS, _TUBE_NAMES)],
                      dtype=np.intp)
_TUBE_COMBO = np.array([_combo(c.region, c.part) if c else _combo("skin", n) for c, n in zip(_TUBE_CAPS, _TUBE_NAMES)],
                       dtype=np.intp)
_TUBE_HALO = np.array([c.halo if c else True for c in _TUBE_CAPS], dtype=bool)
#: bool[T, 2]: which round ends sort behind their neighbours (joints), and which are drawn at all - per tube, A and B.
_CAP_BEHIND = np.array([(c.behind_a, c.behind_b) if c else (True, False) for c in _TUBE_CAPS], dtype=bool)
_CAP_ON = np.array([(c.cap_a, c.cap_b) if c else (False, True) for c in _TUBE_CAPS], dtype=bool)
#: Clothing: (garment tubes, tubes worn over, piece of that tube under the garment).
_FOLLOW = (
    np.array([i for i, c in enumerate(_TUBE_CAPS) if c and c.over], dtype=np.intp),
    np.array([_TUBE_INDEX[c.over[0]] for c in _TUBE_CAPS if c and c.over], dtype=np.intp),
    np.array([c.over[1] for c in _TUBE_CAPS if c and c.over], dtype=np.intp),
)
#: Sort-key offsets (camera depth units) of the head's details relative to the head's own key: a smaller key is drawn
#: later. Ears, then the face decals, the nose, the hair cap and the tuft go over the head while they face the viewer.
_K_EAR = 1.0e-4
_K_FACE = 1.2e-4
_K_NOSE = 1.5e-4
_K_HAIR = 2.0e-4
_K_TUFT = 2.5e-4
#: The tuft faces the viewer when this head-frame direction does (up and forward).
_TUFT_FACE = np.array([0.0, 0.8, 0.6], dtype=np.float32)
#: Ears: small ellipsoidal bumps on the head (head frame): centre, semi-axes along head X, Y, Z, and the outward
#: direction that decides whether each one faces the viewer. They make head tilts and turns readable.
_OVALS: tuple[tuple[str, tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]], ...] = (
    ("l_ear", (0.0555, 0.0430, -0.0040), (0.0080, 0.0170, 0.0110), (1.0, 0.0, -0.1)),
    ("r_ear", (-0.0555, 0.0430, -0.0040), (0.0080, 0.0170, 0.0110), (-1.0, 0.0, -0.1)),
)
_OVAL_NAMES: tuple[str, ...] = tuple(o[0] for o in _OVALS)
_OVAL_C = np.array([o[1] for o in _OVALS], dtype=np.float32) * np.float32(_HEAD_SCALE)
_OVAL_AX = np.array([o[2] for o in _OVALS], dtype=np.float32) * np.float32(_HEAD_SCALE)
_OVAL_COMBO = np.array([_combo("skin", n) for n in _OVAL_NAMES], dtype=np.intp)
#: Outward directions (head frame) of the nose and the ears, for the facing test.
_DETAIL_FACE = np.array([(0.0, -0.15, 1.0)] + [o[3] for o in _OVALS], dtype=np.float32)
_DETAIL_FACE /= np.linalg.norm(_DETAIL_FACE, axis=1, keepdims=True)
_HEELS = np.array([_L["l_heel"], _L["r_heel"]], dtype=np.intp)
_BIG_TOES = np.array([_L["l_big_toe"], _L["r_big_toe"]], dtype=np.intp)
_SMALL_TOES = np.array([_L["l_small_toe"], _L["r_small_toe"]], dtype=np.intp)


def _loft_tables() -> dict[str, np.ndarray]:
    """Static per-station / per-band / per-piece tables of every loft, concatenated in ``_LOFTS`` order."""
    st_loft, st_part, st_exp, st_combo, st_sole, pieces_of_band, piece_bias, piece_range = [], [], [], [], [], [], [], []
    st_open = []
    start = 0
    piece = 0
    for li, lo in enumerate(_LOFTS):
        st_loft += [li] * lo.n
        st_part += [PART_INDEX[p] for p in lo.parts]
        st_exp += [lo.exponent] * lo.n
        st_combo += [_combo(r, p) for r, p in zip(lo.regions, lo.parts, strict=True)]
        st_sole += [_combo("sole", p) if lo.sole else -1 for p in lo.parts]
        st_open += [lo.open_start] + [False] * (lo.n - 1)
        bounds = list(lo.pieces) + [lo.n - 1]
        band_piece = []
        for pi in range(len(lo.pieces)):
            band_piece += [piece + pi] * (bounds[pi + 1] - bounds[pi])
            piece_bias.append(lo.bias[pi])
            piece_range.append((start + bounds[pi], start + bounds[pi + 1] + 1))  # stations [a, b)
        pieces_of_band += band_piece + [-1]  # the band from this loft's last station to the next loft is invalid
        piece += len(lo.pieces)
        start += lo.n
    n = start
    st_loft_a = np.array(st_loft, dtype=np.intp)
    idx = np.arange(n)
    nxt = np.where((idx + 1 < n) & (st_loft_a[np.minimum(idx + 1, n - 1)] == st_loft_a), idx + 1, idx)
    prv = np.where((idx > 0) & (st_loft_a[np.maximum(idx - 1, 0)] == st_loft_a), idx - 1, idx)
    band_piece = np.array(pieces_of_band[:-1], dtype=np.intp)
    first = np.array([True] + list(st_loft_a[1:] != st_loft_a[:-1]))
    last = np.array(list(st_loft_a[1:] != st_loft_a[:-1]) + [True])
    is_open = np.array(st_open, dtype=bool)
    # Ring edges between two bands are inner edges only when both bands belong to the same loft.
    ring_ok = np.zeros(max(n - 1, 0), dtype=bool)
    ring_ok[1:] = (band_piece[1:] >= 0) & (band_piece[:-1] >= 0)
    return {
        "loft": st_loft_a, "part": np.array(st_part, dtype=np.intp), "exp": np.array(st_exp, dtype=np.float32),
        "combo": np.array(st_combo, dtype=np.intp), "sole": np.array(st_sole, dtype=np.intp),
        "next": nxt.astype(np.intp), "prev": prv.astype(np.intp), "band_piece": band_piece,
        "band_valid": band_piece >= 0, "ring_ok": ring_ok, "tip": (first & ~is_open) | last,
        "open_lo": is_open[:-1].copy(), "tip_in": np.where(first, nxt, prv).astype(np.intp),
        "piece_bias": np.array(piece_bias, dtype=np.float32), "piece_a": np.array([r[0] for r in piece_range]),
        "piece_b": np.array([r[1] for r in piece_range]),
    }


_LT = _loft_tables()
_N_ST = int(_LT["loft"].shape[0])
_N_PIECES = int(_LT["piece_bias"].shape[0])
_TIP_IDX = np.flatnonzero(_LT["tip"])
_TIP_IN = _LT["tip_in"][_TIP_IDX]
_PIECE_LEN = (_LT["piece_b"] - _LT["piece_a"]).astype(np.float64)
_HEAD_PIECE = int(_LT["band_piece"][int(np.flatnonzero(_LT["loft"] == 1)[0])])
_HAIR_PIECE = int(_LT["band_piece"][int(np.flatnonzero(_LT["loft"] == 2)[0])])
_HAS_OPEN = bool(_LT["open_lo"].any())
#: Stations of each loft part (for the highlight glow): part index -> (first, last) station; a torso transition
#: station counts for both regions it joins.
_PART_STATIONS: dict[int, tuple[int, int]] = {}
_OWNERS = {PART_INDEX[t]: (PART_INDEX[a], PART_INDEX[b]) for t, (a, b) in _TRANSITIONS.items()}
for _i, _p in enumerate(_LT["part"]):
    for _q in _OWNERS.get(int(_p), (int(_p),)):
        _lo, _hi = _PART_STATIONS.get(_q, (_i, _i))
        _PART_STATIONS[_q] = (min(_lo, _i), max(_hi, _i))
# Torso: each station blends the pelvis, spine and chest frames by height, so bends curve the surface smoothly.
_TW = np.stack((
    np.clip((0.625 - _TORSO_ST[:, 0]) / 0.050, 0.0, 1.0),
    np.zeros(len(_TORSO_ST)),
    np.clip((_TORSO_ST[:, 0] - 0.665) / 0.050, 0.0, 1.0),
), axis=1).astype(np.float32)
_TW[:, 1] = 1.0 - _TW[:, 0] - _TW[:, 2]
_TORSO_LOCAL = np.zeros((len(_TORSO_ST), 3, 3), dtype=np.float32)  # [station, frame, xyz] offset from each origin
_TORSO_LOCAL[:, :, 1] = _TORSO_ST[:, 0:1] - _TORSO_REST_Y[None, :]
_TORSO_LOCAL[:, :, 2] = _TORSO_ST[:, 4:5]
_TORSO_WL = _TORSO_LOCAL * _TW[:, :, None]
_HEAD_LOCAL = (np.stack((np.zeros(len(_HEAD_ST)), _HEAD_ST[:, 0], _HEAD_ST[:, 4]), axis=1)
               * _HEAD_SCALE).astype(np.float32)
_TORSO_ORIGINS = np.array([_J["pelvis"], _J["spine"], _J["chest"]], dtype=np.intp)
#: Station sizes of every loft (unit stature): half-width, +z depth, -z depth.
_LOFT_DIMS = np.concatenate((_TORSO_ST[:, 1:4], _HEAD_ST[:, 1:4] * _HEAD_SCALE, _HAIR_DIMS, _HAND_ST[:, 1:4],
                             _HAND_ST[:, 1:4], _FOOT_ST[:, 1:4], _FOOT_ST[:, 1:4])).astype(np.float32)
_LOFT_BMAX = np.maximum(_LOFT_DIMS[:, 1], _LOFT_DIMS[:, 2])
#: Row of each station in the per-pose axis table [torso stations..., head, hair stations..., left hand, right hand,
#: left foot, right foot] (the head, hands and feet are rigid: one axis pair each; each hair station is tilted).
_N_TORSO = len(_TORSO_ST)
_AXIS_ROW = np.concatenate((np.arange(_N_TORSO), np.full(len(_HEAD_ST), _N_TORSO),
                            _N_TORSO + 1 + np.arange(_N_HAIR),
                            np.full(len(_HAND_ST), _N_TORSO + 1 + _N_HAIR),
                            np.full(len(_HAND_ST), _N_TORSO + 2 + _N_HAIR),
                            np.full(len(_FOOT_ST), _N_TORSO + 3 + _N_HAIR),
                            np.full(len(_FOOT_ST), _N_TORSO + 4 + _N_HAIR))).astype(np.intp)


def _endpoint_tables(points: list[_P]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    i0 = np.array([_J[p[0]] for p in points], dtype=np.intp)
    i1 = np.array([_J[p[1]] for p in points], dtype=np.intp)
    t = np.array([p[2] for p in points], dtype=np.float32)
    fr = np.array([p[3] for p in points], dtype=np.intp)
    loc = np.array([p[4] for p in points], dtype=np.float32)
    return i0, i1, t, fr, loc


#: Both ends of every table capsule in one table (A ends first, then B ends).
_AB_TAB = _endpoint_tables([c.a for c in _TABLE_CAPS] + [c.b for c in _TABLE_CAPS])
_N_CAPS = len(_TABLE_CAPS)
_RA = np.array([c.ra if c else _THUMB_R[0] for c in _TUBE_CAPS], dtype=np.float32)
_RB = np.array([c.rb if c else _THUMB_R[1] for c in _TUBE_CAPS], dtype=np.float32)

#: Region aliases accepted by ``highlight`` besides canonical segment names and part names.
REGION_ALIASES: dict[str, tuple[str, ...]] = {
    "head": ("face", "ear_line"),
    "shoulders": ("shoulder_line", "l_upper_arm", "r_upper_arm"),
    "arms": ("l_upper_arm", "r_upper_arm", "l_forearm", "r_forearm"),
    "back": ("trunk",),
    "side": ("trunk",),
    "hips": ("pelvis_line", "l_thigh", "r_thigh"),
    "legs": ("l_thigh", "r_thigh", "l_shin", "r_shin"),
    "hamstrings": ("l_thigh", "r_thigh"),
    "quads": ("l_thigh", "r_thigh"),
    "calves": ("l_shin", "r_shin"),
}


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    ln = np.sqrt(np.einsum("...i,...i->...", v, v))
    return v / np.maximum(ln, np.float32(_EPS))[..., None]


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``np.cross`` for ``[..., 3]`` without its per-call overhead (it dominates for tiny arrays)."""
    out = np.empty(np.broadcast_shapes(a.shape, b.shape), dtype=np.float32)
    out[..., 0] = a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1]
    out[..., 1] = a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2]
    out[..., 2] = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    return out


def _frames(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Rotation matrices ``[n, 3, 3]`` (columns X, Y, Z) from approximate X and Y axes ``[n, 3]`` (Y is kept)."""
    y = _unit(y)
    x = _unit(x - (x * y).sum(axis=-1, keepdims=True) * y)
    return np.stack((x, y, _cross(x, y)), axis=-1)


def body_frames(joints: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """``float32[5, 3, 3]`` rotation matrices (columns = local X, Y, Z) of the frames used for solids."""
    j = np.asarray(joints, dtype=np.float32)
    lm = np.asarray(landmarks, dtype=np.float32)
    xs = np.stack((j[_J["l_hip"]] - j[_J["r_hip"]], j[_J["l_clavicle"]] - j[_J["r_clavicle"]],
                   lm[_L["l_ear"]] - lm[_L["r_ear"]]))
    ys = np.stack((j[_J["spine"]] - j[_J["pelvis"]], j[_J["neck"]] - j[_J["chest"]], j[_J["head_top"]] - j[_J["head"]]))
    pel, che, hea = _frames(xs, ys)
    spi = _frames((pel[:, 0] + che[:, 0])[None], (j[_J["chest"]] - j[_J["spine"]])[None])[0]
    out = np.empty((5, 3, 3), dtype=np.float32)
    out[0] = np.eye(3, dtype=np.float32)
    out[1], out[2], out[3], out[4] = pel, spi, che, hea
    return out


def stature_of(joints: np.ndarray) -> float:
    """Stature implied by a canonical skeleton (neck-to-pelvis distance is 0.295 of stature in every pose)."""
    d = float(np.linalg.norm(np.asarray(joints[_J["neck"]]) - np.asarray(joints[_J["pelvis"]])))
    return d / 0.295 if d > 1e-6 else 1.0


def _endpoints(tab: tuple, joints: np.ndarray, frames: np.ndarray, s: float) -> np.ndarray:
    i0, i1, t, fr, loc = tab
    base = joints[i0] * (1.0 - t)[:, None] + joints[i1] * t[:, None]
    return base + (frames[fr] @ (loc * s)[:, :, None])[:, :, 0]


@dataclass(slots=True)
class Solids:
    """The figure as 3D solids (body frame, metres)."""

    tube_a: np.ndarray  #: float32[T, 3] capsule (limbs, clothing, neck, nose, hair tuft, thumbs) start points
    tube_b: np.ndarray  #: float32[T, 3] end points
    tube_ra: np.ndarray  #: float32[T] radii at the start
    tube_rb: np.ndarray  #: float32[T] radii at the end
    loft_centre: np.ndarray  #: float32[S, 3] loft station centres (torso, head, hair, hands, feet)
    loft_x: np.ndarray  #: float32[S, 3] unit axis of the half-width ``loft_a``
    loft_z: np.ndarray  #: float32[S, 3] unit depth axis (``loft_bp`` toward +z, ``loft_bn`` toward -z)
    loft_a: np.ndarray  #: float32[S]
    loft_bp: np.ndarray  #: float32[S]
    loft_bn: np.ndarray  #: float32[S]
    head_frame: np.ndarray  #: float32[3, 3] columns = head X, Y, Z (face details decide where they face from it)
    oval_c: np.ndarray  #: float32[2, 3] centres of the ears
    oval_axes: np.ndarray  #: float32[2, 3, 3] their semi-axis vectors (columns)
    stature: float
    head_origin: np.ndarray = field(default_factory=lambda: np.zeros(3, np.float32))  #: the head joint (face decals)


_HAND_T = _HAND_ST[:, 0]
_HAND_OFF = _HAND_ST[:, 4]
_FOOT_T = _FOOT_ST[:, 0]
_FOOT_UP = _FOOT_ST[:, 4]
_THUMB_SIDE = np.array([[-1.0], [1.0]], dtype=np.float32)  # the thumb is on the left hand's -x, the right hand's +x
_DOWN_HALF = np.array([0.0, -0.5, 0.0], dtype=np.float32)
_WRISTS = np.array([_J["l_wrist"], _J["r_wrist"]], dtype=np.intp)
_TIPS = np.array([_J["l_hand_tip"], _J["r_hand_tip"]], dtype=np.intp)
_ANKLES = np.array([_J["l_ankle"], _J["r_ankle"]], dtype=np.intp)


def _extremities(j: np.ndarray, lm: np.ndarray, chest_x: np.ndarray, s: float) -> tuple[np.ndarray, ...]:
    """Loft frames of the hands and feet (rows: left hand, right hand, left foot, right foot), their station centres
    and the thumb capsules.

    A hand runs from the wrist to the hand tip; its palm faces the body's midline and turns down when the arm reaches
    out sideways (arms hanging: palms in, thumbs forward; T pose: palms down; overhead: palms facing each other).
    A foot runs from the heel to between the toes on the sole plane, its depth axis pointing up toward the ankle.
    """
    o = np.concatenate((j[_WRISTS], lm[_HEELS]))
    axis = np.concatenate((j[_TIPS], 0.5 * (lm[_BIG_TOES] + lm[_SMALL_TOES]))) - o
    length = np.sqrt(np.einsum("ij,ij->i", axis, axis))[:, None]
    u = axis / np.maximum(length, np.float32(1e-6))
    want = np.concatenate((_THUMB_SIDE * chest_x + _DOWN_HALF, j[_ANKLES] - o[2:]))
    n = want - np.einsum("ij,ij->i", want, u)[:, None] * u
    nl = np.sqrt(np.einsum("ij,ij->i", n, n))[:, None]
    n = np.where(nl > 1e-3, n / np.maximum(nl, np.float32(1e-6)), np.array([[0.0, 0.0, 1.0]], np.float32))
    x = _cross(u, n)
    hand_c = (o[:2, None, :] + (_HAND_T[None, :, None] * length[:2, :, None]) * u[:2, None, :]
              + (_HAND_OFF * s)[None, :, None] * n[:2, None, :])
    foot_c = (o[2:, None, :] + (_FOOT_T[None, :, None] * length[2:, :, None]) * u[2:, None, :]
              + (_FOOT_UP * s)[None, :, None] * n[2:, None, :])
    hl, hu, hn = length[:2], u[:2], n[:2] * np.float32(s)
    side = _THUMB_SIDE * np.float32(s) * x[:2]
    base = o[:2] + 0.16 * hl * hu + 0.0155 * side + 0.0060 * hn
    tip = o[:2] + 0.44 * hl * hu + 0.0222 * side + 0.0095 * hn
    return hand_c, foot_c, x, n, base, tip


def solids(joints: np.ndarray, landmarks: np.ndarray) -> Solids:
    """Place every body part for the pose given by grounded ``joints [24, 3]`` and ``landmarks [32, 3]``."""
    j = np.asarray(joints, dtype=np.float32)
    lm = np.asarray(landmarks, dtype=np.float32)
    if j.shape != (NUM_JOINTS, 3):
        raise ValueError(f"joints must be [{NUM_JOINTS}, 3], got {j.shape}")
    s = stature_of(j)
    fr = body_frames(j, lm)
    # Table capsules, with the thumbs (their ends come from the hand frames) after the main ones.
    hand_c, foot_c, ext_x, ext_z, thumb_a, thumb_b = _extremities(j, lm, fr[_F_CHEST][:, 0], s)
    ab = _endpoints(_AB_TAB, j, fr, s)
    a_tab, b_tab = ab[:_N_CAPS], ab[_N_CAPS:]
    tube_a = np.concatenate((a_tab[:_N_MAIN], thumb_a, a_tab[_N_MAIN:]))
    tube_b = np.concatenate((b_tab[:_N_MAIN], thumb_b, b_tab[_N_MAIN:]))
    # Torso: every station blends the pelvis, spine and chest frames.
    r3 = fr[1:4]  # pelvis, spine, chest
    torso_c = _TW @ j[_TORSO_ORIGINS] + np.einsum("fij,sfj->si", r3, _TORSO_WL * s)
    tx = _TW @ r3[:, :, 0]
    tz = _unit(_cross(tx, _TW @ r3[:, :, 1]))
    # Head and hair: rigid in the head frame. Hands and feet: rigid along their own axes.
    hf = fr[_F_HEAD]
    head_o = j[_J["head"]]
    head_c = head_o + (_HEAD_LOCAL * s) @ hf.T
    hair_c = head_o + (_HAIR_LOCAL * s) @ hf.T
    hair_z = _HAIR_ZDIR @ hf.T
    centre = np.concatenate((torso_c, head_c, hair_c, hand_c.reshape(-1, 3), foot_c.reshape(-1, 3)))
    hx = hf[:, 0][None]
    xs = np.concatenate((_unit(tx), hx, np.broadcast_to(hx, (_N_HAIR, 3)), ext_x))[_AXIS_ROW]
    zs = np.concatenate((tz, hf[:, 2][None], hair_z, ext_z))[_AXIS_ROW]
    dims = _LOFT_DIMS * np.float32(s)
    return Solids(
        tube_a.astype(np.float32), tube_b.astype(np.float32), _RA * np.float32(s), _RB * np.float32(s),
        centre.astype(np.float32), xs.astype(np.float32), zs.astype(np.float32),
        np.ascontiguousarray(dims[:, 0]), np.ascontiguousarray(dims[:, 1]), np.ascontiguousarray(dims[:, 2]),
        hf, (head_o + (_OVAL_C * s) @ hf.T).astype(np.float32), hf[None, :, :] * (_OVAL_AX * s)[:, None, :], s,
        head_o.astype(np.float32),
    )


def highlight_mask(names: list[str] | tuple[str, ...] | set[str] | frozenset[str]) -> np.ndarray:
    """``bool[len(PART_NAMES)]`` from segment names, part names or region aliases (see ``REGION_ALIASES``)."""
    want: set[str] = set()
    for n in names:
        want.add(n)
        want.update(REGION_ALIASES.get(n, ()))
    mask = np.zeros(len(PART_NAMES), dtype=bool)
    for i, part in enumerate(PART_NAMES):
        if part in want or any(t in want for t in _PART_TAGS[i]):
            mask[i] = True
    return mask


# ========================================================================================================= the face
@dataclass(frozen=True, slots=True)
class _Decal:
    """A flat shape lying on the head's front surface (skeleton-head units, head frame)."""

    region: str
    part: str
    centre: tuple[float, float]  #: head-frame x, y; z follows the surface
    radii: tuple[float, float]
    angle: float = 0.0  #: degrees, turning +x toward +y
    alpha: float = 1.0
    shape: str = "disc"  #: "disc" | "soft" (alpha falls to 0 at the rim: blush) | "smile" (flat top, round bottom)
    tiers: tuple[int, ...] = (1, 2)  #: levels of detail it is drawn at (0 tiny, 1 small, 2 full)


def _face_decals() -> tuple[_Decal, ...]:
    """Cheeks, eyes (lid line, white, iris, pupil, highlights), brows and an open smile, in drawing order.

    The highlights sit toward the figure's left: up and to the screen's left in the mirrored view the kiosk shows,
    where the key light comes from (a fixed head-frame place keeps the mirrored picture an exact reflection)."""
    out: list[_Decal] = []
    for sx in (1.0, -1.0):
        out.append(_Decal("cheek", "head", (sx * 0.0335, 0.0222), (0.0100, 0.0064), 0.0, 0.40, "soft", (2,)))
    for side, sx in (("l", 1.0), ("r", -1.0)):
        e = f"{side}_eye"
        ex, ey = sx * 0.0205, 0.0410
        px, py = ex - sx * 0.0006, ey - 0.0013  # iris and pupil: a touch toward the nose and down (looking at you)
        out += [
            _Decal("pupil", e, (ex, ey - 0.0006), (0.0080, 0.0100), tiers=(0,)),
            _Decal("lid", e, (ex, ey + 0.0004), (0.0112, 0.0141), alpha=0.50, tiers=(2,)),
            _Decal("eye_white", e, (ex, ey), (0.0097, 0.0126)),
            _Decal("iris", e, (px, py), (0.0074, 0.0088), tiers=(2,)),
            _Decal("pupil", e, (px, py), (0.0073, 0.0087), tiers=(1,)),
            _Decal("pupil", e, (px, py - 0.0003), (0.0042, 0.0050), tiers=(2,)),
            _Decal("shine", e, (px + 0.0027, py + 0.0032), (0.0024, 0.0024)),
            _Decal("shine", e, (px - 0.0024, py - 0.0040), (0.0011, 0.0011), alpha=0.85, tiers=(2,)),
            # Brow: a short soft bar, its outer end a little lower.
            _Decal("brow", e, (sx * 0.0215, 0.0603), (0.0086, 0.0021), angle=-sx * 8.0),
        ]
    out += [
        _Decal("mouth", "head", (0.0, 0.0170), (0.0104, 0.0080), shape="smile"),
        _Decal("tongue", "head", (0.0, 0.0170 - 0.0080 * 0.70), (0.0050, 0.0020), tiers=(2,)),
    ]
    return tuple(out)


_DECALS = _face_decals()
_DECAL_COMBO = tuple(_combo(d.region, d.part) for d in _DECALS)
#: The face decals' tiers by device pixels per stature (below the first: tiny; below the second: small).
_FACE_TIER_PX = (300.0, 650.0)
#: Decals fade from fully drawn to gone as their normal turns from this cosine toward the viewer to the next one.
_FACE_FADE = (0.20, 0.04)

# All materials exist now: freeze the table rows.
_N_COMBOS = len(_COMBOS)
_COMBO_REGION = np.array([k[0] for k in _COMBOS], dtype=np.intp)
_COMBO_PART = np.array([k[1] for k in _COMBOS], dtype=np.intp)
_COMBO_FACE = np.isin(_COMBO_PART, _FACE_PARTS)
_COMBO_SIDE = _PART_SIDE[_COMBO_PART]
_REGION_UNLIT_SPEC = np.array([_REGION_LIGHT.get(r, (0.0, 0.40)) for r in _REGIONS], dtype=np.float32)


def _head_front(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Front surface of the head loft (skeleton-head units): z and the unit normal at head-frame (x, y)."""
    h = _HEAD_ST[:, 0].astype(np.float64)

    def z_of(xv: np.ndarray, yv: np.ndarray) -> np.ndarray:
        a = np.interp(yv, h, _HEAD_ST[:, 1])
        bp = np.interp(yv, h, _HEAD_ST[:, 2])
        off = np.interp(yv, h, _HEAD_ST[:, 4])
        u = np.clip(np.abs(xv) / np.maximum(a, 1e-6), 0.0, 0.985)
        return off + bp * np.sqrt(1.0 - u * u)

    e = 2e-4
    z = z_of(x, y)
    dzdx = (z_of(x + e, y) - z_of(x - e, y)) / (2 * e)
    dzdy = (z_of(x, y + e) - z_of(x, y - e)) / (2 * e)
    n = np.stack((-dzdx, -dzdy, np.ones_like(z)), axis=-1)
    return z, n / np.linalg.norm(n, axis=-1, keepdims=True)


@dataclass(frozen=True, slots=True)
class _DecalTab:
    pos: np.ndarray  #: float32[D, V, 3] head-frame points (unit stature, enlarged head)
    nrm: np.ndarray  #: float32[D, V, 3] head-frame normals
    alpha: np.ndarray  #: float32[D, V]
    combo: np.ndarray  #: intp[D, V]
    fsign: np.ndarray  #: float32[D, V] screen-space push along the outline (in feathers): -0.5 rim, +0.5 fringe
    cpos: np.ndarray  #: float32[D, 3] centre of each decal
    cnrm: np.ndarray  #: float32[D, 3] its normal (the facing test)
    tris: np.ndarray  #: intp[T] triangles of one decal


@lru_cache(maxsize=8)
def _decal_table(tier: int, m: int) -> _DecalTab | None:
    """Geometry of the face decals drawn at one level of detail with ``m`` outline points each: a centre, an inner
    ring, the outline and an antialiasing fringe; every point lies on the head's surface."""
    picks = [(d, c) for d, c in zip(_DECALS, _DECAL_COMBO, strict=True) if tier in d.tiers]
    if not picks:
        return None
    phi = np.arange(m) * (2.0 * math.pi / m)
    cs, sn = np.cos(phi), np.sin(phi)
    pos, nrm, alpha, combo, fsign, cpos, cnrm = [], [], [], [], [], [], []
    for d, c in picks:
        if d.shape == "smile":
            ring = np.stack((cs, np.where(sn > 0.0, -0.22 * sn, sn)), axis=1)  # gently curved top, round bottom
            centre = np.array([0.0, -0.55])
        else:
            ring = np.stack((cs, sn), axis=1)
            centre = np.zeros(2)
        uv = np.concatenate((centre[None], centre + 0.62 * (ring - centre), ring, ring))
        ang = math.radians(d.angle)
        rot = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
        xy = (uv * np.asarray(d.radii)) @ rot.T + np.asarray(d.centre)
        z, n = _head_front(xy[:, 0], xy[:, 1])
        p = np.stack((xy[:, 0], xy[:, 1], z), axis=1) + n * 0.0004  # just above the skin
        pos.append(p * _HEAD_SCALE)
        nrm.append(n)
        if d.shape == "soft":
            a = np.concatenate(([1.0], np.full(m, 0.55), np.zeros(2 * m))) * d.alpha
            f = np.zeros(1 + 3 * m)
        else:
            a = np.concatenate((np.ones(1 + 2 * m), np.zeros(m))) * d.alpha
            f = np.concatenate((np.zeros(1 + m), np.full(m, -0.5), np.full(m, 0.5)))
        alpha.append(a)
        fsign.append(f)
        combo.append(np.full(1 + 3 * m, c))
        cpos.append(p[0] * _HEAD_SCALE)
        cnrm.append(n[0])
    tris: list[tuple[int, int, int]] = [(0, 1 + i, 1 + (i + 1) % m) for i in range(m)]
    for band in range(2):
        a0, a1 = 1 + band * m, 1 + (band + 1) * m
        for i in range(m):
            i2 = (i + 1) % m
            tris += [(a0 + i, a0 + i2, a1 + i2), (a0 + i, a1 + i2, a1 + i)]
    f32 = np.float32
    return _DecalTab(np.array(pos, f32), np.array(nrm, f32), np.array(alpha, f32), np.array(combo, np.intp),
                     np.array(fsign, f32), np.array(cpos, f32), np.array(cnrm, f32),
                     np.asarray(tris, dtype=np.intp).reshape(-1))


# ============================================================================================================ styling
def _rgb(code: str) -> tuple[float, float, float]:
    r = sg.hex_rgba(code)
    return (r[0], r[1], r[2])


#: Handles offered in interactive mode (joint names used in the item's signals).
HANDLE_JOINTS: tuple[str, ...] = (
    "head", "chest", "pelvis", "l_wrist", "r_wrist", "l_elbow", "r_elbow", "l_knee", "r_knee", "l_ankle", "r_ankle",
)


@dataclass(slots=True)
class MannequinStyle:
    """Appearance of the figure. Colours are sRGB floats 0..1 (the outfit uses the "Aurora Night" palette)."""

    accent: tuple[float, float, float] = _rgb("#E2C285")  #: rim light (one side), floor pool, handles
    body: tuple[float, float, float] = _rgb("#F0BC94")  #: skin: face, neck, arms, hands, legs
    torso: tuple[float, float, float] = _rgb("#A99F94")  #: the T-shirt at its hem (warm taupe) ...
    shirt_top: tuple[float, float, float] = _rgb("#F3EBDD")  #: ... shading up to this over the chest and sleeves
    shorts: tuple[float, float, float] = _rgb("#2C2832")  #: shorts and the T-shirt's collar (charcoal)
    hair: tuple[float, float, float] = _rgb("#5A3324")  #: hair and brows (dark warm brown)
    shoe: tuple[float, float, float] = _rgb("#F4F5FF")  #: sneakers
    shoe_accent: tuple[float, float, float] = _rgb("#C9A46A")  #: their soles
    sock: tuple[float, float, float] = _rgb("#E9DCC0")
    eye: tuple[float, float, float] = _rgb("#5A3A2A")  #: irises
    rim2: tuple[float, float, float] = _rgb("#C8B6F2")  #: the second rim light, on the other side
    side_tint: float = 0.0  #: how far the figure's left side leans toward the accent (a marker; 0 = none)
    right_shade: float = 1.0  #: brightness of the figure's right side relative to neutral
    #: glow for stretched parts (Theme.stretch): an additive rim and a halo; the surface keeps its own colour
    highlight_colour: tuple[float, float, float] = _rgb("#FF7A3D")
    highlight: np.ndarray = field(default_factory=lambda: np.zeros(len(PART_NAMES), dtype=bool))
    highlight_strength: float = 1.0  #: 0..1, animate for a gentle pulse
    rim_strength: float = 0.6
    feather: float = 1.0  #: item units per device pixel
    detail: int = 0  #: spokes per round shape (0 = automatic from the on-screen size)
    floor: bool = True  #: light pool + contact shadows
    grid: bool = False  #: perspective floor grid (studio)
    camera_marker: bool = False  #: where the kiosk camera is (studio)
    camera_marker_pos: tuple[float, float, float] = (0.0, 0.98, 0.55)  #: units of stature, body frame
    handles: tuple[str, ...] = ()  #: joints with drawn handles
    hover: str = ""  #: handle under the pointer
    active: str = ""  #: handle being dragged
    handle_radius: float = 0.0  #: item units (0 = automatic)
    opacity: float = 1.0

    @classmethod
    def coach(cls, **kw: object) -> "MannequinStyle":
        """Large coach figure (about 1 m tall on the kiosk)."""
        return cls(**kw)  # type: ignore[arg-type]

    @classmethod
    def thumbnail(cls, **kw: object) -> "MannequinStyle":
        """Small figure (about 200 px): fewer vertices, stronger rim so the outline survives downscaling."""
        params: dict[str, object] = {"detail": 12, "rim_strength": 0.8, "grid": False}
        params.update(kw)
        return cls(**params)  # type: ignore[arg-type]

    @classmethod
    def studio(cls, **kw: object) -> "MannequinStyle":
        """Pose Studio: floor grid, camera marker and joint handles."""
        params: dict[str, object] = {"grid": True, "camera_marker": True, "handles": HANDLE_JOINTS}
        params.update(kw)
        return cls(**params)  # type: ignore[arg-type]


def _f3(c: object) -> tuple[float, float, float]:
    v = np.asarray(c, dtype=np.float64).reshape(-1)
    return (float(v[0]), float(v[1]), float(v[2]))


@lru_cache(maxsize=32)
def _region_rgb(skin: tuple, shirt_low: tuple, shirt_top: tuple, shorts: tuple, hair: tuple, shoe: tuple,
                sole: tuple, sock: tuple, iris: tuple) -> np.ndarray:
    """``float32[regions, 3]`` colour of every region for one outfit."""
    rgb = np.zeros((len(_REGIONS), 3), dtype=np.float64)
    named = {"skin": skin, "hair": hair, "brow": tuple(0.8 * v for v in hair), "sleeve": shirt_top,
             "shorts": shorts, "sock": sock, "shoe": shoe, "sole": sole, "eye_white": _EYE_WHITE, "iris": iris,
             "pupil": _PUPIL, "shine": (1.0, 1.0, 1.0), "lid": _LID, "mouth": _MOUTH, "tongue": _TONGUE,
             "cheek": _CHEEK}
    for name, c in named.items():
        rgb[_REGION_INDEX[name]] = c
    lo, hi = np.asarray(shirt_low), np.asarray(shirt_top)
    for i, (h, kind) in enumerate(zip(_TORSO_ST[:, 0], _TORSO_KIND, strict=True)):
        if kind == "shirt":
            t = float(np.clip((h - _SHIRT_RAMP[0]) / (_SHIRT_RAMP[1] - _SHIRT_RAMP[0]), 0.0, 1.0))
            c = lo + (hi - lo) * (t * t * (3.0 - 2.0 * t))
        else:
            c = np.asarray(shorts)
        rgb[_REGION_INDEX[f"torso{i}"]] = c
    return rgb.astype(np.float32)


@lru_cache(maxsize=32)
def _combo_base(regions_key: tuple, accent: tuple, side_tint: float, right_shade: float) -> np.ndarray:
    """``float32[materials, 5]``: base colour (with the side tint), unlit share, specular scale."""
    rgb = _region_rgb(*regions_key)
    out = np.empty((_N_COMBOS, 5), dtype=np.float32)
    out[:, 0:3] = rgb[_COMBO_REGION]
    out[:, 3:5] = _REGION_UNLIT_SPEC[_COMBO_REGION]
    left = _COMBO_SIDE == "l"
    out[left, 0:3] += (np.asarray(accent, np.float32) - out[left, 0:3]) * np.float32(side_tint)
    out[_COMBO_SIDE == "r", 0:3] *= np.float32(right_shade)
    return out


def _materials(st: MannequinStyle, accent: np.ndarray) -> np.ndarray:
    """Per-material table ``float32[materials, 14]``: base colour, unlit share, specular scale, emissive, rim colours
    (accent side, other side)."""
    key = (_f3(st.body), _f3(st.torso), _f3(st.shirt_top), _f3(st.shorts), _f3(st.hair), _f3(st.shoe),
           _f3(st.shoe_accent), _f3(st.sock), _f3(st.eye))
    table = np.empty((_N_COMBOS, 14), dtype=np.float32)
    table[:, 0:5] = _combo_base(key, _f3(accent), float(st.side_tint), float(st.right_shade))
    rs = np.float32(st.rim_strength)
    rim_a = accent * rs
    rim_b = np.asarray(st.rim2, dtype=np.float32) * (rs * np.float32(0.75))
    table[:, 5:8] = 0.0
    table[:, 8:11] = rim_a
    table[:, 11:14] = rim_b
    table[_COMBO_FACE, 8:14] *= np.float32(0.25)
    hl = np.asarray(st.highlight, dtype=bool)
    if hl.shape == (len(PART_NAMES),) and hl.any():
        # Stretched parts glow from their edges (an emissive rim in the highlight colour) over their own surface
        # colour; a torso transition glows half as much. The halo behind them is drawn separately.
        hk = float(np.clip(st.highlight_strength, 0.0, 1.0))
        f = hl.astype(np.float32)
        t, a, b = _TRANSITION_ROWS.T
        f[t] = 0.5 * (f[a] + f[b])
        fc = f[_COMBO_PART][:, None]
        hl_rgb = np.asarray(st.highlight_colour, dtype=np.float32)
        glow = hl_rgb * np.float32(1.6 * hk) + accent * (rs * np.float32(1.0 - hk))
        table[:, 5:8] = hl_rgb * np.float32(0.05 * hk) * fc
        table[:, 8:11] += (glow - table[:, 8:11]) * fc
        table[:, 11:14] += (glow * np.float32(0.75) - table[:, 11:14]) * fc
    return table


# ----------------------------------------------------------------------------------------------------------- lighting
@dataclass(frozen=True, slots=True)
class _Light:
    key: np.ndarray
    fill: np.ndarray
    half: np.ndarray
    rim: np.ndarray
    matrix: np.ndarray  #: float32[3, 5] columns key, fill, half, rim (accent), rim (second colour)


@lru_cache(maxsize=2)
def _light(mirrored: bool) -> _Light:
    sx = -1.0 if mirrored else 1.0  # keep the key light on the screen's upper left after a mirror flip
    key = _unit(np.array([-0.50 * sx, 0.62, -0.60], dtype=np.float32))
    fill = _unit(np.array([0.75 * sx, -0.10, -0.65], dtype=np.float32))
    half = _unit(key + np.array([0.0, 0.0, -1.0], dtype=np.float32))
    rim = _unit(np.array([0.85 * sx, 0.45, 0.0], dtype=np.float32))  # the shadow side: accent
    rim2 = _unit(np.array([-0.92 * sx, -0.10, 0.10], dtype=np.float32))  # the lit side: the second colour
    return _Light(key, fill, half, rim, np.stack((key, fill, half, rim, rim2), axis=1).astype(np.float32))


def _lighting(n: np.ndarray, light: _Light) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(diffuse incl. ambient, specular, rim on the accent side, rim on the other side) for unit view-space normals
    ``[..., 3]`` (z into the scene)."""
    # One matrix product gives all five dot products; powers are written as products (np.power is slow).
    d = n @ light.matrix  # [..., 5]: key, fill, half vector, rim directions
    w = np.clip(d[..., 0] * np.float32(1.0 / 1.4) + np.float32(0.4 / 1.4), 0.0, 1.0)  # soft wrapped key light
    diff = w * (np.float32(0.42) + np.float32(0.24) * w)
    diff += np.clip(d[..., 1], 0.0, 1.0) * np.float32(0.15) + np.float32(0.30) + np.float32(0.05) * n[..., 1]
    h = np.clip(d[..., 2], 0.0, 1.0)
    h2 = h * h
    h4 = h2 * h2
    h8 = h4 * h4
    spec = h8 * h8 * np.float32(0.16)  # h^16: a soft sheen
    g = np.float32(1.0) - np.clip(-n[..., 2], 0.0, 1.0)
    g2 = g * g
    rim = g2 * (np.float32(0.22) + np.float32(0.78) * np.clip(d[..., 3], 0.0, 1.0))
    rim2 = g2 * np.clip(d[..., 4], 0.0, 1.0)
    return diff, spec, rim, rim2


def _sphere_normals(q: np.ndarray) -> np.ndarray:
    """Normals of a sphere seen head-on for in-disc offsets ``q [..., 2]`` (unit radius; y up). Offsets beyond the
    rim (the feather ring) get the rim's normal."""
    r2 = np.einsum("...i,...i->...", q, q)
    out = np.empty(q.shape[:-1] + (3,), dtype=np.float32)
    out[..., :2] = q / np.sqrt(np.maximum(r2, np.float32(1.0)))[..., None]
    out[..., 2] = -np.sqrt(np.maximum(np.float32(1.0) - r2, np.float32(0.0)))
    return out


# ---------------------------------------------------------------------------------------------------------- templates
#: Strip columns across a capsule: -1 .. 1 with more columns near the silhouette, plus two feather columns.
_COLS = np.array([-1.0, -0.93, -0.75, -0.45, 0.0, 0.45, 0.75, 0.93, 1.0], dtype=np.float32)
_NC = _COLS.shape[0] + 2
_PIECES = 3
#: Rings of a capsule's round end (most of them sit behind a neighbouring limb, so two rings are plenty).
_CAP_RINGS = np.array([0.0, 0.72, 1.0], dtype=np.float32)


@lru_cache(maxsize=1)
def _strip_piece_tris() -> np.ndarray:
    """Triangles of one strip piece: boundary 0 is vertices ``0.._NC-1``, boundary 1 is ``_NC..2*_NC-1``."""
    tris: list[tuple[int, int, int]] = []
    for c in range(_NC - 1):
        a0, a1 = c, c + 1
        b0, b1 = _NC + c, _NC + c + 1
        tris.append((a0, a1, b1))
        tris.append((a0, b1, b0))
    return np.asarray(tris, dtype=np.intp).reshape(-1)


@lru_cache(maxsize=16)
def _cap_tris(k: int) -> np.ndarray:
    """Triangles of a cap: vertex 0 = fan centre, then rings (``k + 1`` arc points each), then the feather ring."""
    nr = _CAP_RINGS.shape[0] - 1  # rings after the centre
    w = k + 1
    tris: list[tuple[int, int, int]] = [(0, 1 + i, 2 + i) for i in range(k)]
    for band in range(nr):  # rings 1..nr plus the feather ring
        a0 = 1 + band * w
        a1 = a0 + w
        for i in range(k):
            tris.append((a0 + i, a0 + i + 1, a1 + i + 1))
            tris.append((a0 + i, a1 + i + 1, a1 + i))
    return np.asarray(tris, dtype=np.intp).reshape(-1)


@lru_cache(maxsize=16)
def _ring_tables(r: int) -> dict[str, np.ndarray]:
    """Per ring resolution ``r``: superellipse ring offsets of every loft station, the quad triangle template and the
    material of every ring point (a sneaker's lower ring points are its sole)."""
    theta = np.arange(r, dtype=np.float64) * (2.0 * math.pi / r)
    c, s = np.cos(theta), np.sin(theta)
    e = (2.0 / _LT["exp"].astype(np.float64))[:, None]
    cx = np.sign(c)[None, :] * np.abs(c)[None, :] ** e
    sz = np.sign(s)[None, :] * np.abs(s)[None, :] ** e
    nb = _N_ST - 1
    b = np.arange(nb)[:, None]
    k = np.arange(r)[None, :]
    k1 = (k + 1) % r
    v00, v01 = b * r + k, b * r + k1
    v11, v10 = (b + 1) * r + k1, (b + 1) * r + k
    quads = np.stack((v00, v01, v11, v00, v11, v10), axis=-1).reshape(nb * r, 6).astype(np.intp)
    dims = _LOFT_DIMS.astype(np.float64)
    # Ring offsets of every station for unit stature: half-width along x, depth along z (front / back depths).
    axu = cx * dims[:, 0:1]
    bzu = np.where((s >= 0)[None, :], dims[:, 1:2], dims[:, 2:3]) * sz
    combo = np.repeat(_LT["combo"][:, None], r, axis=1)
    shoe = _LT["sole"] >= 0
    sole = s < _SOLE_SIN
    combo[np.ix_(shoe, sole)] = _LT["sole"][shoe][:, None]
    return {"axu": axu.astype(np.float32), "bzu": bzu.astype(np.float32),
            "kn": ((np.arange(r) + 1) % r).astype(np.intp), "kp": ((np.arange(r) - 1) % r).astype(np.intp),
            "quads": quads, "quad_piece": np.repeat(_LT["band_piece"], r), "combo": combo.reshape(-1),
            "ones": np.ones(_N_ST * r, dtype=np.float32)}


def _arc_steps(radius_px: float, max_error_px: float = 0.45, cap: int = 12) -> int:
    """Steps of a capsule's half-circle end so its outline deviates from the circle by at most ``max_error_px``
    (at most ``cap``: 12 normally, more for a figure taller than ``_TALL_PX`` whose round ends would facet)."""
    if not math.isfinite(radius_px) or radius_px <= 2.0 * max_error_px:
        return 4
    k = math.pi / (2.0 * math.acos(max(1.0 - max_error_px / radius_px, -1.0)))
    return int(min(max(math.ceil(k), 4), cap))


#: Figures at least this many device pixels tall get round ends of up to ``_TALL_ARC_CAP`` steps.
_TALL_PX = 1500.0
_TALL_ARC_CAP = 20


def _ring_count(radius_px: float, max_error_px: float = 0.45) -> int:
    """Samples around a loft ring so a radius of ``radius_px`` device pixels deviates from the true outline by at
    most ``max_error_px`` (even, 12..40)."""
    if not math.isfinite(radius_px) or radius_px <= 2.0 * max_error_px:
        return 12
    n = math.pi / math.acos(max(1.0 - max_error_px / radius_px, -1.0))
    return int(min(max(2 * math.ceil(n / 2.0), 12), 40))


# ============================================================================================================== mesh
@dataclass(slots=True)
class Mesh:
    """Result of :func:`build`."""

    vertices: np.ndarray  #: float32[N, 3] ColoredPoint2D layout, item coordinates
    handle_names: tuple[str, ...]
    handle_xy: np.ndarray  #: float32[H, 2] item coordinates
    handle_depth: np.ndarray  #: float32[H]
    handle_radius: float  #: item units
    camera: Camera
    stature: float


def handle_points(joints: np.ndarray, landmarks: np.ndarray, names: tuple[str, ...] = HANDLE_JOINTS) -> np.ndarray:
    """3D anchor of each handle: the joint itself, except ``head`` (centre of the head) and ``chest`` (sternum)."""
    j = np.asarray(joints, dtype=np.float32)
    out = np.empty((len(names), 3), dtype=np.float32)
    s = stature_of(j)
    fr = body_frames(j, np.asarray(landmarks, dtype=np.float32))
    for i, n in enumerate(names):
        if n == "head":
            out[i] = j[_J["head"]] + fr[_F_HEAD] @ (np.array(_HEAD_CENTRE, dtype=np.float32) * s)
        elif n == "chest":
            out[i] = j[_J["chest"]] + fr[_F_CHEST] @ (np.array((0.0, 0.06, 0.07), dtype=np.float32) * s)
        else:
            out[i] = j[_J[n]]
    return out


def _gather_ragged(flat: np.ndarray, start: np.ndarray, length: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Concatenate ``flat[start[p]:start[p]+length[p]]`` for ``p`` in ``order`` without a Python loop."""
    ls = length[order]
    total = int(ls.sum())
    if total == 0:
        return flat[:0]
    excl = np.cumsum(ls) - ls
    pos = np.repeat(start[order] - excl, ls) + np.arange(total)
    return flat[pos]


def _store_rgba(uniq: np.ndarray, rgb: np.ndarray, alpha: np.ndarray) -> None:
    """Write premultiplied colour bytes into column 2 of ``uniq [..., 3]`` from ``rgb [..., 3]`` and ``alpha [...]``."""
    a = np.clip(alpha, 0.0, 1.0) * np.float32(255.0)
    col = uniq.view(np.uint8).reshape(uniq.shape[:-1] + (sg.VERTEX_BYTES,))
    col[..., 8:11] = (rgb * a[..., None] + np.float32(0.5)).astype(np.uint8)
    col[..., 11] = (a + np.float32(0.5)).astype(np.uint8)


@dataclass(slots=True)
class _Block:
    """Unique vertices of one family of primitives (positions in the view plane, unshaded) and its primitives.

    Primitives either all have the same number of triangle indices (``tris``) or come as a ragged list
    (``flat`` + ``lens``, ``tris`` None).
    """

    pos: np.ndarray  #: float32[V, 2]
    nrm: np.ndarray  #: float32[V, 3] view-space normals
    alpha: np.ndarray  #: float32[V] coverage (0 on feather rings)
    combo: np.ndarray  #: intp[V] material (colour region + part)
    tris: np.ndarray | None  #: intp[P, T] triangle indices into this block, one row per primitive
    depth: np.ndarray  #: float32[P] painter's sort key (larger = farther)
    owner: np.ndarray | None = None  #: intp[P] tube / part each primitive belongs to (where meaningful)
    flat: np.ndarray | None = None  #: ragged form: intp[sum(lens)] triangle indices
    lens: np.ndarray | None = None  #: ragged form: intp[P] indices per primitive

    def ragged(self) -> tuple[np.ndarray, np.ndarray]:
        if self.tris is not None:
            return self.tris.reshape(-1), np.full(self.tris.shape[0], self.tris.shape[1], dtype=np.intp)
        return self.flat, self.lens  # type: ignore[return-value]


@lru_cache(maxsize=4)
def _oval_template(m: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unit disc for the ears: centre, a ring at 0.7, the rim and a feather ring. Returns (xy [V, 2], radius [V],
    depth term of the dome normal [V], alpha [V], triangles [T])."""
    phi = np.arange(m) * (2.0 * math.pi / m)
    ring = np.stack((np.cos(phi), np.sin(phi)), axis=1)
    xy = np.concatenate((np.zeros((1, 2)), 0.7 * ring, ring, ring)).astype(np.float32)
    rho = np.concatenate(([0.0], np.full(m, 0.7), np.ones(2 * m))).astype(np.float32)
    alpha = np.concatenate((np.ones(1 + 2 * m), np.zeros(m))).astype(np.float32)
    tris: list[tuple[int, int, int]] = [(0, 1 + i, 1 + (i + 1) % m) for i in range(m)]
    for band in range(2):
        a0, a1 = 1 + band * m, 1 + (band + 1) * m
        for i in range(m):
            i2 = (i + 1) % m
            tris += [(a0 + i, a0 + i2, a1 + i2), (a0 + i, a1 + i2, a1 + i)]
    return xy, rho, np.sqrt(1.0 - rho * rho).astype(np.float32), alpha, np.asarray(tris, dtype=np.intp).reshape(-1)


#: Device pixels per stature below which the ears are not drawn (they would be under about 2 px).
_DETAIL_PX = 320.0


def _facing_key(head_key: float, cosv: float, offset: float) -> float:
    """Sort key of a head detail: just in front of the head while it faces the viewer (``cosv < 0``), else behind."""
    return head_key - offset if cosv < 0.0 else head_key + 1e-4


def _details(sol: Solids, cam: Camera, feather: float, cb_nose: np.ndarray, c_tuft: np.ndarray, head_key: float,
             ovals: bool = True, segments: int = 10) -> tuple[_Block | None, float, float]:
    """The ears as small shaded ovals (the outline of each ellipsoid, a dome-shaded disc), and the sort keys of the
    nose and the hair tuft.

    A detail that faces the viewer is drawn just after the head, otherwise just before it (the head hides it).
    """
    rot = cam.rot.astype(np.float32)
    d = (_DETAIL_FACE @ sol.head_frame.T) @ rot.T  # outward directions, camera coordinates [3, 3]
    dt = (sol.head_frame @ _TUFT_FACE) @ rot.T
    if cam.orthographic:
        cos_nose, cos_tuft = float(d[0, 2]), float(dt[2])
    else:
        cos_nose = float(d[0] @ cb_nose) / max(float(np.linalg.norm(cb_nose)), 1e-6)
        cos_tuft = float(dt @ c_tuft) / max(float(np.linalg.norm(c_tuft)), 1e-6)
    nose_key = _facing_key(head_key, cos_nose, _K_NOSE)
    tuft_key = _facing_key(head_key, cos_tuft, _K_TUFT)
    if not ovals:
        return None, nose_key, tuft_key
    c = to_view(sol.oval_c, cam)
    n_ov = c.shape[0]
    if cam.orthographic:
        cosv = d[1:, 2]
        k = np.full(n_ov, cam.focal, dtype=np.float32)
    else:
        cosv = (d[1:] * c).sum(axis=1) / np.maximum(np.sqrt((c * c).sum(axis=1)), 1e-6)
        k = (cam.focal / np.maximum(c[:, 2], 1e-4)).astype(np.float32)
    keys = (head_key + np.where(cosv < 0.0, -_K_EAR, 1e-4)).astype(np.float32)
    # Outline of each ellipsoid: Q = A A^T of its projected semi-axes; the template disc maps through sqrt(Q).
    a2 = (rot @ sol.oval_axes)[:, :2, :] * k[:, None, None]  # [n, 2, 3]
    q = a2 @ np.transpose(a2, (0, 2, 1))
    sd = np.sqrt(np.maximum(q[:, 0, 0] * q[:, 1, 1] - q[:, 0, 1] * q[:, 1, 0], 0.0))
    tr = np.sqrt(np.maximum(q[:, 0, 0] + q[:, 1, 1] + 2.0 * sd, 1e-12))
    sq = (q + sd[:, None, None] * np.eye(2, dtype=np.float32)) / tr[:, None, None]
    xy, rho, _nz, alpha, tris = _oval_template(segments)
    w = xy @ np.transpose(sq, (0, 2, 1))  # [n, V, 2]
    wl = np.sqrt((w * w).sum(axis=-1, keepdims=True))
    unit = w / np.maximum(wl, 1e-6)
    shift = np.where(alpha < 0.5, 0.5, np.where(rho >= 0.999, -0.5, 0.0)).astype(np.float32) * np.float32(feather)
    pos = c[:, None, :2] * k[:, None, None] + w + unit * shift[None, :, None]
    nrm = np.concatenate((unit * rho[None, :, None], -np.sqrt(np.maximum(1.0 - rho * rho, 0.0))[None, :, None]
                          * np.ones((n_ov, 1, 1), np.float32)), axis=-1)
    nv = xy.shape[0]
    block = _Block(
        pos.reshape(-1, 2), nrm.reshape(-1, 3), np.tile(alpha, n_ov), np.repeat(_OVAL_COMBO, nv),
        (np.arange(n_ov) * nv)[:, None] + tris[None, :], keys,
    )
    return block, nose_key, tuft_key


def _face_tier(px: float) -> tuple[int, int]:
    """(level of detail, outline points per decal) of the face for a figure of ``px`` device pixels per stature."""
    if px < _FACE_TIER_PX[0]:
        return 0, 8
    if px < _FACE_TIER_PX[1]:
        return 1, 12
    return 2, (16 if px < _TALL_PX else 24)


def _face(sol: Solids, cam: Camera, feather: float, key: float, tier: int, m: int) -> _Block | None:
    """The face decals of one level of detail that face the viewer, as one block drawn in table order with ``key``.

    Every point lies on the head's surface, so a decal turning away foreshortens with it; it fades out over the last
    few degrees before the head's outline (the far eye in a three-quarter view, everything from behind)."""
    tab = _decal_table(tier, m)
    if tab is None:
        return None
    s = np.float32(sol.stature)
    m3 = (cam.rot.astype(np.float32) @ sol.head_frame).astype(np.float32)  # head frame -> camera axes
    o = to_view(sol.head_origin, cam)
    cc = o + (tab.cpos * s) @ m3.T
    cn = tab.cnrm @ m3.T
    if cam.orthographic:
        cosv = cn[:, 2]
    else:
        cosv = (cn * cc).sum(axis=1) / np.maximum(np.sqrt((cc * cc).sum(axis=1)), np.float32(1e-6))
    lo, hi = _FACE_FADE
    fade = np.clip((-cosv - hi) / (lo - hi), 0.0, 1.0)
    sel = np.flatnonzero(fade > 0.02)
    if sel.size == 0:
        return None
    nd = sel.size
    nv = tab.pos.shape[1]
    pc = o + (tab.pos[sel].reshape(-1, 3) * s) @ m3.T
    xy, _ = _plane(pc, cam)
    xy = xy.reshape(nd, nv, 2)
    # Antialiasing: the outline moves in by half a pixel, the fringe out by half a pixel (away from the centre).
    out = xy - xy[:, :1, :]
    out /= np.maximum(np.sqrt((out * out).sum(axis=-1, keepdims=True)), np.float32(1e-6))
    xy += out * (tab.fsign[sel] * np.float32(feather))[..., None]
    return _Block(
        xy.reshape(-1, 2), (tab.nrm[sel].reshape(-1, 3) @ m3.T).astype(np.float32),
        (tab.alpha[sel] * fade[sel, None]).reshape(-1), tab.combo[sel].reshape(-1),
        (np.arange(nd) * nv)[:, None] + tab.tris[None, :], np.full(nd, key, dtype=np.float32),
    )


def build(joints: np.ndarray, landmarks: np.ndarray, view: View, style: MannequinStyle | None = None) -> Mesh:
    """Build the full figure mesh for one pose (see the module docstring)."""
    st = style or MannequinStyle()
    sol = solids(joints, landmarks)
    s = sol.stature
    if abs(view.stature - s) > 1e-6:
        view = replace(view, stature=s)
    cam = camera(view)
    feather = float(st.feather)
    accent = np.asarray(st.accent, dtype=np.float32)
    opacity = np.float32(st.opacity)
    hl = np.asarray(st.highlight, dtype=bool)
    hl_on = hl.shape == (len(PART_NAMES),) and bool(hl.any()) and st.highlight_strength > 0

    # Tessellation from the on-screen size: round outlines deviate from the true curve by under half a pixel.
    px = s * cam.scale / max(feather, 1e-6)  # device pixels per stature
    k_cap = st.detail // 3 if st.detail > 0 else _arc_steps(0.040 * px, cap=_TALL_ARC_CAP if px >= _TALL_PX else 12)
    ring = st.detail if st.detail > 0 else _ring_count(0.10 * px)

    # ---- geometry (unshaded): tubes (strips + caps), lofts, ears, face decals
    nt = _N_TUBES
    pcs = to_view(np.concatenate((sol.tube_a, sol.tube_b, sol.loft_centre)), cam)
    ca, cb = pcs[:nt], pcs[nt:2 * nt]
    pab, kab = _plane(pcs[:2 * nt], cam)
    pa, pb = pab[:nt], pab[nt:]
    sa = sol.tube_ra * kab[:nt]
    sb = sol.tube_rb * kab[nt:]
    strips, caps, tube_vis = _tubes(ca, cb, pa, pb, sa, sb, feather, k_cap, behind=_CAP_BEHIND,
                                    r3=(sol.tube_ra, sol.tube_rb), cap_on=_CAP_ON, combo=_TUBE_COMBO, follow=_FOLLOW)
    lofts = _lofts(sol, cam, feather, ring, pcs[2 * nt:])
    # The head's details sit on it: drawn just after it when they face the viewer, just before it (hidden) otherwise.
    # Below about 2 px (thumbnails) the ears are left out; the nose still tells which way the head faces.
    head_key = float(lofts.depth[_HEAD_PIECE])
    ears, nose_key, tuft_key = _details(sol, cam, feather, cb[_NOSE_TUBE], ca[_TUFT_TUBES[0]], head_key,
                                        px >= _DETAIL_PX, 16 if px >= _TALL_PX else 10)
    lofts.depth[_HAIR_PIECE] = head_key - _K_HAIR
    for blk in (strips, caps):
        blk.depth[blk.owner == _NOSE_TUBE] = nose_key
        blk.depth[(blk.owner == _TUFT_TUBES[0]) | (blk.owner == _TUFT_TUBES[1])] = tuft_key
    face = _face(sol, cam, feather, head_key - _K_FACE, *_face_tier(px))
    blocks = [b for b in (strips, caps, lofts, ears, face) if b is not None]

    # ---- one shading pass over every unique vertex
    pos = np.concatenate([b.pos for b in blocks])
    nrm = np.concatenate([b.nrm for b in blocks])
    alpha = np.concatenate([b.alpha for b in blocks])
    if opacity != 1.0:
        alpha *= opacity
    mat = _materials(st, accent)[np.concatenate([b.combo for b in blocks])]  # [V, 14]
    diff, spec, rim, rim2 = _lighting(nrm, _light(cam.mirrored))
    lit = diff + mat[:, 3] * (np.float32(1.0) - diff)
    rgb = mat[:, 0:3] * lit[:, None]
    rgb += mat[:, 5:8]
    rgb += mat[:, 8:11] * rim[:, None]
    rgb += mat[:, 11:14] * rim2[:, None]
    rgb += (spec * mat[:, 4])[:, None]
    np.clip(rgb, 0.0, 1.0, out=rgb)
    uniq = np.empty((pos.shape[0], 3), dtype=np.float32)
    uniq[:, :2] = _to_item(pos, cam)  # every part is mapped to item coordinates before its final gather
    _store_rgba(uniq, rgb, alpha)

    # ---- painter's algorithm over all primitives (far first; ties keep table order: strips, caps, lofts, details)
    offs = np.cumsum([0] + [b.pos.shape[0] for b in blocks[:-1]])
    rag = [b.ragged() for b in blocks]
    flat = np.concatenate([f + o for (f, _), o in zip(rag, offs, strict=True)])
    lens = np.concatenate([n for _, n in rag])
    depth = np.concatenate([b.depth for b in blocks])
    order = np.lexsort((np.arange(depth.shape[0]), -depth))
    body_v = uniq[_gather_ragged(flat, np.cumsum(lens) - lens, lens, order)]

    parts: list[np.ndarray] = []
    if st.floor or st.grid:
        parts.append(_floor(joints, landmarks, sol, cam, st, feather))
    if hl_on:
        parts.append(_halos(hl, tube_vis, _to_item(pa, cam), _to_item(pb, cam), sa, sb, sol, cam,
                            np.asarray(st.highlight_colour, np.float32),
                            float(np.clip(st.highlight_strength, 0.0, 1.0)) * float(opacity), feather))
    parts.append(body_v)
    if st.camera_marker:
        parts.append(_camera_marker(cam, st, s, feather))

    names = tuple(st.handles)
    hxy = np.zeros((0, 2), dtype=np.float32)
    hdepth = np.zeros(0, dtype=np.float32)
    hr = float(st.handle_radius) if st.handle_radius > 0 else max(0.042 * s * cam.scale, 9.0 * feather)
    if names:
        p3 = handle_points(joints, landmarks, names)
        pc = to_view(p3, cam)
        hxy = _to_item(_plane(pc, cam)[0], cam)
        hdepth = pc[:, 2]
        parts.append(_handles(names, hxy, hdepth, hr, cam, st, accent, feather, s))
    return Mesh(sg.concat(parts), names, hxy, hdepth.astype(np.float32), hr, cam, s)


@dataclass(frozen=True, slots=True)
class _TubeConst:
    cols: np.ndarray  #: float32[NC] column parameter incl. feather columns
    push: np.ndarray  #: float32[NC] radial push (feather straddles the silhouette)
    alpha: np.ndarray  #: float32[(P+1) * NC]
    vcol: np.ndarray  #: float32[NC] clipped column parameter for normals
    vsq: np.ndarray  #: float32[NC] sqrt(1 - vcol^2)
    tb: np.ndarray  #: float32[P+1] boundary parameters
    tmid: np.ndarray  #: float32[P] piece midpoints
    piece_tris: np.ndarray  #: intp[P, Ts] triangles of each piece of one tube
    arc_t: np.ndarray  #: float32[k+1]
    rings: np.ndarray  #: float32[nr]
    cap_alpha: np.ndarray  #: float32[nv]
    cap_tris: np.ndarray  #: intp[Tc]


@lru_cache(maxsize=32)
def _tube_const(feather: float, k: int) -> _TubeConst:
    cols = np.concatenate(([-1.0], _COLS, [1.0])).astype(np.float32)
    is_f = np.zeros(_NC, dtype=bool)
    is_f[0] = is_f[-1] = True
    edge = (np.abs(cols) >= 0.999) & ~is_f
    push = np.where(is_f, 0.5 * feather, np.where(edge, -0.5 * feather, 0.0)).astype(np.float32)
    alpha = np.tile(np.where(is_f, 0.0, 1.0).astype(np.float32), _PIECES + 1)
    vcol = np.clip(cols, -1.0, 1.0)
    tb = np.linspace(0.0, 1.0, _PIECES + 1, dtype=np.float32)
    piece_tris = (np.arange(_PIECES) * _NC)[:, None] + _strip_piece_tris()[None, :]
    rings = _CAP_RINGS[1:].astype(np.float32)
    w = k + 1
    nv = 1 + rings.shape[0] * w + w
    cap_alpha = np.ones(nv, dtype=np.float32)
    cap_alpha[1 + rings.shape[0] * w:] = 0.0
    return _TubeConst(cols, push, alpha, vcol, np.sqrt(1.0 - vcol**2).astype(np.float32), tb,
                      (0.5 * (tb[:-1] + tb[1:])).astype(np.float32), piece_tris,
                      (np.arange(k + 1, dtype=np.float32) / k), rings, cap_alpha, _cap_tris(k))


#: Clothing sorts this far (camera depth units) in front of the limb piece it is worn over.
_FOLLOW_EPS = 2e-5


def _tubes(ca: np.ndarray, cb: np.ndarray, pa: np.ndarray, pb: np.ndarray, sa: np.ndarray, sb: np.ndarray,
           feather: float, k: int, behind: np.ndarray | None = None,
           r3: tuple[np.ndarray, np.ndarray] | None = None, cap_on: np.ndarray | None = None,
           combo: np.ndarray | None = None,
           follow: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None) -> tuple[_Block, _Block, np.ndarray]:
    """Strip pieces and end caps of every tapered capsule (view-plane coordinates, y up), unshaded.

    ``behind`` (bool ``[n, 2]``) marks round ends that sit inside a neighbouring part (joints): their sort keys move
    1.5 radii (``r3``: 3D radii at the two ends) away from the viewer, so the neighbour's surface covers them and
    only the outer wedge of a bent joint shows the sphere. ``cap_on`` (bool ``[n, 2]``) leaves out round ends that
    never show (open hems, ends buried in a hand). ``combo``: material of each tube (default: its index).
    ``follow`` = (garments, tubes worn over, piece): every piece of a garment sorts no farther than just in front of
    that piece of the limb under it, so the limb never shows through the garment.
    """
    tc = _tube_const(round(float(feather), 6), int(k))
    n = ca.shape[0]
    d2 = pb - pa
    length = np.sqrt((d2 * d2).sum(axis=1))
    vis = length > np.abs(sa - sb) + 0.25 * feather
    safe = np.maximum(length, 1e-6)
    u = np.where(length[:, None] > 1e-6, d2 / safe[:, None], np.array([[0.0, 1.0]], np.float32))
    nrm = np.stack((-u[:, 1], u[:, 0]), axis=1)
    # Outer tangents of the two end circles; a capsule whose small end hides inside the big one is a single disc.
    sin_a = np.where(vis, np.clip((sa - sb) / safe, -0.98, 0.98), np.sign(sa - sb + 1e-9)).astype(np.float32)
    cos_a = np.sqrt(np.clip(1.0 - sin_a * sin_a, 0.0, 1.0))
    mats = np.arange(n) if combo is None else combo

    # Strip: [n, boundaries, columns]. At v = +-1 the offset direction is the unit normal of the tangent line, so the
    # silhouette and feather columns are pushed along it by -/+ half a feather.
    cen = pa[:, None, :] + d2[:, None, :] * tc.tb[None, :, None]
    rad = sa[:, None] + (sb - sa)[:, None] * tc.tb[None, :]
    cv = tc.cols[None, :] * cos_a[:, None]
    dirx = cv * nrm[:, 0:1] + sin_a[:, None] * u[:, 0:1]
    diry = cv * nrm[:, 1:2] + sin_a[:, None] * u[:, 1:2]
    reach = rad[:, :, None] + tc.push
    spos = np.empty((n, _PIECES + 1, _NC, 2), dtype=np.float32)
    spos[..., 0] = cen[:, :, None, 0] + reach * dirx[:, None, :]
    spos[..., 1] = cen[:, :, None, 1] + reach * diry[:, None, :]
    # Cylinder normals per (tube, column): v S + sqrt(1 - v^2) T, T = view vector without its axial part.
    a3 = _unit(cb - ca)
    t3 = a3 * a3[:, 2:3]  # V - (V . a) a with V = (0, 0, -1)
    t3[:, 2] -= 1.0
    t3 = np.where((t3 * t3).sum(axis=1, keepdims=True) > 1e-8, _unit(t3), np.array([[0.0, 0.0, -1.0]], np.float32))
    n3 = np.empty((n, _NC, 3), dtype=np.float32)
    n3[..., 0] = tc.vcol * nrm[:, 0:1] + tc.vsq * t3[:, 0:1]
    n3[..., 1] = tc.vcol * nrm[:, 1:2] + tc.vsq * t3[:, 1:2]
    n3[..., 2] = tc.vsq * t3[:, 2:3]
    snrm = np.broadcast_to(_unit(n3)[:, None], (n, _PIECES + 1, _NC, 3))
    vpc = (_PIECES + 1) * _NC
    keep = np.repeat(vis, _PIECES)
    sdepth = ca[:, 2:3] + (cb[:, 2:3] - ca[:, 2:3]) * tc.tmid[None, :]  # [n, P]
    if follow is not None and follow[0].size:
        g, base, piece = follow
        sdepth[g] = np.minimum(sdepth[g], sdepth[base, piece][:, None]) - np.float32(_FOLLOW_EPS)
    strips = _Block(
        spos.reshape(-1, 2), snrm.reshape(-1, 3), np.tile(tc.alpha, n), np.repeat(mats, vpc),
        ((np.arange(n) * vpc)[:, None, None] + tc.piece_tris[None]).reshape(n * _PIECES, -1)[keep],
        sdepth.reshape(-1)[keep].astype(np.float32), owner=np.repeat(np.arange(n), _PIECES)[keep],
    )

    # Caps: the part of each end circle outside the strip. End A spans pi + 2a around -u, end B pi - 2a around +u.
    # Only the ends that are drawn at all are built (``e``: flat index tube * 2 + end).
    e = np.arange(2 * n) if cap_on is None else np.flatnonzero(np.asarray(cap_on, dtype=bool).reshape(-1))
    te = e // 2
    beta = np.arctan2(u[:, 1], u[:, 0])
    alpha_t = np.arcsin(sin_a)
    start = np.stack((beta + 0.5 * np.pi - alpha_t, beta - 0.5 * np.pi + alpha_t), axis=1).reshape(-1)[e]
    span = np.stack((np.pi + 2.0 * alpha_t, np.pi - 2.0 * alpha_t), axis=1).reshape(-1)[e]
    centre = np.stack((pa, pb), axis=1).reshape(-1, 2)[e]  # [m, 2]
    radius = np.stack((sa, sb), axis=1).reshape(-1)[e]
    fan = centre + (radius * np.stack((sin_a, -sin_a), axis=1).reshape(-1)[e])[:, None] * u[te]
    th = start[:, None] + span[:, None] * tc.arc_t  # [m, k+1]
    arc = np.stack((np.cos(th), np.sin(th)), axis=-1).astype(np.float32)  # [m, k+1, 2]
    r_in = np.maximum(radius - 0.5 * feather, 0.0)
    rim_pts = centre[:, None, :] + r_in[:, None, None] * arc
    nr = tc.rings.shape[0]
    w = k + 1
    nv = 1 + nr * w + w
    me = e.shape[0]
    cpos = np.empty((me, nv, 2), dtype=np.float32)
    cpos[:, 0] = fan
    cpos[:, 1:1 + nr * w] = (fan[:, None, None, :] + tc.rings[:, None, None]
                             * (rim_pts - fan[:, None, :])[:, None]).reshape(me, nr * w, 2)
    cpos[:, 1 + nr * w:] = centre[:, None, :] + (r_in + feather)[:, None, None] * arc
    q = (cpos - centre[:, None, :]) / np.maximum(radius, 1e-6)[:, None, None]
    cap_keep = np.abs(span) > 1e-3
    # Each cap sorts with the strip piece it closes (ties keep caps after strips), so a part that covers the strip
    # also covers its cap and no hard chord edge can show; joint ends move behind their neighbour.
    cap_depth = (ca[:, 2:3] + (cb[:, 2:3] - ca[:, 2:3]) * tc.tmid[[0, -1]][None, :])
    if behind is not None and r3 is not None:
        cap_depth = cap_depth + np.where(behind, 1.5 * np.stack(r3, axis=1), 0.0)
    caps = _Block(
        cpos.reshape(-1, 2), _sphere_normals(q).reshape(-1, 3), np.tile(tc.cap_alpha, me),
        np.repeat(mats[te], nv), ((np.arange(me) * nv)[:, None] + tc.cap_tris[None, :])[cap_keep],
        cap_depth.reshape(-1)[e][cap_keep].astype(np.float32), owner=te[cap_keep],
    )
    return strips, caps, vis


def _lofts(sol: Solids, cam: Camera, feather: float, r: int, c: np.ndarray) -> _Block:
    """Every loft as one block of depth-sorted pieces: front-facing quads of the station grid plus antialiasing fins
    on the silhouette edges and along open rims (view-plane coordinates, y up), unshaded. ``c``: station centres in
    camera coordinates.

    Computed in structure-of-arrays layout (``[xyz, station, ring]``), which is several times faster than per-point
    triples for arrays of this size."""
    tb = _ring_tables(int(r))
    s = np.float32(sol.stature)
    xz = (cam.rot.astype(np.float32) * s) @ np.concatenate((sol.loft_x, sol.loft_z)).T  # [3, 2S] axes x stature
    ns = _N_ST
    p = c.T[:, :, None] + tb["axu"] * xz[:, :ns, None] + tb["bzu"] * xz[:, ns:, None]  # [3, S, R] camera coords
    # Outward normals from the grid (camera coordinates are left-handed: n = d(theta) x d(station)); closed ends
    # point along the axis.
    pn = np.concatenate((p[:, :, 1:], p[:, :, :1]), axis=2)
    ta = pn - np.concatenate((p[:, :, -1:], p[:, :, :-1]), axis=2)
    tsn = p[:, _LT["next"]] - p[:, _LT["prev"]]
    n = np.stack((ta[1] * tsn[2] - ta[2] * tsn[1], ta[2] * tsn[0] - ta[0] * tsn[2], ta[0] * tsn[1] - ta[1] * tsn[0]))
    n[:, _TIP_IDX] = (c[_TIP_IDX] - c[_TIP_IN]).T[:, :, None]
    n /= np.maximum(np.sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]), np.float32(1e-12))
    # View plane (y up).
    k = np.float32(cam.focal) if cam.orthographic else np.float32(cam.focal) / np.maximum(p[2], np.float32(1e-4))
    qx = p[0] * k
    qy = p[1] * k
    # A quad faces the viewer when its projection turns clockwise in the y-up view plane (2 n.w = d1 x d2 > 0).
    qxn = np.concatenate((qx[:, 1:], qx[:, :1]), axis=1)
    qyn = np.concatenate((qy[:, 1:], qy[:, :1]), axis=1)
    d1x, d1y = qxn[1:] - qx[:-1], qyn[1:] - qy[:-1]  # (b + 1, k + 1) - (b, k)
    d2x, d2y = qxn[:-1] - qx[1:], qyn[:-1] - qy[1:]  # (b, k + 1) - (b + 1, k)
    front = ((d1x * d2y - d1y * d2x) > 0.0) & _LT["band_valid"][:, None]  # [B, R]
    # Silhouette edges lie between a front and a back quad: around a band (edge (b, k)-(b + 1, k)) and between two
    # bands (edge (b, k)-(b, k + 1)). Their fin points away from the front quad (no centroid needed: front quads
    # wind clockwise, so "out" is a fixed side of the edge direction). The open rim of a loft (the hairline) is an
    # edge wherever its first band faces the viewer.
    rr = front.shape[1]
    lon = front != np.concatenate((front[:, -1:], front[:, :-1]), axis=1)
    ring_e = np.zeros_like(front)
    ring_e[1:] = (front[1:] != front[:-1]) & _LT["ring_ok"][1:, None]
    if _HAS_OPEN:
        ring_e |= front & _LT["open_lo"][:, None]
    lb, lk = np.nonzero(lon)
    gb, gk = np.nonzero(ring_e)
    lf = front[lb, lk]
    gf = front[gb, gk]
    e0 = np.concatenate((lb * rr + lk, gb * rr + gk))
    e1 = np.concatenate(((lb + 1) * rr + lk, gb * rr + tb["kn"][gk]))
    sgn = np.concatenate((np.where(lf, 1.0, -1.0), np.where(gf, -1.0, 1.0))).astype(np.float32)
    fband = np.concatenate((lb, np.where(gf, gb, gb - 1)))
    pos = np.stack((qx.reshape(-1), qy.reshape(-1)), axis=1)  # [S * R, 2]
    q0, q1 = pos[e0], pos[e1]
    ed = q1 - q0
    k_out = sgn * np.float32(feather) / np.maximum(np.sqrt(ed[:, 0] * ed[:, 0] + ed[:, 1] * ed[:, 1]),
                                                   np.float32(1e-6))
    out = np.stack((ed[:, 1] * k_out, -ed[:, 0] * k_out), axis=1)
    ne = e0.shape[0]
    o0 = _N_ST * rr + 2 * np.arange(ne)
    quad_ids = np.flatnonzero(front.reshape(-1))
    tris = np.concatenate((tb["quads"][quad_ids], np.stack((e0, e1, o0 + 1, e0, o0 + 1, o0), axis=1)))
    piece = np.concatenate((tb["quad_piece"][quad_ids], _LT["band_piece"][fband]))
    order = np.argsort(piece, kind="stable")
    lens = np.bincount(piece, minlength=_N_PIECES).astype(np.intp) * 6
    # Piece keys: mean depth of the piece's stations, pulled toward the viewer by a share of its depth extent.
    ex, ez = _LOFT_DIMS[:, 0] * xz[2, :ns], _LOFT_BMAX * xz[2, ns:]
    ext = np.sqrt(ex * ex + ez * ez)
    csum = np.concatenate(([0.0], np.cumsum(c[:, 2], dtype=np.float64)))
    depth = ((csum[_LT["piece_b"]] - csum[_LT["piece_a"]]) / _PIECE_LEN
             - _LT["piece_bias"] * np.maximum.reduceat(ext, _LT["piece_a"])).astype(np.float32)
    nflat = n.reshape(3, -1).T
    combo = tb["combo"]
    ends = np.stack((e0, e1), axis=1).reshape(-1)
    return _Block(
        np.concatenate((pos, np.stack((q0 + out, q1 + out), axis=1).reshape(-1, 2))),
        np.concatenate((nflat, nflat[ends])),
        np.concatenate((tb["ones"], np.zeros(2 * ne, np.float32))),
        np.concatenate((combo, combo[ends])),
        None, depth, owner=np.arange(_N_PIECES), flat=tris[order].reshape(-1), lens=lens,
    )


def _halos(hl: np.ndarray, tube_vis: np.ndarray, pa: np.ndarray, pb: np.ndarray, sa: np.ndarray, sb: np.ndarray,
           sol: Solids, cam: Camera, rgb: np.ndarray, strength: float, feather: float) -> np.ndarray:
    """Soft warm glow behind highlighted parts (screen-space capsules with a wide feather)."""
    parts: list[np.ndarray] = []
    sel = hl[_TUBE_PART] & tube_vis & _TUBE_HALO
    glow_px = 0.035 * sol.stature * cam.scale + 6.0 * feather
    if np.any(sel):
        r = np.maximum(sa, sb)[sel]
        col = np.concatenate((np.broadcast_to(rgb, (int(sel.sum()), 3)),
                              np.full((int(sel.sum()), 1), 0.30 * strength, dtype=np.float32)), axis=1)
        parts.append(sg.capsules(pa[sel], pb[sel], r + 0.5 * glow_px, col, feather=glow_px, k=8))
    loft_parts = [p for p in (PART_INDEX[n] for n in _LOFT_PARTS) if hl[p]]
    if loft_parts:
        first = np.array([_PART_STATIONS[p][0] for p in loft_parts], dtype=np.intp)
        last = np.array([_PART_STATIONS[p][1] for p in loft_parts], dtype=np.intp)
        both = np.concatenate((first, last))
        pc = to_view(sol.loft_centre[both], cam)
        cxy, k = _plane(pc, cam)
        cxy = _to_item(cxy, cam)
        size = np.maximum(sol.loft_a, np.maximum(sol.loft_bp, sol.loft_bn))
        r = np.array([size[a:b + 1].max() for a, b in zip(first, last, strict=True)], dtype=np.float32)
        r = r * k[: len(loft_parts)] * 0.8
        m = len(loft_parts)
        col = np.concatenate((np.broadcast_to(rgb, (m, 3)), np.full((m, 1), 0.30 * strength, dtype=np.float32)),
                             axis=1)
        parts.append(sg.capsules(cxy[:m], cxy[m:], r + 0.5 * glow_px, col, feather=glow_px, k=12))
    return sg.concat(parts)


def _handles(names: tuple[str, ...], hxy: np.ndarray, hdepth: np.ndarray, hr: float, cam: Camera,
             st: MannequinStyle, accent: np.ndarray, feather: float, s: float) -> np.ndarray:
    n = len(names)
    far = hdepth > cam.target_depth + 0.03 * s
    alpha = np.where(far, 0.45, 1.0).astype(np.float32) * st.opacity
    is_hover = np.array([nm == st.hover for nm in names])
    is_active = np.array([nm == st.active for nm in names])
    fill_a = np.where(is_active, 0.55, np.where(is_hover, 0.32, 0.10)).astype(np.float32) * alpha
    fill = np.concatenate((np.broadcast_to(accent, (n, 3)), fill_a[:, None]), axis=1)
    ring = np.concatenate((np.broadcast_to(accent, (n, 3)), alpha[:, None]), axis=1)
    dot = np.concatenate((np.ones((n, 3), np.float32), (alpha * 0.9)[:, None]), axis=1)
    ring_w = np.where(is_active | is_hover, 3.0, 2.0).astype(np.float32) * feather
    radius = np.where(is_active | is_hover, hr * 1.12, hr).astype(np.float32)
    return sg.concat([
        sg.capsules(hxy, hxy, radius * 0.95, fill, feather=feather, k=8),
        sg.rings(hxy, radius, ring_w, ring, feather=feather, m=40),
        sg.capsules(hxy, hxy, np.maximum(0.16 * radius, 1.5 * feather), dot, feather=feather, k=4),
    ])


@lru_cache(maxsize=8)
def _floor_disc_template(m: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unit floor-disc rings: (x, z, falloff weight, triangle indices)."""
    rings = np.array([0.0, 0.3, 0.58, 0.82, 1.0], dtype=np.float32)
    weight = np.exp(-2.6 * rings**2) * (1.0 - rings**3)
    phi = np.arange(m) * (2.0 * math.pi / m)
    xs = [np.zeros(1)] + [r * np.cos(phi) for r in rings[1:]]
    zs = [np.zeros(1)] + [r * np.sin(phi) for r in rings[1:]]
    ws = [weight[:1]] + [np.full(m, wv) for wv in weight[1:]]
    tris: list[tuple[int, int, int]] = [(0, 1 + i, 1 + (i + 1) % m) for i in range(m)]
    for band in range(len(rings) - 2):
        a0 = 1 + band * m
        a1 = a0 + m
        for i in range(m):
            i2 = (i + 1) % m
            tris.append((a0 + i, a0 + i2, a1 + i2))
            tris.append((a0 + i, a1 + i2, a1 + i))
    return (np.concatenate(xs).astype(np.float32), np.concatenate(zs).astype(np.float32),
            np.concatenate(ws).astype(np.float32), np.asarray(tris, dtype=np.intp).reshape(-1))


def _floor_discs(centres: np.ndarray, ax_u: np.ndarray, ax_v: np.ndarray, rgb: np.ndarray, alpha: np.ndarray,
                 cam: Camera, m: int = 40) -> np.ndarray:
    """Soft radial blobs lying on the floor: centres ``[n, 3]``, in-plane semi-axis vectors ``ax_u / ax_v [n, 3]``."""
    xs, zs, ws, tris = _floor_disc_template(m)
    p3 = centres[:, None, :] + xs[None, :, None] * ax_u[:, None, :] + zs[None, :, None] * ax_v[:, None, :]
    pc = to_view(p3, cam)
    xy, _ = _plane(pc, cam)
    n, v = xy.shape[0], xy.shape[1]
    uniq = np.empty((n, v, 3), dtype=np.float32)
    uniq[:, :, :2] = _to_item(xy, cam)
    _store_rgba(uniq, np.broadcast_to(rgb[:, None, :], (n, v, 3)), alpha[:, None] * ws[None, :])
    return uniq[:, tris, :].reshape(-1, 3)


def _floor(joints: np.ndarray, landmarks: np.ndarray, sol: Solids, cam: Camera, st: MannequinStyle,
           feather: float) -> np.ndarray:
    s = sol.stature
    j = np.asarray(joints, dtype=np.float32)
    lm = np.asarray(landmarks, dtype=np.float32)
    parts: list[np.ndarray] = []
    if st.grid:
        parts.append(_grid(cam, st, s, feather))
    if st.floor:
        # One pass over four soft blobs: the accent light pool under the feet, a contact shadow under each foot
        # (growing and fading with its height above the floor) and a broad one under the pelvis.
        heel = lm[_HEELS]
        toe = lm[_BIG_TOES]
        foot_c = 0.5 * (heel + toe)
        h = np.maximum(np.minimum(heel[:, 1], toe[:, 1]), 0.0)
        axis = toe - heel
        axis[:, 1] = 0.0
        ln = np.sqrt((axis * axis).sum(axis=1))
        axis = np.where(ln[:, None] > 1e-6, axis / np.maximum(ln, 1e-6)[:, None], np.array([[0.0, 0.0, 1.0]]))
        side = np.stack((axis[:, 2], np.zeros(2), -axis[:, 0]), axis=1)  # up x axis
        grow = 1.0 + 1.5 * h / s
        pel = j[_J["pelvis"]]
        mid = foot_c.mean(axis=0)
        centres = np.zeros((4, 3), dtype=np.float32)
        centres[0, [0, 2]] = mid[[0, 2]]
        centres[1:3, [0, 2]] = foot_c[:, [0, 2]]
        centres[3, [0, 2]] = pel[[0, 2]]
        ax_u = np.zeros((4, 3), dtype=np.float32)
        ax_v = np.zeros((4, 3), dtype=np.float32)
        ax_u[0, 0], ax_v[0, 2] = 0.50 * s, 0.42 * s
        ax_u[1:3] = axis * ((0.5 * ln + 0.07 * s) * grow)[:, None]
        ax_v[1:3] = side * (0.08 * s * grow)[:, None]
        ax_u[3, 0], ax_v[3, 2] = 0.22 * s, 0.15 * s
        alpha = np.empty(4, dtype=np.float32)
        alpha[0] = 0.26
        alpha[1:3] = 0.80 * np.exp(-h / (0.10 * s))
        alpha[3] = 0.50 * math.exp(-max(float(pel[1]), 0.0) / (1.2 * s))
        rgb = np.empty((4, 3), dtype=np.float32)
        rgb[0] = np.asarray(st.accent, dtype=np.float32) * np.float32(0.8)
        rgb[1:] = (0.016, 0.006, 0.045)  # deep indigo ink
        m = 20 if s * cam.scale >= 400.0 * max(feather, 1e-6) else 12  # soft blobs: few spokes are plenty
        parts.append(_floor_discs(centres, ax_u, ax_v, rgb, alpha * np.float32(st.opacity), cam, m=m))
    return sg.concat(parts)


def _grid(cam: Camera, st: MannequinStyle, s: float, feather: float) -> np.ndarray:
    """Perspective floor grid: lines every 0.25 stature inside a disc of radius 1.1 stature, fading outward."""
    step = 0.25 * s
    radius = 1.1 * s
    vals = np.arange(-4, 5, dtype=np.float32) * step
    sub = 12
    t = np.linspace(-radius, radius, sub + 1, dtype=np.float32)
    nl = vals.shape[0]
    a = np.zeros((2, nl, sub, 3), dtype=np.float32)
    b = np.zeros((2, nl, sub, 3), dtype=np.float32)
    a[0, :, :, 0] = t[None, :-1]
    b[0, :, :, 0] = t[None, 1:]
    a[0, :, :, 2] = b[0, :, :, 2] = vals[:, None]
    a[1, :, :, 2] = t[None, :-1]
    b[1, :, :, 2] = t[None, 1:]
    a[1, :, :, 0] = b[1, :, :, 0] = vals[:, None]
    mid = 0.5 * (a + b)
    r = np.sqrt(mid[..., 0] ** 2 + mid[..., 2] ** 2) / radius
    centre_line = (np.abs(vals) < 1e-6)[None, :, None]
    al = np.clip(1.0 - r, 0.0, 1.0) ** 1.5 * np.where(centre_line, 0.42, 0.22)
    a3, b3, al = a.reshape(-1, 3), b.reshape(-1, 3), al.reshape(-1)
    keep = al > 0.01
    pa = _to_item(_plane(to_view(a3[keep], cam), cam)[0], cam)
    pb = _to_item(_plane(to_view(b3[keep], cam), cam)[0], cam)
    line = np.asarray(sg.MUTED[:3], dtype=np.float32)
    col = np.concatenate((np.broadcast_to(line, (int(keep.sum()), 3)), (al[keep] * st.opacity)[:, None]), axis=1)
    return sg.capsules(pa, pb, 0.75 * feather, col, feather=feather, k=3)


def _camera_marker(cam: Camera, st: MannequinStyle, s: float, feather: float) -> np.ndarray:
    """A small glowing lens with a sight line toward the figure: where the kiosk camera watches from."""
    pos = np.asarray(st.camera_marker_pos, dtype=np.float32) * s
    look = np.array([0.0, 0.9 * s, 0.0], dtype=np.float32)
    p3 = np.stack((pos, pos + 0.25 * (look - pos)))
    pc = to_view(p3, cam)
    if np.any(pc[:, 2] <= 0.05 * s):
        return sg.empty_vertices()
    xy, k = _plane(pc, cam)
    xy = _to_item(xy, cam)
    accent = np.asarray(st.accent, dtype=np.float32)
    r = max(float(0.028 * s * k[0]), 5.0 * feather)
    glow = np.concatenate((accent, [0.25 * st.opacity])).astype(np.float32)
    core = np.concatenate((accent, [0.9 * st.opacity])).astype(np.float32)
    line = np.concatenate((accent, [0.45 * st.opacity])).astype(np.float32)
    return sg.concat([
        sg.capsules(xy[:1], xy[:1], r * 2.2, glow, feather=r * 1.5, k=8),
        sg.capsules(xy[:1], xy[1:], 1.2 * feather, line, feather=feather, k=3),
        sg.capsules(xy[:1], xy[:1], r, core, feather=feather, k=8),
    ])


def build_mesh(joints: np.ndarray, landmarks: np.ndarray, view: View,
               style: MannequinStyle | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Contract form of :func:`build`: ``(vertices float32[N, 3], colours uint8[N, 4] view of the same memory)``."""
    mesh = build(joints, landmarks, view, style)
    return mesh.vertices, sg.colours(mesh.vertices)


__all__ = [
    "View", "Camera", "camera", "to_view", "project", "ray", "pick", "PART_NAMES", "PART_INDEX", "REGION_ALIASES",
    "Solids", "solids", "body_frames", "stature_of", "highlight_mask", "HANDLE_JOINTS", "MannequinStyle", "Mesh",
    "handle_points", "build", "build_mesh",
]
