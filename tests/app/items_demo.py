"""Standalone demo of the native items: ``python tests/app/items_demo.py [--seconds 10] [--shots DIR] [--bench]``.

* A synthetic **NV12** video (1280 x 720) of a figure drawn from the canonical skeleton through a kiosk camera model,
  with a BT.601 colour test pattern in the top-left corner of the (unmirrored) image, pushed through ``VideoFeed``.
* The figure's **live skeleton** and a **ghost** (goal pose: arms overhead) drawn by ``SkeletonItem``s over the
  mirrored video. White markers are burned into the video at every landmark, so the strokes must pass exactly through
  them; one ankle is reported with low confidence so its segments appear dashed.
* A **coach mannequin** rotating while cycling through arms raised, side bend, lunge, forward fold and one-leg balance.
* A **studio mannequin** in interactive mode; dragging its wrist handles moves the hand (two-bone IK in this file).

``--shots DIR`` renders PNG sheets (demo canvas, mannequin views, thumbnails, overlay close-up) off screen and exits.
``--bench`` measures the cost of pushing one 1920 x 1080 NV12 frame. The window closes by itself after ``--seconds``.
"""
from __future__ import annotations

import argparse
import logging
import math
import os
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from posekiosk.core.camera import CameraModel  # noqa: E402
from posekiosk.core.rot import q_from_two_vectors, qconj, qmul, qrot, qslerp  # noqa: E402
from posekiosk.core.skeleton_def import (  # noqa: E402
    JOINT_INDEX,
    LANDMARK_INDEX,
    NUM_BASE_LANDMARKS,
    NUM_SEGMENTS,
    SEGMENT_CHILD,
    SEGMENT_INDEX,
    SEGMENT_PARENT,
)
from posekiosk.core.types import BodyScale  # noqa: E402
from posekiosk.kinematics.anatomy import pose_from_spec  # noqa: E402
from posekiosk.kinematics.fk import grounded_joints  # noqa: E402
from posekiosk.scoring.synth import synth_observation  # noqa: E402

_log = logging.getLogger("items_demo")
QML_FILE = ROOT / "posekiosk" / "app" / "qml" / "dev" / "ItemsDemo.qml"

# ------------------------------------------------------------------------------------------------------------ poses
POSES: dict[str, dict] = {
    "rest": {},
    "arms_raised": {
        "l_shoulder": {"flexion": 172, "abduction": 8}, "r_shoulder": {"flexion": 172, "abduction": 8},
        "l_elbow": {"flexion": 6}, "r_elbow": {"flexion": 6}, "neck": {"flexion": -8},
    },
    "side_bend": {
        "l_hip": {"abduction": 12}, "r_hip": {"abduction": 12},
        "spine": {"lateral": 14}, "chest": {"lateral": 16}, "neck": {"lateral": 6},
        "r_shoulder": {"abduction": 165, "flexion": 10}, "r_elbow": {"flexion": 15},
        "l_shoulder": {"abduction": 50, "flexion": -15, "rotation": -75}, "l_elbow": {"flexion": 110},
    },
    # Angles chosen so both feet rest on the floor (front foot flat, rear foot on the ball).
    "lunge": {
        "l_hip": {"flexion": 70, "abduction": 4}, "l_knee": {"flexion": 75}, "l_ankle": {"dorsiflexion": 5},
        "r_hip": {"flexion": -50, "abduction": 4}, "r_knee": {"flexion": 20}, "r_ankle": {"dorsiflexion": -20},
        "spine": {"flexion": 4},
        "l_shoulder": {"flexion": 45, "abduction": 8}, "r_shoulder": {"flexion": 45, "abduction": 8},
        "l_elbow": {"flexion": 15}, "r_elbow": {"flexion": 15},
    },
    "forward_fold": {
        "pelvis": {"flexion": 70}, "l_hip": {"flexion": 70}, "r_hip": {"flexion": 70},
        "spine": {"flexion": 28}, "chest": {"flexion": 24}, "neck": {"flexion": 18},
        "l_shoulder": {"flexion": 125}, "r_shoulder": {"flexion": 125},
    },
    "one_leg_balance": {
        "r_hip": {"flexion": 80, "abduction": 6}, "r_knee": {"flexion": 95},
        "l_shoulder": {"abduction": 82}, "r_shoulder": {"abduction": 82},
        "l_elbow": {"flexion": 8}, "r_elbow": {"flexion": 8},
    },
}
CYCLE = ("arms_raised", "side_bend", "lunge", "forward_fold", "one_leg_balance")
HIGHLIGHT = {
    "arms_raised": ["shoulders", "trunk"], "side_bend": ["trunk"], "lunge": ["r_thigh", "pelvis"],
    "forward_fold": ["hamstrings"], "one_leg_balance": ["l_thigh", "l_shin"],
}


def pose_quat(name: str) -> np.ndarray:
    return np.asarray(pose_from_spec(POSES[name]).quat, dtype=np.float32)


# ------------------------------------------------------------------------------------------------- synthetic video
def bt601(rgb: tuple[float, float, float]) -> tuple[int, int, int]:
    """Limited-range BT.601 Y, U, V of an sRGB colour (Qt's default for NV12 without colour-space metadata)."""
    r, g, b = rgb
    y = 16 + 65.481 * r + 128.553 * g + 24.966 * b
    u = 128 - 37.797 * r - 74.203 * g + 112.0 * b
    v = 128 + 112.0 * r - 93.786 * g - 18.214 * b
    return int(round(y)), int(round(u)), int(round(v))


#: Test-pattern swatches (sRGB) burned into the top-left of the unmirrored image.
SWATCHES: tuple[tuple[str, tuple[float, float, float]], ...] = (
    ("white", (1.0, 1.0, 1.0)), ("yellow", (1.0, 1.0, 0.0)), ("cyan", (0.0, 1.0, 1.0)), ("green", (0.0, 1.0, 0.0)),
    ("magenta", (1.0, 0.0, 1.0)), ("red", (1.0, 0.0, 0.0)), ("blue", (0.0, 0.0, 1.0)), ("black", (0.0, 0.0, 0.0)),
)
SWATCH_W, SWATCH_H, SWATCH_X0, SWATCH_Y0 = 56, 40, 416, 24

_BODY_SEGMENTS = [SEGMENT_INDEX[n] for n in (
    "l_upper_arm", "l_forearm", "r_upper_arm", "r_forearm", "l_thigh", "l_shin", "r_thigh", "r_shin", "trunk",
    "shoulder_line", "pelvis_line", "neck", "l_hand", "r_hand", "l_foot", "r_foot")]


class SyntheticScene:
    """A person in front of a kiosk camera, rendered to NV12 with landmarks known exactly."""

    def __init__(self, width: int = 1280, height: int = 720) -> None:
        self.w, self.h = width, height
        self.camera = CameraModel.from_fov(width, height, hfov_deg=78.0, height_m=1.75, pitch_deg=14.0)
        self.scale = BodyScale.default(1.68)
        self.root = np.array([0.0, 0.0, -2.7], dtype=np.float32)
        self.rest = pose_quat("rest")
        self.goal = pose_quat("arms_raised")
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        vign = 1.0 - 0.35 * (((xx - width / 2) / (width / 2)) ** 2 + ((yy - height / 2) / (height / 2)) ** 2)
        self.bg_y = np.clip(30 + 34 * (1.0 - yy / height) * vign, 16, 235).astype(np.uint8)
        hy, hx = height // 2, width // 2
        self.bg_uv = np.empty((hy, hx, 2), dtype=np.uint8)
        gx = np.linspace(0.0, 1.0, hx, dtype=np.float32)[None, :]
        self.bg_uv[..., 0] = np.clip(128 + 10 * gx + 0 * np.zeros((hy, 1)), 0, 255).astype(np.uint8)  # slightly blue
        self.bg_uv[..., 1] = np.clip(126 - 6 * gx + 0 * np.zeros((hy, 1)), 0, 255).astype(np.uint8)
        self.lo_w, self.lo_h = width // 4, height // 4
        ly, lx = np.mgrid[0:self.lo_h, 0:self.lo_w].astype(np.float32)
        self.lo_xy = np.stack((lx * 4 + 1.5, ly * 4 + 1.5), axis=-1)  # pixel centres at full resolution
        self._swatches()

    def _swatches(self) -> None:
        self.sw_y = self.bg_y.copy()
        self.sw_uv = self.bg_uv.copy()
        for i, (_, rgb) in enumerate(SWATCHES):
            y, u, v = bt601(rgb)
            x0 = SWATCH_X0 + i * SWATCH_W
            self.sw_y[SWATCH_Y0:SWATCH_Y0 + SWATCH_H, x0:x0 + SWATCH_W] = y
            self.sw_uv[SWATCH_Y0 // 2:(SWATCH_Y0 + SWATCH_H) // 2, x0 // 2:(x0 + SWATCH_W) // 2] = (u, v)

    def pose_at(self, t: float) -> np.ndarray:
        """Live pose: arms rise toward the goal and fall back (period 6 s), a little sway."""
        k = 0.5 - 0.5 * math.cos(2.0 * math.pi * t / 6.0)
        q = qslerp(self.rest, self.goal, np.float32(0.15 + 0.8 * k))
        sway = pose_from_spec({"spine": {"lateral": 4.0 * math.sin(t * 1.3)}, "neck": {"lateral": 6 * math.sin(t)}})
        q = np.asarray(q, dtype=np.float32)
        for j in ("spine", "neck"):
            q[JOINT_INDEX[j]] = sway.quat[JOINT_INDEX[j]]
        return q

    def observe(self, quat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        obs = synth_observation(quat, self.scale, self.camera, self.root, heading=0.0)
        conf = obs.conf.copy()
        conf[LANDMARK_INDEX["l_ankle"]] = 0.38  # one uncertain landmark: its segments draw dashed
        conf[LANDMARK_INDEX["l_heel"]] = conf[LANDMARK_INDEX["l_big_toe"]] = 0.38
        return obs.xy.copy(), conf

    def frame(self, xy: np.ndarray) -> np.ndarray:
        """NV12 ``uint8[h * 3 / 2, w]`` with the figure's silhouette and white landmark markers."""
        h, w = self.h, self.w
        a = xy[SEGMENT_PARENT[_BODY_SEGMENTS]]
        b = xy[SEGMENT_CHILD[_BODY_SEGMENTS]]
        out = np.empty((h * 3 // 2, w), dtype=np.uint8)
        out[:h] = self.sw_y
        out[h:] = self.sw_uv.reshape(h // 2, w)
        # Distance field on the quarter-resolution grid, composited only inside the person's box (keeps the GUI
        # thread free: the whole frame costs a few milliseconds).
        pts = np.concatenate((a, b))
        pts = pts[np.isfinite(pts).all(axis=1)]
        if pts.size:
            x0 = int(np.clip((pts[:, 0].min() - 40) // 4, 0, self.lo_w))
            x1 = int(np.clip((pts[:, 0].max() + 40) // 4 + 1, 0, self.lo_w))
            y0 = int(np.clip((pts[:, 1].min() - 40) // 4, 0, self.lo_h))
            y1 = int(np.clip((pts[:, 1].max() + 40) // 4 + 1, 0, self.lo_h))
            if x1 > x0 and y1 > y0:
                p = self.lo_xy[y0:y1, x0:x1, None, :]
                ab = (b - a)[None, None]
                t = np.clip(((p - a[None, None]) * ab).sum(-1) / np.maximum((ab**2).sum(-1), 1e-6), 0.0, 1.0)
                d = np.sqrt(((p - a[None, None] - t[..., None] * ab) ** 2).sum(-1)).min(axis=-1)
                body = np.clip((26.0 - d) / 10.0, 0.0, 1.0).astype(np.float32)
                yb = out[4 * y0:4 * y1, 4 * x0:4 * x1]
                y_full = np.repeat(np.repeat(body, 4, axis=0), 4, axis=1)
                yb[:] = np.clip(yb + 95.0 * y_full, 16, 235).astype(np.uint8)
                uvb = out[h + 2 * y0:h + 2 * y1, 4 * x0:4 * x1].reshape(2 * (y1 - y0), 2 * (x1 - x0), 2)
                b2 = np.repeat(np.repeat(body, 2, axis=0), 2, axis=1)[..., None]
                warm = np.array([112.0, 148.0], dtype=np.float32)
                uvb[:] = (uvb + b2 * (warm - uvb) * 0.85).astype(np.uint8)  # warm figure
        # Markers (full resolution): white dots with a dark ring at every visible base landmark.
        ys = out[:h]
        for (x, y) in xy[:NUM_BASE_LANDMARKS]:
            if not (np.isfinite(x) and np.isfinite(y)):
                continue
            xi, yi = int(round(x)), int(round(y))
            x0, x1, y0, y1 = max(xi - 7, 0), min(xi + 8, w), max(yi - 7, 0), min(yi + 8, h)
            if x0 >= x1 or y0 >= y1:
                continue
            gy, gx = np.mgrid[y0:y1, x0:x1]
            r2 = (gx - x) ** 2 + (gy - y) ** 2
            box = ys[y0:y1, x0:x1]
            box[r2 <= 36] = 40
            box[r2 <= 12] = 235
        return out

    def closeness(self, live: np.ndarray, ghost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per-segment closeness from image-space direction agreement; active = arms + trunk + head."""
        def dirs(x: np.ndarray) -> np.ndarray:
            v = x[SEGMENT_CHILD] - x[SEGMENT_PARENT]
            return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)

        cos = np.clip((dirs(live) * dirs(ghost)).sum(axis=1), -1.0, 1.0)
        ang = np.degrees(np.arccos(cos))
        close = np.exp(-((ang / 28.0) ** 2)).astype(np.float32)
        active = np.zeros(NUM_SEGMENTS, dtype=bool)
        for n in ("l_upper_arm", "l_forearm", "r_upper_arm", "r_forearm", "trunk", "neck"):
            active[SEGMENT_INDEX[n]] = True
        return close, active


# ------------------------------------------------------------------------------------------------------------- IK
def solve_arm(quat: np.ndarray, side: str, target: np.ndarray) -> np.ndarray:
    """Two-bone IK: rotate shoulder and elbow so the wrist reaches ``target`` (body frame of the grounded figure)."""
    q = np.asarray(quat, dtype=np.float32).copy()
    pos, rot, _ = grounded_joints(q)
    js, je, jw = JOINT_INDEX[f"{side}_shoulder"], JOINT_INDEX[f"{side}_elbow"], JOINT_INDEX[f"{side}_wrist"]
    jp = JOINT_INDEX[f"{side}_clavicle"]
    s, e, w = pos[js], pos[je], pos[jw]
    l1, l2 = float(np.linalg.norm(e - s)), float(np.linalg.norm(w - e))
    d = np.asarray(target, dtype=np.float32) - s
    dist = float(np.clip(np.linalg.norm(d), abs(l1 - l2) + 1e-4, (l1 + l2) * 0.999))
    dn = d / max(float(np.linalg.norm(d)), 1e-6)
    sign = 1.0 if side == "l" else -1.0
    pole = np.array([0.35 * sign, -0.6, -0.5], dtype=np.float32)
    perp = pole - (pole @ dn) * dn
    perp = perp / max(float(np.linalg.norm(perp)), 1e-6)
    ca = (l1 * l1 + dist * dist - l2 * l2) / (2.0 * l1 * dist)
    elbow = s + dn * l1 * ca + perp * l1 * math.sqrt(max(1.0 - ca * ca, 0.0))
    wrist = s + dn * dist
    w_s = qmul(q_from_two_vectors(e - s, elbow - s), rot[js])
    q[js] = qmul(qconj(rot[jp]), w_s)
    w_e0 = qmul(w_s, q[je])
    cur = qrot(w_e0, np.array([0.0, -1.0, 0.0], dtype=np.float32))
    w_e = qmul(q_from_two_vectors(cur, wrist - elbow), w_e0)
    q[je] = qmul(qconj(w_s), w_e)
    return q / np.linalg.norm(q, axis=1, keepdims=True)


# ------------------------------------------------------------------------------------------------------------ demo
class Demo:
    """Drives ItemsDemo.qml: video + overlays at 30 Hz, coach cycling, studio IK."""

    def __init__(self, view, root) -> None:  # noqa: ANN001 - Qt objects
        from PySide6.QtCore import QObject, QTimer

        self.view = view
        self.root = root
        self.feed = root.findChild(QObject, "feed")
        self.live = root.findChild(QObject, "live")
        self.ghost = root.findChild(QObject, "ghost")
        self.coach = root.findChild(QObject, "coach")
        self.studio = root.findChild(QObject, "studio")
        self.scene = SyntheticScene()
        self.goal_xy, _ = self.scene.observe(self.scene.goal)  # the goal pose does not move
        self.t0 = time.monotonic()
        self.frame_id = 0
        self.push_ms: list[float] = []
        self.cycle_i = 0
        self.studio_q = pose_quat("rest")
        self.studio.set_pose(self.studio_q)
        self.studio.handleDragged.connect(self.on_drag)
        self.video_timer = QTimer()
        self.video_timer.setInterval(33)
        self.video_timer.timeout.connect(self.step)
        self.pose_timer = QTimer()
        self.pose_timer.setInterval(2600)
        self.pose_timer.timeout.connect(self.next_pose)

    def start(self) -> None:
        self.step()
        self.coach.set_pose(pose_quat("rest"))
        self.next_pose()
        self.video_timer.start()
        self.pose_timer.start()

    def step(self, t: float | None = None) -> None:
        t = (time.monotonic() - self.t0) if t is None else t
        q = self.scene.pose_at(t)
        xy, conf = self.scene.observe(q)
        gxy = self.goal_xy
        nv12 = self.scene.frame(xy)
        t1 = time.perf_counter()
        self.feed.push_frame(nv12, "nv12", self.scene.w, self.scene.h, self.frame_id)
        self.push_ms.append((time.perf_counter() - t1) * 1000.0)
        close, active = self.scene.closeness(xy, gxy)
        self.live.set_pose(xy, conf, close, active)
        self.ghost.set_pose(gxy, None, close, active)
        self.frame_id += 1
        if self.frame_id % 30 == 0:
            ms = float(np.median(self.push_ms[-30:]))
            self.set_caption("stats", f"NV12 1280x720 push {ms:.2f} ms")

    def set_caption(self, key: str, value: object) -> None:
        caps = dict(self.root.property("captions").toVariant() if hasattr(self.root.property("captions"), "toVariant")
                    else self.root.property("captions") or {})
        caps[key] = value
        self.root.setProperty("captions", caps)

    def next_pose(self) -> None:
        name = CYCLE[self.cycle_i % len(CYCLE)]
        self.cycle_i += 1
        self.coach.setProperty("loop", False)
        self.coach.play_quaternions(self.coach.quaternions(), pose_quat(name), 1.1)
        self.coach.setProperty("highlight", HIGHLIGHT.get(name, []))
        self.set_caption("coach", name.replace("_", " "))

    def on_drag(self, joint: str, origin, direction) -> None:  # noqa: ANN001 - QVector3D
        if joint not in ("l_wrist", "r_wrist"):
            return
        o = np.array([origin.x(), origin.y(), origin.z()], dtype=np.float32)
        d = np.array([direction.x(), direction.y(), direction.z()], dtype=np.float32)
        wrist = self.studio.joints()[JOINT_INDEX[joint]]
        # Move in the plane through the current wrist facing the viewer.
        t = float((wrist - o) @ d)
        target = o + t * d
        self.studio_q = solve_arm(self.studio_q, joint[0], target)
        self.studio.set_pose(self.studio_q)


def make_view(visible: bool, width: int, height: int):  # noqa: ANN201
    from PySide6.QtCore import QUrl
    from PySide6.QtQuick import QQuickView

    view = QQuickView()
    view.setColor("#05070A")
    view.setResizeMode(QQuickView.ResizeMode.SizeRootObjectToView)
    view.resize(width, height)
    view.setSource(QUrl.fromLocalFile(str(QML_FILE)))
    if view.status() != QQuickView.Status.Ready:
        raise RuntimeError("ItemsDemo.qml failed: " + "; ".join(e.toString() for e in view.errors()))
    if visible:
        view.setTitle("POSEKIOSK items demo")
        view.show()
    return view


def bench_push(n: int = 120) -> dict[str, float]:
    """Median / p95 milliseconds of one 1920 x 1080 NV12 push into a QVideoSink (no window needed)."""
    from PySide6.QtMultimedia import QVideoSink

    from posekiosk.app.items.video import VideoFeed

    sink = QVideoSink()
    feed = VideoFeed()
    feed.videoSink = sink
    rng = np.random.default_rng(1)
    frame = rng.integers(16, 235, size=(1080 * 3 // 2, 1920), dtype=np.uint8)
    times = []
    for i in range(n):
        t0 = time.perf_counter()
        feed.push_frame(frame, "nv12", 1920, 1080, i)
        times.append((time.perf_counter() - t0) * 1000.0)
    a = np.array(times[10:])
    return {"median_ms": float(np.median(a)), "p95_ms": float(np.percentile(a, 95)), "max_ms": float(a.max())}


# ---------------------------------------------------------------------------------------------------------- shots
SHEET_QML = """
import QtQuick
import Posekiosk.Native 1.0
Rectangle {
    color: "#05070A"
    property var poses: []
    property var yaws: []
    property int cell: 300
    property string drawStyle: "coach"
    property bool mirroredFigures: false
    width: yaws.length * cell; height: poses.length * cell * %RATIO%
    Grid {
        columns: yaws.length
        Repeater {
            model: poses.length * yaws.length
            MannequinItem {
                objectName: "m" + index
                width: cell; height: cell * %RATIO%
                yaw: yaws[index % yaws.length]
                pitch: 7
                drawStyle: parent.parent.drawStyle
                mirrored: parent.parent.mirroredFigures
            }
        }
    }
}
"""


def grab(view, path: pathlib.Path, app) -> None:  # noqa: ANN001
    for _ in range(4):
        app.processEvents()
    img = view.grabWindow()
    img.save(str(path))
    _log.info("wrote %s (%dx%d)", path, img.width(), img.height())


def sheet(app, path: pathlib.Path, poses: list[str], yaws: list[float], cell: int, ratio: float,  # noqa: ANN001
          draw_style: str = "coach", highlight: dict[str, list[str]] | None = None, interactive: bool = False) -> None:
    from PySide6.QtCore import QByteArray, QObject, QUrl
    from PySide6.QtQml import QQmlComponent
    from PySide6.QtQuick import QQuickView

    view = QQuickView()
    view.setColor("#05070A")
    comp = QQmlComponent(view.engine())
    comp.setData(QByteArray(SHEET_QML.replace("%RATIO%", str(ratio)).encode()), QUrl("file:///sheet.qml"))
    obj = comp.createWithInitialProperties({"poses": poses, "yaws": yaws, "cell": cell, "drawStyle": draw_style})
    if obj is None:
        raise RuntimeError("; ".join(e.toString() for e in comp.errors()))
    view.setContent(QUrl("file:///sheet.qml"), comp, obj)
    view.resize(int(obj.width()), int(obj.height()))
    items = {it.objectName(): it for it in _all_items(obj)}
    for i in range(len(poses) * len(yaws)):
        m = items[f"m{i}"]
        name = poses[i // len(yaws)]
        m.set_pose(pose_quat(name))
        if highlight and name in highlight:
            m.setProperty("highlightPulse", False)
            m.setProperty("highlight", highlight[name])
        if interactive:
            m.setProperty("interactive", True)
    grab(view, path, app)
    view.close()
    del view


def run_shots(app, out_dir: pathlib.Path) -> None:  # noqa: ANN001
    out_dir.mkdir(parents=True, exist_ok=True)
    # Demo canvas at half scale (1337 x 2200 canvas -> 669 x 1100).
    view = make_view(False, 669, 1100)
    demo = Demo(view, view.rootObject())
    demo.coach.setProperty("highlightPulse", False)
    demo.root.setProperty("captions", {"spin": False, "mirror": "", "coach": "", "studio": "", "stats": ""})
    demo.coach.setProperty("yaw", 28)
    demo.coach.set_pose(pose_quat("side_bend"))
    demo.coach.setProperty("highlight", HIGHLIGHT["side_bend"])
    demo.step(t=0.9)
    # Simulate dragging the studio figure's left wrist to the upper right.
    demo.studio.setProperty("interactive", True)
    for _ in range(3):
        app.processEvents()
    o, d = demo.studio.pointer_ray(_qpointf(demo.studio.width() * 0.68, demo.studio.height() * 0.22))
    demo.on_drag("l_wrist", o, d)
    grab(view, out_dir / "partB_items_demo.png", app)
    view.close()
    del demo, view
    # Overlay close-up at 1:1 canvas scale (a hidden window does not re-layout on resize: build a second one).
    view = make_view(False, 1337, 2200)
    demo = Demo(view, view.rootObject())
    demo.root.setProperty("captions", {"spin": False, "mirror": "", "coach": "", "studio": "", "stats": ""})
    demo.step(t=0.9)
    for _ in range(4):
        app.processEvents()
    img = view.grabWindow()
    img.copy(60, 60, 1217, 1000).save(str(out_dir / "partB_overlay_full.png"))
    _log.info("wrote %s", out_dir / "partB_overlay_full.png")
    view.close()
    del demo, view
    views = [0.0, 35.0, 90.0]
    sheet(app, out_dir / "partB_mannequin_views_a.png", ["rest", "arms_raised", "side_bend"], views, 360, 1.5,
          highlight=HIGHLIGHT)
    sheet(app, out_dir / "partB_mannequin_views_b.png", ["lunge", "forward_fold", "one_leg_balance"], views, 360, 1.5,
          highlight=HIGHLIGHT)
    sheet(app, out_dir / "partB_mannequin_thumbs.png", ["rest"] + list(CYCLE), [25.0], 200, 1.0, "thumbnail")
    sheet(app, out_dir / "partB_mannequin_studio.png", ["rest", "lunge"], [30.0, 180.0], 420, 1.4, "studio",
          interactive=True)


def _all_items(item):  # noqa: ANN001, ANN202
    """Every visual descendant of ``item`` (Repeater delegates are not QObject children, so findChild misses them)."""
    out = []
    stack = list(item.childItems())
    while stack:
        it = stack.pop()
        out.append(it)
        stack.extend(it.childItems())
    return out


def _qpointf(x: float, y: float):  # noqa: ANN202
    from PySide6.QtCore import QPointF

    return QPointF(x, y)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seconds", type=float, default=10.0, help="close the window after this many seconds")
    ap.add_argument("--shots", type=pathlib.Path, default=None, help="render PNG sheets into this directory and exit")
    ap.add_argument("--bench", action="store_true", help="measure a 1920x1080 NV12 push and exit")
    ap.add_argument("--software", action="store_true", help="use the software scene graph (no GPU)")
    ap.add_argument("--grab", type=pathlib.Path, default=None, help="save a grab of the live window mid-run")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    os.environ.setdefault("QT_FORCE_STDERR_LOGGING", "1")

    if args.shots is not None:
        os.environ["QT_ENABLE_HIGHDPI_SCALING"] = "0"  # 1 canvas pixel = 1 image pixel in the sheets
    from PySide6.QtCore import QTimer
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtQuick import QQuickWindow, QSGRendererInterface

    if args.software:
        QQuickWindow.setGraphicsApi(QSGRendererInterface.GraphicsApi.Software)
    else:
        QQuickWindow.setGraphicsApi(QSGRendererInterface.GraphicsApi.Direct3D11)
    app = QGuiApplication.instance() or QGuiApplication(sys.argv[:1])
    from posekiosk.app.items import register_types

    register_types()
    if args.bench:
        r = bench_push()
        print(f"NV12 1920x1080 push: median {r['median_ms']:.2f} ms, p95 {r['p95_ms']:.2f} ms, max {r['max_ms']:.2f} ms")
        return 0
    if args.shots is not None:
        run_shots(app, args.shots)
        return 0
    view = make_view(True, 560, 920)  # fits a 1440 px tall monitor at 150 % scaling
    demo = Demo(view, view.rootObject())
    demo.start()
    if args.grab is not None:
        def _grab() -> None:
            # NOT view.grabWindow(): on a visible window with the threaded render loop it blocks the GUI thread while
            # holding the GIL, and the render thread then waits for the GIL in our Python updatePaintNode (deadlock,
            # observed here). A screen capture reads the composited pixels without involving the scene graph.
            view.screen().grabWindow(view.winId()).save(str(args.grab))
            _log.info("grabbed the live window to %s", args.grab)

        QTimer.singleShot(int(min(args.seconds * 0.6, args.seconds - 0.5) * 1000), _grab)
    QTimer.singleShot(int(args.seconds * 1000), app.quit)
    rc = app.exec()
    demo.video_timer.stop()
    demo.pose_timer.stop()
    if demo.push_ms:
        a = np.array(demo.push_ms[5:] or demo.push_ms)
        print(f"NV12 1280x720 push in the demo: median {np.median(a):.2f} ms over {a.size} frames")
    view.close()
    del demo, view
    return rc


if __name__ == "__main__":
    sys.exit(main())
