"""Headless tests of the native items (offscreen platform, software scene graph: no GPU, no camera, no visible window).

They exercise the real Qt paths: QML registration, ``updatePaintNode`` (allocate + memmove into a QSGGeometry),
the mannequin's GUI-thread animation timer and pointer handling, and the ``VideoFeed`` plane copy into Qt-owned
``QVideoFrame``s. The software adaptation does not rasterise custom geometry nodes, so pixels are checked elsewhere
(tests/app/items_demo.py --shots); here the vertex uploads and frame bytes are verified.
"""
from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QUICK_BACKEND", "software")

import time  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("PySide6.QtQuick")

from PySide6.QtCore import QByteArray, QEvent, QPointF, QRectF, Qt, QUrl  # noqa: E402
from PySide6.QtGui import QGuiApplication, QMouseEvent  # noqa: E402
from PySide6.QtMultimedia import QVideoFrame, QVideoFrameFormat, QVideoSink  # noqa: E402
from PySide6.QtQml import QQmlComponent  # noqa: E402
from PySide6.QtQuick import QQuickView  # noqa: E402

from posekiosk.app.items import register_types  # noqa: E402
from posekiosk.app.items.mannequin import MannequinItem, ease_in_out, spec_to_quat  # noqa: E402
from posekiosk.app.items.skeleton import SkeletonItem  # noqa: E402
from posekiosk.app.items.video import VideoFeed  # noqa: E402
from posekiosk.app.render import stroke_geo as sg  # noqa: E402
from posekiosk.core.camera import CameraModel  # noqa: E402
from posekiosk.core.skeleton_def import JOINT_INDEX, LANDMARK_INDEX, NUM_JOINTS, NUM_SEGMENTS  # noqa: E402
from posekiosk.core.types import BodyScale, Pose  # noqa: E402
from posekiosk.kinematics.anatomy import pose_from_spec  # noqa: E402
from posekiosk.scoring.synth import synth_observation  # noqa: E402


@pytest.fixture(scope="module")
def app():
    inst = QGuiApplication.instance() or QGuiApplication([])
    register_types()
    yield inst


def _view(app, qml: str, w: int, h: int) -> QQuickView:  # noqa: ANN001
    view = QQuickView()
    comp = QQmlComponent(view.engine())
    comp.setData(QByteArray(qml.encode()), QUrl("file:///items_test.qml"))
    obj = comp.create()
    assert obj is not None, [e.toString() for e in comp.errors()]
    view.setContent(QUrl("file:///items_test.qml"), comp, obj)
    view.resize(w, h)
    return view


def _render(app, view: QQuickView) -> None:  # noqa: ANN001
    for _ in range(3):
        app.processEvents()
    view.grabWindow()  # renders off screen: polish -> sync (updatePaintNode) -> render


def _find(root, name):  # noqa: ANN001, ANN202
    stack = [root]
    while stack:
        it = stack.pop()
        if it.objectName() == name:
            return it
        stack.extend(it.childItems())
    raise LookupError(name)


def _person() -> tuple[np.ndarray, np.ndarray]:
    cam = CameraModel.from_fov(1280, 720, hfov_deg=78.0, height_m=1.75, pitch_deg=14.0)
    obs = synth_observation(Pose.rest().quat, BodyScale.default(1.7), cam, np.array([0.0, 0.0, -2.7]), 0.0)
    return obs.xy.copy(), obs.conf.copy()


# ---------------------------------------------------------------------------------------------------- registration
def test_register_types_is_idempotent(app):
    register_types()
    register_types()
    view = _view(app, "import QtQuick\nimport Posekiosk.Native 1.0\nItem { SkeletonItem {} MannequinItem {} VideoFeed {} }",
                 50, 50)
    view.close()
    del view


# --------------------------------------------------------------------------------------------------- SkeletonItem
SKELETON_QML = """
import QtQuick
import Posekiosk.Native 1.0
Item {
    width: 600; height: 400
    SkeletonItem {
        objectName: "s"; anchors.fill: parent
        style: "live"; mirrored: true; sourceWidth: 1280; sourceHeight: 720; strokeWidth: 7
        sourceRect: Qt.rect(80, 0, 1120, 720)
    }
}
"""


def test_skeleton_item_uploads_exactly_the_prepared_vertices(app):
    view = _view(app, SKELETON_QML, 600, 400)
    item = _find(view.rootObject(), "s")
    assert isinstance(item, SkeletonItem)
    xy, conf = _person()
    close = np.linspace(0.0, 1.0, NUM_SEGMENTS).astype(np.float32)
    act = np.arange(NUM_SEGMENTS) % 3 != 0
    item.set_pose(xy, conf, close, act)
    _render(app, view)
    assert item.upload_count >= 1
    expected = sg.build_from_image(xy, (80, 0, 1120, 720), (600, 400), True, conf, close, act, item.stroke_style())
    assert item.last_vertex_count == expected.shape[0] > 0
    # Property changes rebuild; ghost draws fewer segments than live.
    n_live = item.last_vertex_count
    item.setProperty("style", "ghost")
    _render(app, view)
    assert 0 < item.last_vertex_count < n_live
    assert item.property("baseColor").name() == "#c8b6f2"  # ghost default: Theme.violet (pearl lavender)
    item.setProperty("baseColor", "#ff0000")
    assert item.property("baseColor").name() == "#ff0000"
    item.clear()
    _render(app, view)
    assert item.last_vertex_count == 0 and not item.property("hasPose")
    with pytest.raises(ValueError):
        item.set_pose(np.zeros((3, 2), np.float32))
    view.close()
    del view


def test_hidden_items_defer_their_rebuild_until_shown(app):
    view = _view(app, SKELETON_QML, 600, 400)
    item = _find(view.rootObject(), "s")
    xy, conf = _person()
    item.set_pose(xy, conf)
    _render(app, view)
    n0, uploads = item.last_vertex_count, item.upload_count
    item.setVisible(False)
    item.set_pose(xy, conf, np.zeros(NUM_SEGMENTS, np.float32), np.zeros(NUM_SEGMENTS, bool))  # all inactive
    _render(app, view)
    assert item.upload_count == uploads  # nothing built or copied while hidden
    item.setVisible(True)
    _render(app, view)
    assert item.upload_count > uploads and item.last_vertex_count != n0
    view.close()
    del view


def test_skeleton_item_survives_rapid_updates(app):
    view = _view(app, SKELETON_QML, 600, 400)
    item = _find(view.rootObject(), "s")
    xy, conf = _person()
    rng = np.random.default_rng(0)
    t0 = time.perf_counter()
    for i in range(40):
        item.set_pose(xy + rng.normal(0, 3, xy.shape).astype(np.float32), conf, rng.random(NUM_SEGMENTS), None)
        if i % 4 == 0:
            item.setProperty("strokeWidth", 5 + i % 7)
        _render(app, view)
    assert item.upload_count >= 40
    assert time.perf_counter() - t0 < 10.0
    view.close()
    del view


# -------------------------------------------------------------------------------------------------- MannequinItem
MANNEQUIN_QML = """
import QtQuick
import Posekiosk.Native 1.0
Item {
    width: 400; height: 600
    MannequinItem { objectName: "m"; anchors.fill: parent; yaw: 20; pitch: 6; mirrored: true }
}
"""


def _wait(app, cond, timeout: float = 3.0) -> bool:  # noqa: ANN001
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.005)
    return cond()


def test_mannequin_item_draws_poses_and_highlight(app):
    view = _view(app, MANNEQUIN_QML, 400, 600)
    item = _find(view.rootObject(), "m")
    assert isinstance(item, MannequinItem)
    _render(app, view)
    rest_count = item.last_vertex_count
    assert rest_count > 1000 and item.upload_count >= 1
    item.setPoseSpec({"l_shoulder": {"flexion": 160}, "r_knee": {"flexion": 60}})
    assert np.allclose(item.quaternions(), pose_from_spec({"l_shoulder": {"flexion": 160},
                                                          "r_knee": {"flexion": 60}}).quat, atol=1e-6)
    item.setProperty("highlight", ["l_upper_arm", "hamstrings"])
    item.setProperty("highlightPulse", False)
    _render(app, view)
    assert item.last_vertex_count > rest_count  # halos
    assert list(item.property("highlight")) == ["l_upper_arm", "hamstrings"]
    raw = pose_from_spec({"neck": {"lateral": 20}}).quat.astype("<f4").tobytes()
    item.setQuaternions(QByteArray(raw))
    assert np.allclose(item.quaternions(), np.frombuffer(raw, "<f4").reshape(NUM_JOINTS, 4), atol=1e-6)
    item.setProperty("drawStyle", "thumbnail")
    _render(app, view)
    assert item.build_ms > 0
    view.close()
    del view


def test_mannequin_play_path_eases_and_finishes(app):
    view = _view(app, MANNEQUIN_QML, 400, 600)
    item = _find(view.rootObject(), "m")
    finished = []
    item.pathFinished.connect(lambda: finished.append(True))
    item.setProperty("loop", False)
    a = {"l_shoulder": {"abduction": 0}}
    b = {"l_shoulder": {"abduction": 120}}
    item.playPath(a, b, 0.25)
    assert item.property("playing")
    mid = []
    assert _wait(app, lambda: (mid.append(item.quaternions()[JOINT_INDEX["l_shoulder"]].copy()) or bool(finished)))
    assert np.allclose(item.quaternions(), spec_to_quat(b), atol=1e-5)
    assert not item.property("playing")
    w = np.array([m[0] for m in mid])
    assert len(w) >= 3 and np.all(np.diff(w) <= 1e-6)  # monotone motion from A to B
    # Looping playback keeps going until stop().
    item.setProperty("loop", True)
    item.setProperty("holdSeconds", 0.05)
    item.playPath(a, b, 0.1)
    assert _wait(app, lambda: False, 0.35) is False and item.property("playing")
    item.stop()
    assert not item.property("playing")
    assert ease_in_out(0.0) == 0.0 and ease_in_out(1.0) == 1.0 and ease_in_out(0.5) == pytest.approx(0.5)
    view.close()
    del view


def test_mannequin_moves_along_the_anatomical_path(app):
    """playPath follows posekiosk.app.render.pose_path (not per-joint slerp): on the way from standing to "arms up" the
    wrists never cross the body's midline; startHoldSeconds sets the pause at the first pose on its own."""
    from posekiosk.app.render.pose_path import PosePath
    from posekiosk.kinematics.fk import pose_landmarks

    view = _view(app, MANNEQUIN_QML, 400, 600)
    item = _find(view.rootObject(), "m")
    up = {"l_shoulder": {"flexion": 172, "abduction": 14, "rotation": 90},
          "r_shoulder": {"flexion": 172, "abduction": 14, "rotation": 90}}
    item.setProperty("loop", False)
    item.playPath({}, up, 0.3)
    seen = []
    assert _wait(app, lambda: (seen.append(item.quaternions()) or not item.property("playing")))
    path = PosePath(spec_to_quat({}), spec_to_quat(up))
    for k in (0.25, 0.5, 0.75):
        assert np.allclose(np.abs(np.sum(item.path_pose(k) * path.at(k), axis=-1)), 1.0, atol=1e-5)
    lm, _ = pose_landmarks(np.stack(seen))
    across = np.maximum(-lm[:, LANDMARK_INDEX["l_wrist"], 0], lm[:, LANDMARK_INDEX["r_wrist"], 0])
    assert len(seen) >= 3 and float(across.max()) < 0.02  # the old slerp crossed them by about 0.16 stature
    assert item.property("startHoldSeconds") < 0
    item.setProperty("startHoldSeconds", 2.0)
    assert item.property("startHoldSeconds") == 2.0
    item.setProperty("startHoldSeconds", float("nan"))
    assert item.property("startHoldSeconds") < 0
    view.close()
    del view


def _mouse(kind: QEvent.Type, pos: QPointF, button=Qt.MouseButton.LeftButton) -> QMouseEvent:  # noqa: ANN001
    buttons = Qt.MouseButton.NoButton if kind == QEvent.Type.MouseButtonRelease else button
    return QMouseEvent(kind, pos, pos, pos, button, buttons, Qt.KeyboardModifier.NoModifier)


def test_mannequin_handles_emit_pointer_rays(app):
    view = _view(app, MANNEQUIN_QML, 400, 600)
    item = _find(view.rootObject(), "m")
    item.setPoseSpec({"l_shoulder": {"abduction": 70}})
    item.setProperty("interactive", True)
    _render(app, view)
    mesh = item._mesh
    assert mesh is not None and "l_wrist" in mesh.handle_names
    hx, hy = mesh.handle_xy[mesh.handle_names.index("l_wrist")]
    pressed, dragged, released = [], [], []
    item.handlePressed.connect(pressed.append)
    item.handleDragged.connect(lambda n, o, d: dragged.append((n, o, d)))
    item.handleReleased.connect(released.append)
    item.mousePressEvent(_mouse(QEvent.Type.MouseButtonPress, QPointF(hx + 2, hy - 1)))
    item.mouseMoveEvent(_mouse(QEvent.Type.MouseMove, QPointF(hx + 30, hy - 40)))
    item.mouseReleaseEvent(_mouse(QEvent.Type.MouseButtonRelease, QPointF(hx + 30, hy - 40)))
    assert pressed == ["l_wrist"] and released == ["l_wrist"]
    assert len(dragged) >= 2 and all(n == "l_wrist" for n, _, _ in dragged)
    _, o, d = dragged[0]
    wrist = item.joints()[JOINT_INDEX["l_wrist"]]
    o = np.array([o.x(), o.y(), o.z()])
    d = np.array([d.x(), d.y(), d.z()])
    assert np.linalg.norm(d) == pytest.approx(1.0, abs=1e-5)
    assert np.linalg.norm(np.cross(wrist - o, d)) < 0.02  # the press ray passes (almost) through the wrist
    # A press on empty space orbits the view instead of grabbing a handle.
    yaw0 = item.property("yaw")
    item.mousePressEvent(_mouse(QEvent.Type.MouseButtonPress, QPointF(5, 5)))
    item.mouseMoveEvent(_mouse(QEvent.Type.MouseMove, QPointF(105, 5)))
    item.mouseReleaseEvent(_mouse(QEvent.Type.MouseButtonRelease, QPointF(105, 5)))
    assert item.property("yaw") != yaw0 and pressed == ["l_wrist"]
    view.close()
    del view


def test_mannequin_receives_real_mouse_events(app):
    """Events delivered by Qt (not direct calls) reach the Python overrides: press / move / release and hover."""
    from PySide6.QtCore import QPoint
    from PySide6.QtTest import QTest

    view = _view(app, MANNEQUIN_QML, 400, 600)
    view.show()  # offscreen platform: no window appears on screen
    item = _find(view.rootObject(), "m")
    item.setPoseSpec({"l_shoulder": {"abduction": 70}})
    item.setProperty("interactive", True)
    _render(app, view)
    m = item._mesh
    hx, hy = (int(v) for v in m.handle_xy[m.handle_names.index("l_wrist")])
    got = []
    item.handlePressed.connect(lambda n: got.append(("press", n)))
    item.handleDragged.connect(lambda n, o, d: got.append(("drag", n)))
    item.handleReleased.connect(lambda n: got.append(("release", n)))
    QTest.mousePress(view, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(hx, hy))
    QTest.mouseMove(view, QPoint(hx + 20, hy - 20))
    QTest.mouseRelease(view, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(hx + 20, hy - 20))
    app.processEvents()
    assert got[0] == ("press", "l_wrist") and got[-1] == ("release", "l_wrist") and ("drag", "l_wrist") in got
    QTest.mouseMove(view, QPoint(hx, hy))
    app.processEvents()
    assert item._hover == "l_wrist"
    view.close()
    del view


# ------------------------------------------------------------------------------------------------------- VideoFeed
def _nv12_pattern(w: int, h: int) -> np.ndarray:
    y = (np.add.outer(np.arange(h), np.arange(w)) % 220 + 16).astype(np.uint8)
    uv = np.empty((h // 2, w), np.uint8)
    uv[:, 0::2] = (np.arange(w // 2) % 200 + 28).astype(np.uint8)[None, :]
    uv[:, 1::2] = (np.arange(h // 2) % 200 + 28).astype(np.uint8)[:, None]
    return np.concatenate((y, uv))


def _plane_rows(frame: QVideoFrame, plane: int, rows: int, row_bytes: int) -> np.ndarray:
    bpl = frame.bytesPerLine(plane)
    return np.frombuffer(frame.bits(plane), np.uint8)[: rows * bpl].reshape(rows, bpl)[:, :row_bytes].copy()


def test_video_feed_copies_nv12_planes_exactly(app):
    sink = QVideoSink()
    feed = VideoFeed()
    feed.videoSink = sink
    w, h = 1280, 720
    px = _nv12_pattern(w, h)
    assert feed.push_frame(px, "nv12", w, h, 7)
    frame = sink.videoFrame()
    assert frame.isValid() and frame.width() == w and frame.height() == h
    assert frame.pixelFormat() == QVideoFrameFormat.PixelFormat.Format_NV12
    assert frame.startTime() == 7 and feed.property("frameId") == 7
    assert frame.map(QVideoFrame.MapMode.ReadOnly)
    try:
        assert np.array_equal(_plane_rows(frame, 0, h, w), px[:h])
        assert np.array_equal(_plane_rows(frame, 1, h // 2, w), px[h:])
    finally:
        frame.unmap()
    assert feed.property("frameWidth") == w and feed.property("frameHeight") == h


def test_video_feed_bgr_and_bgra_and_bad_input(app):
    sink = QVideoSink()
    feed = VideoFeed()
    feed.videoSink = sink
    w, h = 64, 48
    rng = np.random.default_rng(5)
    bgr = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    assert feed.push_frame(bgr, "bgr", w, h, 1)
    f = sink.videoFrame()
    assert f.pixelFormat() == QVideoFrameFormat.PixelFormat.Format_BGRX8888
    assert f.map(QVideoFrame.MapMode.ReadOnly)
    try:
        px = _plane_rows(f, 0, h, w * 4).reshape(h, w, 4)
    finally:
        f.unmap()
    assert np.array_equal(px[..., :3], bgr) and np.all(px[..., 3] == 255)
    bgra = rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
    assert feed.push_frame(bgra, "bgra", w, h, 2)
    f = sink.videoFrame()
    assert f.pixelFormat() == QVideoFrameFormat.PixelFormat.Format_BGRA8888
    # Bad input is rejected without touching the sink.
    assert not feed.push_frame(bgr, "nv12", w, h, 3)  # wrong size for NV12
    assert not feed.push_frame(bgr.astype(np.float32), "bgr", w, h, 3)
    assert not feed.push_frame(bgr, "yuy2", w, h, 3)
    assert not feed.push_frame(_nv12_pattern(64, 48)[:, :63].copy(), "nv12", 63, 48, 3)
    assert sink.videoFrame().startTime() == 2
    feed.setProperty("active", False)
    assert not feed.push_frame(bgra, "bgra", w, h, 4)
    assert not sink.videoFrame().isValid()  # cleared
    feed.setProperty("active", True)
    feed.videoSink = None
    assert not feed.push_frame(bgra, "bgra", w, h, 5)


def test_video_feed_in_qml_and_push_cost(app):
    qml = """
import QtQuick
import QtMultimedia
import Posekiosk.Native 1.0
Item {
    width: 320; height: 180
    VideoOutput { id: out; anchors.fill: parent; mirrored: true }
    VideoFeed { objectName: "feed"; videoSink: out.videoSink }
}
"""
    view = _view(app, qml, 320, 180)
    feed = view.rootObject().findChild(VideoFeed, "feed")
    assert isinstance(feed.videoSink, QVideoSink)
    px = _nv12_pattern(1920, 1080)
    times = []
    for i in range(25):
        t0 = time.perf_counter()
        assert feed.push_frame(px, "nv12", 1920, 1080, i)
        times.append((time.perf_counter() - t0) * 1000.0)
    _render(app, view)
    assert feed.videoSink.videoSize().width() == 1920
    med = float(np.median(times[5:]))
    print(f"1920x1080 NV12 push (copy into a Qt-owned QVideoFrame + setVideoFrame): median {med:.2f} ms")
    assert med < 25.0
    view.close()
    del view


# ------------------------------------------------------------------------------------------ source space (S12)
def test_skeleton_built_in_source_space_moves_without_a_rebuild(app):
    """The live skeleton is built once per pose in image pixels; a crop that eases (auto-framing) only moves its
    transform node. A zoom of more than 10 % rebuilds (stroke widths are in canvas units)."""
    view = _view(app, SKELETON_QML, 600, 400)
    item = _find(view.rootObject(), "s")
    assert item.source_space
    xy, conf = _person()
    item.set_pose(xy, conf)
    _render(app, view)
    builds, uploads = item.build_count, item.upload_count
    for dx in range(1, 11):  # a pan of 10 px, one per frame
        item.setProperty("sourceRect", QRectF(80 + dx, 0, 1120, 720))
        _render(app, view)
    assert item.build_count == builds and item.upload_count == uploads
    sx, sy, tx, ty = item._xform
    assert sx == pytest.approx(-600 / 1120) and tx == pytest.approx(600 + 600 / 1120 * 90)  # mirrored mapping
    item.setProperty("sourceRect", QRectF(90, 0, 1120 * 0.95, 720 * 0.95))  # 5 % zoom: still no rebuild
    _render(app, view)
    assert item.build_count == builds
    item.setProperty("sourceRect", QRectF(90, 0, 1120 * 0.8, 720 * 0.8))  # 25 %: rebuilt for the new stroke scale
    _render(app, view)
    assert item.build_count == builds + 1
    item.set_pose(xy + 1.0, conf)  # a new pose always rebuilds
    _render(app, view)
    assert item.build_count == builds + 2
    view.close()
    del view


# ---------------------------------------------------------------------------------------------- releasing (S9)
LEAK_QML = """
import QtQuick
import Posekiosk.Native 1.0
Item {
    id: root
    width: 400; height: 600
    property bool on: true
    Loader {
        objectName: "loader"
        anchors.fill: parent
        active: root.on
        sourceComponent: Item {
            anchors.fill: parent
            Repeater { model: 3; SkeletonItem { anchors.fill: parent; objectName: "leakSkeleton" } }
            MannequinItem { anchors.fill: parent; objectName: "leakMannequin" }
        }
    }
}
"""


def test_unloaded_items_keep_no_buffers(app):
    """PySide6 6.12 keeps the Python wrapper of every QML-created Python item after its C++ object is gone; what it
    holds must be released when the item leaves its window: 30 Loader cycles leave no dead wrapper with vertex
    buffers, meshes or pose arrays (the wrapper_leak.py pattern)."""
    import gc

    import shiboken6

    from posekiosk.app.items.skeleton import VertexBufferItem

    view = _view(app, LEAK_QML, 400, 600)
    root = view.rootObject()
    xy, conf = _person()
    for _cycle in range(30):
        root.setProperty("on", True)
        _render(app, view)
        stack, made = [root], 0
        while stack:
            it = stack.pop()
            stack.extend(it.childItems())
            if it.objectName() == "leakSkeleton":
                it.set_pose(xy, conf)
                made += 1
            elif it.objectName() == "leakMannequin":
                it.playPath({}, {"l_shoulder": {"flexion": 90}}, 0.5)
                made += 1
        assert made == 4
        _render(app, view)
        root.setProperty("on", False)
        _render(app, view)
    view.engine().collectGarbage()
    gc.collect()
    dead = [o for o in gc.get_objects() if isinstance(o, VertexBufferItem) and not shiboken6.isValid(o)]
    holding = [type(o).__name__ for o in dead if o.holds_buffers()]
    assert holding == [], f"{len(holding)} of {len(dead)} dead wrappers still hold buffers"
    view.close()
    del view


def test_a_released_mannequin_keeps_no_mesh_and_stops_ticking(app):
    """Defect 4 of the 2026-11-15 stability run: MannequinItem defined ``_release`` twice - the pointer release
    (mouse / touch up) replaced the buffer release - so a coach figure that left its window kept its mesh, path and
    joints (about 1.4 MB per Pose Studio visit in the memory probe) and its timer."""
    from posekiosk.app.items.mannequin import MannequinItem as M

    assert M._release is not M._pointer_release
    view = _view(app, MANNEQUIN_QML, 400, 600)
    item = _find(view.rootObject(), "m")
    item.playPath({}, {"l_shoulder": {"flexion": 90}}, 0.6)
    _render(app, view)
    _wait(app, lambda: item._mesh is not None, 2.0)
    assert item.holds_buffers()
    item.release()  # what releaseResources / leaving the window run
    assert not item.holds_buffers() and not item._wake.isActive()
    assert item._mesh is None and item._path is None and item._joints is None
    view.close()
    del view


FEED_QML = """
import QtQuick
import QtMultimedia
import Posekiosk.Native 1.0
Item {
    width: 200; height: 200
    property bool on: false
    Loader {
        anchors.fill: parent
        active: parent.on
        sourceComponent: Item {
            anchors.fill: parent
            VideoFeed { objectName: "pageFeed"; videoSink: out.videoSink }
            VideoOutput { id: out; anchors.fill: parent }
        }
    }
}
"""


def test_a_destroyed_video_feed_keeps_no_frames(app):
    """Defect 4 of the 2026-11-15 stability run (app memory +130-190 MB/h): PySide keeps the wrapper of a QML-created
    VideoFeed after the feed is destroyed, and the wrapper kept its frame ring - three 1080p NV12 frames, ~9 MB - for
    every admin page with the live picture ever shown. A destroyed feed now lets go of every frame and sink."""
    import gc

    import shiboken6
    from PySide6.QtCore import QCoreApplication, QEvent

    view = _view(app, FEED_QML, 200, 200)
    root = view.rootObject()
    pixels = np.zeros((1080 * 3 // 2, 1920), np.uint8)
    for _cycle in range(8):
        root.setProperty("on", True)
        _render(app, view)
        page = root.childItems()[0].childItems()[0]
        feed = next(c for c in page.children() if isinstance(c, VideoFeed))
        for k in range(5):
            assert feed.push_frame(pixels, "nv12", 1920, 1080, k)
        assert feed.holds_frames() and feed.allocations == 3
        del feed, page
        root.setProperty("on", False)
        for _ in range(3):
            app.processEvents()
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    view.engine().collectGarbage()
    gc.collect()
    dead = [o for o in gc.get_objects() if isinstance(o, VideoFeed) and not shiboken6.isValid(o)]
    assert len(dead) >= 8  # (the PySide behaviour this works around)
    assert [o for o in dead if o.holds_frames()] == []
    view.close()
    del view


def test_a_feed_whose_sink_was_deleted_never_raises_into_the_frame_handler(app):
    """A sink deleted under the feed (its VideoOutput went first) is dropped, never an exception per frame: an
    exception in the frame handler stopped people, players and overlays from updating."""
    feed = VideoFeed()
    sink = QVideoSink()
    feed.setProperty("videoSink", sink)
    pixels = np.zeros((360 * 3 // 2, 640), np.uint8)
    assert feed.push_frame(pixels, "nv12", 640, 360, 1)
    import shiboken6

    shiboken6.delete(sink)
    assert feed.push_frame(pixels, "nv12", 640, 360, 2) is True  # copied; no sink to show it on any more
    assert feed.sink_count() == 0
    feed.release()
    assert not feed.holds_frames()


# ------------------------------------------------------------------------- scene-graph node ownership (2026-11-15)
def test_a_node_handed_to_the_scene_graph_is_never_deleted_by_its_python_wrapper():
    """The access violation on leaving an admin page with the live picture: PySide6 moves the node *returned* by
    updatePaintNode to C++, but a geometry node appended below it stays owned by its Python wrapper, which deleted it
    (removing it from its parent) while the render thread drew it. ``hand_to_scene_graph`` gives it to C++."""
    import gc

    import shiboken6
    from PySide6.QtQuick import QSGGeometryNode, QSGNode, QSGTransformNode

    from posekiosk.app.items import skeleton
    from posekiosk.app.items.skeleton import hand_to_scene_graph

    # the shiboken6 call is found (a PySide upgrade that renames it must be noticed: the fallback keeps wrappers)
    assert skeleton._release_ownership is not None
    for handed in (False, True):
        parent, child = QSGTransformNode(), QSGGeometryNode()
        parent.appendChildNode(child)
        child.setFlag(QSGNode.Flag.OwnedByParent)
        if handed:
            hand_to_scene_graph(child)
            assert not shiboken6.ownedByPython(child)
        del child
        gc.collect()
        # without the hand-over the wrapper deleted the node under the scene graph's feet (the bug)
        assert parent.childCount() == (1 if handed else 0)
        if handed:
            assert isinstance(parent.firstChild(), QSGGeometryNode)
        del parent  # (deletes its OwnedByParent child once, in C++)
        gc.collect()


def test_release_ownership_keeps_the_gil_and_the_fallback_never_deletes_twice(monkeypatch):
    """Review of the stability fixes. (1) ``releaseOwnership`` changes Python object state and runs on the render
    thread: it must be called with the GIL held (``ctypes.PyDLL``; a ``CDLL`` call releases the GIL). (2) The fallback
    (symbol missing after a PySide upgrade) keeps Python-owned wrappers; when the scene graph deletes such a node the
    C++ destructor invalidates the wrapper, so the list cleared at interpreter exit deletes nothing a second time."""
    import ctypes

    import shiboken6
    from PySide6.QtQuick import QSGGeometryNode, QSGNode, QSGTransformNode

    from posekiosk.app.items import skeleton

    fn = skeleton._release_ownership
    assert fn is not None and fn._flags_ & ctypes._FUNCFLAG_PYTHONAPI, "releaseOwnership would run without the GIL"
    kept: list = []
    monkeypatch.setattr(skeleton, "_release_ownership", None)
    monkeypatch.setattr(skeleton, "_kept_wrappers", kept)
    parent, child = QSGTransformNode(), QSGGeometryNode()
    parent.appendChildNode(child)
    child.setFlag(QSGNode.Flag.OwnedByParent)
    skeleton.hand_to_scene_graph(child)
    assert kept == [child] and shiboken6.isValid(child)
    shiboken6.delete(parent)  # what the scene graph does: the root and its OwnedByParent child go (C++)
    assert not shiboken6.isValid(kept[0])  # nothing left for the wrapper to delete at exit
    del child
    kept.clear()  # (the interpreter-exit path: must not crash)


LIVE_QML = """
import QtQuick
import Posekiosk.Native 1.0
Item {
    width: 400; height: 300
    property bool on: false
    Loader {
        anchors.fill: parent
        active: parent.on
        sourceComponent: Item {
            anchors.fill: parent
            Repeater { model: 4; SkeletonItem { anchors.fill: parent; objectName: "liveSkeleton"; sourceWidth: 1280;
                                                sourceHeight: 720 } }
            MannequinItem { anchors.fill: parent; objectName: "liveMannequin" }
        }
    }
}
"""


def test_no_scene_graph_node_is_owned_or_kept_by_python(app, monkeypatch):
    """Every node an item's updatePaintNode builds belongs to the scene graph (root and the geometry node below the
    transform node), no item keeps a node wrapper between frames, and items keep uploading through many build /
    tear-down cycles of a page (the AdmLiveView pattern: a Repeater of SkeletonItems in a Loader)."""
    import gc

    import shiboken6
    from PySide6.QtQuick import QSGGeometry, QSGNode

    from posekiosk.app.items.skeleton import VertexBufferItem

    seen: list[bool | None] = []  #: new subtrees: is the node below the root owned by Python?
    roots: list[bool] = []  #: later frames: is the root handed back as ``old`` owned by Python?
    real = VertexBufferItem.updatePaintNode

    def spy(self, old, data):  # noqa: ANN001, ANN202
        if old is not None:
            roots.append(shiboken6.ownedByPython(old))
        root = real(self, old, data)
        if root is not None and old is None:  # (the root itself passes to C++ when this override returns)
            child = root.firstChild()
            seen.append(None if child is None else shiboken6.ownedByPython(child))
        return root

    monkeypatch.setattr(VertexBufferItem, "updatePaintNode", spy)
    view = _view(app, LIVE_QML, 400, 300)
    root = view.rootObject()
    xy, conf = _person()
    uploads = 0
    for _cycle in range(25):
        root.setProperty("on", True)
        _render(app, view)
        stack, items = [root], []
        while stack:
            it = stack.pop()
            stack.extend(it.childItems())
            if it.objectName() == "liveSkeleton":
                it.set_pose(xy, conf)
                items.append(it)
            elif it.objectName() == "liveMannequin":
                it.playPath({}, {"l_shoulder": {"flexion": 90}}, 0.5)
                items.append(it)
        _render(app, view)
        _render(app, view)
        assert len(items) == 5
        for it in items:
            kept = [k for k, v in vars(it).items() if isinstance(v, (QSGNode, QSGGeometry))]
            assert kept == [], f"{type(it).__name__} keeps scene-graph wrappers: {kept}"
        uploads += sum(it.upload_count for it in items if isinstance(it, VertexBufferItem))
        root.setProperty("on", False)
        _render(app, view)
        gc.collect()
    assert seen and all(c in (None, False) for c in seen), seen[:5]
    assert seen.count(False) >= 25 * 4  # the transform-node path (SkeletonItem) was exercised every cycle
    assert roots and not any(roots)
    assert uploads >= 25 * 4
    view.close()
    del view


# --------------------------------------------------------------------------------------- mannequin cost (S8)
def test_mannequin_ticks_on_the_frame_clock_only_while_seen(app):
    """No tick, kinematics or mesh while the coach is hidden or faded out; at most maxFps ticks a second (auto: 30 for a
    figure under 1200 units tall); a finished non-looping path stops ticking."""
    view = _view(app, MANNEQUIN_QML, 400, 600)
    item = _find(view.rootObject(), "m")
    assert item.property("maxFps") == 0 and item._fps() == 30.0
    item.setProperty("highlight", [])
    item.setProperty("loop", True)
    item.setProperty("holdSeconds", 0.0)
    item.setProperty("startHoldSeconds", 0.0)
    item.playPath({}, {"l_shoulder": {"abduction": 150}}, 0.6)
    _wait(app, lambda: False, 0.3)
    n0, t0 = item.tick_count, time.monotonic()
    _wait(app, lambda: False, 1.0)
    rate = (item.tick_count - n0) / (time.monotonic() - t0)
    assert 5 < rate <= 33, rate
    item.setVisible(False)
    _wait(app, lambda: False, 0.1)
    n1 = item.tick_count
    _wait(app, lambda: False, 0.6)
    assert item.tick_count == n1, "ticked while hidden"
    item.setVisible(True)
    view.rootObject().setOpacity(0.0)
    _wait(app, lambda: False, 0.3)
    n2 = item.tick_count
    _wait(app, lambda: False, 0.6)
    assert item.tick_count == n2, "ticked while faded out"
    view.rootObject().setOpacity(1.0)
    assert _wait(app, lambda: item.tick_count > n2 + 3, 2.0), "did not resume when faded in"
    item.setProperty("maxFps", 10)
    n3, t3 = item.tick_count, time.monotonic()
    _wait(app, lambda: False, 1.0)
    assert (item.tick_count - n3) / (time.monotonic() - t3) <= 12
    item.setProperty("loop", False)
    item.playPath({}, {"l_shoulder": {"abduction": 60}}, 0.2)
    assert _wait(app, lambda: not item.property("playing"), 2.0)
    n4 = item.tick_count
    _wait(app, lambda: False, 0.5)
    assert item.tick_count == n4 and not item._wake.isActive(), "ticked while holding a finished pose"
    view.close()
    del view
