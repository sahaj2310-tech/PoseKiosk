"""Render a contact sheet of the coach mannequin: many poses and views, full height and as 200 px thumbnails.

Development / visual-review tool for ``posekiosk/app/render/mannequin_geo.py`` (not collected by pytest). The real
``MannequinItem`` draws into a window that is never shown; ``grabWindow()`` renders it offscreen through Direct3D 11
(the software scene graph does not draw custom geometry nodes), so nothing appears on the screen.

    python tests/app/games/mannequin_sheet.py                       # var/shots/mannequin_sheet.png
    python tests/app/games/mannequin_sheet.py --out var/shots/m.png --bench
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

#: Poses as exercise-file specs (front-observable library moves and a few harder ones).
POSES: dict[str, dict] = {
    "rest": {},
    "neck_tilt": {"neck": {"lateral": 26}, "head": {"lateral": 10}},
    "side_bend": {"spine": {"lateral": 16}, "chest": {"lateral": 13}, "l_shoulder": {"flexion": -24, "abduction": 56,
                  "rotation": -70}, "l_elbow": {"flexion": 122}, "r_clavicle": {"elevation": 20},
                  "r_shoulder": {"abduction": 175}, "l_hip": {"abduction": 14}, "r_hip": {"abduction": 14}},
    "arms_up": {"l_shoulder": {"abduction": 165}, "r_shoulder": {"abduction": 165}},
    "t_pose": {"l_shoulder": {"abduction": 90}, "r_shoulder": {"abduction": 90}},
    "cross_body": {"r_shoulder": {"flexion": 90, "abduction": -35}, "l_shoulder": {"flexion": 70, "rotation": 60},
                   "l_elbow": {"flexion": 110}, "neck": {"twist": 35}},
    "overhead_elbow": {"r_shoulder": {"flexion": 165, "abduction": 10}, "r_elbow": {"flexion": 140},
                       "l_shoulder": {"flexion": 150, "abduction": -10}, "l_elbow": {"flexion": 110}},
    "forward_fold": {"pelvis": {"flexion": 70}, "l_hip": {"flexion": 70}, "r_hip": {"flexion": 70},
                     "spine": {"flexion": 28}, "chest": {"flexion": 24}, "neck": {"flexion": 18},
                     "l_shoulder": {"flexion": 125}, "r_shoulder": {"flexion": 125}},
    "lunge": {"l_hip": {"flexion": 70, "abduction": 4}, "l_knee": {"flexion": 75}, "l_ankle": {"dorsiflexion": 5},
              "r_hip": {"flexion": -50, "abduction": 4}, "r_knee": {"flexion": 20}, "r_ankle": {"dorsiflexion": -20},
              "spine": {"flexion": 4}, "l_shoulder": {"flexion": 45}, "r_shoulder": {"flexion": 45}},
    "knee_hug": {"r_hip": {"flexion": 100}, "r_knee": {"flexion": 110},
                 "l_shoulder": {"flexion": 55, "abduction": -10}, "r_shoulder": {"flexion": 55, "abduction": -10},
                 "l_elbow": {"flexion": 80}, "r_elbow": {"flexion": 80}},
    "squat_twist": {"l_hip": {"flexion": 70, "abduction": 30}, "r_hip": {"flexion": 70, "abduction": 30},
                    "l_knee": {"flexion": 80}, "r_knee": {"flexion": 80}, "spine": {"twist": 20, "flexion": 15},
                    "chest": {"twist": 15}, "l_shoulder": {"flexion": 40}, "r_shoulder": {"flexion": 40}},
}

#: (pose, yaw, pitch, label, highlight) of the big figures.
BIG = (
    ("rest", 0, 6, "front", []), ("rest", 35, 6, "3/4", []), ("rest", 90, 6, "side", []), ("rest", 180, 6, "back", []),
    ("neck_tilt", 0, 6, "neck tilt", ["neck"]), ("side_bend", 0, 6, "side bend", ["trunk"]),
    ("arms_up", 25, 6, "arms up", ["shoulders"]), ("forward_fold", 0, 6, "fold front", ["hamstrings"]),
    ("forward_fold", 90, 6, "fold side", []), ("lunge", 70, 6, "lunge", []), ("knee_hug", 30, 6, "knee hug", []),
    ("rest", 20, 70, "top", []),
)
THUMBS = ("rest", "neck_tilt", "side_bend", "arms_up", "t_pose", "cross_body", "overhead_elbow", "forward_fold",
          "lunge", "knee_hug", "squat_twist")


def qml_source(big_w: int, big_h: int, cols: int, thumb: int, only: str = "", thumbs: bool = True,
               zoom: float = 1.0, panel: str = "#150F3D", window: str = "#0A0720") -> tuple[str, int, int]:
    big = [b for b in BIG if not only or any(o.strip() == b[3] for o in only.split(","))]
    rows = (len(big) + cols - 1) // cols
    gap = 24
    w = cols * big_w + (cols + 1) * gap
    th_cols = max(1, (w - gap) // (thumb + gap))
    th_rows = (len(THUMBS) + th_cols - 1) // th_cols
    if not thumbs:
        th_rows = 0
    h = rows * (big_h + 60 + gap) + gap + th_rows * (thumb + gap) + gap + 60
    items = []
    for i, (pose, yaw, pitch, label, hl) in enumerate(big):
        x = gap + (i % cols) * (big_w + gap)
        y = gap + (i // cols) * (big_h + 60 + gap)
        items.append(f"""
    Rectangle {{ x: {x}; y: {y}; width: {big_w}; height: {big_h}; color: "{panel}"; radius: 24 }}
    MannequinItem {{ x: {x}; y: {y}; width: {big_w}; height: {big_h}; mirrored: true; yaw: {yaw}; pitch: {pitch}
        zoom: {zoom}; highlight: {json.dumps(hl)}; highlightPulse: false
        Component.onCompleted: setPoseSpec({json.dumps(POSES[pose])}) }}
    Text {{ x: {x + 16}; y: {y + big_h + 8}; text: "{label}"; color: "#8FA1B3"; font.pixelSize: 32 }}""")
    y0 = gap + rows * (big_h + 60 + gap) + 40
    for i, pose in enumerate(THUMBS if thumbs else ()):
        x = gap + (i % th_cols) * (thumb + gap)
        y = y0 + (i // th_cols) * (thumb + gap)
        items.append(f"""
    Rectangle {{ x: {x}; y: {y}; width: {thumb}; height: {thumb}; color: "{panel}"; radius: 16 }}
    MannequinItem {{ x: {x}; y: {y}; width: {thumb}; height: {thumb}; mirrored: true; drawStyle: "thumbnail"; yaw: 20
        Component.onCompleted: setPoseSpec({json.dumps(POSES[pose])}) }}""")
    src = f"""
import QtQuick
import QtQuick.Window
import Posekiosk.Native
Window {{
  width: {w}; height: {h}; color: "{window}"; visible: false
  Item {{
    anchors.fill: parent
{''.join(items)}
  }}
}}"""
    return src, w, h


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "var" / "shots" / "mannequin_sheet.png")
    ap.add_argument("--big", default="420x1000", help="size of the big figures")
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--thumb", type=int, default=200)
    ap.add_argument("--scale", type=float, default=1.0, help="scale of the saved picture")
    ap.add_argument("--bench", action="store_true", help="also time the mesh build of each big figure")
    ap.add_argument("--only", default="", help="comma-separated labels of the big figures to draw (default: all)")
    ap.add_argument("--no-thumbs", action="store_true")
    ap.add_argument("--zoom", type=float, default=1.0)
    ap.add_argument("--panel", default="#150F3D", help="card colour behind each figure (default: Aurora Night indigo)")
    ap.add_argument("--window", default="#0A0720", help="sheet background")
    args = ap.parse_args(argv)
    os.environ.setdefault("QSG_RENDER_LOOP", "basic")
    os.environ["QT_ENABLE_HIGHDPI_SCALING"] = "0"

    from PySide6.QtCore import QSizeF, Qt, QUrl
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtQml import QQmlApplicationEngine
    from PySide6.QtQuick import QQuickWindow, QSGRendererInterface

    from posekiosk.app.items import register_types

    QQuickWindow.setGraphicsApi(QSGRendererInterface.GraphicsApi.Direct3D11)
    app = QGuiApplication.instance() or QGuiApplication(sys.argv[:1])
    register_types()
    bw, bh = (int(v) for v in args.big.split("x"))
    src, w, h = qml_source(bw, bh, args.cols, args.thumb, args.only, not args.no_thumbs, args.zoom, args.panel,
                           args.window)
    engine = QQmlApplicationEngine()
    engine.loadData(src.encode("utf-8"), QUrl.fromLocalFile(str(ROOT / "sheet.qml")))
    roots = engine.rootObjects()
    if not roots:
        print("QML failed to load")
        return 2
    win = roots[0]
    win.contentItem().setSize(QSizeF(w, h))
    t_end = time.monotonic() + 1.5
    while time.monotonic() < t_end:
        app.processEvents()
        time.sleep(0.01)
    image = win.grabWindow()
    if args.scale != 1.0:
        image = image.scaled(int(w * args.scale), int(h * args.scale), Qt.AspectRatioMode.KeepAspectRatio,
                             Qt.TransformationMode.SmoothTransformation)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    image.save(str(args.out))
    print(f"saved {args.out} ({image.width()}x{image.height()})")
    if args.bench:
        import numpy as np

        from posekiosk.app.render import mannequin_geo as mg
        from posekiosk.kinematics.anatomy import pose_from_spec
        from posekiosk.kinematics.fk import grounded_joints

        for pose, yaw, pitch, label, hl in BIG:
            j, _, lm = grounded_joints(pose_from_spec(POSES[pose]).quat)
            j, lm = np.asarray(j, np.float32), np.asarray(lm, np.float32)
            view = mg.View(width=bw, height=bh, yaw_deg=yaw, pitch_deg=pitch, mirrored=True)
            style = mg.MannequinStyle.coach(highlight=mg.highlight_mask(hl))
            for _ in range(5):
                mg.build(j, lm, view, style)
            t0 = time.perf_counter()
            for _ in range(40):
                mesh = mg.build(j, lm, view, style)
            print(f"  {label:12s} {(time.perf_counter() - t0) / 40 * 1000:.2f} ms  {mesh.vertices.shape[0]} vertices")
    win.close()
    del engine
    return 0


if __name__ == "__main__":
    sys.exit(main())
