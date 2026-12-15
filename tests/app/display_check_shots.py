"""Screenshots of the start-up display check (posekiosk/app/displayfit.py, screens/DisplayCheck.qml) on tower, portrait and
landscape screens, in Korean and English, with a choice highlighted.

Development / visual-review tool (not collected by pytest). Each picture comes from its own child process running the
real application exactly like ``python -m posekiosk.app --sim attract --preview WxH --display-check``, with its window
never shown (``grabWindow()`` renders offscreen) and a throw-away data folder (nothing is remembered). Pictures go to
``var/shots/fit_<aspect>_<lang>_<choice>.png`` at ``--scale``.

Examples (from the project root, venv interpreter)::

    python tests/app/display_check_shots.py                                  # tower, portrait, landscape; ko
    python tests/app/display_check_shots.py --lang ko,en --choices auto,tower,rotate_90
    python tests/app/display_check_shots.py --aspects bar --choices auto      # 3840 x 1337 reported landscape
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
SHOTS = ROOT / "var" / "shots"
#: Window sizes per screen (pixels = canvas units with high-DPI scaling off). "bar" is the kiosk panel as Windows
#: reports it unrotated (the preview has no real monitor behind it, so the rotation is forced to 90 there).
ASPECTS = {"tower": (1337, 3840), "portrait": (1080, 1920), "landscape": (2560, 1440), "bar": (3840, 1337),
           "square": (1280, 1024)}

CHILD = r"""
import json, os, sys, threading, time
threading.Timer(90, lambda: os._exit(9)).start()             # watchdog: never hang
args = json.loads(sys.argv[1])
from PySide6.QtCore import QCoreApplication, QEventLoop, Qt
from posekiosk.app.application import AppContext, Options, qt_messages

def spin(seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        QCoreApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
        time.sleep(0.01)

w, h = args["size"]
ctx = AppContext(Options(sim="attract", preview=f"{w}x{h}", mute=True, configure_logging=False, show=False,
                         rotate=args["rotate"], lang=args["lang"], data_dir=args["data"], display_check=True,
                         overrides=["display.fit_prompt_seconds=120"])).build()
fit = ctx.display_fit
spin(1.5)
if args["choice"] != fit.property("current"):
    fit.highlight(args["choice"])
spin(1.5)
win = ctx.window
image = win.grabWindow()
image.setDevicePixelRatio(1.0)
scale = float(args["scale"])
small = image.scaled(int(image.width() * scale), int(image.height() * scale), Qt.AspectRatioMode.KeepAspectRatio,
                     Qt.TransformationMode.SmoothTransformation)
ok = small.save(args["out"])
print("REPORT " + json.dumps({"ok": ok, "open": bool(fit.property("open")), "current": fit.property("current"),
                              "size": [image.width(), image.height()], "qt_warnings": qt_messages}))
sys.stdout.flush()
os._exit(0)
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aspects", default="tower,portrait,landscape", help=f"comma list of {', '.join(ASPECTS)}")
    ap.add_argument("--lang", default="ko", help="comma list of ko, en")
    ap.add_argument("--choices", default="auto", help="comma list of auto, tower, rotate_90, rotate_270")
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--out", type=pathlib.Path, default=SHOTS)
    ap.add_argument("--software", action="store_true", help="offscreen platform + software scene graph")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, QT_ENABLE_HIGHDPI_SCALING="0", QSG_RENDER_LOOP="basic", PYTHONPATH=str(ROOT),
               PYTHONIOENCODING="utf-8")
    if args.software:
        env.update(QT_QPA_PLATFORM="offscreen", QT_QUICK_BACKEND="software",
                   QT_QPA_FONTDIR=str(ROOT / "posekiosk" / "app" / "assets" / "fonts"))
    failures = 0
    for aspect in [a for a in args.aspects.split(",") if a]:
        for lang in [x for x in args.lang.split(",") if x]:
            for choice in [c for c in args.choices.split(",") if c]:
                out = args.out / f"fit_{aspect}_{lang}_{choice}.png"
                with tempfile.TemporaryDirectory(prefix="posekiosk-fit-") as data:
                    spec = {"size": ASPECTS[aspect], "lang": lang, "choice": choice, "data": data, "out": str(out),
                            "scale": args.scale, "rotate": "90" if aspect == "bar" else "config"}
                    done = subprocess.run([sys.executable, "-c", CHILD, json.dumps(spec)], cwd=str(ROOT), env=env,
                                          capture_output=True, text=True, encoding="utf-8", errors="replace",
                                          timeout=120)
                lines = [ln for ln in done.stdout.splitlines() if ln.startswith("REPORT ")]
                if done.returncode != 0 or not lines:
                    failures += 1
                    print(f"FAILED {out.name}: exit {done.returncode}\n{done.stderr[-3000:]}")
                    continue
                rep = json.loads(lines[-1][len("REPORT "):])
                print(f"{out}  {rep['size']}  current={rep['current']}  warnings={len(rep['qt_warnings'])}")
                for _, text in rep["qt_warnings"]:
                    print("   ", text)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
