"""Walk the real application against a running engine and render screenshots of every phase (not collected by pytest).

Integration tool: start the engine first (no camera needed)::

    python -m posekiosk.engine --replay research/tmp/replay/two_people.npy
    python tests/app/engine_walk.py                       # every phase, tower 1337 x 3840
    python tests/app/engine_walk.py --phases visitor --aspect landscape --prefix land_
    python tests/app/engine_walk.py --phases duel wall2 --geometry --prefix eng_cells_   # cells + their numbers

The application connects to the engine's default pipe and key exactly as ``python -m posekiosk.app`` does, with a
throw-away data folder whose administrator PIN is 2468. A still frame cannot raise a hand, so the walk joins the way a
visitor without a free hand does: the touch join (``Kiosk.choose("engage")``). Phases:

* ``visitor`` - join, menu, course picker, notice, course intro / ready / live, skip, quit, goodbye;
* ``duel`` - join, invite a friend, second join, duel intro / count / live / verdict;
* ``wall`` - join, Pose Wall for a few seconds;
* ``studio`` - PIN, open an exercise (engine compile report), capture my pose, try it;
* ``versions`` - save the open exercise twice, open the earlier-versions sheet and restore the oldest version (the
  engine reloads its library);
* ``photo`` - the studio's "import from a photo" through the engine's ``pose_from_image``: the picker shows a picture
  in a throw-away folder (deleted at the end of the phase). With ``--photo-file`` (any local image that is not a camera
  picture, e.g. a still of the deck) a copy of that file is decoded and sent for real; without it a made-up picture is
  listed and the replay frame (``--photo-frame``, NV12 converted to RGB in memory) stands in for its pixels - no camera
  image is ever written to disk;
* ``admin`` - every page of the administrator area;
* ``calibration`` - the camera page's calibration wizard against the engine: start, live counts from
  ``calibration_progress``, then abandon it (cancel);
* ``board`` - the Data page's Pose Wall board: refresh, export the CSV (into the data folder's exports) and reset.

``--data-dir`` shares one data folder with the engine (start the engine with the same ``--data-dir``), so the engine
sees what the studio saves; the folder is kept for inspection afterwards. By default a fresh throw-away folder is used.

The window is never shown (nothing appears on the desktop). The walk is a generator stepped by a timer inside the
application's event loop: grabs of a never-exposed window taken outside ``exec()`` miss the video texture. Every grab
first re-pushes the current video frame and re-processes vector shapes, as ``tour_shots.py`` does. Pictures:
``var/shots/<prefix>NN_<phase>_<what>.png``. A JSON summary (modes seen, Qt warnings, Python warnings, engine replies
that failed, notes) ends the output.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import pathlib
import sys
import tempfile
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
SHOTS = ROOT / "var" / "shots"
ASPECTS = {"tower": (1337, 3840), "portrait": (1080, 1920), "landscape": (2560, 1440)}
PHASES = ("visitor", "quiz", "duel", "wall", "wall2", "studio", "versions", "photo", "admin", "calibration", "board")
ADMIN_PAGES = ("dashboard", "camera", "zone", "library", "courses", "settings", "data", "diagnostics")
PIN = "2468"

log = logging.getLogger("posekiosk.engine_walk")


class _Collector(logging.Handler):
    """Keeps every WARNING-or-worse record of the application's loggers."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.records: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        if record.name.startswith("posekiosk.engine_walk"):
            return
        self.records.append(f"{record.levelname} {record.name}: {record.getMessage()}"[:400])


def seed(data_dir: pathlib.Path) -> None:
    """A known administrator PIN (no change forced) in the data folder (other settings already there are kept)."""
    from posekiosk.core.security import hash_pin

    path = data_dir / "config.json"
    try:
        settings = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except ValueError:
        settings = {}
    settings = settings if isinstance(settings, dict) else {}
    app = settings.get("app") if isinstance(settings.get("app"), dict) else {}
    settings["app"] = dict(app, admin_pin_hash=hash_pin(PIN, iterations=1000), admin_pin_must_change=False)
    path.write_text(json.dumps(settings), encoding="utf-8")


def wait(seconds: float, until=None) -> tuple[float, object]:
    """What the walk yields: go on after ``seconds`` or as soon as ``until()`` is true."""
    return float(seconds), until


def refresh_shapes(item) -> int:
    """Mark every QtQuick.Shapes Shape below ``item`` dirty (as ``tour_shots.refresh_shapes``; copied because importing
    the ``tests.app`` package would switch Qt to the headless offscreen platform and software scene graph)."""
    n = 0
    stack = [item]
    while stack:
        it = stack.pop()
        try:
            if it.metaObject().className().startswith("QQuickShape"):
                it.setProperty("asynchronous", True)
                it.setProperty("asynchronous", False)
                n += 1
            stack.extend(it.childItems())
        except RuntimeError:
            continue
    return n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aspect", choices=tuple(ASPECTS), default="tower")
    ap.add_argument("--phases", nargs="*", default=list(PHASES), choices=PHASES)
    ap.add_argument("--lang", choices=("ko", "en"), default="ko")
    ap.add_argument("--scale", type=float, default=0.45)
    ap.add_argument("--prefix", default="eng_")
    ap.add_argument("--out", type=pathlib.Path, default=SHOTS)
    ap.add_argument("--max-seconds", type=float, default=420.0)
    ap.add_argument("--live-seconds", type=float, default=6.0, help="seconds of live exercise before a skip")
    ap.add_argument("--exercise", default="standing_side_bend", help="exercise the studio phase opens")
    ap.add_argument("--photo-frame", type=pathlib.Path, default=ROOT / "research" / "tmp" / "replay" / "one_person.npy",
                    help="NV12 1920 x 1080 replay frame whose pixels the photo phase sends (held in memory only)")
    ap.add_argument("--photo-file", type=pathlib.Path, default=None,
                    help="a local image (not a camera picture) the photo phase imports for real (a copy, deleted after)")
    ap.add_argument("--data-dir", type=pathlib.Path, default=None,
                    help="data folder to use and keep (share it with the engine's --data-dir); default: a fresh one")
    ap.add_argument("--geometry", action="store_true",
                    help="write <prefix>geometry.json: mirror cells, player boxes, HUD rectangles, wall openings per "
                         "picture (tour_shots.geometry)")
    ap.add_argument("--full", action="store_true", help="also keep the full-size picture (<name>_full.png)")
    ap.add_argument("--scroll", type=float, nargs="*", default=[],
                    help="admin phase: also shoot every page scrolled to these fractions of its length (e.g. 0.5 1)")
    args = ap.parse_args(argv)

    os.environ.setdefault("QSG_RENDER_LOOP", "basic")  # grabs on the GUI thread (see application._environment)
    os.environ["QT_ENABLE_HIGHDPI_SCALING"] = "0"  # one canvas unit = one pixel on the tower
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    collector = _Collector()
    logging.getLogger().addHandler(collector)
    threading.Timer(args.max_seconds + 30, lambda: os._exit(9)).start()  # never leave the app behind

    from PySide6.QtCore import Qt, QTimer

    from posekiosk.app.application import AppContext, Options, qt_message_counts, qt_messages

    data_dir = args.data_dir if args.data_dir is not None else pathlib.Path(tempfile.mkdtemp(prefix="engine_walk_"))
    data_dir.mkdir(parents=True, exist_ok=True)
    seed(data_dir)
    w, h = ASPECTS[args.aspect]
    ctx = AppContext(Options(preview=f"{w}x{h}", mute=True, lang=args.lang, configure_logging=False, show=False,
                             rotate="0", data_dir=str(data_dir))).build()
    kiosk, session = ctx.kiosk, ctx.kiosk.session
    args.out.mkdir(parents=True, exist_ok=True)
    state = {"n": 0, "written": [], "failed_replies": [], "t0": time.monotonic(), "notes": [], "geo": []}
    # tour_shots.py is a standalone script (it does not import the offscreen tests.app package): its QML probe
    # re-processes vector shapes before a grab and measures the scene (--geometry).
    import importlib.util

    spec = importlib.util.spec_from_file_location("tour_shots", pathlib.Path(__file__).with_name("tour_shots.py"))
    tour_shots = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(tour_shots)
    measure = tour_shots.geometry if args.geometry else None

    def on_reply(msg_id: int, ok: bool, data) -> None:
        if hasattr(data, "toVariant"):
            data = data.toVariant()
        if not ok:
            state["failed_replies"].append(str(data)[:200])
        elif isinstance(data, dict) and isinstance(data.get("legs"), list) and "leg_count" in data:
            v2["plans"] += 1  # a start_exercise reply with the leg plan rows (APP_CONTRACT 7.F)
            v2["plan_keys"] |= {k for row in data["legs"] if isinstance(row, dict) for k in row}

    kiosk.commandReplied.connect(on_reply)
    #: What the real engine sent of scoring v2 (APP_CONTRACT 7.F) while the walk ran: runner keys, cue keys, the
    #: frames with a turn / a withheld grade / a limited view, the summaries' per-side fields, the plan replies.
    v2: dict = {"frames": 0, "runner_keys": set(), "cue_keys": set(), "turning": 0, "cannot_see": 0, "limited": 0,
                "facing_target": 0, "plans": 0, "plan_keys": set(), "summaries": []}

    def on_frame(fields, _arrays) -> None:
        for r in (fields.get("runners") or []) if isinstance(fields, dict) else []:
            if not isinstance(r, dict):
                continue
            v2["frames"] += 1
            v2["runner_keys"] |= set(r)
            v2["turning"] += bool(r.get("turning"))
            v2["cannot_see"] += not r.get("can_see", True)
            v2["limited"] += bool(r.get("view_limited"))
            v2["facing_target"] += r.get("facing_target") is not None
            v2["cue_keys"] |= {str(c.get("key")) for c in r.get("cues") or [] if isinstance(c, dict)}

    def on_event(fields) -> None:
        data = fields.get("data") if isinstance(fields, dict) else None
        if isinstance(fields, dict) and fields.get("kind") == "exercise_complete" and isinstance(data, dict):
            s = data.get("summary") if isinstance(data.get("summary"), dict) else data
            v2["summaries"].append({k: s.get(k) for k in ("exercise_id", "sides_distinguishable", "asymmetry",
                                                           "off_facing_sides", "passed") if k in s})

    link = getattr(kiosk, "_link", None)
    if link is not None:
        link.frameReceived.connect(on_frame)
        link.eventReceived.connect(on_event)

    def note(text: str) -> None:
        log.info("%s", text)
        state["notes"].append(text)

    def shot(phase: str, what: str) -> None:
        win = ctx.window
        if win is None:
            return
        kiosk.refreshVideo()
        try:  # in QML's own JavaScript: a Python walk of the items misses subtrees behind stale wrappers
            tour_shots._probe_module().refresh_shapes(ctx)
        except Exception:  # noqa: BLE001 - fall back to the Python walk
            refresh_shapes(win.contentItem())
        # (A never-shown window lays out its positioners only when it is grabbed, so a size that follows a Column's
        # height through Qt.callLater shows one layout late in this picture. Grabbing twice settles it but drops the
        # vector icons from the second picture, so there is one grab.)
        image = win.grabWindow()
        image.setDevicePixelRatio(1.0)
        small = image.scaled(int(image.width() * args.scale), int(image.height() * args.scale),
                             Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        path = args.out / f"{args.prefix}{state['n']:02d}_{phase}_{what}.png"
        state["n"] += 1
        small.save(str(path))
        if args.full:
            image.save(str(path.with_name(path.stem + "_full.png")))
        state["written"].append(path.name)
        if measure is not None:
            try:
                state["geo"].append({"shot": path.stem, "mode": kiosk.mode, "stage": session.stage,
                                     "language": kiosk.language, **measure(ctx)})
            except Exception as exc:  # noqa: BLE001 - a broken measurement must not stop the walk
                note(f"geometry of {path.stem} failed: {exc}")
        log.info("shot %s (mode %s, stage %s)", path.name, kiosk.mode, session.stage)

    def tour_shots_scroll(fraction: float) -> None:
        """Scroll every long Flickable on screen to ``fraction`` of its length (as tests/app/admin/admin_shots.py)."""
        from PySide6.QtQml import QQmlExpression

        js = """(function (fraction) {
            function walk(item) {
                if (!item || !item.visible)
                    return
                if (item.flickableDirection !== undefined && item.contentHeight > item.height + 200)
                    item.contentY = (item.contentHeight - item.height) * fraction
                for (let i = 0; i < item.children.length; i++)
                    walk(item.children[i])
            }
            walk(contentItem)
        })(%r)""" % float(fraction)
        expression = QQmlExpression(ctx.engine.rootContext(), ctx.window, js)
        expression.evaluate()
        if expression.hasError():
            note(f"scroll failed: {expression.error().toString()}")

    def mode_is(*modes: str):
        return lambda: kiosk.mode in modes

    def join(players: int = 1):
        """Touch-join until ``players`` are engaged (the engine engages the best candidate each time)."""
        for _ in range(12):
            if kiosk.playerCount >= players:
                return
            kiosk.choose("engage")
            yield wait(1.5, lambda: kiosk.playerCount >= players)
        if kiosk.playerCount < players:
            note(f"touch join failed: {kiosk.playerCount} of {players} player(s) after 12 attempts")

    def to_attract():
        if kiosk.mode not in ("attract", "approach", "join"):
            kiosk.choose("quit")
            yield wait(12, mode_is("attract", "approach", "join"))
        yield wait(1.5)

    def studio_root():
        stack = [ctx.window.contentItem()] if ctx.window is not None else []
        while stack:
            it = stack.pop()
            if it.objectName() == "studioRoot":
                return it
            stack.extend(it.childItems())
        return None

    def photo_phase():
        """Import a pose from a "photo" through the engine (see the module docstring: a copy of ``--photo-file``, or the
        replay frame's pixels, converted in memory, standing in for a made-up picture's)."""
        import shutil

        import numpy as np
        from PySide6.QtGui import QColor, QImage

        from posekiosk.app.studio import photo
        from posekiosk.perception.imaging import nv12_planes, yuv_to_rgb

        studio = ctx.studio
        folder = pathlib.Path(tempfile.mkdtemp(prefix="engine_walk_photos_"))
        os.environ["POSEKIOSK_PHOTO_DIRS"] = str(folder)
        read_image = photo.read_image
        if args.photo_file is not None:
            name = "visitor" + args.photo_file.suffix.lower()
            shutil.copyfile(args.photo_file, folder / name)
        else:
            name = "visitor.jpg"
            stand_in = QImage(480, 640, QImage.Format.Format_RGB32)
            stand_in.fill(QColor("#2b3a4a"))
            stand_in.save(str(folder / name))
            y, uv = nv12_planes(np.load(args.photo_frame), 1920, 1080)
            uv_full = uv.repeat(2, axis=0).repeat(2, axis=1).astype(np.float32)
            rgb = yuv_to_rgb(y.astype(np.float32), uv_full[..., 0], uv_full[..., 1]).astype(np.uint8)
            photo.read_image = lambda _path, max_side=photo.MAX_IMAGE_SIDE: rgb  # memory only
        try:
            yield from photo_import(studio, folder, name)
        finally:
            photo.read_image = read_image
            os.environ.pop("POSEKIOSK_PHOTO_DIRS", None)
            shutil.rmtree(folder, ignore_errors=True)
            note(f"photo folder removed: {not folder.exists()}")

    def photo_import(studio, folder: pathlib.Path, name: str):
        if kiosk.mode != "studio":
            studio.open(args.exercise)
            ctx.admin.openStudio()
            yield wait(6, mode_is("studio"))
            yield wait(3.0)
        root = studio_root()
        if root is not None:
            root.setProperty("photoOpen", True)
        yield wait(3.0, lambda: len(studio.photoFiles) > 0)
        beats = studio.beatCount
        studio.importPhoto(str(folder / name))
        yield wait(30, lambda: studio.photoState in ("done", "error"))
        yield wait(1.0)
        res = dict(studio.photoResult)
        note(f"photo: state={studio.photoState} message={studio.photoMessage} quality={res.get('quality')} "
             f"people={res.get('people')} warnings={[w.get('code') for w in res.get('warnings') or []]} "
             f"beats {beats} -> {studio.beatCount}")
        shot("photo", "sheet")
        if root is not None:
            root.setProperty("photoOpen", False)
        yield wait(1.5)
        shot("photo", "pose")

    def walk():
        yield wait(20, lambda: kiosk.engineConnected and kiosk.people and kiosk.exercises)
        yield wait(2.0)
        note(f"connected={kiosk.engineConnected} people={len(kiosk.people)} exercises={len(kiosk.exercises)} "
             f"mode={kiosk.mode} source={kiosk.sourceWidth}x{kiosk.sourceHeight}")
        admin = ctx.admin
        if "visitor" in args.phases:
            shot("visitor", kiosk.mode)
            yield from join(1)
            yield wait(6, mode_is("menu"))
            yield wait(1.2)
            shot("visitor", "menu")
            kiosk.choose("course")
            yield wait(1.5)
            if kiosk.mode == "menu" and session.stage == "courses":
                shot("visitor", "courses")
                choices = list(session.courseChoices or [])
                kiosk.choose(f"course:{choices[0]['id'] if choices else ''}")
            yield wait(4, mode_is("notice"))
            yield wait(2.5)
            shot("visitor", "notice")
            yield wait(20, lambda: kiosk.mode == "course" and session.stage == "intro")
            yield wait(1.5)
            shot("visitor", "course_intro")
            yield wait(15, lambda: session.stage == "ready")
            yield wait(0.8)
            shot("visitor", "course_ready")
            yield wait(10, lambda: session.stage == "live")
            yield wait(args.live_seconds / 2)
            shot("visitor", "course_live")
            yield wait(args.live_seconds / 2)
            shot("visitor", "course_live_b")
            index = session.exerciseIndex
            kiosk.choose("skip")
            yield wait(8, lambda: session.stage == "result")
            yield wait(1.0)
            shot("visitor", f"course_{session.stage}")
            yield wait(15, lambda: session.exerciseIndex != index or kiosk.mode != "course")
            yield wait(2.0)
            shot("visitor", f"{kiosk.mode}_{session.stage}")
            kiosk.choose("quit")
            yield wait(6, mode_is("goodbye"))
            yield wait(1.0)
            shot("visitor", "goodbye")
            yield wait(12, mode_is("attract", "approach", "join"))
            yield wait(2.0)

        if "quiz" in args.phases:  # skip through a course to the body quiz after its third item
            yield from to_attract()
            yield from join(1)
            yield wait(6, mode_is("menu"))
            yield wait(1.0)
            kiosk.choose("course")
            yield wait(1.5)
            if kiosk.mode == "menu" and session.stage == "courses":
                choices = list(session.courseChoices or [])
                kiosk.choose(f"course:{choices[0]['id'] if choices else ''}")
            yield wait(25, lambda: kiosk.mode == "course" and session.stage == "intro")
            for _ in range(3):
                yield wait(10, lambda: kiosk.mode != "course" or session.stage == "intro")
                if kiosk.mode != "course":
                    break
                yield wait(0.6)
                kiosk.choose("skip")
                yield wait(1.0)
            yield wait(10, mode_is("quiz"))
            yield wait(3.0)
            shot("quiz", "question")
            yield wait(6.0)
            shot("quiz", "later")
            note(f"quiz: mode={kiosk.mode} stage={session.stage}")
            yield from to_attract()

        if "duel" in args.phases:
            yield from to_attract()
            yield from join(1)
            yield wait(6, mode_is("menu"))
            yield wait(1.0)
            kiosk.choose("duel")
            yield wait(1.5)
            shot("duel", f"{kiosk.mode}_{session.stage}_invite")
            yield from join(2)
            yield wait(10, mode_is("notice", "duel"))
            yield wait(2.0)
            shot("duel", f"{kiosk.mode}_{session.stage}")
            yield wait(25, lambda: kiosk.mode == "duel" and session.stage in ("intro", "count", "live"))
            yield wait(1.5)
            shot("duel", f"{session.stage}")
            yield wait(6, lambda: session.stage == "count")
            yield wait(0.8)
            if session.stage == "count":
                shot("duel", "count")
            yield wait(12, lambda: session.stage == "live")
            yield wait(3.0)
            shot("duel", "live")
            yield wait(10, lambda: session.stage == "verdict")
            yield wait(1.0)
            shot("duel", "verdict")
            note(f"duel: split={kiosk.session.exercise.get('split') if hasattr(kiosk.session.exercise, 'get') else '?'}")
            yield from to_attract()

        if "wall" in args.phases:
            yield from to_attract()
            yield from join(1)
            yield wait(6, mode_is("menu"))
            yield wait(1.0)
            kiosk.choose("wall")
            yield wait(20, mode_is("wall"))
            yield wait(3.0)
            shot("wall", "intro")
            yield wait(6.0)
            shot("wall", "play")
            yield wait(5.0)
            shot("wall", "play_b")
            yield from to_attract()

        if "wall2" in args.phases:  # two players at the Pose Wall: each gets an opening of their own
            yield from to_attract()
            yield from join(2)
            yield wait(6, mode_is("menu"))
            yield wait(1.0)
            kiosk.choose("wall")
            yield wait(20, mode_is("wall"))
            wall_state = ctx.games.wall
            yield wait(8, lambda: wall_state.get("phase") == "intro")
            yield wait(1.0)
            shot("wall2", "intro")
            yield wait(8, lambda: wall_state.get("phase") == "approach")
            yield wait(0.4)
            shot("wall2", "approach")
            yield wait(6, lambda: bool(wall_state.get("judging")))
            shot("wall2", "judging")
            yield wait(6, lambda: wall_state.get("phase") == "result")
            yield wait(0.3)
            shot("wall2", "result")
            note(f"wall2: players={kiosk.playerCount} slots={list(wall_state.get('slots') or [])} "
                 f"split={wall_state.get('split')}")
            yield wait(8, lambda: wall_state.get("phase") == "approach")
            yield wait(1.2)
            shot("wall2", "play_b")
            yield from to_attract()

        if {"studio", "versions", "photo", "admin", "calibration", "board"} & set(args.phases):
            yield from to_attract()
            kiosk.go("admin")
            yield wait(1.0)
            for d in PIN:
                admin.pin.press(d)
            admin.pin.submit()
            yield wait(10, lambda: admin.unlocked)
            if not admin.unlocked:
                note("admin did not unlock")
            yield wait(1.0)

        if "studio" in args.phases:
            studio = ctx.studio
            studio.open(args.exercise)
            admin.openStudio()
            yield wait(6, mode_is("studio"))
            yield wait(4.0)  # the engine's compile report (preview_exercise)
            shot("studio", "edit")
            studio.capture()
            yield wait(12, lambda: studio.captureState in ("idle", "error"))
            yield wait(1.0)
            note(f"capture: state={studio.captureState} message={studio.captureMessage}")
            shot("studio", "captured")
            studio.tryIt()
            yield wait(15, lambda: studio.tryState == "running")
            yield wait(5.0)
            note(f"try it: state={studio.tryState} message={studio.tryMessage}")
            shot("studio", "try")
            studio.stopTry()
            yield wait(2.0)

        if "versions" in args.phases:
            yield from versions_phase()

        if "photo" in args.phases:
            yield from photo_phase()

        if {"studio", "versions", "photo"} & set(args.phases):
            kiosk.go("admin")
            yield wait(1.5)

        if "admin" in args.phases:
            for page in ADMIN_PAGES:
                admin.setPage(page)
                yield wait(2.0)
                shot("admin", page)
                for fraction in args.scroll:  # the lower cards of a long page (admin_shots.py's QML scroll)
                    tour_shots_scroll(fraction)
                    yield wait(1.0)
                    shot("admin", f"{page}_scroll{int(round(fraction * 100)):02d}")
                if args.scroll:
                    tour_shots_scroll(0.0)
                if page == "dashboard":  # the engine's devices and NPU block as the dashboard says them
                    proc = dict(admin.dash.get("status").get("processors") or {})
                    note(f"dashboard processors: state={proc.get('state')} stateKey={proc.get('stateKey')} "
                         f"detail={proc.get('detailKey')} stages={[(s['stage'], s['device']) for s in proc.get('stages') or []]} "
                         f"reasons={[r.get('key') or r.get('text') for r in proc.get('reasons') or []]} "
                         f"parts={[p['name'] for p in admin.dash.get('stageParts')]}")

        if "calibration" in args.phases:
            yield from calibration_phase()

        if "board" in args.phases:
            yield from board_phase()

    def versions_phase():
        """Save the open exercise twice (each save keeps the one before), then restore the oldest kept version."""
        studio = ctx.studio
        toasts: list[str] = []
        studio.toast.connect(lambda key, _kind: toasts.append(str(key)))
        if kiosk.mode != "studio":
            studio.open(args.exercise)
            ctx.admin.openStudio()
            yield wait(6, mode_is("studio"))
            yield wait(2.0)
        for name in ("Walk A", "Walk B", "Walk C"):
            studio.setName("en", name)
            if not studio.save():
                note(f"versions: save of {name!r} refused ({studio.saveError})")
                return
            yield wait(10, lambda: not studio.saving)
            yield wait(1.1)  # distinct version stamps
        ex_id = studio.exerciseId
        yield wait(5, lambda: studio.historyCount >= 2)
        root = studio_root()
        if root is not None:
            root.setProperty("versionsOpen", True)
        studio.listVersions(ex_id)
        yield wait(8, lambda: not studio.versionsLoading)
        yield wait(1.0)
        rows = list(studio.versions)
        note(f"versions: {ex_id} history={studio.historyCount} listed={[r['name']['en'] for r in rows]}")
        shot("versions", "sheet")
        if rows:
            studio.restoreVersion(ex_id, rows[-1]["version"])
            yield wait(10, lambda: "studio.versions.restored" in toasts or "studio.versions.restore_failed" in toasts)
            yield wait(1.5)
        note(f"versions: toasts={toasts} name={studio.nameEn!r} dirty={studio.dirty}")
        if root is not None:
            root.setProperty("versionsOpen", False)
        yield wait(1.0)
        shot("versions", "restored")

    def calibration_phase():
        """The calibration wizard against the engine: start, live counts, then abandon it."""
        cam = ctx.admin.camera
        ctx.admin.setPage("camera")
        yield wait(1.5)
        cam.calibStart()
        yield wait(12, lambda: (cam.get("wizard").get("progress") or {}).get("samples", 0) > 0)
        yield wait(2.0)
        wiz = dict(cam.get("wizard"))
        note(f"calibration: stage={wiz.get('stage')} progress={wiz.get('progress')} "
             f"supported={wiz.get('progressSupported')}")
        shot("calibration", "collecting")
        cam.calibCancel()
        yield wait(1.5)
        note(f"calibration: after cancel stage={cam.get('wizard').get('stage')}")
        shot("calibration", "cancelled")

    def board_phase():
        """The Data page's Pose Wall board: refresh, export the CSV, reset."""
        page = ctx.admin.data
        ctx.admin.setPage("data")
        yield wait(2.0)
        page.refreshWall()
        yield wait(1.0)
        page.exportWallCsv()
        yield wait(10, lambda: not page.get("wallBusy"))
        result = dict(page.get("wallResult"))
        exported = pathlib.Path(str(result.get("path") or ""))
        note(f"board: top={len(page.get('wallTop'))} runs={page.get('wallRuns')} export ok={result.get('ok')} "
             f"rows={result.get('rows')} file={exported.name} exists={exported.is_file()}")
        page.resetWallBoard()
        yield wait(1.5)
        note(f"board: after reset top={len(page.get('wallTop'))} runs={page.get('wallRuns')}")
        shot("board", "data")

    script = walk()
    pending = {"until": None, "end": 0.0}

    def tick() -> None:
        if time.monotonic() - state["t0"] > args.max_seconds:
            note("stopped: the walk took too long")
            ctx.app.quit()
            return
        until = pending["until"]
        if time.monotonic() < pending["end"] and not (until is not None and until()):
            return
        try:
            seconds, until = next(script)
        except StopIteration:
            ctx.app.quit()
            return
        except Exception:  # noqa: BLE001 - report and end the walk
            log.exception("walk step failed")
            ctx.app.quit()
            return
        pending["until"], pending["end"] = until, time.monotonic() + seconds

    timer = QTimer()
    timer.setInterval(50)
    timer.timeout.connect(tick)
    timer.start()
    ctx.exec()
    timer.stop()
    modes = list(ctx.modes_seen)
    ctx.shutdown()
    ctx.release()
    if args.geometry:
        (args.out / f"{args.prefix}geometry.json").write_text(json.dumps(state["geo"], ensure_ascii=False, indent=1),
                                                              encoding="utf-8")
    summary = {"pictures": len(state["written"]), "modes": modes, "seconds": round(time.monotonic() - state["t0"], 1),
               "qt_warnings": qt_messages, "qt_counts": qt_message_counts, "warnings": collector.records[:60],
               "failed_replies": state["failed_replies"][:30], "notes": state["notes"],
               "scoring_v2": {k: sorted(v) if isinstance(v, set) else v for k, v in v2.items()}}
    print("SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)
    os._exit(0)


if __name__ == "__main__":
    sys.exit(main())
