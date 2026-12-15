"""Run the Posekiosk component gallery (posekiosk/app/qml/dev/Gallery.qml) alone, or render its pages to PNG files.

Usage (from the project root, with the venv interpreter)::

    python tests/app/gallery_run.py                         # preview window, Left/Right or 1-4 switch pages, L language
    python tests/app/gallery_run.py --seconds 8             # same, closes itself after 8 s
    python tests/app/gallery_run.py --shot                  # every page -> var/shots/gallery_<page>.png (+ zone crops)
    python tests/app/gallery_run.py --shot --page mirror --aspect landscape
    python tests/app/gallery_run.py --shot --software       # software scene graph (what the automated tests use)

Screenshots are rendered by grabbing a window that is never shown: on the normal Windows platform plugin this renders
through Direct3D 11 offscreen, so it shows the real look (curve renderer, MultiEffect) without putting a window on the
screen. ``--software`` switches to the offscreen platform and the software scene graph instead.

By default (``--native auto``) the real ``Posekiosk.Native`` services are registered through
``posekiosk.app.application.register_types``: the real ``I18n`` catalogues, a muted ``Audio``, a ``Kiosk`` without an
engine and the native items. ``--native standin`` (and auto, if the real ones fail) registers minimal stand-ins instead:
``I18n`` (component strings from ``posekiosk/app/qml/Posekiosk/strings.json``; unknown keys come back unchanged so the gallery
uses its own sample text), ``Kiosk`` with fake values and ``Audio`` that only records the tones it was asked to play
(``tests/app/test_qml_components.py`` uses those to test components in isolation). Development tool only - never
imported by the product.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import pathlib
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[2]
QML_DIR = ROOT / "posekiosk" / "app" / "qml"
GALLERY = QML_DIR / "dev" / "Gallery.qml"
STRINGS = QML_DIR / "Posekiosk" / "strings.json"
FONT_DIR = ROOT / "posekiosk" / "app" / "assets" / "fonts"
SHOTS = ROOT / "var" / "shots"
PAGES = ("indicators", "selection", "mirror", "type", "pass")
#: Window size per aspect class (pixels). The tower is the product's 1337 x 3840 panel.
ASPECTS = {"tower": (1337, 3840), "portrait": (1080, 1920), "landscape": (2560, 1440)}
#: Tower zones (y ranges in canvas units) for the zone crops.
ZONES = {"A": (0, 460), "B": (460, 2520), "C": (2520, 3320), "D": (3320, 3840)}
#: Scripted moment and settle time per page for screenshots (selection: the hand is mid-dwell on a tile).
PAGE_TIMING = {"selection": (2.05, 1.3)}

log = logging.getLogger("posekiosk.gallery")


def configure_environment(software: bool) -> None:
    """Set Qt environment variables; must run before the QGuiApplication is created."""
    os.environ.setdefault("QT_FORCE_STDERR_LOGGING", "1")
    os.environ.setdefault("QML_DISABLE_DISK_CACHE", "1")
    if software:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        os.environ["QT_QUICK_BACKEND"] = "software"
        # The offscreen platform has no system fonts; point it at the bundled ones (also silences its warning).
        os.environ["QT_QPA_FONTDIR"] = str(FONT_DIR)


# --------------------------------------------------------------------------------------------------------- stand-ins
from PySide6.QtCore import Property, QObject, Signal, Slot  # noqa: E402  (after the environment helpers on purpose)


def _load_strings() -> dict[str, dict[str, str]]:
    try:
        data = json.loads(STRINGS.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:  # pragma: no cover - development convenience
        log.warning("cannot read %s: %s", STRINGS, exc)
        return {"ko": {}, "en": {}}
    return {lang: dict(data.get(lang, {})) for lang in ("ko", "en")}


class I18nStandIn(QObject):
    """Stand-in for ``Posekiosk.Native.I18n``: ``t(key)``, ``language``, ``revision``, ``setLanguage(code)``."""

    languageChanged = Signal()
    revisionChanged = Signal()

    def __init__(self, language: str = "ko", extra: dict[str, dict[str, str]] | None = None, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._language = language if language in ("ko", "en") else "ko"
        self._revision = 0
        self._tables = _load_strings()
        for lang, table in (extra or {}).items():
            self._tables.setdefault(lang, {}).update(table)

    @Property(str, notify=languageChanged)
    def language(self) -> str:
        return self._language

    @Property(int, notify=revisionChanged)
    def revision(self) -> int:
        return self._revision

    @Slot(str, result=str)
    def t(self, key: str) -> str:
        """Translated text, or the key itself when it is unknown."""
        return self._tables.get(self._language, {}).get(key, key)

    @Slot(str)
    def setLanguage(self, code: str) -> None:
        if code in ("ko", "en") and code != self._language:
            self._language = code
            self._revision += 1
            self.languageChanged.emit()
            self.revisionChanged.emit()


class AudioStandIn(QObject):
    """Stand-in for ``Posekiosk.Native.Audio``: records tone and speech requests instead of playing them."""

    played = Signal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.history: list[str] = []

    @Slot(str)
    def play(self, name: str) -> None:
        self.history.append(name)
        log.debug("tone %s", name)
        self.played.emit(name)

    @Slot(str)
    def say(self, key: str) -> None:
        self.history.append("say:" + key)


def _notifying_class(name: str, fields: dict[str, tuple[Any, Any]]) -> type:
    """Build a QObject class with one notifying, writable property per field (``{name: (qt_type, default)}``)."""
    namespace: dict[str, Any] = {}
    for field, (qt_type, _default) in fields.items():
        sig = Signal()
        namespace[field + "Changed"] = sig

        def getter(self: QObject, _f: str = field) -> Any:
            return self._values[_f]

        def setter(self: QObject, value: Any, _f: str = field) -> None:
            if self._values[_f] != value:
                self._values[_f] = value
                getattr(self, _f + "Changed").emit()

        namespace[field] = Property(qt_type, getter, setter, notify=sig)

    def __init__(self: QObject, parent: QObject | None = None) -> None:
        QObject.__init__(self, parent)
        self._values = {k: v[1] for k, v in fields.items()}

    namespace["__init__"] = __init__
    return type(name, (QObject,), namespace)


StatusStandIn = _notifying_class("StatusStandIn", {
    "fpsCamera": (float, 30.0), "fpsPipeline": (float, 29.6), "msTotal": (float, 41.0), "msP95": (float, 58.0),
    "dropped": (int, 0), "poseDevice": (str, "GPU"), "cameraOk": (bool, True), "cameraName": (str, "stand-in camera"),
    "memoryMb": (float, 612.0),
})

_KioskBase = _notifying_class("_KioskBase", {
    "mode": (str, "course"), "language": (str, "ko"), "aspectClass": (str, "tower"), "canvasScale": (float, 1.0),
    "players": ("QVariantList", []), "runners": ("QVariantList", []), "people": ("QVariantList", []),
    "engineConnected": (bool, True), "frameId": (int, 0), "sourceWidth": (int, 1920), "sourceHeight": (int, 1080),
    "simulated": (bool, True),
})


class KioskStandIn(_KioskBase):  # type: ignore[misc, valid-type]
    """Stand-in for ``Posekiosk.Native.Kiosk`` with fake values (one player, two people in view)."""

    eventRaised = Signal(str, int, "QVariant")
    frameAdvanced = Signal()
    commandReplied = Signal(int, bool, "QVariant")

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._status = StatusStandIn(self)
        self._next_id = 0
        self.players = [{"slot": 0, "trackId": 1, "nickname": "용감한 수달", "color": "#E2C285", "engaged": True,
                         "inZone": True, "quality": 0.9, "statureM": 1.68, "heading": 0.0, "cursorX": 0.5,
                         "cursorY": 0.4, "cursorActive": False}]
        self.people = [{"trackId": 1, "slot": 0, "engaged": True, "inZone": True, "x": 0.2, "z": 2.3},
                       {"trackId": 4, "slot": -1, "engaged": False, "inZone": False, "x": 1.4, "z": 3.4}]

    @Property(QObject, constant=True)
    def status(self) -> QObject:
        return self._status

    @Slot(str)
    def go(self, mode: str) -> None:
        self.mode = mode

    @Slot()
    def back(self) -> None:
        self.mode = "menu"

    @Slot(str)
    def setLanguage(self, code: str) -> None:
        self.language = code

    @Slot(str, "QVariant", result=int)
    def command(self, name: str, args: Any) -> int:
        self._next_id += 1
        log.debug("command %s %r", name, args)
        return self._next_id

    @Slot(str, result=bool)
    def adminUnlock(self, pin: str) -> bool:
        return pin == "0000"


class ShellStandIn(QObject):
    """Stand-in for ``Posekiosk.Native.Shell``: the contrast mode (``setContrast``), no touch screen, preview."""

    contrastChanged = Signal()

    def __init__(self, contrast: str = "normal", parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._contrast = contrast if contrast in ("normal", "high") else "normal"

    @Property(str, notify=contrastChanged)
    def contrast(self) -> str:
        return self._contrast

    @Property(bool, constant=True)
    def hasTouch(self) -> bool:  # noqa: N802 - QML API
        return False

    @Property(bool, constant=True)
    def preview(self) -> bool:
        return True

    @Slot(str)
    def setContrast(self, mode: str) -> None:  # noqa: N802 - QML API
        if mode in ("normal", "high") and mode != self._contrast:
            self._contrast = mode
            self.contrastChanged.emit()


_KEEP: list[QObject] = []  # singleton instances must outlive every engine that uses them


def register_standins(language: str = "ko", contrast: str = "normal") -> dict[str, QObject]:
    """Register the ``Posekiosk.Native`` stand-in singletons (call once per process, after QGuiApplication exists)."""
    from PySide6.QtQml import qmlRegisterSingletonInstance

    i18n, kiosk, audio, shell = I18nStandIn(language), KioskStandIn(), AudioStandIn(), ShellStandIn(contrast)
    kiosk.language = i18n.language
    for qt_type, name, inst in ((I18nStandIn, "I18n", i18n), (KioskStandIn, "Kiosk", kiosk), (AudioStandIn, "Audio", audio),
                                (ShellStandIn, "Shell", shell)):
        qmlRegisterSingletonInstance(qt_type, "Posekiosk.Native", 1, 0, name, inst)
    _KEEP.extend((i18n, kiosk, audio, shell))
    return {"I18n": i18n, "Kiosk": kiosk, "Audio": audio, "Shell": shell}


def register_native(mode: str = "auto", language: str = "ko", contrast: str = "normal") -> str:
    """Register Posekiosk.Native: the real services (I18n, Audio muted, a Kiosk without an engine, Shell) and the native
    items for mode auto / real, the stand-ins for mode standin (or when auto fails). Returns which."""
    if mode in ("auto", "real"):
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        try:
            from posekiosk.app import application
            from posekiosk.app.audio import Audio
            from posekiosk.app.i18n import I18n
            from posekiosk.app.state import Kiosk

            application.load_fonts()
            i18n = I18n(language)
            audio = Audio(i18n, muted=True)
            kiosk = Kiosk(None, i18n, audio, None, initial_mode="course")
            shell = application._make_shell_class()(0, False, True, "", {}, contrast=contrast)
            shell._native = application.register_types(kiosk, i18n, audio, shell)
            _KEEP.extend((i18n, audio, kiosk, shell))
            return "real"
        except Exception as exc:  # noqa: BLE001 - any failure means "not present" for a dev tool
            if mode == "real":
                raise
            log.info("real Posekiosk.Native not available (%s); using stand-ins", exc)
    register_standins(language, contrast)
    return "standin"


# ------------------------------------------------------------------------------------------------------------- runner
def _messages_handler(store: list[str]):
    from PySide6.QtCore import QtMsgType

    def handler(mode: QtMsgType, _ctx: Any, message: str) -> None:
        if mode in (QtMsgType.QtWarningMsg, QtMsgType.QtCriticalMsg, QtMsgType.QtFatalMsg):
            store.append(message)
            log.warning("qt: %s", message)
        else:
            log.debug("qt: %s", message)

    return handler


def build_view(page: str, aspect: str, reflow: bool, start_clock: float, rotation: int = 0):
    """Create a QQuickView showing the gallery at the window size of `aspect` (not shown)."""
    from PySide6.QtCore import QUrl
    from PySide6.QtQuick import QQuickView

    view = QQuickView()
    view.setColor("black")
    view.setResizeMode(QQuickView.ResizeMode.SizeRootObjectToView)
    view.engine().addImportPath(str(QML_DIR))
    w, h = ASPECTS[aspect]
    if rotation in (90, 270):
        w, h = h, w
    # A window that is never shown gets no resize events, so the root item is sized explicitly as well.
    view.setInitialProperties({"page": page, "reflow": reflow, "startClock": start_clock, "rotationDeg": rotation,
                               "width": w, "height": h})
    view.setSource(QUrl.fromLocalFile(str(GALLERY)))
    view.resize(w, h)
    return view


def shoot(pages: list[str], aspect: str, reflow: bool, settle_s: float, start_clock: float, zones: bool,
          out_dir: pathlib.Path, rotation: int = 0, prefix: str = "") -> list[pathlib.Path]:
    """Render each page to ``out_dir/gallery_<page>[_<aspect>].png`` (plus zone crops for the tower)."""
    from PySide6.QtCore import QEventLoop, QRect, QTimer, Qt
    from PySide6.QtGui import QGuiApplication

    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[pathlib.Path] = []
    # One view (one QML engine) for every page: singleton instances may only be used by a single engine.
    view = build_view(pages[0], aspect, reflow, start_clock, rotation)
    if view.status() != view.Status.Ready:
        for err in view.errors():
            log.error("qml: %s", err.toString())
        raise SystemExit("gallery failed to load")
    root = view.rootObject()
    for page in pages:
        clock0, settle = PAGE_TIMING.get(page, (start_clock, settle_s)) if start_clock == 0.0 else (start_clock, settle_s)
        root.setProperty("page", page)
        root.setProperty("clock", clock0)
        loop = QEventLoop()
        QTimer.singleShot(int(settle * 1000), loop.quit)
        loop.exec()
        image = view.grabWindow()
        dpr = image.devicePixelRatio() or 1.0
        image.setDevicePixelRatio(1.0)
        suffix = "" if aspect == "tower" and rotation == 0 else f"_{aspect}" + (f"_r{rotation}" if rotation else "")
        full = image
        limit = 1720.0
        scale = min(1.0, limit / max(full.width(), full.height()))
        overview = full.scaled(int(full.width() * scale), int(full.height() * scale),
                               Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        path = out_dir / f"{prefix}gallery_{page}{suffix}.png"
        overview.save(str(path))
        written.append(path)
        if zones and aspect == "tower" and rotation == 0:
            k = full.height() / 3840.0
            for zone, (y0, y1) in ZONES.items():
                crop = full.copy(QRect(0, int(y0 * k), full.width(), int((y1 - y0) * k)))
                zs = min(1.0, 830.0 / full.width())
                crop = crop.scaled(int(crop.width() * zs), int(crop.height() * zs),
                                   Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
                zpath = out_dir / f"{prefix}gallery_{page}_zone{zone}.png"
                crop.save(str(zpath))
                written.append(zpath)
    view.destroy()
    del view
    QGuiApplication.processEvents()
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--page", choices=(*PAGES, "all"), default="all")
    parser.add_argument("--aspect", choices=tuple(ASPECTS), default="tower")
    parser.add_argument("--shot", action="store_true", help="render PNGs to var/shots and exit")
    parser.add_argument("--zones", action="store_true", help="with --shot: also write one crop per tower zone")
    parser.add_argument("--out", type=pathlib.Path, default=SHOTS)
    parser.add_argument("--software", action="store_true", help="software scene graph on the offscreen platform")
    parser.add_argument("--no-reflow", action="store_true", help="keep the fixed 1337 x 3840 surface in every aspect")
    parser.add_argument("--rotate", type=int, choices=(0, 90, 180, 270), default=0)
    parser.add_argument("--settle", type=float, default=2.2, help="seconds to run before a screenshot")
    parser.add_argument("--clock", type=float, default=0.0, help="scripted start time of the gallery demo")
    parser.add_argument("--seconds", type=float, default=0.0, help="close the preview window after this many seconds")
    parser.add_argument("--lang", choices=("ko", "en"), default="ko")
    parser.add_argument("--native", choices=("auto", "standin", "real"), default="auto")
    parser.add_argument("--contrast", choices=("normal", "high"), default="normal")
    parser.add_argument("--prefix", default="", help="file name prefix of the screenshots")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    configure_environment(args.software)
    if args.shot and not args.software:
        # One canvas unit = one output pixel in the screenshots, whatever the monitor's scale factor.
        os.environ["QT_ENABLE_HIGHDPI_SCALING"] = "0"

    from PySide6.QtCore import QTimer, qInstallMessageHandler
    from PySide6.QtGui import QFontDatabase, QGuiApplication

    warnings: list[str] = []
    qInstallMessageHandler(_messages_handler(warnings))
    app = QGuiApplication(sys.argv[:1])
    for font in sorted(FONT_DIR.glob("*.otf")):
        QFontDatabase.addApplicationFont(str(font))
    which = register_native(args.native, args.lang, args.contrast)
    log.info("Posekiosk.Native: %s", which)
    pages = list(PAGES) if args.page == "all" else [args.page]

    if args.shot:
        written = shoot(pages, args.aspect, not args.no_reflow, args.settle, args.clock, args.zones, args.out, args.rotate,
                        args.prefix)
        for path in written:
            print(path)
        if warnings:
            print(f"{len(warnings)} Qt warning(s):", *warnings, sep="\n  ")
        return 1 if warnings else 0

    view = build_view(pages[0], args.aspect, not args.no_reflow, args.clock, args.rotate)
    screen = app.primaryScreen().availableGeometry()
    w, h = ASPECTS[args.aspect]
    k = min(screen.width() * 0.9 / w, screen.height() * 0.92 / h)
    view.resize(int(w * k), int(h * k))
    view.setTitle("POSEKIOSK component gallery")
    view.show()
    if args.seconds > 0:
        QTimer.singleShot(int(args.seconds * 1000), app.quit)
    code = app.exec()
    del view
    return code


if __name__ == "__main__":
    sys.exit(main())
