"""Entry point: ``python -m posekiosk.engine [options]``.

The supervisor passes POSEKIOSK_IPC_ADDR, POSEKIOSK_IPC_KEY and POSEKIOSK_DATA_DIR; the command-line options exist for development.
Camera, zone, scoring and model choices come from the kiosk settings (``config\\default.json`` overlaid with the data
root's ``config.json``, which the admin pages write); ``--variant``, ``--camera`` and ``--rotate`` override them for
one run only.
"""
from __future__ import annotations

import argparse
import logging
import os
import pathlib
import sys

from .pipeline import ROOT, Engine, EngineConfig

CTRL_EVENTS = {0: "CTRL_C", 1: "CTRL_BREAK", 2: "CTRL_CLOSE", 5: "CTRL_LOGOFF", 6: "CTRL_SHUTDOWN"}
_console_handler_ref = None  #: the registered ctypes callback (must outlive the registration)


class ConsoleStop:
    """The engine's answer to a console control event: ``handle(event) -> bool`` (True: handled).

    Ctrl+Break and closing the console stop the engine in order, so its NPU mark is cleared (``posekiosk.engine.npu``)
    instead of Windows ending the process with 0xC000013A - which the next start would count as an NPU loss. On Ctrl+Break
    the process goes on and returns 0 (an engine still being built stops as soon as it is, ``attach``); on a close
    Windows ends the process about 5 s after the event, so the handler waits up to ``wait_s`` for the loop and clears
    the mark itself if the loop is not done. Ctrl+C is left to Python (the loop's ``finally`` runs on
    KeyboardInterrupt). Sign-out and shutdown events never reach a process that loads user32 (this one does); the NPU
    bookkeeping tells those ends apart by the Windows sign-in instead."""

    def __init__(self, book, wait_s: float = 4.0) -> None:
        self.book = book  #: the engine's NpuLossBook (also before the engine exists)
        self.wait_s = wait_s
        self.engine: Engine | None = None
        self.requested: str | None = None  #: a stop asked for before the engine existed

    def attach(self, engine: Engine) -> None:
        self.engine = engine
        if self.requested:
            engine.request_stop(self.requested)

    def handle(self, event: int) -> bool:
        if event not in (1, 2, 5, 6):
            return False
        reason = f"console event {CTRL_EVENTS.get(event, event)}"
        engine = self.engine
        if engine is None:
            self.requested = reason
        else:
            engine.request_stop(reason)
        if event == 1:
            return True
        if engine is None or not engine.stopped.wait(self.wait_s):
            self.book.clear_running()  # the event ends this process, not the NPU
        return True


def install_console_handler(stop: ConsoleStop) -> bool:
    """Register ``stop.handle`` with Windows (``SetConsoleCtrlHandler``); False where that is not possible."""
    global _console_handler_ref
    if os.name != "nt":
        return False
    try:
        import ctypes
        from ctypes import wintypes

        prototype = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        register = kernel32.SetConsoleCtrlHandler
        register.argtypes = (prototype, wintypes.BOOL)
        register.restype = wintypes.BOOL
        callback = prototype(lambda event: bool(stop.handle(int(event))))
        if not register(callback, True):
            return False
        _console_handler_ref = callback
        return True
    except Exception:  # noqa: BLE001 - without it the engine still runs; console events then end it at once
        return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m posekiosk.engine", description="POSEKIOSK pose engine")
    ap.add_argument("--address", default=os.environ.get("POSEKIOSK_IPC_ADDR", r"\\.\pipe\posekiosk-engine"))
    ap.add_argument("--authkey", default=os.environ.get("POSEKIOSK_IPC_KEY", "posekiosk-dev"))
    ap.add_argument("--data-dir", default=os.environ.get("POSEKIOSK_DATA_DIR", str(ROOT / "var")))
    ap.add_argument("--variant", default=None, choices=("lite", "full", "heavy"),
                    help="pose model size (default: the perception.model_size setting)")
    ap.add_argument("--camera", default=None, help="camera name substring or index (default: the camera.device setting)")
    ap.add_argument("--rotate", type=int, default=None, choices=(0, 90, 180, 270),
                    help="clockwise frame rotation (default: the camera.rotation_deg setting)")
    ap.add_argument("--hfov", type=float, default=90.0, help="horizontal field of view until calibrated")
    ap.add_argument("--replay", nargs="+", default=None, help="development: loop NV12 .npy frames instead of a camera")
    ap.add_argument("--replay-size", default="1920x1080", help="frame size of the --replay files, WxH")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv)

    data_dir = pathlib.Path(a.data_dir)
    (data_dir / "log").mkdir(parents=True, exist_ok=True)
    try:
        from ..core.logging_setup import configure_logging  # type: ignore[attr-defined]

        configure_logging("engine", data_dir / "log", logging.DEBUG if a.verbose else logging.INFO)
    except Exception:  # noqa: BLE001 - logging set-up must never stop the engine
        logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                            format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        from ..platform import win  # optional process tuning (priority, power throttling, timer resolution)

        win.tune_process("engine")  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        pass

    from ..core.config import Config
    from ..core.paths import Paths
    from .pipeline import camera_config_from_settings

    settings = Config.load(Paths.resolve(data_dir))
    for issue in settings.issues:
        logging.getLogger("posekiosk.engine").warning("settings: %s", issue)
    cam = camera_config_from_settings(settings)
    if a.rotate is not None:
        cam.rotation_deg = a.rotate
    if a.camera is not None:
        cam.device = int(a.camera) if a.camera.isdigit() else a.camera
    variant = a.variant or str(settings.get("perception.model_size") or "heavy")
    if variant not in ("lite", "full", "heavy"):
        variant = "heavy"
    detector = [str(d).upper() for d in settings.get("perception.devices.detector")] or ["NPU"]
    landmark = [str(d).upper() for d in settings.get("perception.devices.pose")] or ["NPU"]
    cfg = EngineConfig(address=a.address, authkey=a.authkey.encode("utf-8"), data_dir=data_dir, variant=variant,
                       camera=cam, hfov_deg=a.hfov, detector_device=detector[0], landmark_device=landmark[0],
                       settings=settings)
    source = None
    if a.replay:
        from .sources import ReplaySource

        w, h = (int(v) for v in a.replay_size.lower().split("x"))
        source = ReplaySource([pathlib.Path(p) for p in a.replay], w, h)
    from . import npu as npu_book

    console = ConsoleStop(npu_book.NpuLossBook(data_dir / "run" / npu_book.STATE_FILE))
    install_console_handler(console)  # before the engine: its NPU self-tests are inside the NPU mark
    engine = Engine(cfg, source=source)
    console.attach(engine)
    code = engine.run()
    if engine.pose.npu_lost is not None:
        # The dead NPU objects must not be destroyed by the interpreter's exit: a call on a lost NPU can abort the
        # process (0xC0000409), which would turn the restart request (10) into a crash. Leave without destructors.
        logging.getLogger("posekiosk.engine").info("exit %d without releasing the lost NPU's objects", code)
        logging.shutdown()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
    return code


if __name__ == "__main__":
    sys.exit(main())
