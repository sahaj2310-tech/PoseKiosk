"""``python -m posekiosk.app``: start the kiosk application (argument parsing only; see :mod:`posekiosk.app.application`).

Examples::

    python -m posekiosk.app --sim tour --preview            # whole visitor flow on any monitor, no camera, no engine
    python -m posekiosk.app --sim course --preview 600x1720  # one mode, fixed window size
    python -m posekiosk.app --sim duel --preview --shot var/shots/duel.png --shot-mode duel --shot-delay 6
    python -m posekiosk.app --sim attract --preview 1920x1080 --display-check   # the start-up display check
    python -m posekiosk.app                                 # kiosk: full screen, connect to the engine process
"""
from __future__ import annotations

import argparse
import sys

from .application import Options, run

SCENARIOS = ("attract", "approach", "join", "menu", "course", "duel", "wall", "tour", "studio")
MODES = ("attract", "approach", "join", "menu", "notice", "course", "duel", "wall", "quiz", "results", "survey",
         "goodbye", "admin", "studio", "offline")


def parse_args(argv: list[str] | None = None) -> Options:
    p = argparse.ArgumentParser(prog="python -m posekiosk.app", description="PoseKiosk application")
    p.add_argument("--sim", choices=SCENARIOS, help="run against the built-in simulator with this scenario")
    p.add_argument("--engine", metavar="ADDRESS", help="engine pipe address (default \\\\.\\pipe\\posekiosk-engine)")
    p.add_argument("--preview", nargs="?", const="", metavar="WxH",
                   help="windowed preview (tower aspect fitted to the monitor, or an explicit size)")
    p.add_argument("--rotate", default="config", choices=("0", "90", "180", "270", "auto", "config"),
                   help="canvas rotation for panels reported unrotated (default: display.rotation_deg)")
    p.add_argument("--screen", metavar="N|NAME", help="display to use (index, device or monitor name)")
    p.add_argument("--lang", choices=("ko", "en"), help="start language")
    p.add_argument("--mode", choices=MODES, help="start in this mode")
    p.add_argument("--gallery", action="store_true", help="show the component gallery instead of the kiosk")
    p.add_argument("--shot", metavar="PNG", help="render one frame of the scene to this file and exit")
    p.add_argument("--shot-delay", type=float, default=3.0, metavar="S", help="seconds before the shot (default 3)")
    p.add_argument("--shot-mode", choices=MODES, help="take the shot once this mode is reached (after --shot-delay)")
    p.add_argument("--speed", type=float, default=1.0, help="speed factor of the flow and the simulator (tests)")
    p.add_argument("--seed", type=int, default=0, help="simulator seed")
    p.add_argument("--mute", action="store_true", help="no tones, no speech")
    p.add_argument("--software", action="store_true", help="software scene graph (no GPU)")
    p.add_argument("--exit-after", type=float, metavar="S", help="quit after this many seconds")
    p.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    p.add_argument("--data-dir", metavar="DIR", default=None,
                   help="folder for everything the kiosk writes (default: POSEKIOSK_DATA_DIR, else var; simulator runs "
                        "use var\\sim so that simulated visits never reach the kiosk's records)")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                   help="override one setting for this run (repeatable)")
    p.add_argument("--display-check", dest="display_check", action="store_const", const=True, default=None,
                   help="show the start-up display check in this run whatever display.fit_prompt says (also in a "
                        "preview or simulator run, which never show it otherwise)")
    p.add_argument("--no-display-check", dest="display_check", action="store_const", const=False,
                   help="never show the start-up display check in this run (the stored display.fit_mode applies)")
    a = p.parse_args(argv)
    return Options(sim=a.sim, engine=a.engine, preview=a.preview, rotate=a.rotate, screen=a.screen, lang=a.lang,
                   mode=a.mode, gallery=a.gallery, shot=a.shot, shot_delay=a.shot_delay, shot_mode=a.shot_mode,
                   speed=a.speed, seed=a.seed, mute=a.mute, software=a.software, data_dir=a.data_dir,
                   overrides=a.overrides, log_level=a.log_level, exit_after=a.exit_after,
                   display_check=a.display_check)


def main(argv: list[str] | None = None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
