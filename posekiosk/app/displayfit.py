"""Display fit: how the user interface is fitted to the screen found at start-up, and when the kiosk asks about it.

The kiosk draws on a 1337 x 3840 design surface (``KioskCanvas``). How that surface meets the screen is the *fit mode*
(setting ``display.fit_mode``):

=============  ==========================================================================================
``auto``       Fit to this screen (recommended): automatic rotation (90 degrees only for a stretched bar
               panel that Windows reports landscape) and re-flow to the screen's aspect class - the
               behaviour of every version before this setting.
``tower``      Keep the tower layout: automatic rotation, but always the fixed 1337 x 3840 surface,
               letterboxed (no re-flow).
``rotate_90``  Rotate the canvas 90 degrees clockwise (a portrait panel Windows reports unrotated), re-flow.
``rotate_270`` Rotate it 270 degrees (the same panel mounted the other way round), re-flow.
=============  ==========================================================================================

An explicit rotation still wins over the fit mode's rotation: ``--rotate 0|90|180|270|auto`` on the command line,
else a number in ``display.rotation_deg`` (``"auto"`` there, the default, leaves the rotation to the fit mode). The
re-flow part of the fit mode always applies.

**The display check.** At start-up the application compares the screen it found - monitor name, resolution and
orientation, the *screen signature* - with the one remembered in ``display.fit_screen`` and, by
``display.fit_prompt``, shows a full-screen question before the visitor experience: ``on_change`` (default) asks on the
first start and whenever the signature differs, ``always`` at every start, ``never`` never. A visible countdown
(``display.fit_prompt_seconds``, 20 s) confirms the default choice by itself, so an unattended restart never waits:
the default is *Fit to this screen* on a new or changed screen and the remembered mode on an unchanged one (only the
``always`` policy asks then). Input restarts the countdown, never beyond ``MAX_OPEN_S`` in all. A choice with
*Remember for this screen* (on by default) stores the mode and the signature; without it the choice holds until the
next start, which asks again. When nothing is asked the stored mode is applied silently.

Preview, simulator, screenshot and test runs never ask (:func:`automatic_skip`) unless the run asks for the check
explicitly (``--display-check``); ``--no-display-check`` suppresses it everywhere.

The pure functions here have no Qt dependency (unit tests); :class:`DisplayFit` is the QML-facing object
(``Shell.displayFit``) that runs the countdown, applies a choice to the ``Shell`` and saves it.
"""
from __future__ import annotations

import logging
import math
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

_log = logging.getLogger(__name__)

FIT_MODES: tuple[str, ...] = ("auto", "tower", "rotate_90", "rotate_270")
PROMPT_POLICIES: tuple[str, ...] = ("on_change", "always", "never")
RECOMMENDED = "auto"
#: Default length of the countdown (``display.fit_prompt_seconds``).
DEFAULT_SECONDS = 20
#: Hard limit of the display check on screen: input restarts the countdown, but never beyond this many seconds.
MAX_OPEN_S = 180.0
#: Fixed rotation of the two rotation modes.
MODE_ROTATION: dict[str, int] = {"rotate_90": 90, "rotate_270": 270}
#: Aspect-class thresholds of KioskCanvas.qml (height / width of the area after rotation): above TOWER_RATIO "tower",
#: from 1 / LANDSCAPE_RATIO up "portrait", wider "landscape". Keep in step with posekiosk/app/qml/Posekiosk/KioskCanvas.qml.
TOWER_RATIO = 2.2
LANDSCAPE_RATIO = 1.3
#: A screen this elongated (long side / short side) is a stretched bar panel (displays.BAR_RATIO).
BAR_RATIO = 2.5


# ------------------------------------------------------------------------------------------------------- screen facts
@dataclass(frozen=True, slots=True)
class ScreenFacts:
    """The screen the kiosk found: what the display check shows and what its signature is made of."""

    name: str  #: monitor name (EDID), else the driver's or Qt's name
    width: int  #: desktop rectangle in physical pixels, as Windows reports it (after Windows' own rotation)
    height: int
    windows_deg: int = 0  #: rotation Windows itself applies (0 / 90 / 180 / 270)
    device: str = ""  #: e.g. \\.\DISPLAY1
    virtual: bool = False  #: a preview window rather than a monitor
    bar_panel: bool = False  #: a stretched bar panel (elongation >= BAR_RATIO), like the 3840 x 1337 kiosk panel

    @property
    def orientation(self) -> str:
        """``portrait`` when taller than wide, else ``landscape``."""
        return "portrait" if self.height > self.width else "landscape"

    @property
    def signature(self) -> str:
        """``name|WxH|orientation|windows_deg`` - what ``display.fit_screen`` remembers."""
        name = " ".join(str(self.name or self.device or "screen").split())[:80]
        return f"{name}|{int(self.width)}x{int(self.height)}|{self.orientation}|{int(self.windows_deg) % 360}"

    def as_dict(self) -> dict[str, Any]:
        """For QML (``DisplayFit.screen``) and the log."""
        return {"name": self.name, "width": int(self.width), "height": int(self.height),
                "orientation": self.orientation, "windowsDeg": int(self.windows_deg) % 360, "device": self.device,
                "virtual": bool(self.virtual), "barPanel": bool(self.bar_panel), "signature": self.signature}


def is_bar(width: float, height: float) -> bool:
    """True for a stretched bar panel (long side at least ``BAR_RATIO`` times the short side)."""
    short, long_ = sorted((max(float(width), 0.0), max(float(height), 0.0)))
    return short > 0 and long_ / short >= BAR_RATIO


def aspect_class(width: float, height: float, rotation: int = 0) -> str:
    """``tower`` | ``portrait`` | ``landscape`` of a ``width`` x ``height`` area after a canvas rotation, exactly as
    KioskCanvas classifies it."""
    w, h = (height, width) if int(rotation) % 180 == 90 else (width, height)
    if w <= 0 or h <= 0:
        return "tower"
    ratio = h / w
    if ratio > TOWER_RATIO:
        return "tower"
    return "portrait" if ratio >= 1.0 / LANDSCAPE_RATIO else "landscape"


def auto_rotation(width: float, height: float, bar_panel: bool) -> int:
    """The automatic rotation: 90 for a stretched bar panel reported landscape (the 3840 x 1337 case), else 0 (an
    ordinary landscape monitor keeps 0 and re-flows to its landscape class instead)."""
    return 90 if bar_panel and width > height else 0


def rotation_override(cli_rotate: Any, configured: Any) -> int | str | None:
    """What decides the rotation instead of the fit mode: ``--rotate`` unless it is ``config`` (``"auto"`` = automatic
    rotation, a number = that rotation), else a number in ``display.rotation_deg``; None when the fit mode decides."""
    for value, source in ((cli_rotate, "cli"), (configured, "config")):
        text = "" if value is None else str(value).strip().lower()
        if source == "cli" and text in ("", "config"):
            continue
        if text == "auto":
            return "auto" if source == "cli" else None
        try:
            return int(float(text)) % 360
        except ValueError:
            if source == "cli":
                continue
            return None
    return None


def fit(mode: str, auto_rot: int, override: int | str | None = None) -> tuple[int, bool]:
    """``(rotation, reflow)`` of a fit mode, given the automatic rotation and an explicit override."""
    mode = mode if mode in FIT_MODES else RECOMMENDED
    if isinstance(override, int) and not isinstance(override, bool):
        rotation = override % 360
    elif override == "auto":
        rotation = int(auto_rot) % 360
    else:
        rotation = MODE_ROTATION.get(mode, int(auto_rot) % 360)
    return rotation, mode != "tower"


def choices(auto_rot: int, override: int | str | None = None) -> list[dict[str, Any]]:
    """The four choices of the display check for QML: ``{id, rotation, reflow, recommended, enabled}`` (the rotation
    modes are disabled while an explicit rotation is in force)."""
    out = []
    for mode in FIT_MODES:
        rotation, reflow = fit(mode, auto_rot, override)
        out.append({"id": mode, "rotation": rotation, "reflow": reflow, "recommended": mode == RECOMMENDED,
                    "enabled": not (mode in MODE_ROTATION and override is not None)})
    return out


# ------------------------------------------------------------------------------------------------------------ decision
@dataclass(frozen=True, slots=True)
class Decision:
    """Whether to ask at start-up, why, and which mode is applied meanwhile (and confirmed by the countdown / Esc)."""

    ask: bool
    #: first | changed | always | forced (asked); unchanged | never | skipped (not asked)
    reason: str
    default_mode: str


def automatic_skip(*, preview: bool = False, sim: bool = False, shot: bool = False, gallery: bool = False,
                   show: bool = True, exit_after: bool = False, environ: Mapping[str, str] | None = None) -> str:
    """Why a run must never be held up by the display check on its own ("" = it is a kiosk run that may ask):
    preview windows, simulator runs, screenshots, the gallery, windows that are never shown, timed runs, the
    offscreen platform and pytest."""
    env = os.environ if environ is None else environ
    for flag, why in ((preview, "preview"), (sim, "simulator"), (shot, "screenshot"), (gallery, "gallery"),
                      (not show, "hidden window"), (exit_after, "timed run")):
        if flag:
            return why
    if env.get("QT_QPA_PLATFORM", "").startswith("offscreen"):
        return "offscreen platform"
    if env.get("PYTEST_CURRENT_TEST"):
        return "pytest"
    return ""


def decide(policy: str, remembered: str, signature: str, stored_mode: str, *, skip: str = "",
           forced: bool | None = None) -> Decision:
    """The start-up decision (see the module docstring).

    ``forced`` True asks whatever the policy and the run (``--display-check``), False never asks
    (``--no-display-check``); None follows ``skip`` (:func:`automatic_skip`) and the policy."""
    stored = stored_mode if stored_mode in FIT_MODES else RECOMMENDED
    remembered = str(remembered or "").strip()
    same = bool(remembered) and remembered == signature
    if forced is False:
        return Decision(False, "skipped", stored)
    if forced is True:
        return Decision(True, "forced", stored if same else RECOMMENDED)
    if skip:
        return Decision(False, "skipped", stored)
    policy = policy if policy in PROMPT_POLICIES else "on_change"
    if policy == "never":
        return Decision(False, "never", stored)
    if policy == "always":
        return Decision(True, "always", stored if same else RECOMMENDED)
    if not remembered:
        return Decision(True, "first", RECOMMENDED)
    if not same:
        return Decision(True, "changed", RECOMMENDED)
    return Decision(False, "unchanged", stored)


def to_save(mode: str, signature: str, remember: bool) -> dict[str, Any]:
    """The settings a choice writes: with *remember* the mode and the screen signature; without it only a forgotten
    screen (so the next start asks again; the stored mode stays)."""
    if remember:
        return {"display.fit_mode": mode if mode in FIT_MODES else RECOMMENDED, "display.fit_screen": signature}
    return {"display.fit_screen": ""}


# -------------------------------------------------------------------------------------------------------- Qt object
try:  # the pure functions above must stay usable without Qt (tests, tools)
    from PySide6.QtCore import Property, QObject, QTimer, Signal, Slot

    _HAVE_QT = True
except ImportError:  # pragma: no cover - PySide6 is part of the product
    _HAVE_QT = False


if _HAVE_QT:

    class DisplayFit(QObject):
        """The display check for QML (``Shell.displayFit``): the screen found, the four choices, the countdown.

        Python owns the timing, so the countdown runs even if the overlay's QML failed to load. ``shell`` must
        offer ``apply_fit(rotation, reflow)``; ``config`` is an ``posekiosk.core.config.Config`` (or None: nothing is
        saved)."""

        changed = Signal()
        openChanged = Signal()
        countdownChanged = Signal()
        #: A choice was confirmed: (mode, how) - how = user | timeout | escape | admin.
        decided = Signal(str, str)

        def __init__(self, shell: Any, config: Any, facts: ScreenFacts, decision: Decision, *, auto_rot: int = 0,
                     override: int | str | None = None, seconds: float = DEFAULT_SECONDS,
                     clock: Callable[[], float] = time.monotonic, parent: QObject | None = None) -> None:
            super().__init__(parent)
            self._shell = shell
            self._config = config
            self._facts = facts
            self._auto_rot = int(auto_rot)
            self._override = override
            self._seconds = max(1.0, float(seconds))
            self._clock = clock
            self._choices = choices(self._auto_rot, override)
            self._mode = decision.default_mode  # the mode in force
            self._default = decision.default_mode
            self._current = decision.default_mode
            self._reason = decision.reason
            self._remember = True
            self._open = bool(decision.ask)
            self._opened_at = 0.0
            self._deadline = 0.0
            self._left = int(math.ceil(self._seconds))
            self._cursor_pushed = False
            self._timer = QTimer(self)
            self._timer.setInterval(200)
            self._timer.timeout.connect(self._tick)

        # ------------------------------------------------------------------ properties
        open = Property(bool, lambda s: s._open, notify=openChanged)
        screen = Property("QVariantMap", lambda s: s._facts.as_dict(), notify=changed)
        choices = Property("QVariantList", lambda s: s._choices, notify=changed)
        #: The highlighted choice (the overlay previews it).
        current = Property(str, lambda s: s._current, notify=changed)
        #: What the countdown and Esc confirm.
        defaultChoice = Property(str, lambda s: s._default, notify=changed)
        recommended = Property(str, lambda s: RECOMMENDED, constant=True)
        #: The fit mode in force.
        mode = Property(str, lambda s: s._mode, notify=changed)
        remember = Property(bool, lambda s: s._remember, notify=changed)
        #: first | changed | always | forced | admin
        reason = Property(str, lambda s: s._reason, notify=changed)
        secondsLeft = Property(int, lambda s: s._left, notify=countdownChanged)
        seconds = Property(int, lambda s: int(round(s._seconds)), notify=changed)
        #: An explicit rotation is in force (--rotate or a number in display.rotation_deg): -1 = none.
        pinnedRotation = Property(int, lambda s: s._override if isinstance(s._override, int) else -1, notify=changed)
        autoRotation = Property(int, lambda s: s._auto_rot, constant=True)

        @property
        def facts(self) -> ScreenFacts:
            return self._facts

        # ------------------------------------------------------------------ lifecycle
        def start(self) -> None:
            """Begin the countdown (call once the event loop runs, so the QML load does not eat into it)."""
            if not self._open:
                return
            now = self._clock()
            self._opened_at = now
            self._deadline = now + self._seconds
            self._set_left(self._seconds)
            self._show_cursor(True)
            self._timer.start()
            _log.info("display check shown (%s): %s; default %s in %.0f s", self._reason, self._facts.signature,
                      self._default, self._seconds)

        @Slot()
        @Slot(str)
        def show(self, reason: str = "admin") -> None:  # noqa: D401 - QML API
            """Show the display check now (the admin's "check the screen now"): the default is the mode in force."""
            self._reason = str(reason or "admin")
            self._default = self._mode
            self._current = self._mode
            self._remember = True
            self.changed.emit()
            if not self._open:
                self._open = True
                self.openChanged.emit()
            self.start()

        # ------------------------------------------------------------------ QML slots
        @Slot(str)
        def highlight(self, mode: str) -> None:
            """Highlight (preview) a choice; disabled or unknown choices are ignored."""
            self.touch()
            entry = next((c for c in self._choices if c["id"] == mode), None)
            if entry is None or not entry["enabled"] or mode == self._current:
                return
            self._current = mode
            self.changed.emit()

        @Slot(int)
        def step(self, delta: int) -> None:
            """Move the highlight by ``delta`` over the enabled choices (keyboard arrows)."""
            enabled = [c["id"] for c in self._choices if c["enabled"]]
            if not enabled:
                return
            i = enabled.index(self._current) if self._current in enabled else 0
            self.highlight(enabled[max(0, min(len(enabled) - 1, i + int(delta)))])

        @Slot(bool)
        def setRemember(self, on: bool) -> None:  # noqa: N802 - QML API
            self.touch()
            if bool(on) != self._remember:
                self._remember = bool(on)
                self.changed.emit()

        @Slot()
        def touch(self) -> None:
            """Somebody is at the screen: restart the countdown (never beyond ``MAX_OPEN_S`` after it appeared)."""
            if not self._open or not self._timer.isActive():
                return
            now = self._clock()
            self._deadline = min(now + self._seconds, self._opened_at + MAX_OPEN_S)
            self._set_left(self._deadline - now)

        @Slot()
        def confirm(self) -> None:
            """Confirm the highlighted choice (Enter, the confirm button)."""
            self.choose(self._current)

        @Slot(str)
        def choose(self, mode: str, how: str = "user") -> None:
            """Confirm ``mode``: apply it, save it (with *remember*), close the check."""
            if mode not in FIT_MODES:
                return
            entry = next((c for c in self._choices if c["id"] == mode), None)
            if entry is not None and not entry["enabled"]:
                mode = self._default
            self._apply(mode)
            self._save(to_save(mode, self._facts.signature, self._remember))
            _log.info("display fit: %s (%s, %s, remember %s)", mode, how, self._reason, self._remember)
            self._close()
            self.decided.emit(mode, how)

        @Slot()
        def chooseDefault(self) -> None:  # noqa: N802 - QML API
            """Esc: confirm the default choice now."""
            if self._open:
                self.choose(self._default, "escape")

        # ------------------------------------------------------------------ Python API
        def apply_mode(self, mode: str, *, remember: bool = True) -> None:
            """The administrator set ``display.fit_mode`` (already saved): apply it at once and, with ``remember``,
            remember this screen with it (so the next start does not ask and its countdown cannot undo the choice)."""
            if mode not in FIT_MODES:
                return
            self._apply(mode)
            if remember:
                self._save({"display.fit_screen": self._facts.signature})

        def mode_now(self) -> str:
            return self._mode

        # ------------------------------------------------------------------ internals
        def _apply(self, mode: str) -> None:
            rotation, reflow = fit(mode, self._auto_rot, self._override)
            self._mode = mode
            try:
                self._shell.apply_fit(rotation, reflow)
            except Exception:  # noqa: BLE001 - a display preference never stops the kiosk
                _log.exception("the fit mode %s could not be applied", mode)
            self.changed.emit()

        def _save(self, values: dict[str, Any]) -> None:
            if self._config is None:
                return
            try:
                if not self._config.update(values):
                    _log.warning("display fit: %s is in effect but could not be written to the settings file", values)
            except Exception:  # noqa: BLE001 - e.g. a settings file another tool locked; the choice still applies
                _log.exception("display fit: %s could not be saved", values)

        def _close(self) -> None:
            self._timer.stop()
            self._show_cursor(False)
            if self._open:
                self._open = False
                self.openChanged.emit()

        def _set_left(self, seconds: float) -> None:
            left = max(0, int(math.ceil(seconds - 1e-6)))
            if left != self._left:
                self._left = left
                self.countdownChanged.emit()

        def _tick(self) -> None:
            if not self._open:
                self._timer.stop()
                return
            left = self._deadline - self._clock()
            self._set_left(left)
            if left <= 0:
                _log.info("display check: no answer within the countdown; %s is used", self._default)
                self.choose(self._default, "timeout")

        def _show_cursor(self, visible: bool) -> None:
            """The kiosk hides the mouse pointer for visitors; the display check is also operated with a mouse."""
            try:
                from PySide6.QtCore import Qt
                from PySide6.QtGui import QCursor, QGuiApplication

                if visible and not self._cursor_pushed:
                    current = QGuiApplication.overrideCursor()
                    if current is not None and current.shape() == Qt.CursorShape.BlankCursor:
                        QGuiApplication.setOverrideCursor(QCursor(Qt.CursorShape.ArrowCursor))
                        self._cursor_pushed = True
                elif not visible and self._cursor_pushed:
                    QGuiApplication.restoreOverrideCursor()
                    self._cursor_pushed = False
            except Exception:  # noqa: BLE001 - no cursor handling (e.g. no QGuiApplication): nothing to do
                _log.debug("cursor not changed", exc_info=True)

        def shutdown(self) -> None:
            self._timer.stop()


__all__ = [
    "FIT_MODES", "PROMPT_POLICIES", "RECOMMENDED", "DEFAULT_SECONDS", "MAX_OPEN_S", "ScreenFacts", "Decision",
    "is_bar", "aspect_class", "auto_rotation", "rotation_override", "fit", "choices", "automatic_skip", "decide",
    "to_save", "DisplayFit",
]
