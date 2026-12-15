"""Admin entry: the PIN pad's state machine over :mod:`posekiosk.core.security` (UI_DESIGN section 7, APP_CONTRACT 7).

:class:`PinFlow` is plain Python (no Qt) so the whole flow is unit-tested without a window:

* ``enter``   - the administrator types the PIN; ``submit`` checks it (one PBKDF2 run, so the check is returned as a
  job for a worker thread and its result handed back with :meth:`PinFlow.finish`);
* ``new`` / ``confirm`` - choosing a new PIN, mandatory while the factory PIN is in force (``must_change``) and
  available later from the settings page (then it starts at ``current``);
* ``locked``  - too many wrong PINs: the countdown comes from the persistent attempt limiter, so it survives restarts;
* ``unlocked`` - the admin area is open.

No PIN is ever logged or exposed: the screen only learns how many digits were typed. The PIN that was just accepted
is kept in memory only while a PIN change needs it as the "current PIN" and is wiped right after.
"""
from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ...core.security import PIN_MAX_LENGTH, PIN_MIN_LENGTH, AdminAuth, AuthResult, pin_problem

_log = logging.getLogger(__name__)

STAGES: tuple[str, ...] = ("enter", "current", "new", "confirm", "checking", "locked", "unlocked", "unavailable")


@dataclass
class PinView:
    """What the PIN screen shows (never the digits themselves)."""

    stage: str = "enter"
    length: int = 0
    message: str = ""  #: catalogue key, "" for none
    args: dict[str, Any] = field(default_factory=dict)
    tone: str = "info"  #: info | warn | error | success
    locked_s: int = 0
    attempts_left: int = 0
    must_change: bool = False
    changing: bool = False  #: a PIN change is in progress (forced or voluntary)
    voluntary: bool = False  #: the change was asked for from the settings page
    step: int = 0  #: 0 current PIN, 1 new PIN, 2 confirmation (stepper during a change)


class PinFlow:
    """State machine of the PIN pad. ``auth_factory`` builds the :class:`AdminAuth` on first use (lazily, because
    constructing it reads the configuration and logs a warning while the factory PIN is still in force)."""

    def __init__(self, auth_factory: Callable[[], AdminAuth | None]) -> None:
        self._factory = auth_factory
        self._auth: AdminAuth | None = None
        self._digits = ""
        self._current = ""  # the accepted PIN, kept only during a change
        self._new = ""
        self._pending: str = ""  # what the running job is: verify | verify_current | change
        self.view = PinView()

    # ------------------------------------------------------------------ auth
    @property
    def auth(self) -> AdminAuth | None:
        if self._auth is None:
            try:
                self._auth = self._factory()
            except Exception:  # noqa: BLE001 - no configuration: the admin area stays closed
                _log.exception("administrator authentication unavailable")
                self._auth = None
        return self._auth

    @property
    def unlocked(self) -> bool:
        return self.view.stage == "unlocked"

    @property
    def busy(self) -> bool:
        return self.view.stage == "checking"

    # ------------------------------------------------------------------ typing
    def press(self, digit: str) -> bool:
        """Add one digit (0-9). Returns True when the view changed."""
        if self.view.stage not in ("enter", "current", "new", "confirm"):
            return False
        digit = str(digit)
        if len(digit) != 1 or not digit.isdigit() or not digit.isascii():
            return False
        if len(self._digits) >= PIN_MAX_LENGTH:
            return False
        self._digits += digit
        self.view.length = len(self._digits)
        if self.view.tone == "error":
            self._say("", tone="info")
        return True

    def backspace(self) -> bool:
        if not self._digits or self.view.stage not in ("enter", "current", "new", "confirm"):
            return False
        self._digits = self._digits[:-1]
        self.view.length = len(self._digits)
        return True

    def clear(self) -> bool:
        if not self._digits:
            return False
        self._digits = ""
        self.view.length = 0
        return True

    # ------------------------------------------------------------------ opening / closing
    def open(self) -> None:
        """The PIN screen appears: start over (a locked entry shows its countdown at once)."""
        self._wipe()
        auth = self.auth
        if auth is None:
            self.view = PinView(stage="unavailable", message="admin.pin.unavailable", tone="error")
            return
        self.view = PinView(stage="enter", must_change=auth.must_change, attempts_left=auth.attempts_left())
        if auth.must_change:
            self._say("admin.pin.factory_hint", tone="info")
        self.tick()

    def lock(self) -> None:
        """Close the admin area (leaving it, idle timeout)."""
        self._wipe()
        self.view = PinView(stage="enter")

    def begin_change(self) -> bool:
        """Voluntary PIN change from the settings page (the admin area stays open meanwhile)."""
        if self.view.stage != "unlocked":
            return False
        self._wipe()
        self.view = PinView(stage="current", changing=True, voluntary=True, step=0)
        self._say("admin.pin.enter_current")
        return True

    def cancel(self) -> bool:
        """Abandon a PIN change. A forced change cannot be skipped: it goes back to the locked entry."""
        if not self.view.changing:
            self.clear()
            return False
        voluntary = self.view.voluntary
        self._wipe()
        if voluntary:
            self.view = PinView(stage="unlocked")
            return True
        self.open()
        return True

    # ------------------------------------------------------------------ submit / finish
    def submit(self) -> Callable[[], AuthResult] | None:
        """Act on the typed digits. Returns a job to run off the GUI thread (its result goes to :meth:`finish`), or
        None when the step was decided locally (too short, mismatch, rules of a new PIN)."""
        stage = self.view.stage
        auth = self.auth
        if auth is None or stage not in ("enter", "current", "new", "confirm"):
            return None
        typed, self._digits = self._digits, ""
        self.view.length = 0
        if stage in ("enter", "current"):
            if len(typed) < PIN_MIN_LENGTH:
                self._say("admin.pin.too_short", {"n": PIN_MIN_LENGTH}, tone="error")
                return None
            self._pending = "verify" if stage == "enter" else "verify_current"
            self.view.stage = "checking"
            self._current = typed
            return lambda: auth.verify(typed)
        if stage == "new":
            problem = pin_problem(typed)
            if problem is None and typed == self._current:
                problem = "unchanged"
            if problem is not None:
                self._say(f"admin.pin.problem.{problem}", {"min": PIN_MIN_LENGTH, "max": PIN_MAX_LENGTH}, tone="error")
                return None
            self._new = typed
            self.view.stage = "confirm"
            self.view.step = 2
            self._say("admin.pin.confirm_new")
            return None
        # confirm
        if typed != self._new:
            self._new = ""
            self.view.stage = "new"
            self.view.step = 1
            self._say("admin.pin.mismatch", tone="error")
            return None
        current, new = self._current, self._new
        self._pending = "change"
        self.view.stage = "checking"
        return lambda: auth.change_pin(current, new)

    def finish(self, result: AuthResult | BaseException) -> None:
        """Apply the outcome of the job returned by :meth:`submit`."""
        pending, self._pending = self._pending, ""
        if isinstance(result, BaseException):
            _log.error("PIN check failed: %s", result)
            self._wipe()
            back = "current" if pending == "verify_current" else "enter"
            self.view.stage = "unlocked" if pending == "change" and self.view.voluntary else back
            self._say("admin.pin.unavailable", tone="error")
            return
        if pending in ("verify", "verify_current"):
            self._after_verify(result, voluntary=pending == "verify_current")
        elif pending == "change":
            self._after_change(result)

    def _after_verify(self, r: AuthResult, voluntary: bool) -> None:
        if r.ok:
            self.view.attempts_left = r.attempts_left
            if r.must_change or voluntary:
                self.view.stage = "new"
                self.view.changing = True
                self.view.voluntary = voluntary
                self.view.must_change = r.must_change
                self.view.step = 1
                self._say("admin.pin.must_change" if r.must_change and not voluntary else "admin.pin.choose_new")
                return
            self._wipe()
            self.view = PinView(stage="unlocked")
            return
        self._current = ""
        self.view.attempts_left = r.attempts_left
        if r.reason == "locked" or r.locked_for_s > 0.0:
            self._enter_locked(r.locked_for_s)
            return
        self.view.stage = "current" if voluntary else "enter"
        self._say("admin.pin.wrong", {"n": r.attempts_left}, tone="error")

    def _after_change(self, r: AuthResult) -> None:
        if r.ok:
            self._wipe()
            self.view = PinView(stage="unlocked")
            self._say("admin.pin.changed" if r.saved else "admin.pin.changed_not_saved",
                      tone="success" if r.saved else "warn")
            return
        if r.reason in ("wrong_pin", "locked"):
            voluntary = self.view.voluntary
            self._wipe()
            if r.reason == "locked" or r.locked_for_s > 0.0:
                self._enter_locked(r.locked_for_s)
                return
            self.view = PinView(stage="current" if voluntary else "enter", attempts_left=r.attempts_left,
                                changing=voluntary, voluntary=voluntary)
            self._say("admin.pin.wrong", {"n": r.attempts_left}, tone="error")
            return
        self._new = ""
        self.view.stage = "new"
        self.view.step = 1
        key = "admin.pin.not_saved" if r.reason == "not_saved" else f"admin.pin.problem.{r.reason}"
        self._say(key, {"min": PIN_MIN_LENGTH, "max": PIN_MAX_LENGTH}, tone="error")

    # ------------------------------------------------------------------ lock-out countdown
    def _enter_locked(self, seconds: float) -> None:
        voluntary = self.view.voluntary
        self._wipe()
        if voluntary:  # the area is already open: the lock-out applies to the next entry, the change is abandoned
            self.view = PinView(stage="unlocked")
            self._say("admin.pin.change_locked", {"seconds": int(math.ceil(seconds))}, tone="error")
            return
        self.view = PinView(stage="locked", locked_s=int(math.ceil(seconds)))
        self._say("admin.pin.locked", {"seconds": self.view.locked_s}, tone="error")

    def tick(self) -> bool:
        """Refresh the lock-out countdown (call about once a second). Returns True when the view changed."""
        auth = self.auth
        if auth is None or self.view.stage not in ("enter", "locked"):
            return False
        left = auth.locked_for()
        if left > 0.0:
            seconds = int(math.ceil(left))
            if self.view.stage != "locked" or seconds != self.view.locked_s:
                self._digits = ""
                self.view.stage = "locked"
                self.view.length = 0
                self.view.locked_s = seconds
                self._say("admin.pin.locked", {"seconds": seconds}, tone="error")
                return True
            return False
        if self.view.stage == "locked":
            self.view.stage = "enter"
            self.view.locked_s = 0
            self.view.attempts_left = auth.attempts_left()
            self._say("admin.pin.try_again")
            return True
        return False

    # ------------------------------------------------------------------ helpers
    def _say(self, key: str, args: dict[str, Any] | None = None, tone: str = "info") -> None:
        self.view.message = key
        self.view.args = dict(args or {})
        self.view.tone = tone

    def _wipe(self) -> None:
        self._digits = self._current = self._new = ""
        self._pending = ""
        self.view.length = 0


def default_auth_factory(config: Any, lock_file: Any) -> Callable[[], AdminAuth | None]:
    """The production factory: the kiosk configuration and the persistent lock-out file."""

    def make() -> AdminAuth | None:
        if config is None:
            return None
        return AdminAuth(config, lock_file)

    return make


__all__ = ["PinFlow", "PinView", "STAGES", "default_auth_factory"]
