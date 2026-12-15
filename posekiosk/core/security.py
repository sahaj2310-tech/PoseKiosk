"""Administrator PIN: salted hash, constant-time check, forced change of the factory PIN, persistent lock-out.

The admin area of an unattended public kiosk is protected by a numeric PIN.

* Only a salted PBKDF2-HMAC-SHA256 hash is stored (``app.admin_pin_hash`` in the configuration), in the form
  ``pbkdf2_sha256$<iterations>$<salt, base64>$<digest, base64>``. Comparison is constant-time.
* A new kiosk accepts the **factory PIN** (:data:`DEFAULT_PIN`, printed in the operator manual). While the
  configuration flag ``app.admin_pin_must_change`` is true, or whenever the PIN that was just accepted is the factory
  PIN, :class:`AuthResult` carries ``must_change`` and the application must demand a new PIN before anything else.
* A PIN is short, so the real protection is the **attempt limiter**: after a few wrong PINs the admin entry locks
  for a time that doubles with every further failure. The counters live in a small file under the data root, so
  switching the kiosk off and on does not reset them.

Forgotten PIN: delete ``admin_pin_hash`` and ``admin_pin_must_change`` from the user configuration file (or the
file itself) while the kiosk is stopped; the factory PIN is then valid again and must be changed at the next entry.

Checking a PIN costs one PBKDF2 run (tens of milliseconds); call :meth:`AdminAuth.verify` from a worker thread if
the user interface must not pause. Nothing in this module logs or stores a PIN.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import logging
import math
import os
import secrets
import threading
import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .config import SCHEMA, Config, ConfigError
from .paths import atomic_write_text, read_bytes_retry

#: PIN a kiosk accepts until an administrator has set their own. Deliberately not a guessable pattern.
DEFAULT_PIN = "7391"
PIN_MIN_LENGTH = 4
PIN_MAX_LENGTH = 12
#: Work factor for new hashes (OWASP password-storage guidance for PBKDF2-HMAC-SHA256, checked 2026-11).
PBKDF2_ITERATIONS = 600_000
#: Bounds accepted when reading a stored hash, so that a corrupted value can neither weaken nor stall the check.
MIN_ITERATIONS = 1_000
MAX_ITERATIONS = 5_000_000
SCHEME = "pbkdf2_sha256"
KEY_PIN_HASH = "app.admin_pin_hash"
KEY_MUST_CHANGE = "app.admin_pin_must_change"
#: Every value :attr:`AuthResult.reason` can take; the user interface maps them to translated messages.
REASONS: tuple[str, ...] = (
    "ok", "wrong_pin", "locked", "not_digits", "too_short", "too_long", "factory_pin", "too_simple", "unchanged",
    "not_saved",
)

_log = logging.getLogger(__name__)
_SALT_BYTES = 16
_MAX_INPUT_CHARS = 64  # longer input is rejected without hashing
_MAX_EXPONENT = 40  # keeps the lock-out arithmetic finite however many failures pile up


# ------------------------------------------------------------------------------------------------------------- hashing
def hash_pin(pin: str, *, iterations: int = PBKDF2_ITERATIONS, salt: bytes | None = None) -> str:
    """Hash ``pin`` with a fresh random salt (or the given one) and return the storable text form."""
    if not MIN_ITERATIONS <= iterations <= MAX_ITERATIONS:
        raise ValueError(f"iterations must be between {MIN_ITERATIONS} and {MAX_ITERATIONS}")
    salt_bytes = secrets.token_bytes(_SALT_BYTES) if salt is None else bytes(salt)
    if not 8 <= len(salt_bytes) <= 64:
        raise ValueError("salt must be 8 to 64 bytes")
    digest = hashlib.pbkdf2_hmac("sha256", _pin_bytes(pin), salt_bytes, iterations)
    return f"{SCHEME}${iterations}${_b64(salt_bytes)}${_b64(digest)}"


def verify_pin(pin: str, encoded: str) -> bool:
    """True when ``pin`` matches the stored hash. Constant-time comparison; False for a malformed hash or input."""
    parsed = _parse_hash(encoded)
    if parsed is None or not isinstance(pin, str) or len(pin) > _MAX_INPUT_CHARS:
        return False
    iterations, salt, expected = parsed
    actual = hashlib.pbkdf2_hmac("sha256", _pin_bytes(pin), salt, iterations, dklen=len(expected))
    return hmac.compare_digest(actual, expected)


def is_valid_hash(encoded: object) -> bool:
    """True when ``encoded`` is a hash this module can check."""
    return _parse_hash(encoded) is not None


def pin_problem(pin: str) -> str | None:
    """Why ``pin`` may not become the new admin PIN, as a reason code, or None when it is acceptable.

    A PIN is 4 to 12 digits, is not the factory PIN, and is neither one repeated digit nor a straight run such as
    1234, 9876 or 7890 - the first things a visitor would try.
    """
    text = _normalise(pin) if isinstance(pin, str) else ""
    if not text or not (text.isascii() and text.isdigit()):
        return "not_digits"
    if len(text) < PIN_MIN_LENGTH:
        return "too_short"
    if len(text) > PIN_MAX_LENGTH:
        return "too_long"
    if _same(text, DEFAULT_PIN):
        return "factory_pin"
    steps = {(int(b) - int(a)) % 10 for a, b in zip(text, text[1:])}
    if steps in ({0}, {1}, {9}):
        return "too_simple"
    return None


# ------------------------------------------------------------------------------------------------------------ lock-out
@dataclass(frozen=True, slots=True)
class LockoutPolicy:
    """How wrong PINs are answered."""

    max_attempts: int = 5  #: wrong PINs in a row before the first lock-out
    base_lock_s: float = 30.0  #: length of the first lock-out
    lock_factor: float = 2.0  #: every further wrong PIN multiplies the lock-out by this
    max_lock_s: float = 900.0  #: longest lock-out
    forget_after_s: float = 3600.0  #: a quiet period this long clears the count of wrong PINs


class AttemptLimiter:
    """Counts wrong PINs and enforces the lock-out; the state survives restarts. Thread-safe.

    Time is wall-clock time because it must mean the same thing after a reboot. A clock that jumps backwards (dead
    clock battery, manual change) can therefore never lock an administrator out for longer than
    ``policy.max_lock_s``, and it cannot make the count of wrong PINs permanent. If the state file is damaged or
    cannot be written the limiter keeps working in memory and says so in the log.
    """

    def __init__(
        self,
        state_file: str | os.PathLike[str] | None = None,
        policy: LockoutPolicy | None = None,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._file = Path(state_file) if state_file is not None else None
        self._policy = policy if policy is not None else LockoutPolicy()
        self._clock = clock
        self._lock = threading.Lock()
        self._failures = 0
        self._last_failure = 0.0
        self._locked_until = 0.0
        self._load()

    @property
    def policy(self) -> LockoutPolicy:
        """The policy in force."""
        return self._policy

    @property
    def failures(self) -> int:
        """Wrong PINs in a row so far."""
        with self._lock:
            self._settle(self._clock())
            return self._failures

    def locked_for(self) -> float:
        """Seconds until a PIN is accepted again; 0 when the entry is not locked."""
        with self._lock:
            now = self._clock()
            self._settle(now)
            return max(0.0, self._locked_until - now)

    def attempts_left(self) -> int:
        """Wrong PINs still allowed before the next lock-out (0 while locked)."""
        with self._lock:
            now = self._clock()
            self._settle(now)
            if self._locked_until > now:
                return 0
            return max(1, self._policy.max_attempts - self._failures)

    def record_failure(self) -> float:
        """Count one wrong PIN. Returns the length in seconds of the lock-out it started, or 0."""
        with self._lock:
            now = self._clock()
            self._settle(now)
            self._failures += 1
            self._last_failure = now
            duration = 0.0
            over = self._failures - self._policy.max_attempts
            if over >= 0:
                growth = max(1.0, self._policy.lock_factor) ** min(over, _MAX_EXPONENT)
                duration = min(self._policy.base_lock_s * growth, self._policy.max_lock_s)
                self._locked_until = now + duration
            self._store()
            return duration

    def record_success(self) -> None:
        """Forget every wrong PIN (the right one was entered)."""
        with self._lock:
            if self._failures or self._locked_until:
                self._failures, self._last_failure, self._locked_until = 0, 0.0, 0.0
                self._store()

    # ------------------------------------------------------------------ internals (caller holds the lock)
    def _settle(self, now: float) -> None:
        changed = False
        if self._locked_until - now > self._policy.max_lock_s:  # the clock was set back
            self._locked_until = now + self._policy.max_lock_s
            changed = True
        if self._last_failure > now:  # the clock was set back: the quiet period starts again from now
            self._last_failure = now
            changed = True
        if self._failures and now >= self._locked_until and now - self._last_failure >= self._policy.forget_after_s:
            self._failures, self._last_failure, self._locked_until = 0, 0.0, 0.0
            changed = True
        if changed:
            self._store()

    def _load(self) -> None:
        if self._file is None:
            return
        try:
            raw = read_bytes_retry(self._file)
        except FileNotFoundError:
            return
        except OSError as exc:
            _log.warning("cannot read the admin lock-out state %s: %s; starting with a clean count", self._file, exc)
            return
        try:
            state = json.loads(raw)
            failures = state["failures"]
            last_failure = float(state["last_failure"])
            locked_until = float(state["locked_until"])
            if isinstance(failures, bool) or not isinstance(failures, int) or failures < 0:
                raise ValueError("failures is not a count")
            if not (math.isfinite(last_failure) and math.isfinite(locked_until)):
                raise ValueError("times are not finite")
        except (ValueError, TypeError, KeyError, RecursionError) as exc:
            _log.warning("admin lock-out state %s is damaged (%s); starting with a clean count", self._file, exc)
            return
        self._failures = min(failures, 1_000_000)
        self._last_failure = last_failure
        self._locked_until = locked_until

    def _store(self) -> None:
        if self._file is None:
            return
        state = {
            "version": 1,
            "failures": self._failures,
            "last_failure": self._last_failure,
            "locked_until": self._locked_until,
        }
        try:
            atomic_write_text(self._file, json.dumps(state) + "\n")
        except OSError as exc:
            _log.error("cannot save the admin lock-out state %s: %s (it stays in force until restart)", self._file, exc)


# ---------------------------------------------------------------------------------------------------------- admin auth
@dataclass(frozen=True, slots=True)
class AuthResult:
    """Outcome of a PIN check or a PIN change."""

    ok: bool
    reason: str  #: one of :data:`REASONS`
    must_change: bool = False  #: the accepted PIN is the factory PIN (or a change was ordered): demand a new one
    attempts_left: int = 0  #: wrong PINs still allowed before the next lock-out
    locked_for_s: float = 0.0  #: seconds until the next attempt is possible
    saved: bool = True  #: False when a new PIN is in force but could not be written to disk


class AdminAuth:
    """PIN entry for the admin area: check, forced change, lock-out. Thread-safe.

    ``config`` supplies and stores the hash (``app.admin_pin_hash``) and the change flag
    (``app.admin_pin_must_change``); ``state_file`` (normally ``paths.admin_lock_file``) holds the lock-out counters,
    ``None`` keeps them in memory only.
    """

    def __init__(
        self,
        config: Config,
        state_file: str | os.PathLike[str] | None = None,
        *,
        policy: LockoutPolicy | None = None,
        clock: Callable[[], float] = time.time,
        iterations: int = PBKDF2_ITERATIONS,
    ) -> None:
        self._config = config
        self._limiter = AttemptLimiter(state_file, policy, clock=clock)
        self._iterations = iterations
        self._lock = threading.Lock()
        if self.must_change:
            _log.warning("the administrator PIN is still the factory PIN; the first admin entry has to change it")

    @property
    def limiter(self) -> AttemptLimiter:
        """The attempt limiter (for status displays)."""
        return self._limiter

    @property
    def must_change(self) -> bool:
        """True while the factory PIN is in force or a PIN change has been ordered in the configuration."""
        stored = self._stored_hash()
        return bool(self._config.get(KEY_MUST_CHANGE)) or stored == SCHEMA[KEY_PIN_HASH].default

    def locked_for(self) -> float:
        """Seconds until a PIN is accepted again; 0 when the entry is not locked."""
        return self._limiter.locked_for()

    def attempts_left(self) -> int:
        """Wrong PINs still allowed before the next lock-out."""
        return self._limiter.attempts_left()

    def verify(self, pin: str) -> AuthResult:
        """Check a PIN typed at the admin entry.

        While locked nothing is checked and nothing is counted. A wrong PIN is counted and may start a lock-out
        (``locked_for_s`` then says for how long). A right PIN clears the count.
        """
        with self._lock:
            return self._verify(pin)

    def change_pin(self, current_pin: str, new_pin: str) -> AuthResult:
        """Replace the PIN. The current PIN is checked again (and counted like any other attempt).

        ``ok`` is False with reason ``wrong_pin`` / ``locked`` when the current PIN was not accepted, with one of the
        :func:`pin_problem` codes or ``unchanged`` when the new PIN is not acceptable, and with ``not_saved`` when
        the configuration refused the change. On success the change flag is cleared; ``saved`` is False if the new
        PIN is in force but could not be written to disk (it would be lost at the next restart).
        """
        with self._lock:
            checked = self._verify(current_pin)
            if not checked.ok:
                return checked
            left = self._limiter.attempts_left()
            problem = pin_problem(new_pin)
            if problem is None and _same(_normalise(new_pin), _normalise(current_pin)):
                problem = "unchanged"
            if problem is not None:
                return AuthResult(False, problem, must_change=checked.must_change, attempts_left=left)
            try:
                saved = self._config.update({
                    KEY_PIN_HASH: hash_pin(new_pin, iterations=self._iterations),
                    KEY_MUST_CHANGE: False,
                })
            except (ConfigError, ValueError) as exc:
                _log.error("the new administrator PIN was not accepted by the configuration: %s", exc)
                return AuthResult(False, "not_saved", must_change=checked.must_change, attempts_left=left)
            _log.info("administrator PIN changed%s", "" if saved else " (NOT written to disk)")
            return AuthResult(True, "ok", attempts_left=left, saved=bool(saved))

    # ------------------------------------------------------------------ internals
    def _verify(self, pin: str) -> AuthResult:
        locked = self._limiter.locked_for()
        if locked > 0.0:
            return AuthResult(False, "locked", locked_for_s=locked)
        stored = self._stored_hash()
        if isinstance(pin, str) and verify_pin(pin, stored):
            self._limiter.record_success()
            must_change = self.must_change or _same(_normalise(pin), DEFAULT_PIN)
            _log.info("administrator PIN accepted%s", " (factory PIN: change required)" if must_change else "")
            return AuthResult(True, "ok", must_change=must_change, attempts_left=self._limiter.attempts_left())
        duration = self._limiter.record_failure()
        failures = self._limiter.failures
        if duration > 0.0:
            _log.warning("wrong administrator PIN (%d in a row): entry locked for %.0f s", failures, duration)
        else:
            _log.warning("wrong administrator PIN (%d in a row)", failures)
        return AuthResult(False, "wrong_pin", attempts_left=self._limiter.attempts_left(), locked_for_s=duration)

    def _stored_hash(self) -> str:
        stored = self._config.get(KEY_PIN_HASH)
        if is_valid_hash(stored):
            return stored
        _log.error("the stored administrator PIN hash is unusable; the factory PIN applies")
        return SCHEMA[KEY_PIN_HASH].default


# ------------------------------------------------------------------------------------------------------------- private
def _normalise(pin: str) -> str:
    """Full-width digits typed through an input method become plain digits."""
    return unicodedata.normalize("NFKC", pin)


def _pin_bytes(pin: str) -> bytes:
    return _normalise(pin).encode("utf-8", "surrogatepass")


def _same(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode("utf-8", "surrogatepass"), b.encode("utf-8", "surrogatepass"))


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _parse_hash(encoded: object) -> tuple[int, bytes, bytes] | None:
    if not isinstance(encoded, str) or len(encoded) > 512:
        return None
    parts = encoded.split("$")
    if len(parts) != 4 or parts[0] != SCHEME or not (parts[1].isascii() and parts[1].isdigit()):
        return None
    iterations = int(parts[1])
    try:
        salt = base64.b64decode(parts[2], validate=True)
        digest = base64.b64decode(parts[3], validate=True)
    except (binascii.Error, ValueError):
        return None
    if not MIN_ITERATIONS <= iterations <= MAX_ITERATIONS or not 8 <= len(salt) <= 64 or not 16 <= len(digest) <= 64:
        return None
    return iterations, salt, digest


__all__ = [
    "DEFAULT_PIN", "PIN_MIN_LENGTH", "PIN_MAX_LENGTH", "PBKDF2_ITERATIONS", "MIN_ITERATIONS", "MAX_ITERATIONS",
    "SCHEME", "KEY_PIN_HASH", "KEY_MUST_CHANGE", "REASONS", "hash_pin", "verify_pin", "is_valid_hash", "pin_problem",
    "LockoutPolicy", "AttemptLimiter", "AuthResult", "AdminAuth",
]
