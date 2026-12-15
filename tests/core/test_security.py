"""Admin PIN: hashing, constant-time verification, forced change of the factory PIN, persistent lock-out."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from posekiosk.core import security as security_module
from posekiosk.core.config import SCHEMA, Config
from posekiosk.core.security import (
    DEFAULT_PIN,
    KEY_MUST_CHANGE,
    KEY_PIN_HASH,
    PBKDF2_ITERATIONS,
    PIN_MAX_LENGTH,
    PIN_MIN_LENGTH,
    REASONS,
    AdminAuth,
    AttemptLimiter,
    AuthResult,
    LockoutPolicy,
    hash_pin,
    is_valid_hash,
    pin_problem,
    verify_pin,
)

FAST = 1_000  # PBKDF2 iterations for tests: the algorithm is the same, the wait is not
GOOD_PIN = "482916"


class Clock:
    """A wall clock the test moves by hand."""

    def __init__(self, now: float = 1_800_000_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def config_with_pin(pin: str = GOOD_PIN, user_file=None) -> Config:
    """A configuration whose admin PIN is ``pin`` (hashed quickly) and needs no change."""
    config = Config(user_file=user_file)
    config.update({KEY_PIN_HASH: hash_pin(pin, iterations=FAST), KEY_MUST_CHANGE: False})
    return config


# ------------------------------------------------------------------------------------------------------------- hashing
def test_hash_format_and_verification():
    encoded = hash_pin(GOOD_PIN, iterations=FAST)
    scheme, iterations, salt, digest = encoded.split("$")
    assert scheme == "pbkdf2_sha256" and iterations == str(FAST) and salt and digest
    assert GOOD_PIN not in encoded
    assert verify_pin(GOOD_PIN, encoded) is True
    assert verify_pin("482917", encoded) is False and verify_pin("", encoded) is False
    assert hash_pin(GOOD_PIN, iterations=FAST) != encoded  # a fresh salt every time
    fixed = hash_pin(GOOD_PIN, iterations=FAST, salt=b"0123456789abcdef")
    assert fixed == hash_pin(GOOD_PIN, iterations=FAST, salt=b"0123456789abcdef")
    assert SCHEMA[KEY_PIN_HASH].validate(encoded) == encoded  # the configuration accepts what we produce
    assert hash_pin(GOOD_PIN).split("$")[1] == str(PBKDF2_ITERATIONS) == "600000"


def test_full_width_digits_are_the_same_pin():
    encoded = hash_pin("１２９４", iterations=FAST)  # typed through a Korean / Japanese input method
    assert verify_pin("1294", encoded) and verify_pin("１２９４", encoded)
    assert pin_problem("１２９４") is None


@pytest.mark.parametrize(
    "encoded",
    [
        "", "1234", None, 5, "pbkdf2_sha256$1000$c2FsdHNhbHQ=", "md5$1000$c2FsdHNhbHRzYWx0$ZGlnZXN0ZGlnZXN0ZGlnZXN0",
        "pbkdf2_sha256$abc$c2FsdHNhbHRzYWx0$ZGlnZXN0ZGlnZXN0ZGlnZXN0",
        "pbkdf2_sha256$10$c2FsdHNhbHRzYWx0$ZGlnZXN0ZGlnZXN0ZGlnZXN0",  # absurdly few iterations
        "pbkdf2_sha256$999999999999$c2FsdHNhbHRzYWx0$ZGlnZXN0ZGlnZXN0ZGlnZXN0",  # would stall the kiosk for hours
        "pbkdf2_sha256$1000$!!!notbase64!!!$ZGlnZXN0ZGlnZXN0ZGlnZXN0",
        "pbkdf2_sha256$1000$c2FsdA==$ZGlnZXN0ZGlnZXN0ZGlnZXN0",  # salt too short
        "pbkdf2_sha256$1000$c2FsdHNhbHRzYWx0$ZGln",  # digest too short
        "pbkdf2_sha256$1000$c2FsdHNhbHRzYWx0$ZGlnZXN0ZGlnZXN0ZGlnZXN0$extra",
        "x" * 5000,
    ],
)
def test_malformed_hashes_never_verify_and_never_raise(encoded):
    assert is_valid_hash(encoded) is False
    assert verify_pin(GOOD_PIN, encoded) is False


def test_odd_input_never_raises():
    encoded = hash_pin(GOOD_PIN, iterations=FAST)
    assert verify_pin("4" * 10_000, encoded) is False  # rejected without hashing a novel
    assert verify_pin("\ud800", encoded) is False  # a lone surrogate from a broken input device
    assert verify_pin(None, encoded) is False  # type: ignore[arg-type]
    assert verify_pin(482916, encoded) is False  # type: ignore[arg-type]
    for bad_iterations in (0, 999, 10**9):
        with pytest.raises(ValueError):
            hash_pin(GOOD_PIN, iterations=bad_iterations)
    with pytest.raises(ValueError):
        hash_pin(GOOD_PIN, iterations=FAST, salt=b"short")


@pytest.mark.parametrize(
    "pin, problem",
    [
        ("482916", None), ("0852", None), ("135790246813", None), ("1235", None), ("1224", None),
        ("", "not_digits"), ("12ab", "not_digits"), ("12 34", "not_digits"), ("-1234", "not_digits"), ("१२३४", "not_digits"),
        ("123", "too_short"), ("1" * (PIN_MIN_LENGTH - 1), "too_short"), ("1357902468135", "too_long"),
        ("9" * (PIN_MAX_LENGTH + 1), "too_long"),
        (DEFAULT_PIN, "factory_pin"),
        ("0000", "too_simple"), ("777777", "too_simple"), ("1234", "too_simple"), ("123456", "too_simple"),
        ("4321", "too_simple"), ("7890", "too_simple"), ("0987", "too_simple"), ("2109", "too_simple"),
        (None, "not_digits"), (1234, "not_digits"),
    ],
)
def test_pin_policy(pin, problem):
    assert pin_problem(pin) == problem
    assert problem is None or problem in REASONS


# --------------------------------------------------------------------------------------------------------- factory PIN
def test_the_built_in_hash_is_the_factory_pin():
    built_in = SCHEMA[KEY_PIN_HASH].default
    assert is_valid_hash(built_in) and verify_pin(DEFAULT_PIN, built_in)
    assert not verify_pin("0000", built_in)
    assert built_in.split("$")[1] == str(PBKDF2_ITERATIONS)
    assert SCHEMA[KEY_MUST_CHANGE].default is True
    assert PIN_MIN_LENGTH <= len(DEFAULT_PIN) <= PIN_MAX_LENGTH and DEFAULT_PIN.isdigit()
    assert pin_problem(DEFAULT_PIN) == "factory_pin"  # it can never be chosen again


def test_first_admin_entry_forces_a_new_pin(tmp_path, caplog):
    user_file = tmp_path / "config.json"
    state_file = tmp_path / "state" / "admin_lock.json"
    with caplog.at_level(logging.INFO, logger="posekiosk.core.security"):
        auth = AdminAuth(Config(user_file=user_file), state_file, iterations=FAST)
        assert auth.must_change is True
        entered = auth.verify(DEFAULT_PIN)
        assert entered == AuthResult(True, "ok", must_change=True, attempts_left=5)

        # the new PIN has to be a real one
        assert auth.change_pin(DEFAULT_PIN, "1234").reason == "too_simple"
        assert auth.change_pin(DEFAULT_PIN, DEFAULT_PIN).reason == "factory_pin"
        assert auth.change_pin(DEFAULT_PIN, "12").reason == "too_short"
        assert auth.must_change is True and not user_file.exists()

        changed = auth.change_pin(DEFAULT_PIN, GOOD_PIN)
        assert changed.ok and changed.reason == "ok" and changed.saved and not changed.must_change
        assert auth.must_change is False
        assert auth.verify(GOOD_PIN) == AuthResult(True, "ok", must_change=False, attempts_left=5)
        assert auth.verify(DEFAULT_PIN).ok is False  # the factory PIN is dead
    stored = json.loads(user_file.read_text(encoding="utf-8"))["app"]
    assert stored["admin_pin_must_change"] is False and is_valid_hash(stored["admin_pin_hash"])
    assert GOOD_PIN not in user_file.read_text(encoding="utf-8")
    # neither PIN ever reaches the log
    logged = "\n".join(record.getMessage() for record in caplog.records)
    assert GOOD_PIN not in logged and DEFAULT_PIN not in logged and "factory PIN" in logged

    # after a restart the new PIN is the PIN
    restarted = AdminAuth(Config(user_file=user_file), state_file, iterations=FAST)
    assert restarted.must_change is False
    assert restarted.verify(GOOD_PIN).ok and not restarted.verify(DEFAULT_PIN).ok


def test_factory_pin_always_demands_a_change_even_if_the_flag_was_lost(tmp_path):
    # e.g. the stored hash was damaged and ignored, but "must change: false" survived in the user file
    user_file = tmp_path / "config.json"
    user_file.write_text(json.dumps({"app": {"admin_pin_hash": "garbage", "admin_pin_must_change": False}}), encoding="utf-8")
    config = Config(user_file=user_file)
    assert config.get(KEY_MUST_CHANGE) is False and config.get(KEY_PIN_HASH) == SCHEMA[KEY_PIN_HASH].default
    auth = AdminAuth(config, iterations=FAST)
    assert auth.must_change is True
    assert auth.verify(DEFAULT_PIN).must_change is True


def test_an_ordered_pin_change_cannot_be_dodged():
    config = config_with_pin()
    config.set(KEY_MUST_CHANGE, True)  # the operator orders a rotation
    auth = AdminAuth(config, iterations=FAST)
    assert auth.verify(GOOD_PIN).must_change is True
    assert auth.change_pin(GOOD_PIN, GOOD_PIN).reason == "unchanged"
    assert auth.change_pin(GOOD_PIN, "605183").ok and auth.must_change is False


def test_an_unusable_stored_hash_falls_back_to_the_factory_pin(caplog):
    config = Config()
    # passes the configuration's shape check but asks for more iterations than this module will ever run
    config.set(KEY_PIN_HASH, "pbkdf2_sha256$9999999$c2FsdHNhbHRzYWx0c2FsdA==$ZGlnZXN0ZGlnZXN0ZGlnZXN0ZGlnZXN0ZGlnZXN0MTI=")
    config.set(KEY_MUST_CHANGE, False)
    with caplog.at_level(logging.ERROR, logger="posekiosk.core.security"):
        auth = AdminAuth(config, iterations=FAST)
        result = auth.verify(DEFAULT_PIN)
    assert result.ok and result.must_change
    assert any("unusable" in record.getMessage() for record in caplog.records)


def test_changing_the_pin_needs_the_current_pin():
    auth = AdminAuth(config_with_pin(), iterations=FAST)
    refused = auth.change_pin("111222", "605183")
    assert refused.ok is False and refused.reason == "wrong_pin" and refused.attempts_left == 4
    assert auth.verify(GOOD_PIN).ok  # unchanged
    assert auth.change_pin(GOOD_PIN, "605183").ok
    assert auth.verify("605183").ok and not auth.verify(GOOD_PIN).ok


def test_a_pin_change_that_cannot_be_saved_is_reported(tmp_path, monkeypatch):
    user_file = tmp_path / "config.json"
    config = config_with_pin(user_file=user_file)
    auth = AdminAuth(config, iterations=FAST)

    def disk_full(target, text, encoding="utf-8"):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("posekiosk.core.config.atomic_write_text", disk_full)
    result = auth.change_pin(GOOD_PIN, "605183")
    assert result.ok is True and result.saved is False  # in force now, but would be lost at the next restart
    assert auth.verify("605183").ok


# ------------------------------------------------------------------------------------------------------------ lock-out
def test_wrong_pins_lock_the_entry_for_longer_and_longer():
    clock = Clock()
    auth = AdminAuth(config_with_pin(), clock=clock, iterations=FAST)
    assert auth.attempts_left() == 5 and auth.locked_for() == 0.0
    for expected_left in (4, 3, 2, 1):
        result = auth.verify("000111")
        assert result == AuthResult(False, "wrong_pin", attempts_left=expected_left)
    fifth = auth.verify("000111")
    assert fifth.ok is False and fifth.reason == "wrong_pin" and fifth.locked_for_s == 30.0 and fifth.attempts_left == 0

    # while locked even the right PIN is refused, nothing is hashed and nothing is counted
    clock.advance(10.0)
    locked = auth.verify(GOOD_PIN)
    assert locked == AuthResult(False, "locked", locked_for_s=20.0)
    assert auth.limiter.failures == 5 and auth.attempts_left() == 0
    assert auth.change_pin(GOOD_PIN, "605183").reason == "locked"

    # after the lock-out there is one try; each further wrong PIN doubles the wait, up to the ceiling
    waits = []
    for _ in range(8):
        clock.advance(auth.locked_for())
        assert auth.attempts_left() == 1
        waits.append(auth.verify("000111").locked_for_s)
    assert waits == [60.0, 120.0, 240.0, 480.0, 900.0, 900.0, 900.0, 900.0]

    # the right PIN, once the wait is over, clears everything
    clock.advance(900.0)
    assert auth.verify(GOOD_PIN) == AuthResult(True, "ok", attempts_left=5)
    assert auth.limiter.failures == 0 and auth.locked_for() == 0.0


def test_lock_out_survives_a_restart(tmp_path):
    state_file = tmp_path / "state" / "admin_lock.json"
    clock = Clock()
    config = config_with_pin()
    auth = AdminAuth(config, state_file, clock=clock, iterations=FAST)
    for _ in range(3):
        auth.verify("000111")
    assert json.loads(state_file.read_text(encoding="utf-8"))["failures"] == 3

    # power-cycling the kiosk does not hand back the attempts ...
    restarted = AdminAuth(config, state_file, clock=clock, iterations=FAST)
    assert restarted.attempts_left() == 2
    restarted.verify("000111")
    assert restarted.verify("000111").locked_for_s == 30.0

    # ... nor does it end a lock-out
    clock.advance(12.0)
    again = AdminAuth(config, state_file, clock=clock, iterations=FAST)
    assert again.locked_for() == 18.0
    assert again.verify(GOOD_PIN).reason == "locked"
    clock.advance(18.0)
    assert again.verify(GOOD_PIN).ok
    assert json.loads(state_file.read_text(encoding="utf-8"))["failures"] == 0
    assert [entry.name for entry in state_file.parent.iterdir()] == ["admin_lock.json"]


def test_a_clock_set_back_cannot_lock_the_administrator_out_for_ever(tmp_path):
    state_file = tmp_path / "admin_lock.json"
    clock = Clock(1_800_000_000.0)
    policy = LockoutPolicy()
    limiter = AttemptLimiter(state_file, policy, clock=clock)
    for _ in range(6):
        limiter.record_failure()
    assert limiter.locked_for() == 60.0
    clock.now = 1_500_000_000.0  # dead clock battery: the kiosk wakes up years "earlier"
    woke = AttemptLimiter(state_file, policy, clock=clock)
    assert woke.locked_for() == policy.max_lock_s  # still locked, but never for longer than the ceiling
    clock.advance(policy.max_lock_s)
    assert woke.locked_for() == 0.0 and woke.attempts_left() == 1
    clock.advance(policy.forget_after_s)  # and the count is not frozen in the future either
    assert woke.failures == 0 and woke.attempts_left() == policy.max_attempts


def test_a_quiet_hour_clears_old_mistakes():
    clock = Clock()
    limiter = AttemptLimiter(None, clock=clock)
    for _ in range(4):
        limiter.record_failure()
    assert limiter.attempts_left() == 1
    clock.advance(3599.0)
    assert limiter.failures == 4
    clock.advance(1.0)
    assert limiter.failures == 0 and limiter.attempts_left() == 5
    # but hammering never gets a fresh start while it continues
    for _ in range(50):
        limiter.record_failure()
        clock.advance(limiter.locked_for())
    assert limiter.failures == 50 and limiter.record_failure() == 900.0


def test_lock_arithmetic_stays_finite():
    clock = Clock()
    limiter = AttemptLimiter(None, LockoutPolicy(max_attempts=1, base_lock_s=1.0, lock_factor=10.0, max_lock_s=50.0), clock=clock)
    for _ in range(2000):
        assert limiter.record_failure() <= 50.0
        clock.advance(limiter.locked_for())
    assert limiter.failures == 2000


@pytest.mark.parametrize(
    "content",
    [b"", b"{ half", b"[]", b'{"failures": "many", "last_failure": 0, "locked_until": 0}',
     b'{"failures": -3, "last_failure": 0, "locked_until": 0}', b'{"failures": true, "last_failure": 0, "locked_until": 0}',
     b'{"failures": 2, "last_failure": NaN, "locked_until": Infinity}', b'{"failures": 2}', b"\xff\xfe\x00"],
)
def test_a_damaged_state_file_is_ignored_not_fatal(tmp_path, content, caplog):
    state_file = tmp_path / "admin_lock.json"
    state_file.write_bytes(content)
    with caplog.at_level(logging.WARNING, logger="posekiosk.core.security"):
        limiter = AttemptLimiter(state_file, clock=Clock())
    assert limiter.failures == 0 and limiter.locked_for() == 0.0
    assert any("damaged" in record.getMessage() for record in caplog.records)
    limiter.record_failure()
    assert json.loads(state_file.read_text(encoding="utf-8"))["failures"] == 1  # and it heals itself


def test_a_busy_state_file_does_not_forgive_a_lock_out(tmp_path, monkeypatch):
    state_file = tmp_path / "admin_lock.json"
    clock = Clock()
    first = AttemptLimiter(state_file, clock=clock)
    for _ in range(5):
        first.record_failure()
    monkeypatch.setattr("posekiosk.core.paths.time.sleep", lambda seconds: None)
    real_read = Path.read_bytes
    busy = {"times": 3}

    def sometimes_busy(self: Path) -> bytes:
        if busy["times"] > 0:
            busy["times"] -= 1
            raise PermissionError(13, "being used by another process")
        return real_read(self)

    monkeypatch.setattr(Path, "read_bytes", sometimes_busy)
    restarted = AttemptLimiter(state_file, clock=clock)  # the file is held by a scanner just as the kiosk restarts
    assert restarted.failures == 5 and restarted.locked_for() == 30.0


def test_state_that_cannot_be_written_does_not_break_the_check(tmp_path, monkeypatch, caplog):
    def disk_full(target, text, encoding="utf-8"):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(security_module, "atomic_write_text", disk_full)
    clock = Clock()
    auth = AdminAuth(config_with_pin(), tmp_path / "admin_lock.json", clock=clock, iterations=FAST)
    with caplog.at_level(logging.ERROR, logger="posekiosk.core.security"):
        for _ in range(5):
            auth.verify("000111")
    assert auth.locked_for() == 30.0  # still enforced in memory
    assert any("cannot save the admin lock-out state" in record.getMessage() for record in caplog.records)
    clock.advance(30.0)
    assert auth.verify(GOOD_PIN).ok


def test_results_use_known_reason_codes():
    auth = AdminAuth(config_with_pin(), clock=Clock(), iterations=FAST)
    seen = {auth.verify(GOOD_PIN).reason, auth.verify("000111").reason, auth.change_pin(GOOD_PIN, "12").reason,
            auth.change_pin(GOOD_PIN, "abcd").reason, auth.change_pin(GOOD_PIN, "1" * 13).reason,
            auth.change_pin(GOOD_PIN, "2222").reason, auth.change_pin(GOOD_PIN, DEFAULT_PIN).reason,
            auth.change_pin(GOOD_PIN, GOOD_PIN).reason}
    assert seen == {"ok", "wrong_pin", "too_short", "not_digits", "too_long", "too_simple", "factory_pin", "unchanged"}
    assert seen <= set(REASONS)
