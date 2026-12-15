"""Admin entry: PIN flow over posekiosk.core.security - wrong PINs, lock-out that survives a restart, the mandatory change
of the factory PIN, a voluntary change. Plain Python (no Qt): the jobs a real screen runs in a worker are run here
directly."""
from __future__ import annotations

import pytest

from posekiosk.app.admin.pin import PinFlow
from posekiosk.core.config import Config
from posekiosk.core.security import DEFAULT_PIN, AdminAuth, LockoutPolicy, hash_pin

FAST = 1000  # PBKDF2 iterations for test hashes (the stored hash says how many to use)


class Clock:
    def __init__(self) -> None:
        self.t = 1_800_000_000.0

    def __call__(self) -> float:
        return self.t


def make_config(tmp_path, pin: str | None = "2468") -> Config:
    config = Config(user_file=tmp_path / "config.json")
    if pin is not None:
        config.update({"app.admin_pin_hash": hash_pin(pin, iterations=FAST), "app.admin_pin_must_change": False})
    return config


def make_flow(config: Config, lock_file, clock: Clock) -> PinFlow:
    policy = LockoutPolicy(max_attempts=5, base_lock_s=30.0, lock_factor=2.0, max_lock_s=900.0)
    return PinFlow(lambda: AdminAuth(config, lock_file, policy=policy, clock=clock, iterations=FAST))


def type_pin(flow: PinFlow, digits: str) -> None:
    for d in digits:
        assert flow.press(d)


def submit(flow: PinFlow) -> None:
    job = flow.submit()
    if job is not None:
        assert flow.view.stage == "checking"
        flow.finish(job())


def test_right_pin_unlocks_and_digits_are_never_exposed(tmp_path):
    flow = make_flow(make_config(tmp_path), tmp_path / "lock.json", Clock())
    flow.open()
    assert flow.view.stage == "enter" and flow.view.length == 0
    type_pin(flow, "2468")
    assert flow.view.length == 4 and not hasattr(flow.view, "digits")
    assert flow.backspace() and flow.view.length == 3
    assert flow.press("8") and flow.view.length == 4
    assert not flow.press("x") and not flow.press("12")  # one digit at a time, digits only
    submit(flow)
    assert flow.unlocked and flow.view.length == 0


def test_too_short_is_refused_without_counting(tmp_path):
    clock = Clock()
    flow = make_flow(make_config(tmp_path), tmp_path / "lock.json", clock)
    flow.open()
    type_pin(flow, "12")
    assert flow.submit() is None
    assert flow.view.stage == "enter" and flow.view.message == "admin.pin.too_short"
    assert flow.auth.attempts_left() == 5


def test_wrong_pins_lock_the_entry_and_the_lock_survives_a_restart(tmp_path):
    clock = Clock()
    config = make_config(tmp_path)
    lock = tmp_path / "state" / "admin_lock.json"
    flow = make_flow(config, lock, clock)
    flow.open()
    for n in range(4):
        type_pin(flow, "1357")
        submit(flow)
        assert flow.view.stage == "enter"
        assert flow.view.message == "admin.pin.wrong" and flow.view.args == {"n": 4 - n}
        assert flow.view.tone == "error"
    type_pin(flow, "1357")
    submit(flow)
    assert flow.view.stage == "locked" and flow.view.locked_s == 30
    assert flow.view.message == "admin.pin.locked"
    assert not flow.press("2")  # no typing while locked

    # "restart": a new flow and a new AdminAuth over the same lock file
    clock.t += 10.0
    again = make_flow(config, lock, clock)
    again.open()
    assert again.view.stage == "locked" and again.view.locked_s == 20
    clock.t += 21.0
    assert again.tick()
    assert again.view.stage == "enter" and again.view.message == "admin.pin.try_again"
    # one more wrong PIN after the first lock-out locks for twice as long
    type_pin(again, "1357")
    submit(again)
    assert again.view.stage == "locked" and again.view.locked_s == 60
    clock.t += 61.0
    again.tick()
    type_pin(again, "2468")
    submit(again)
    assert again.unlocked
    assert again.auth.attempts_left() == 5  # the right PIN clears the count


def test_factory_pin_must_be_changed_before_anything_else(tmp_path):
    clock = Clock()
    config = make_config(tmp_path, pin=None)  # factory state: built-in hash of DEFAULT_PIN, change required
    flow = make_flow(config, tmp_path / "lock.json", clock)
    flow.open()
    assert flow.view.must_change and flow.view.message == "admin.pin.factory_hint"
    type_pin(flow, DEFAULT_PIN)
    submit(flow)
    assert flow.view.stage == "new" and flow.view.changing and not flow.view.voluntary
    assert flow.view.message == "admin.pin.must_change" and flow.view.step == 1
    for bad, code in (("1234", "too_simple"), ("0000", "too_simple"), (DEFAULT_PIN, "factory_pin"), ("12a4", None)):
        flow.clear()
        for d in bad:
            flow.press(d)
        if code is None:  # a letter never gets in
            assert flow.view.length == 3
            continue
        assert flow.submit() is None
        assert flow.view.stage == "new" and flow.view.message == f"admin.pin.problem.{code}"
    flow.clear()
    type_pin(flow, "5826")
    assert flow.submit() is None and flow.view.stage == "confirm" and flow.view.step == 2
    type_pin(flow, "5827")
    assert flow.submit() is None and flow.view.stage == "new" and flow.view.message == "admin.pin.mismatch"
    type_pin(flow, "5826")
    flow.submit()
    type_pin(flow, "5826")
    submit(flow)
    assert flow.unlocked and flow.view.message == "admin.pin.changed" and flow.view.tone == "success"
    # the new PIN is stored as a hash, the change flag is cleared, and the factory PIN no longer opens the area
    assert config.get("app.admin_pin_must_change") is False
    assert "5826" not in str(config.to_dict(include_secrets=True))
    check = make_flow(config, tmp_path / "lock.json", clock)
    check.open()
    assert not check.view.must_change
    type_pin(check, DEFAULT_PIN)
    submit(check)
    assert check.view.stage == "enter" and check.view.message == "admin.pin.wrong"
    type_pin(check, "5826")
    submit(check)
    assert check.unlocked


def test_a_forced_change_cannot_be_skipped(tmp_path):
    flow = make_flow(make_config(tmp_path, pin=None), tmp_path / "lock.json", Clock())
    flow.open()
    type_pin(flow, DEFAULT_PIN)
    submit(flow)
    assert flow.view.stage == "new"
    assert flow.cancel()
    assert flow.view.stage == "enter" and not flow.unlocked  # back to the locked entry, not into the area


def test_voluntary_change_from_settings(tmp_path):
    config = make_config(tmp_path)
    flow = make_flow(config, tmp_path / "lock.json", Clock())
    flow.open()
    type_pin(flow, "2468")
    submit(flow)
    assert flow.begin_change()
    assert flow.view.stage == "current" and flow.view.voluntary and flow.view.step == 0
    type_pin(flow, "1111")
    submit(flow)
    assert flow.view.stage == "current" and flow.view.message == "admin.pin.wrong"
    type_pin(flow, "2468")
    submit(flow)
    assert flow.view.stage == "new" and flow.view.message == "admin.pin.choose_new"
    type_pin(flow, "2468")
    assert flow.submit() is None and flow.view.message == "admin.pin.problem.unchanged"
    type_pin(flow, "9152")
    flow.submit()
    type_pin(flow, "9152")
    submit(flow)
    assert flow.unlocked
    # cancelling a voluntary change keeps the area open
    assert flow.begin_change()
    assert flow.cancel() and flow.unlocked


def test_without_configuration_the_area_stays_closed(tmp_path):
    flow = PinFlow(lambda: None)
    flow.open()
    assert flow.view.stage == "unavailable" and flow.submit() is None and not flow.press("1")


@pytest.mark.parametrize("stage_after", ["lock"])
def test_lock_forgets_everything(tmp_path, stage_after):
    flow = make_flow(make_config(tmp_path), tmp_path / "lock.json", Clock())
    flow.open()
    type_pin(flow, "2468")
    submit(flow)
    assert flow.unlocked
    flow.lock()
    assert flow.view.stage == "enter" and flow.view.length == 0 and not flow.unlocked
