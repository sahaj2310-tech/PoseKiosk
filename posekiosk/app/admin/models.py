"""Qt models of the admin pages: thin QObjects over the plain-Python logic of this package.

Each page has its own model (``Admin.pin``, ``Admin.dash``, ``Admin.camera``, ``Admin.zone``, ``Admin.library``,
``Admin.courses``, ``Admin.settings``, ``Admin.data``, ``Admin.diag``) with one notify signal per property, so the 1 Hz
engine status never re-evaluates the bindings of the library list. The models never block the GUI thread: anything
slow (PIN hashing, database reports, file scans, compiling an exercise) runs through :class:`~.qtstate.Jobs`.

The models reach the rest of the application only through :class:`AdminHub` (implemented by
:class:`posekiosk.app.admin.backend.Admin`): engine commands, the configuration, the paths, the data store, notifications.
"""
from __future__ import annotations

import logging
import math
import re
import time
from collections import deque
from datetime import date
from pathlib import Path
from typing import Any, Protocol

from PySide6.QtCore import QObject, Slot

from . import calibration as calib_mod
from . import data as data_mod
from . import library as library_mod
from .courses import POOLS, CoursesDoc
from .pin import PinFlow
from .qtstate import Jobs, state_class
from .settings import SettingsBook
from .zone import PRESETS, Zone, ZoneEditor, issues as zone_issues, people_on_floor, warnings as zone_warnings

_log = logging.getLogger(__name__)


class AdminHub(Protocol):
    """What the page models need from the admin backend."""

    jobs: Jobs
    config: Any
    paths: Any

    def send(self, name: str, args: dict[str, Any], on_reply: Any = None) -> int: ...

    def notify(self, key: str, args: dict[str, Any] | None = None, tone: str = "info") -> None: ...

    def store(self) -> Any: ...

    def hello(self) -> dict[str, Any]: ...

    def wall_board(self) -> Any: ...

    def engine_library(self) -> list[dict[str, Any]]: ...

    def tr(self, key: str, args: dict[str, Any] | None = None, language: str | None = None) -> str: ...

    def kiosk_people(self) -> list[dict[str, Any]]: ...

    def set_kiosk_zone(self, zone: dict[str, float]) -> None: ...

    def config_changed(self, key: str, value: Any) -> None: ...

    def camera_model(self) -> dict[str, Any] | None: ...


def _variant(value: Any) -> Any:
    return value.toVariant() if hasattr(value, "toVariant") else value


# ================================================================================================================ PIN
PinState = state_class("PinState", {
    "stage": (str, "enter"), "length": (int, 0), "message": (str, ""), "args": ("QVariantMap", {}),
    "tone": (str, "info"), "lockedSeconds": (int, 0), "attemptsLeft": (int, 0), "mustChange": (bool, False),
    "changing": (bool, False), "voluntary": (bool, False), "step": (int, 0), "minLength": (int, 4),
    "maxLength": (int, 12), "serial": (int, 0),
})


class PinModel(PinState):  # type: ignore[misc,valid-type]
    """The PIN pad (``Admin.pin``). ``serial`` increments on every refused PIN (the dots shake)."""

    def __init__(self, hub: AdminHub, flow: PinFlow, on_unlocked: Any, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._hub = hub
        self.flow = flow
        self._on_unlocked = on_unlocked
        from ...core.security import PIN_MAX_LENGTH, PIN_MIN_LENGTH

        self.set(minLength=PIN_MIN_LENGTH, maxLength=PIN_MAX_LENGTH)

    def sync(self, refused: bool = False) -> None:
        v = self.flow.view
        self.set(stage=v.stage, length=v.length, message=v.message, args=dict(v.args), tone=v.tone,
                 lockedSeconds=v.locked_s, attemptsLeft=v.attempts_left, mustChange=v.must_change,
                 changing=v.changing, voluntary=v.voluntary, step=v.step)
        if refused and v.tone == "error":
            self.set(serial=self.get("serial") + 1)

    @Slot(str)
    def press(self, digit: str) -> None:
        if self.flow.press(digit):
            self.sync()

    @Slot()
    def backspace(self) -> None:
        if self.flow.backspace():
            self.sync()

    @Slot()
    def clear(self) -> None:
        if self.flow.clear():
            self.sync()

    @Slot()
    def submit(self) -> None:
        if self._hub.jobs.busy("pin"):
            return
        job = self.flow.submit()
        self.sync(refused=job is None)
        if job is None:
            return
        self._hub.jobs.submit(job, self._finish, self._finish, tag="pin")

    def _finish(self, result: Any) -> None:
        self.flow.finish(result)
        self.sync(refused=True)
        if self.flow.unlocked:
            msg = self.flow.view.message
            if msg:
                self._hub.notify(msg, dict(self.flow.view.args), self.flow.view.tone)
            self._on_unlocked()

    @Slot()
    def cancel(self) -> None:
        self.flow.cancel()
        self.sync()

    @Slot()
    def beginChange(self) -> None:  # noqa: N802 - QML API
        if self.flow.begin_change():
            self.sync()

    def tick(self) -> None:
        if self.flow.tick():
            self.sync()


# ========================================================================================================== dashboard
DashState = state_class("DashState", {
    "engine": ("QVariantMap", {}), "status": ("QVariantMap", {}), "stages": ("QVariantList", []),
    "stageParts": ("QVariantList", []),
    "fpsHistory": ("QVariantList", []), "p95History": ("QVariantList", []), "today": ("QVariantMap", {}),
    "todayBusy": (bool, False), "health": ("QVariantList", []), "people": ("QVariantMap", {}),
    "statusAge": (float, -1.0),
})
#: Top-level stages of the engine's ``ms`` status block, in pipeline order (protocol.STATUS_FIELDS); a stage this
#: version does not know is listed after them.
STAGE_ORDER = ("pose", "runners", "publish")
#: Stages the engine measures *inside* ``pose`` (the network calls of the tracker update; ``detect`` over the frames
#: that search for people only): listed under the bar, never added to it.
STAGE_PARTS = ("landmarks", "detect")
HISTORY_N = 120

#: Pipeline stages of the engine's ``devices`` (status, and ``hello.pose.devices``), in the order the pages list them:
#: the person detector, the pose network and - only while a stage runs on the NPU - the device that cuts the NPU's
#: input crops and the warm fallback (posekiosk.perception.blazepose.BlazePose.stage_devices).
DEVICE_STAGES = ("detector", "pose", "crop", "standby")
#: ``npu.state`` values the dashboard says in words (posekiosk.engine.pipeline.Engine.npu_fields).
NPU_STATES = ("active", "lost", "quarantined", "unused")
#: Prefixes of the ``devices.degraded`` reasons said in words (``admin.dash.reason.<prefix>[_<stage>]``); any other
#: reason is shown as the engine sent it.
DEGRADED_REASONS = ("npu_lost", "npu_quarantined", "npu_quarantine_over", "npu_selftest_failed",
                    "npu_crop_unavailable")
_QUARANTINE_DETAIL = re.compile(r"^(\d+) NPU losses in 24 h, until (.+)$")


def device_rows(devices: Any) -> list[dict[str, str]]:
    """``devices`` (status or ``hello.pose``) as ``[{stage, device}]``: the known stages first, in pipeline order, then
    any other plain value under its own name; ``degraded`` (a list) is left to :func:`degraded_rows`."""
    dev = devices if isinstance(devices, dict) else {}
    known = [k for k in DEVICE_STAGES if k in dev]
    rows = []
    for key in known + sorted(str(k) for k in dev if k not in DEVICE_STAGES):
        value = dev.get(key)
        if value is None or value == "" or isinstance(value, (list, dict)):
            continue
        rows.append({"stage": str(key), "device": str(value)})
    return rows


def degraded_rows(reasons: Any) -> list[dict[str, Any]]:
    """The engine's ``devices.degraded`` reasons as ``[{key, args, text}]``: ``key`` is the plain-language text
    (``admin.dash.reason.*``) for a reason this version knows, else empty and ``text`` is shown as sent."""
    rows = []
    for raw in (reasons if isinstance(reasons, list) else [])[:6]:
        text = str(raw)
        prefix, _, detail = text.partition(":")
        prefix, detail = prefix.strip(), detail.strip()
        key, args = "", {}
        if prefix == "npu_lost":
            key, args = "admin.dash.reason.npu_lost", {"detail": detail[:160]}
        elif prefix == "npu_quarantined":
            m = _QUARANTINE_DETAIL.match(detail)
            key, args = ("admin.dash.reason.npu_quarantined", {"n": int(m.group(1)), "until": m.group(2)}) if m else \
                ("admin.dash.reason.npu_quarantined_other", {"detail": detail[:160]})
        elif prefix == "npu_quarantine_over":
            key = ("admin.dash.reason.npu_quarantine_over_restart" if detail.startswith("restart")
                   else "admin.dash.reason.npu_quarantine_over_next_start")
        elif prefix in ("npu_selftest_failed", "npu_crop_unavailable") and detail in ("detector", "pose"):
            key = f"admin.dash.reason.{prefix}_{detail}"
        rows.append({"key": key, "args": args, "text": text[:240]})
    return rows


def processor_report(fields: dict[str, Any]) -> dict[str, Any]:
    """The processors of the engine's status (``devices`` and the ``npu`` block, protocol.STATUS_FIELDS) in plain
    words for the dashboard: which device runs each stage, the NPU's state with what it means for the kiosk
    (``stateKey`` / ``detailKey`` with ``args``, ``tone``), and the reasons the engine runs below its settings.

    ``state`` is empty when the engine sends no ``npu`` block (an engine before 2026-11-15)."""
    dev = fields.get("devices") if isinstance(fields.get("devices"), dict) else {}
    npu = fields.get("npu") if isinstance(fields.get("npu"), dict) else {}
    state = str(npu.get("state") or "")
    state = state if state in NPU_STATES else ""
    losses, limit = int(_f(npu.get("losses_24h"))), int(_f(npu.get("max_losses_per_day")))
    restart = bool(npu.get("restart_pending"))
    lost = npu.get("lost") if isinstance(npu.get("lost"), dict) else {}
    when = _f(lost.get("t_unix"), -1.0)
    detail = state
    if state == "lost":
        detail = "lost_restart" if restart else ("lost_quarantine" if limit and losses >= limit else "lost_stay")
    elif state == "unused" and restart:
        detail = "unused_restart"  # a quarantine has ended: the engine restarts when idle to use the NPU again
    p99 = npu.get("wait_ms_p99")
    return {
        "state": state,
        "tone": {"active": "ok", "lost": "warn", "quarantined": "warn"}.get(state, "neutral"),
        "stateKey": f"admin.dash.npu.state.{state}" if state else "",
        "detailKey": f"admin.dash.npu.detail.{detail}" if detail else "",
        "args": {"n": losses, "max": limit,
                 "time": time.strftime("%H:%M", time.localtime(when)) if when > 0 else "-",
                 "reason": str(lost.get("reason") or "")[:160]},
        "stages": device_rows(dev),
        "reasons": degraded_rows(dev.get("degraded")),
        "restartPending": restart,
        "timeouts": int(_f(npu.get("timeouts"))),
        "waitP99": round(_f(p99), 1) if p99 is not None else -1.0,
        "known": bool(npu),
    }


class DashModel(DashState):  # type: ignore[misc,valid-type]
    """Live engine status, people, today's counts and the health log tail (``Admin.dash``)."""

    def __init__(self, hub: AdminHub, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._hub = hub
        self._fps: deque[float] = deque(maxlen=HISTORY_N)
        self._p95: deque[float] = deque(maxlen=HISTORY_N)
        self._last_status_t = 0.0
        self._raw: dict[str, Any] = {}

    def on_status(self, fields: dict[str, Any]) -> None:
        self._raw = dict(fields)
        self._last_status_t = time.monotonic()
        ms = fields.get("ms") if isinstance(fields.get("ms"), dict) else {}
        cam = fields.get("camera") if isinstance(fields.get("camera"), dict) else {}
        dev = fields.get("devices") if isinstance(fields.get("devices"), dict) else {}
        ppl = fields.get("people") if isinstance(fields.get("people"), dict) else {}
        fps = _f(fields.get("fps_pipeline"))
        p95 = _f(fields.get("ms_p95_total"))
        self._fps.append(round(fps, 2))
        self._p95.append(round(p95, 1))
        stages, parts = [], []
        for name in STAGE_ORDER:
            if name in ms and ms.get(name) is not None:
                stages.append({"name": name, "ms": round(_f(ms.get(name)), 2)})
        nested = "pose" in ms  # the engine measures its network calls inside the pose stage
        for name, value in ms.items():
            if name in STAGE_ORDER or name == "total" or value is None:
                continue
            row = {"name": str(name), "ms": round(_f(value), 2)}
            (parts if nested and name in STAGE_PARTS else stages).append(row)
        parts.sort(key=lambda r: STAGE_PARTS.index(r["name"]))
        degraded = dev.get("degraded") if isinstance(dev.get("degraded"), list) else []
        self.set(
            status={
                "fpsCamera": round(_f(fields.get("fps_camera")), 1), "fpsPipeline": round(fps, 1),
                "msTotal": round(_f(ms.get("total")), 1), "msP95": round(p95, 1),
                "dropped": int(_f(fields.get("dropped"))), "memoryMb": round(_f(fields.get("memory_mb")), 0),
                "devices": {str(k): str(v) for k, v in dev.items() if k != "degraded" and not isinstance(v, (list, dict))},
                "degraded": [str(d) for d in degraded][:6],
                "camera": {"ok": bool(cam.get("ok", False)), "device": str(cam.get("device", "")),
                           "mode": str(cam.get("mode", "")), "fps": round(_f(cam.get("fps")), 1),
                           "repeats": round(_f(cam.get("repeats_ratio")), 3), "error": str(cam.get("error") or ""),
                           "reconnects": int(_f(cam.get("reconnects")))},
                "libraryProblems": [str(p) for p in (fields.get("library_problems") or [])][:6],
                "processors": processor_report(fields),
            },
            stages=stages, stageParts=parts, fpsHistory=list(self._fps), p95History=list(self._p95),
            people={"inView": int(_f(ppl.get("in_view"))), "inZone": int(_f(ppl.get("in_zone"))),
                    "engaged": int(_f(ppl.get("engaged"))), "known": bool(ppl)},
            statusAge=0.0,
        )

    @property
    def raw(self) -> dict[str, Any]:
        return self._raw

    def tick(self) -> None:
        if self._last_status_t > 0:
            self.set(statusAge=round(time.monotonic() - self._last_status_t, 0))

    def set_engine(self, info: dict[str, Any]) -> None:
        self.set(engine=info)

    @Slot()
    def refresh(self) -> None:
        """Today's counts and the health log (database / log files, in a worker)."""
        if self._hub.jobs.busy("today"):
            return
        store = self._hub.store()
        log_dir = getattr(self._hub.paths, "log_dir", None) if self._hub.paths is not None else None
        self.set(todayBusy=True)

        def work() -> tuple[dict[str, Any], list[dict[str, Any]]]:
            today = data_mod.today_counts(store) if store is not None else {}
            health = data_mod.health_tail(log_dir, store, 8)
            return today, health

        def done(result: tuple[dict[str, Any], list[dict[str, Any]]]) -> None:
            self.set(today=result[0], health=result[1], todayBusy=False)

        def failed(exc: BaseException) -> None:
            _log.warning("dashboard refresh failed: %s", exc)
            self.set(todayBusy=False)

        self._hub.jobs.submit(work, done, failed, tag="today")


# ============================================================================================================ camera
CameraState = state_class("CameraState", {
    "status": ("QVariantMap", {}), "model": ("QVariantMap", {}), "rotation": (int, 0), "powerLine": (int, 60),
    # backlight: the saved setting camera.backlight_compensation (1 on, 0 off, -1 left to the camera driver);
    # backlightCamera: the value the camera reports now (BacklightCompensation control), -1 when it reports none
    "exposureLock": (bool, False), "backlight": (int, -1), "backlightCamera": (int, -1), "modes": ("QVariantList", []),
    "devices": ("QVariantList", []), "device": (str, "auto"),
    "wizard": ("QVariantMap", {}), "grid": ("QVariantMap", {}), "showGrid": (bool, True),
    "pending": (str, ""), "message": ("QVariantMap", {}), "preferredMode": (str, ""),
    "calibrationNote": (str, ""), "calibrated": (bool, False),
})
#: UVC PowerlineFrequency values: 0 disabled, 1 = 50 Hz, 2 = 60 Hz.
POWER_LINE_UVC = {0: 0, 50: 1, 60: 2}


class CameraPage(CameraState):  # type: ignore[misc,valid-type]
    """Camera status and controls, the calibration wizard and the floor grid (``Admin.camera``)."""

    def __init__(self, hub: AdminHub, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._hub = hub
        self.wiz = calib_mod.CalibrationWizard()
        self._camera: dict[str, Any] = {}
        self._zone: tuple[float, float, float, float] | None = None
        self._read_config()
        self._sync_wizard()

    # ------------------------------------------------------------------ inputs from the backend
    def _read_config(self) -> None:
        cfg = self._hub.config
        if cfg is None:
            return
        try:
            modes = cfg.get("camera.preferred_modes") or []
            self.set(rotation=int(cfg.get("camera.rotation_deg")), powerLine=int(cfg.get("camera.power_line_hz")),
                     exposureLock=bool(cfg.get("camera.exposure_lock")), preferredMode=str(modes[0]) if modes else "",
                     device=str(cfg.get("camera.device") or "auto"),
                     backlight=int(cfg.get("camera.backlight_compensation")))
        except Exception:  # noqa: BLE001
            _log.debug("camera settings unavailable", exc_info=True)

    def on_hello(self, hello: dict[str, Any]) -> None:
        status = hello.get("camera_status")
        if isinstance(status, dict) and status:
            self.on_status({"camera": status, "calibration_note": hello.get("calibration_note", "")})
        elif "calibration_note" in hello:
            self.set(calibrationNote=str(hello.get("calibration_note") or ""))

    def on_status(self, status: dict[str, Any]) -> None:
        cam = status.get("camera") if isinstance(status.get("camera"), dict) else {}
        controls = cam.get("controls") if isinstance(cam.get("controls"), dict) else {}
        # The camera's own value is shown next to the setting, never in its place: with the setting at -1 ("leave it to
        # the camera") a driver value of 0 or 1 used to make the page show "off" / "on" as if the kiosk had chosen it.
        back = controls.get("BacklightCompensation")
        try:
            camera_value = int(back.get("value")) if isinstance(back, dict) and back.get("value") is not None else -1
        except (TypeError, ValueError):
            camera_value = -1
        current = str(cam.get("mode", ""))
        modes = []
        for label in cam.get("modes") or []:
            text = str(label)
            modes.append({"label": text, "current": text == current, "config": mode_config_text(text),
                          "preferred": bool(mode_config_text(text)) and mode_config_text(text) == self.get("preferredMode")})
        devices = [str(d.get("name") if isinstance(d, dict) else d) for d in cam.get("devices") or []]
        info = {k: _plain_scalar(v) for k, v in cam.items() if k not in ("controls", "modes", "devices")}
        info["controls"] = {str(k): (dict(v) if isinstance(v, dict) else v) for k, v in controls.items()}
        values: dict[str, Any] = {"status": info, "modes": modes, "backlightCamera": camera_value}
        if devices:
            values["devices"] = devices
        if "calibration_note" in status:
            values["calibrationNote"] = str(status.get("calibration_note") or "")
        if "calibrated" in status:
            values["calibrated"] = bool(status.get("calibrated"))
        self.set(**values)

    def set_camera_model(self, camera: dict[str, Any] | None) -> None:
        if not isinstance(camera, dict) or not camera:
            return
        self._camera = dict(camera)
        summary = calib_mod.camera_summary(self._camera)
        self.set(model=summary)
        if self.wiz.stage in ("idle", "result", "failed"):  # the markers of a running calibration stay put
            self.wiz.near_m, self.wiz.far_m = calib_mod.marker_distances(self._camera)
            self._sync_wizard()
        self._regrid()

    def set_zone(self, zone: Zone) -> None:
        self._zone = (zone.x_min, zone.x_max, zone.d_min, zone.d_max)
        self._regrid()

    def _regrid(self) -> None:
        if not self._camera:
            self.set(grid={})
            return
        grid = calib_mod.floor_grid(self._camera, zone=self._zone)
        self.set(grid=grid)

    @property
    def camera_dict(self) -> dict[str, Any]:
        return dict(self._camera)

    def on_event(self, kind: str, data: Any) -> None:
        if self.wiz.on_event(kind, data, time.monotonic()):
            if kind == "calibration_done":
                self._after_result()
            self._sync_wizard()

    def tick(self) -> None:
        if self.wiz.tick(time.monotonic()):
            self._sync_wizard()

    def _sync_wizard(self) -> None:
        self.set(wizard=self.wiz.to_dict())

    def _say(self, key: str, tone: str = "info", detail: str = "") -> None:
        self.set(message={"key": key, "tone": tone, "detail": detail, "t": time.monotonic()})

    # ------------------------------------------------------------------ controls
    # Settings that have a configuration key are saved here (validated by the schema) and the engine applies them with
    # set_config (APP_CONTRACT 7.E); controls without a setting go out with set_camera {..., persist: false}.
    @Slot(int)
    def setRotation(self, degrees: int) -> None:  # noqa: N802
        degrees = int(degrees) % 360
        if degrees in (0, 90, 180, 270):
            self._setting({"camera.rotation_deg": degrees}, "rotation", rotation=degrees)

    @Slot(int)
    def setPowerLine(self, hz: int) -> None:  # noqa: N802
        if int(hz) in POWER_LINE_UVC:
            self._setting({"camera.power_line_hz": int(hz)}, "power_line", powerLine=int(hz))

    @Slot(bool)
    def setExposureLock(self, locked: bool) -> None:  # noqa: N802
        # The engine applies camera.exposure_lock itself (set_config; APP_CONTRACT 7.E "Camera controls in every
        # session"): it holds exposure and white balance verified. Writing Exposure here as well would mark it as set
        # by hand, and the engine's hold would then leave it alone ("manual").
        self._setting({"camera.exposure_lock": bool(locked)}, "exposure", exposureLock=bool(locked))

    @Slot(str)
    def chooseMode(self, label: str) -> None:  # noqa: N802
        text = mode_config_text(label) or str(label)
        if self._setting({"camera.preferred_modes": [text]}, "mode", preferredMode=text):
            self.on_status({"camera": {**self.get("status"), "modes": [m["label"] for m in self.get("modes")],
                                       "controls": self.get("status").get("controls") or {}}})

    @Slot(str)
    def chooseDevice(self, name: str) -> None:  # noqa: N802
        name = str(name).strip() or "auto"
        self._setting({"camera.device": name}, "device", device=name)

    @Slot(int)
    def setBacklightMode(self, mode: int) -> None:  # noqa: N802
        """1 on, 0 off, -1 leave it to the camera driver. Saved (camera.backlight_compensation) so that it survives an
        engine restart; the engine writes the control in this and every later camera session (set_config) - with -1
        it no longer writes it (the camera may keep the value written last until its driver sets its own again)."""
        mode = int(mode)
        if mode in (-1, 0, 1):
            self._setting({"camera.backlight_compensation": mode}, "backlight", backlight=mode)

    @Slot(bool)
    def setBacklight(self, on: bool) -> None:  # noqa: N802
        """On / off (older callers); see :meth:`setBacklightMode`."""
        self.setBacklightMode(1 if on else 0)

    @Slot(bool)
    def setShowGrid(self, on: bool) -> None:  # noqa: N802
        self.set(showGrid=bool(on))

    def _setting(self, values: dict[str, Any], what: str, **shown: Any) -> bool:
        """Save settings, show them, and have the engine apply them (set_config)."""
        cfg = self._hub.config
        if cfg is None:
            self._say("admin.msg.no_config", "error")
            return False
        from ...core.config import ConfigError

        try:
            cfg.update(values)
        except ConfigError as exc:
            self._say("admin.set.err.invalid", "error", exc.problem)
            return False
        self.set(pending=what, **shown)
        keys = list(values)

        def reply(ok: bool, data: Any) -> None:
            self.set(pending="")
            if ok:
                self._say("admin.cam.msg.applied", "success")
            else:
                self._say("admin.cam.msg.saved_restart", "warn", _error_text(data))

        for key in keys:
            self._hub.config_changed(key, values[key], reply if key == keys[-1] else None)
        return True

    def _command(self, args: dict[str, Any], what: str) -> None:
        self.set(pending=what)

        def reply(ok: bool, data: Any) -> None:
            self.set(pending="")
            if ok:
                cam = data.get("camera") if isinstance(data, dict) else None
                if isinstance(cam, dict):
                    self.set_camera_model(cam)
                status = data.get("camera_status") if isinstance(data, dict) else None
                if isinstance(status, dict) and status:
                    self.on_status({"camera": status, **({"calibration_note": data["calibration_note"]}
                                                         if "calibration_note" in data else {})})
                self._say("admin.cam.msg.applied", "success")
            else:
                self._say("admin.cam.msg.not_applied", "warn", _error_text(data))

        self._hub.send("set_camera", args, reply)

    # ------------------------------------------------------------------ wizard
    @Slot()
    def calibStart(self) -> None:  # noqa: N802
        cmd = self.wiz.start(time.monotonic())
        self._sync_wizard()
        if cmd is not None:
            self._hub.send(cmd[0], cmd[1], lambda ok, data: self._wizard_reply("start", ok, data))

    @Slot()
    def calibNext(self) -> None:  # noqa: N802
        if self.wiz.next_step():
            self._sync_wizard()

    @Slot()
    def calibBack(self) -> None:  # noqa: N802
        if self.wiz.previous_step():
            self._sync_wizard()

    @Slot(str, str, str)
    def calibApply(self, height_m: str, hfov_deg: str, stature_m: str) -> None:  # noqa: N802
        out = self.wiz.apply(height_m, hfov_deg, stature_m)
        if isinstance(out, str):
            self._say(out, "error")
            self._sync_wizard()
            return
        self._sync_wizard()
        self._hub.send(out[0], out[1], lambda ok, data: self._wizard_reply("apply", ok, data))

    @Slot()
    def calibCancel(self) -> None:  # noqa: N802
        cmd = self.wiz.cancel()
        self._sync_wizard()
        if cmd is not None:
            self._hub.send(cmd[0], cmd[1])

    @Slot()
    def calibAgain(self) -> None:  # noqa: N802
        self.wiz.again()
        self._sync_wizard()

    @Slot()
    def calibReset(self) -> None:  # noqa: N802
        cmd = self.wiz.reset()
        self._sync_wizard()

        def reply(ok: bool, data: Any) -> None:
            self.wiz.on_reply("reset", ok, data)
            if ok:
                cam = data.get("camera") if isinstance(data, dict) else None
                if isinstance(cam, dict):
                    self.set_camera_model(cam)
                cfg = self._hub.config
                if cfg is not None:
                    try:
                        cfg.reset("geometry")
                    except Exception:  # noqa: BLE001
                        _log.debug("geometry reset failed", exc_info=True)
                self._say("admin.calib.msg.reset", "success")
            self._sync_wizard()

        self._hub.send(cmd[0], cmd[1], reply)

    def _wizard_reply(self, action: str, ok: bool, data: Any) -> None:
        self.wiz.on_reply(action, ok, data)
        if action == "apply" and self.wiz.stage == "result":
            self._after_result()
        self._sync_wizard()

    def _after_result(self) -> None:
        result = self.wiz.result
        camera = result.get("camera")
        applied = bool(result.get("applied", True))
        if isinstance(camera, dict):
            if applied:  # a refused estimate is the prior camera: the engine kept its own, so does the app
                self.set_camera_model(camera)
            values = calib_mod.camera_config_values(camera)
            if applied and values and self._hub.config is not None and result.get("verdict") in ("good", "usable"):
                try:
                    self._hub.config.update(values)
                except Exception:  # noqa: BLE001 - the engine keeps its own calibration.json anyway
                    _log.warning("calibrated camera could not be stored in the configuration", exc_info=True)
            store = self._hub.store()
            if store is not None:
                try:
                    from ...data import CalibrationRecord

                    store.add_calibration(CalibrationRecord(camera=camera, diagnostics=result.get("diagnostics"),
                                                            applied=applied))
                except Exception:  # noqa: BLE001
                    _log.debug("calibration record not stored", exc_info=True)


def mode_config_text(label: str) -> str:
    """``"MJPG 1920x1080@30 s0 (frame server)"`` -> ``"1920x1080@30:MJPG"`` (the ``camera.preferred_modes`` form)."""
    parts = str(label).split()
    if len(parts) < 2 or "x" not in parts[1]:
        return ""
    subtype, size = parts[0], parts[1]
    size, _, fps = size.partition("@")
    try:
        w, h = (int(v) for v in size.split("x"))
        rate = int(round(float(fps))) if fps else 0
    except ValueError:
        return ""
    text = f"{w}x{h}" + (f"@{rate}" if rate else "")
    if subtype.isalnum() and 3 <= len(subtype) <= 4:
        text += f":{subtype}"
    return text


# ============================================================================================================== zone
ZoneState = state_class("ZoneState", {
    "draft": ("QVariantMap", {}), "saved": ("QVariantMap", {}), "dirty": (bool, False),
    "issues": ("QVariantList", []), "warnings": ("QVariantList", []), "people": ("QVariantList", []),
    "hfovDeg": (float, 75.0), "floor": ("QVariantMap", {}), "presets": ("QVariantList", list(PRESETS)),
    "applying": (bool, False),
})


class ZonePage(ZoneState):  # type: ignore[misc,valid-type]
    """The play-zone editor (``Admin.zone``)."""

    def __init__(self, hub: AdminHub, camera: CameraPage, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._hub = hub
        self._camera = camera
        saved = Zone()
        if hub.config is not None:
            try:
                saved = Zone.from_config(hub.config.get)
            except Exception:  # noqa: BLE001
                saved = Zone()
        self.editor = ZoneEditor(saved)
        self._sync()

    def _sync(self) -> None:
        z = self.editor.draft
        hfov = self.get("hfovDeg")
        self.set(draft=z.to_qml(), saved=self.editor.saved.to_qml(), dirty=self.editor.dirty, issues=zone_issues(z),
                 warnings=zone_warnings(z, hfov))
        self._camera.set_zone(z)
        cam = self._camera.camera_dict
        if cam:
            grid = calib_mod.floor_grid(cam, zone=(z.x_min, z.x_max, z.d_min, z.d_max), step=1.0, samples=16)
            self.set(floor={"zone": grid["zone"], "major": grid["major"], "width": grid["width"],
                            "height": grid["height"]})

    def on_camera(self, camera: dict[str, Any]) -> None:
        s = calib_mod.camera_summary(camera)
        if s:
            self.set(hfovDeg=float(s["hfovDeg"]))
        self._sync()

    def on_people(self, people: list[dict[str, Any]]) -> None:
        dots = people_on_floor(people, self.editor.draft)
        if dots != self.get("people"):
            self.set(people=dots)

    def adopt(self, zone: Zone) -> None:
        """The zone in force changed outside the editor (engine hello)."""
        if not self.editor.dirty:
            self.editor.reset(zone)
        else:
            self.editor.saved = zone
        self._sync()

    @Slot(float, float, float, float)
    def setDraft(self, x_min: float, x_max: float, d_min: float, d_max: float) -> None:  # noqa: N802
        self.editor.set(x_min, x_max, d_min, d_max)
        self._sync()

    @Slot(str, float, float, float, float, float, float)
    def drag(self, handle: str, dx: float, dd: float, x0: float, x1: float, d0: float, d1: float) -> None:
        """Move ``handle`` by (dx, dd) metres from the zone (x0, x1, d0, d1) the drag started with."""
        self.editor.drag(handle, dx, dd, Zone(x0, x1, d0, d1))
        self._sync()

    @Slot(str)
    def preset(self, name: str) -> None:
        if self.editor.preset(name):
            self._sync()

    @Slot()
    def revert(self) -> None:
        self.editor.revert()
        self._sync()

    @Slot()
    def apply(self) -> None:
        z = self.editor.draft
        if zone_issues(z):
            self._hub.notify("admin.zone.msg.invalid", {}, "error")
            return
        cfg = self._hub.config
        if cfg is not None:
            from ...core.config import ConfigError

            try:
                cfg.update(z.to_config())
            except ConfigError as exc:
                self._hub.notify("admin.zone.msg.refused", {"detail": exc.problem}, "error")
                return
        self.editor.commit()
        self._hub.set_kiosk_zone(z.to_kiosk())
        self.set(applying=True)

        def reply(ok: bool, data: Any) -> None:
            self.set(applying=False)
            self._hub.notify("admin.zone.msg.applied" if ok else "admin.zone.msg.saved_only", {},
                             "success" if ok else "warn")

        self._hub.send("set_zone", z.to_engine(), reply)
        self._sync()


# =========================================================================================================== library
LibraryState = state_class("LibraryState", {
    "items": ("QVariantList", []), "busy": (bool, False), "selected": (str, ""), "detail": ("QVariantMap", {}),
    "preview": ("QVariantMap", {}), "check": ("QVariantMap", {}), "checkBusy": (bool, False),
    "counts": ("QVariantMap", {}), "filter": (str, "all"),
})


class LibraryPage(LibraryState):  # type: ignore[misc,valid-type]
    """Built-in and custom exercises (``Admin.library``)."""

    def __init__(self, hub: AdminHub, courses: CoursesPage, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._hub = hub
        self._courses = courses
        self._dirs = _library_dirs(hub.paths)

    @Slot()
    def refresh(self) -> None:
        builtin, user = self._dirs
        engine = self._hub.engine_library()
        doc = self._courses.document()
        disabled = set(doc.disabled)
        pools = {p: list(doc.pools.get(p, [])) for p in POOLS}
        course_ids = {i for c in doc.courses for i in c.exercise_ids}
        self.set(busy=True)

        def work() -> list[dict[str, Any]]:
            return library_mod.scan(builtin, user, engine, disabled, pools, course_ids)

        def done(items: list[dict[str, Any]]) -> None:
            counts = {"all": len(items), "builtin": sum(1 for i in items if i["builtin"]),
                      "custom": sum(1 for i in items if i["custom"]),
                      "problems": sum(1 for i in items if i["errors"] or i["warnings"]),
                      "disabled": sum(1 for i in items if not i["enabled"])}
            self.set(items=items, busy=False, counts=counts)
            sel = self.get("selected")
            if not sel or not any(i["id"] == sel for i in items):
                sel = items[0]["id"] if items else ""
            self._select(sel, force=True)

        def failed(exc: BaseException) -> None:
            _log.warning("library scan failed: %s", exc)
            self.set(busy=False)

        self._hub.jobs.submit(work, done, failed, tag="library")

    @Slot(str)
    def setFilter(self, name: str) -> None:  # noqa: N802
        if name in ("all", "builtin", "custom", "problems", "disabled"):
            self.set(filter=name)

    @Slot(str)
    def select(self, ex_id: str) -> None:
        self._select(ex_id)

    def _select(self, ex_id: str, force: bool = False) -> None:
        if ex_id == self.get("selected") and not force:
            return
        item = next((i for i in self.get("items") if i["id"] == ex_id), {})
        self.set(selected=ex_id, detail=dict(item), check={})
        if not ex_id:
            self.set(preview={})
            return
        builtin, user = self._dirs
        engine = self._hub.engine_library()

        def work() -> dict[str, Any]:
            return library_mod.preview(builtin, user, ex_id, engine)

        def done(pv: dict[str, Any]) -> None:
            if self.get("selected") == ex_id:
                self.set(preview=pv)

        self._hub.jobs.submit(work, done, lambda exc: _log.debug("preview failed: %s", exc), tag="preview")

    @Slot(str, bool)
    def setEnabled(self, ex_id: str, enabled: bool) -> None:  # noqa: N802
        if self._courses.set_enabled(ex_id, enabled):
            items = [dict(i, enabled=enabled) if i["id"] == ex_id else i for i in self.get("items")]
            self.set(items=items, counts={**self.get("counts"),
                                          "disabled": sum(1 for i in items if not i["enabled"])})
            if self.get("selected") == ex_id:
                self.set(detail=dict(self.get("detail"), enabled=enabled))
            self._hub.notify("admin.lib.msg.enabled" if enabled else "admin.lib.msg.disabled", {}, "success")

    @Slot(str)
    def duplicate(self, ex_id: str) -> None:
        builtin, user = self._dirs
        taken = {i["id"] for i in self.get("items")}
        suffix = {lang: self._hub.tr("admin.lib.copy_suffix", None, lang) for lang in ("ko", "en")}

        def done(new_id: str) -> None:
            self._hub.notify("admin.lib.msg.duplicated", {"id": new_id}, "success")
            self.set(selected=new_id)
            self._reload()

        def failed(exc: BaseException) -> None:
            self._hub.notify("admin.lib.msg.failed", {"detail": str(exc).splitlines()[0][:160]}, "error")

        self._hub.jobs.submit(lambda: library_mod.duplicate(builtin, user, ex_id, taken, suffix), done, failed,
                              tag="library_write")

    @Slot(str)
    def remove(self, ex_id: str) -> None:
        _builtin, user = self._dirs

        def done(_path: Any) -> None:
            self._courses.forget(ex_id)
            self._hub.notify("admin.lib.msg.deleted", {"id": ex_id}, "success")
            self.set(selected="")
            self._reload()

        def failed(exc: BaseException) -> None:
            self._hub.notify("admin.lib.msg.failed", {"detail": str(exc).splitlines()[0][:160]}, "error")

        self._hub.jobs.submit(lambda: library_mod.delete(user, ex_id), done, failed, tag="library_write")

    @Slot(str)
    def runCheck(self, ex_id: str) -> None:  # noqa: N802
        builtin, user = self._dirs
        camera = self._hub.camera_model()
        self.set(checkBusy=True, check={})

        def done(result: dict[str, Any]) -> None:
            if self.get("selected") == ex_id:
                self.set(check=result)
            self.set(checkBusy=False)

        def failed(exc: BaseException) -> None:
            self.set(checkBusy=False, check={"ok": False, "warnings": [], "error": str(exc)[:200]})

        self._hub.jobs.submit(lambda: library_mod.compile_warnings(builtin, user, ex_id, camera), done, failed,
                              tag="compile")

    def _reload(self) -> None:
        self._hub.send("reload_library", {})
        self.refresh()


def _library_dirs(paths: Any) -> tuple[Path, Path]:
    if paths is not None:
        return Path(paths.builtin_library_dir), Path(paths.user_library_dir)
    from ...core.paths import get_paths

    p = get_paths()
    return Path(p.builtin_library_dir), Path(p.user_library_dir)


# =========================================================================================================== courses
CoursesState = state_class("CoursesState", {
    "courses": ("QVariantList", []), "pools": ("QVariantMap", {}), "disabled": ("QVariantList", []),
    "defaultId": (str, ""), "selected": (int, 0), "dirty": (bool, False), "issues": ("QVariantList", []),
    "exercises": ("QVariantList", []), "source": (str, ""), "saving": (bool, False), "loaded": (bool, False),
})


class CoursesPage(CoursesState):  # type: ignore[misc,valid-type]
    """Ordered course lists and the duel / wall pools, saved as ``courses.json`` (``Admin.courses``)."""

    def __init__(self, hub: AdminHub, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._hub = hub
        self._dirs = _library_dirs(hub.paths)
        self._saved: CoursesDoc | None = None
        self._doc: CoursesDoc | None = None
        self._catalog: list[dict[str, Any]] = []

    def document(self) -> CoursesDoc:
        if self._doc is None:
            self.reload()
        assert self._doc is not None
        return self._doc

    @Slot()
    def reload(self) -> None:
        builtin, user = self._dirs
        library = self._hub.engine_library()
        name = {lang: self._hub.tr("admin.courses.default_name", None, lang) for lang in ("ko", "en")}
        self._doc = CoursesDoc.load(user, builtin, library, self._hub.hello(), name)
        self._saved = self._doc.copy()
        self._catalog = self._exercise_catalog(library)
        self.set(loaded=True, selected=0)
        self._sync()

    def set_catalog(self, items: list[dict[str, Any]]) -> None:
        """Library entries (from the library page scan): names and categories for the pickers."""
        self._catalog = [{"id": i["id"], "name": i["name"], "category": i["category"], "facing": i["facing"],
                          "enabled": i["enabled"]} for i in items]
        if self._doc is not None:
            self._sync()

    def _exercise_catalog(self, library: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for e in library:
            ex_id = str(e.get("id") or "")
            if ex_id:
                out.append({"id": ex_id, "name": dict(e.get("name") or {}),
                            "category": library_mod.REGION_TO_CATEGORY.get(str(e.get("region", "")),
                                                                           str(e.get("category") or "full")),
                            "facing": str(e.get("facing") or "auto"), "enabled": True})
        return out

    def _names(self) -> dict[str, dict[str, str]]:
        return {e["id"]: e["name"] for e in self._catalog}

    def _sync(self) -> None:
        doc = self._doc
        if doc is None:
            return
        names = self._names()
        disabled = set(doc.disabled)
        courses = []
        for c in doc.courses:
            items = [{"exercise": it.exercise, "rest": -5 if it.rest_s is None else it.rest_s,
                      "name": names.get(it.exercise, {}), "known": it.exercise in names,
                      "enabled": it.exercise not in disabled,
                      "holdScale": it.extra.get("hold_scale") if isinstance(it.extra.get("hold_scale"), (int, float))
                      else None,
                      "reps": it.extra.get("repetitions") if isinstance(it.extra.get("repetitions"), int) else None,
                      "gate": str(it.extra.get("gate") or "")} for it in c.items]
            total = sum(1 for it in items if it["enabled"])
            courses.append({"id": c.id, "name": dict(c.name), "items": items, "isDefault": c.id == doc.default,
                            "count": total})
        pools = {}
        for pool in POOLS:
            pools[pool] = [{"exercise": i, "name": names.get(i, {}), "known": i in names, "enabled": i not in disabled}
                           for i in doc.pools.get(pool, [])]
        catalog = [dict(e, enabled=e["id"] not in disabled) for e in self._catalog]
        known = {e["id"] for e in self._catalog} or None
        front = {e["id"] for e in self._catalog if e.get("facing") in ("front", "auto", "any")} or None
        sel = max(0, min(self.get("selected"), len(courses) - 1))
        self.set(courses=courses, pools=pools, disabled=list(doc.disabled), defaultId=doc.default,
                 dirty=self._saved is not None and doc.to_dict() != self._saved.to_dict(),
                 issues=doc.issues(known, front), exercises=catalog, source=doc.source, selected=sel)

    def _edit(self, changed: bool) -> None:
        if changed:
            self._sync()

    # ------------------------------------------------------------------ edits
    @Slot(int)
    def select(self, index: int) -> None:
        self.set(selected=max(0, min(int(index), len(self.get("courses")) - 1)))

    @Slot()
    def addCourse(self) -> None:  # noqa: N802
        doc = self.document()
        n = len(doc.courses) + 1
        name = {lang: self._hub.tr("admin.courses.new_name", {"n": n}, lang) for lang in ("ko", "en")}
        cid = doc.add_course(name)
        if cid:
            self.set(selected=doc.index_of(cid))
            self._sync()

    @Slot(int)
    def removeCourse(self, index: int) -> None:  # noqa: N802
        self._edit(self.document().remove_course(int(index)))

    @Slot(int, str, str)
    def rename(self, index: int, language: str, text: str) -> None:
        self._edit(self.document().rename_course(int(index), language, text))

    @Slot(int)
    def setDefault(self, index: int) -> None:  # noqa: N802
        self._edit(self.document().set_default(int(index)))

    @Slot(str)
    def addItem(self, ex_id: str) -> None:  # noqa: N802
        self._edit(self.document().add_item(self.get("selected"), ex_id))

    @Slot(int)
    def removeItem(self, item: int) -> None:  # noqa: N802
        self._edit(self.document().remove_item(self.get("selected"), int(item)))

    @Slot(int, int)
    def moveItem(self, item: int, to: int) -> None:  # noqa: N802
        self._edit(self.document().move_item(self.get("selected"), int(item), int(to)))

    @Slot(int, float)
    def setRest(self, item: int, seconds: float) -> None:  # noqa: N802
        self._edit(self.document().set_rest(self.get("selected"), int(item), float(seconds)))

    @Slot(str, str)
    def togglePool(self, pool: str, ex_id: str) -> None:  # noqa: N802
        self._edit(self.document().toggle_pool(pool, ex_id))

    def set_enabled(self, ex_id: str, enabled: bool) -> bool:
        """Enable / disable an exercise: saved at once (it is a library decision, not a course draft)."""
        doc = self.document()
        if not doc.set_enabled(ex_id, enabled):
            return False
        if self._saved is not None:
            self._saved.set_enabled(ex_id, enabled)
        self._write(self._saved if self._saved is not None and doc.to_dict() != self._saved.to_dict() else doc,
                    quiet=True)
        self._sync()
        return True

    def forget(self, ex_id: str) -> None:
        doc = self.document()
        changed = doc.forget_exercise(ex_id)
        if self._saved is not None:
            changed |= self._saved.forget_exercise(ex_id)
        if changed:
            self._write(self._saved or doc, quiet=True)
        self._sync()

    @Slot()
    def save(self) -> None:
        doc = self.document()
        if any(i["level"] == "error" for i in doc.issues()):
            self._hub.notify("admin.courses.msg.invalid", {}, "error")
            return
        if self._write(doc, quiet=False):
            self._saved = doc.copy()
            self._sync()

    def _write(self, doc: CoursesDoc, quiet: bool) -> bool:
        _builtin, user = self._dirs
        try:
            doc.save(user)
        except OSError as exc:
            self._hub.notify("admin.courses.msg.failed", {"detail": str(exc)[:160]}, "error")
            return False
        self.set(saving=True)

        def reply(ok: bool, data: Any) -> None:
            self.set(saving=False)
            if not quiet:
                self._hub.notify("admin.courses.msg.saved" if ok else "admin.courses.msg.saved_only", {},
                                 "success" if ok else "warn")

        self._hub.send("reload_library", {}, reply)
        return True

    @Slot()
    def revert(self) -> None:
        if self._saved is not None:
            self._doc = self._saved.copy()
            self._sync()


# ========================================================================================================== settings
SettingsState = state_class("SettingsState", {
    "items": ("QVariantList", []), "message": ("QVariantMap", {}), "available": (bool, True),
    # the pose network the running engine uses (hello ``pose.variant``: lite | full | heavy; "" = not known)
    "modelInUse": (str, ""),
})


class SettingsPage(SettingsState):  # type: ignore[misc,valid-type]
    """Configuration values an administrator may change (``Admin.settings``)."""

    def __init__(self, hub: AdminHub, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._hub = hub
        self.book = SettingsBook(hub.config)
        self.refresh()

    def on_hello(self, hello: dict[str, Any]) -> None:
        """The engine's hello: which pose network it actually runs (``pose.variant``)."""
        pose = hello.get("pose") if isinstance(hello.get("pose"), dict) else {}
        self.set(modelInUse=str(pose.get("variant") or ""))

    def on_connected(self, connected: bool) -> None:
        if not connected:
            self.set(modelInUse="")  # a restarting engine says again in its hello

    @Slot()
    def restartEngine(self) -> None:  # noqa: N802
        """Ask the engine for a planned restart (``shutdown {restart: true}``: it exits with the supervisor's restart
        code and comes back with the saved settings - a new ``perception.model_size``)."""
        saved = ""
        if self._hub.config is not None:
            try:
                saved = str(self._hub.config.get("perception.model_size"))
            except Exception:  # noqa: BLE001
                saved = ""
        _log.warning("administrator restarts the engine (pose model in use %r, saved %r)", self.get("modelInUse"),
                     saved)

        def reply(ok: bool, data: Any) -> None:
            if ok:
                self._hub.notify("admin.set.model.restarting", {}, "info")
            else:
                self._hub.notify("admin.set.model.restart_failed", {"detail": _error_text(data)}, "error")

        self._hub.send("shutdown", {"restart": True}, reply)

    @Slot()
    def refresh(self) -> None:
        self.set(items=self.book.items(), available=self._hub.config is not None)

    @Slot(str, "QVariant")
    def setValue(self, key: str, value: Any) -> None:  # noqa: N802
        ok, err, detail = self.book.set(key, _variant(value))
        self.refresh()
        if ok:
            new = next((i["value"] for i in self.get("items") if i["key"] == key), None)
            self._hub.config_changed(key, new)
            self.set(message={"key": err or "admin.set.msg.saved", "setting": key, "detail": detail,
                              "tone": "warn" if err else "success", "t": time.monotonic()})
        else:
            self.set(message={"key": err, "setting": key, "detail": detail, "tone": "error", "t": time.monotonic()})

    @Slot(str)
    def reset(self, key: str) -> None:
        if self._hub.config is None or key not in self._hub.config:
            return
        self.setValue(key, self._hub.config.default(key))


# ============================================================================================================== data
DataState = state_class("DataState", {
    "range": (str, "week"), "start": (str, ""), "end": (str, ""), "kpis": ("QVariantList", []),
    "summary": ("QVariantMap", {}), "busy": (bool, False), "exportResult": ("QVariantMap", {}),
    "exportBusy": (bool, False), "purgeResult": ("QVariantMap", {}), "purgeBusy": (bool, False),
    "counts": ("QVariantMap", {}), "error": (str, ""), "retentionDays": (int, 365), "exportsDir": (str, ""),
    "updated": (str, ""),
    # Pose Wall board: today's top five ({score, nick: [adj, animal], ...}), runs on today's board, the last export
    "wallTop": ("QVariantList", []), "wallRuns": (int, 0), "wallBusy": (bool, False),
    "wallResult": ("QVariantMap", {}),
})


class DataPage(DataState):  # type: ignore[misc,valid-type]
    """KPI summary against the deck targets, export, purge, the Pose Wall board (``Admin.data``)."""

    def __init__(self, hub: AdminHub, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._hub = hub
        self._dates()
        if hub.config is not None:
            try:
                self.set(retentionDays=int(hub.config.get("data.retention_days")))
            except Exception:  # noqa: BLE001
                pass

    def _dates(self) -> tuple[date | None, date | None, str]:
        start, end, err = data_mod.resolve_range(self.get("range"), self.get("start"), self.get("end"))
        if not err and self.get("range") != "custom":
            self.set(start=start.isoformat() if start else "", end=end.isoformat() if end else "")
        return start, end, err

    @Slot(str)
    def setRange(self, preset: str) -> None:  # noqa: N802
        if preset not in data_mod.RANGES:
            return
        self.set(range=preset, error="")
        self.refresh()

    @Slot(str, str)
    def setCustom(self, start: str, end: str) -> None:  # noqa: N802
        self.set(range="custom", start=str(start).strip(), end=str(end).strip())
        self.refresh()

    @Slot()
    def refresh(self) -> None:
        start, end, err = self._dates()
        if err:
            self.set(error=err)
            return
        store = self._hub.store()
        if store is None:
            self.set(error="admin.data.err.no_store")
            return
        self.set(busy=True, error="")

        def work() -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, int]]:
            return (data_mod.kpi_rows(store, start, end), data_mod.participation_summary(store, start, end),
                    data_mod.table_counts(store))

        def done(result: tuple[list[dict[str, Any]], dict[str, Any], dict[str, int]]) -> None:
            kpis, summary, counts = result
            from datetime import datetime

            self.set(kpis=kpis, summary=summary, counts=counts, busy=False,
                     updated=datetime.now().strftime("%H:%M:%S"))

        def failed(exc: BaseException) -> None:
            _log.warning("KPI report failed: %s", exc)
            self.set(busy=False, error="admin.data.err.report")

        self._hub.jobs.submit(work, done, failed, tag="kpi")
        self.refreshWall()

    # ------------------------------------------------------------------ Pose Wall board
    def _board(self) -> Any:
        board = getattr(self._hub, "wall_board", None)
        try:
            return board() if callable(board) else None
        except Exception:  # noqa: BLE001 - no session package: the board is read from the database below
            return None

    @Slot()
    def refreshWall(self) -> None:  # noqa: N802
        """Today's Pose Wall board as visitors see it (the session's board, read from the database)."""
        board = self._board()
        if board is not None:
            self.set(wallTop=board.top(5), wallRuns=int(board.count()))
            return
        store = self._hub.store()
        if store is None:
            return

        def work() -> tuple[list[dict[str, Any]], int]:
            from ..session.board import WallBoard

            fresh = WallBoard()
            fresh.load(store)
            return fresh.top(5), fresh.count()

        self._hub.jobs.submit(work, lambda r: self.set(wallTop=r[0], wallRuns=int(r[1])),
                              lambda exc: _log.warning("wall board unreadable: %s", exc), tag="wall")

    def _nicknames(self) -> dict[tuple[int, int], str]:
        """Every nickname by its stored indices, in the current language (read on the GUI thread)."""
        out: dict[tuple[int, int], str] = {}
        for adj in range(12):
            for animal in range(12):
                out[(adj, animal)] = self._hub.tr("nick.format", {"adj": self._hub.tr(f"nick.adj.{adj}"),
                                                                  "animal": self._hub.tr(f"nick.animal.{animal}")})
        return out

    @Slot()
    def exportWallCsv(self) -> None:  # noqa: N802
        """Every Pose Wall run of the period with its place on that day's board, as CSV in the exports folder."""
        start, end, err = self._dates()
        store = self._hub.store()
        if err or store is None:
            self.set(error=err or "admin.data.err.no_store")
            return
        names = self._nicknames()
        self.set(wallBusy=True, wallResult={})

        def done(result: dict[str, Any]) -> None:
            self.set(wallBusy=False, wallResult=result, exportsDir=result.get("folder") or self.get("exportsDir"))
            self._hub.notify("admin.data.msg.wall_exported", {"n": result.get("rows", 0)}, "success")

        def failed(exc: BaseException) -> None:
            _log.warning("wall board export failed: %s", exc)
            self.set(wallBusy=False, wallResult={"ok": False, "error": str(exc)[:200]})
            self._hub.notify("admin.data.msg.wall_export_failed", {}, "error")

        self._hub.jobs.submit(lambda: data_mod.wall_board_export(store, start, end, names), done, failed,
                              tag="wall_export")

    @Slot()
    def resetWallBoard(self) -> None:  # noqa: N802
        """Clear today's Pose Wall board (the runs stay in the records; the reset is recorded as an event)."""
        board = self._board()
        store = self._hub.store()
        if board is None:
            from ..session.board import WallBoard

            board = WallBoard()
        stored = board.reset(store)
        self._hub.notify("admin.data.msg.wall_reset" if stored else "admin.data.msg.wall_reset_unsaved", {},
                         "success" if stored else "warn")
        self.set(wallTop=board.top(5), wallRuns=int(board.count()))

    @Slot()
    def exportNow(self) -> None:  # noqa: N802
        start, end, err = self._dates()
        store = self._hub.store()
        if err or store is None:
            self.set(error=err or "admin.data.err.no_store")
            return
        self.set(exportBusy=True, exportResult={})

        def done(result: dict[str, Any]) -> None:
            self.set(exportBusy=False, exportResult=result, exportsDir=str(Path(result["folder"]).parent)
                     if result.get("folder") else self.get("exportsDir"))
            self._hub.notify("admin.data.msg.exported" if result.get("ok") else "admin.data.msg.export_problem",
                             {"n": result.get("files", 0)}, "success" if result.get("ok") else "warn")

        def failed(exc: BaseException) -> None:
            self.set(exportBusy=False, exportResult={"ok": False, "errors": [str(exc)[:200]]})

        self._hub.jobs.submit(lambda: data_mod.export(store, start, end), done, failed, tag="export")

    @Slot(str)
    def openFolder(self, path: str) -> None:  # noqa: N802
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        target = Path(path) if path else None
        if target is None or not target.exists():
            self._hub.notify("admin.data.msg.no_folder", {}, "warn")
            return
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(target))):
            self._hub.notify("admin.data.msg.no_folder", {}, "warn")

    @Slot(int)
    def purgeOlder(self, days: int) -> None:  # noqa: N802
        store = self._hub.store()
        if store is None:
            return
        self.set(purgeBusy=True, purgeResult={})
        self._hub.jobs.submit(lambda: data_mod.purge(store, max(0, int(days))), self._purged,
                              lambda exc: self._purged({"ok": False, "error": str(exc)[:200], "rows": 0}),
                              tag="purge")

    @Slot()
    def wipeAll(self) -> None:  # noqa: N802
        store = self._hub.store()
        if store is None:
            return
        self.set(purgeBusy=True, purgeResult={})
        self._hub.jobs.submit(lambda: data_mod.wipe(store), self._purged,
                              lambda exc: self._purged({"ok": False, "error": str(exc)[:200], "rows": 0}),
                              tag="purge")

    def _purged(self, result: dict[str, Any]) -> None:
        self.set(purgeBusy=False, purgeResult=result)
        self._hub.notify("admin.data.msg.purged" if result.get("ok") else "admin.data.msg.purge_failed",
                         {"n": result.get("rows", 0)}, "success" if result.get("ok") else "error")
        self.refresh()


# ======================================================================================================= diagnostics
DiagState = state_class("DiagState", {
    "pose": ("QVariantMap", {}), "camera": ("QVariantList", []), "engineLog": ("QVariantList", []),
    "appLog": ("QVariantList", []), "recording": ("QVariantMap", {"active": False}), "framesAllowed": (bool, False),
    "paths": ("QVariantList", []), "versions": ("QVariantList", []), "ping": ("QVariantMap", {}),
    "store": ("QVariantMap", {}), "configIssues": ("QVariantList", []), "logsBusy": (bool, False),
})
RECORD_MAX_S = 600.0


class DiagPage(DiagState):  # type: ignore[misc,valid-type]
    """Devices and self-tests, logs, camera, test recording (``Admin.diag``)."""

    def __init__(self, hub: AdminHub, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._hub = hub
        self.engine_log = data_mod.LogRing(300)
        self._record_t0 = 0.0
        allowed = False
        if hub.config is not None:
            try:
                allowed = not bool(hub.config.get("privacy.never_store_frames"))
            except Exception:  # noqa: BLE001
                allowed = False
        self.set(framesAllowed=allowed)

    def on_hello(self, hello: dict[str, Any]) -> None:
        self.set(pose=pose_report(hello))

    def on_status(self, status: dict[str, Any]) -> None:
        cam = status.get("camera") if isinstance(status.get("camera"), dict) else {}
        self.set(camera=camera_rows(cam))

        rec = status.get("recording")
        if isinstance(rec, dict) and self.recording_active and rec.get("bytes") is not None:
            self.set(recording={**self.get("recording"), "bytes": int(rec.get("bytes") or 0),
                                "framesWritten": int(rec.get("frames_written") or 0)})

    def on_log(self, fields: dict[str, Any]) -> None:
        self.engine_log.add(fields)

    def on_recording_stopped(self, data: dict[str, Any]) -> None:
        """The engine ended a recording by itself (time or size limit, ``recording_stopped``)."""
        if not self.recording_active:
            return
        seconds = data.get("seconds")
        self.set(recording={"active": False, "busy": False, "lastPath": str(data.get("path") or ""),
                            "lastSeconds": int(seconds) if isinstance(seconds, (int, float))
                            else int(time.monotonic() - self._record_t0)})
        self._hub.notify("admin.diag.msg.recorded", {}, "success")

    def tick(self) -> None:
        rec = self.get("recording")
        if rec.get("active"):
            elapsed = time.monotonic() - self._record_t0
            self.set(recording={**rec, "seconds": int(elapsed)})
            if elapsed > RECORD_MAX_S + 5.0:  # the engine stops at max_seconds; this is the safety net
                self.recordStop()

    @Slot()
    def refresh(self) -> None:
        import platform
        import sys

        from PySide6.QtCore import qVersion

        paths = self._hub.paths
        rows = []
        if paths is not None:
            for key, value in paths.describe().items():
                if key in ("data_root", "config_file", "database_file", "log_dir", "user_library_dir",
                           "recordings_dir", "exports_dir"):
                    rows.append({"key": key, "value": value})
        versions = [{"key": "python", "value": sys.version.split()[0]}, {"key": "qt", "value": qVersion()},
                    {"key": "os", "value": platform.platform(terse=True)}]
        try:
            hello = self._hub.hello() or {}
        except Exception:  # noqa: BLE001 - diagnostics show what they can
            hello = {}
        if "protocol" in hello:  # the engine's wire version against the app's (APP_CONTRACT 4)
            from ...core.protocol import PROTOCOL_VERSION

            engine_p = hello.get("protocol")
            versions.append({"key": "protocol", "value": str(engine_p) if engine_p == PROTOCOL_VERSION
                             else f"{engine_p} (app {PROTOCOL_VERSION})"})
        issues = []
        cfg = self._hub.config
        if cfg is not None:
            issues = [f"{i.source}: {i.key or '-'}: {i.problem}" for i in cfg.issues][:12]
        store = self._hub.store()
        info: dict[str, Any] = {}
        if store is not None:
            try:
                s = store.stats()
                info = {"state": s.state, "written": s.written, "queued": s.queued, "dropped": s.dropped,
                        "lastError": s.last_error or ""}
            except Exception:  # noqa: BLE001
                info = {}
        self.set(paths=rows, versions=versions, configIssues=issues, store=info)
        self.refreshLogs()

    @Slot()
    def refreshLogs(self) -> None:  # noqa: N802
        paths = self._hub.paths
        self.set(engineLog=self.engine_log.items(60))
        if paths is None:
            return
        log_dir = Path(paths.data_root) / "log"
        self.set(logsBusy=True)

        def work() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
            app = [data_mod.parse_log_line(ln) for ln in data_mod.tail_lines(log_dir / "app.log", 60)]
            eng = [data_mod.parse_log_line(ln) for ln in data_mod.tail_lines(log_dir / "engine.log", 60)]
            return app, eng

        def done(result: tuple[list[dict[str, Any]], list[dict[str, Any]]]) -> None:
            app, eng = result
            live = self.engine_log.items(60)
            self.set(appLog=app, engineLog=live if len(live) >= len(eng) else eng, logsBusy=False)

        self._hub.jobs.submit(work, done, lambda exc: self.set(logsBusy=False), tag="logs")

    @Slot()
    def pingEngine(self) -> None:  # noqa: N802
        t0 = time.perf_counter()
        self.set(ping={"busy": True})

        def reply(ok: bool, data: Any) -> None:
            self.set(ping={"busy": False, "ok": ok, "ms": round((time.perf_counter() - t0) * 1000.0, 1)})

        if self._hub.send("ping", {}, reply) < 0:
            self.set(ping={"busy": False, "ok": False, "ms": -1})

    @Slot(bool)
    def recordStart(self, frames: bool) -> None:  # noqa: N802
        frames = bool(frames) and bool(self.get("framesAllowed"))
        self.set(recording={"active": False, "busy": True, "frames": frames})

        def reply(ok: bool, data: Any) -> None:
            if ok:
                self._record_t0 = time.monotonic()
                path = str(data.get("path", "")) if isinstance(data, dict) else ""
                self.set(recording={"active": True, "busy": False, "frames": frames, "path": path, "seconds": 0})
                self._hub.notify("admin.diag.msg.recording", {}, "warn")
            else:
                self.set(recording={"active": False, "busy": False, "error": _error_text(data), "unsupported": True})
                self._hub.notify("admin.diag.msg.record_failed", {}, "error")

        args = {"action": "start", "frames": frames, "frame_every": 15, "max_seconds": RECORD_MAX_S,
                "note": "admin test recording"}
        if self._hub.send("record", args, reply) < 0:
            reply(False, {"error": "not connected"})

    @Slot()
    def recordStop(self) -> None:  # noqa: N802
        rec = self.get("recording")
        if not rec.get("active"):
            return

        def reply(ok: bool, data: Any) -> None:
            path = str(data.get("path", "")) if ok and isinstance(data, dict) else rec.get("path", "")
            self.set(recording={"active": False, "busy": False, "lastPath": path,
                                "lastSeconds": int(time.monotonic() - self._record_t0)})
            self._hub.notify("admin.diag.msg.recorded", {}, "success")

        self.set(recording={**rec, "busy": True})
        if self._hub.send("record", {"action": "stop"}, reply) < 0:
            reply(False, {})

    @property
    def recording_active(self) -> bool:
        return bool(self.get("recording").get("active"))


def pose_report(hello: dict[str, Any]) -> dict[str, Any]:
    """``hello.pose`` (devices and self-test reports) flattened for the page; the devices as :func:`device_rows` (the
    ``degraded`` list is the dashboard's, from the live status)."""
    pose = hello.get("pose") if isinstance(hello.get("pose"), dict) else {}
    devices = device_rows(pose.get("devices"))
    fused = []
    for kind in ("fused_landmarks", "fused_detector"):
        for size, dev in (pose.get(kind) or {}).items():
            fused.append({"kind": kind.split("_", 1)[1], "size": str(size), "device": str(dev) if dev else "-"})
    tests = []
    for model, report in (pose.get("selftest") or {}).items():
        attempts = report.get("attempts") if isinstance(report, dict) else None
        if not attempts and isinstance(report, dict) and report.get("rel_err") is not None:
            attempts = [dict(report, device="", ok=True)]
        for a in attempts or []:
            errs = [float(e) for e in a.get("rel_err") or [] if isinstance(e, (int, float))]
            tests.append({"model": str(model), "device": str(a.get("device", "")),
                          "cache": bool(a.get("cache", False)), "ok": bool(a.get("ok", False)) and not a.get("error"),
                          "maxErr": round(max(errs), 5) if errs else None, "error": str(a.get("error") or "")[:160]})
    return {"variant": str(pose.get("variant") or ""), "devices": devices, "fused": fused, "selftests": tests,
            "known": bool(pose)}


CAMERA_FIELDS = ("ok", "device", "mode", "fps", "frames", "repeats_ratio", "reconnects", "delay_ms", "rotation_deg",
                 "exposure_locked", "controls", "devices", "modes", "error")


def camera_rows(cam: dict[str, Any]) -> list[dict[str, Any]]:
    """The camera's ``describe()`` (status ``camera``) as labelled lines for the diagnostics page.

    Known fields come first, in a fixed order, with a text key for their label (``admin.diag.cam.<field>``) and a
    readable value; fields this version does not know are listed after them under their raw name.
    """
    rows: list[dict[str, Any]] = []
    known = [k for k in CAMERA_FIELDS if k in cam]
    for key in known + sorted(str(k) for k in cam if k not in CAMERA_FIELDS):
        value = cam.get(key)
        row = {"key": key, "labelKey": f"admin.diag.cam.{key}" if key in CAMERA_FIELDS else "", "value": "",
               "valueKey": "", "tone": "neutral"}
        if key == "ok":
            row.update(valueKey="admin.diag.cam.ok_yes" if value else "admin.diag.cam.ok_no",
                       tone="ok" if value else "bad")
        elif key == "error":
            if value:
                row.update(value=str(value)[:240], tone="warn")
            else:
                row["valueKey"] = "admin.diag.cam.none"
        elif value is None or value == "" or value == [] or value == {}:
            continue
        elif key == "exposure_locked":
            row["valueKey"] = "admin.common.on" if value else "admin.common.off"
        else:
            row["value"] = _camera_value(key, value)[:240]
        rows.append(row)
    return rows


def _camera_value(key: str, value: Any) -> str:
    try:
        if key == "fps":
            return f"{float(value):.1f} fps"
        if key == "repeats_ratio":
            return f"{float(value) * 100:.1f} %"
        if key == "delay_ms":
            return f"{float(value):.0f} ms"
        if key == "rotation_deg":
            return f"{int(value)}°"
    except (TypeError, ValueError):
        return str(value)
    if key == "controls" and isinstance(value, dict):
        return ", ".join(f"{k}={_control_text(v)}" for k, v in value.items())
    if isinstance(value, (list, tuple)):
        names = [str(v.get("name") or v.get("label") or v) if isinstance(v, dict) else str(v) for v in value]
        return ", ".join(names[:6]) + (f" (+{len(names) - 6})" if len(names) > 6 else "")
    if isinstance(value, dict):
        return ", ".join(f"{k}={v}" for k, v in value.items())
    if isinstance(value, bool):  # a field this version does not know: shown raw, like its name
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def _control_text(value: Any) -> str:
    if isinstance(value, dict):
        if "error" in value:
            return "error"
        return f"{value.get('value')}{' auto' if value.get('auto') else ''}"
    return str(value)


def _error_text(data: Any) -> str:
    if isinstance(data, dict) and data.get("error"):
        return str(data["error"])[:200]
    return ""


def _plain_scalar(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _f(value: Any, default: float = 0.0) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


__all__ = ["PinModel", "DashModel", "CameraPage", "ZonePage", "LibraryPage", "CoursesPage", "SettingsPage",
           "DataPage", "DiagPage", "mode_config_text", "pose_report", "processor_report", "device_rows",
           "degraded_rows", "AdminHub"]
