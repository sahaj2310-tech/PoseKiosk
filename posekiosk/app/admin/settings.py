"""Settings an administrator may change (UI_DESIGN section 7 "Settings"), validated by the configuration schema.

:data:`SPECS` lists the settings the page shows, grouped, with the control each gets. Values are read from and written
to :class:`posekiosk.core.config.Config` (persisted in the user file), so the schema's types, ranges and rules decide what
is accepted; the page's control ranges are a comfortable subset of the schema's. Nothing here imports Qt.

Who reads what (APP_CONTRACT 7): the visitor flow reads ``app.*``, ``content.*`` and ``scoring.*`` when a session or an
exercise starts (``difficulty_scale``, ``hold_scale``, ``adapt_range`` go into ``start_exercise`` options); the
engine is told every change with ``set_config {path, value}``; audio switches also apply at once, and so do
``display.contrast`` and ``display.fit_mode`` (``Shell``). ``perception.model_size`` is read by the engine only when it
starts: the page offers to restart the engine (``shutdown {restart: true}``).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

_log = logging.getLogger(__name__)

GROUPS: tuple[str, ...] = ("language", "display", "difficulty", "flow", "perception", "admin")
#: The pose network sizes the page offers (``perception.model_size``), lightest first, with their catalogue labels
#: (``admin.set.model.<size>``: Light / Standard / Accurate).
MODEL_SIZES: tuple[str, ...] = ("lite", "full", "heavy")


@dataclass(frozen=True)
class SettingSpec:
    key: str
    group: str
    control: str  #: toggle | slider | choice | optional_slider
    minimum: float = 0.0
    maximum: float = 1.0
    step: float = 1.0
    unit: str = ""  #: s | x | % | "" (display only)
    choices: tuple[Any, ...] = ()
    #: for optional_slider: the value the slider starts at when the option is switched on
    on_value: float = 0.0
    #: show the slider reversed (left = maximum), e.g. strictness: left strict (small tolerance scale)
    reversed: bool = False
    hint: str = ""  #: extra catalogue key under the control (e.g. what 1.0 means)
    extra: dict[str, Any] = field(default_factory=dict)
    #: for a choice: catalogue prefix of the option labels (``prefix + value``); "" shows the value itself
    choice_prefix: str = ""

    @property
    def label_key(self) -> str:
        return "admin.set." + self.key.replace(".", "_") + ".label"

    @property
    def desc_key(self) -> str:
        return "admin.set." + self.key.replace(".", "_") + ".desc"


SPECS: tuple[SettingSpec, ...] = (
    SettingSpec("app.default_language", "language", "choice", choices=("ko", "en")),
    SettingSpec("audio.effects", "language", "toggle"),
    SettingSpec("audio.speech", "language", "toggle"),
    SettingSpec("audio.music", "language", "toggle"),
    SettingSpec("audio.volume.master", "language", "slider", 0.0, 1.0, 0.05, "%"),
    # applied at once through Shell.setContrast (Admin.config_changed); visitors see it on the next frame
    SettingSpec("display.contrast", "display", "choice", choices=("normal", "high")),
    # applied at once through Shell.displayFit (Admin.config_changed), and remembered for the screen in use
    SettingSpec("display.fit_mode", "display", "choice", choices=("auto", "tower", "rotate_90", "rotate_270"),
                choice_prefix="admin.set.fit_mode."),
    SettingSpec("display.fit_prompt", "display", "choice", choices=("on_change", "always", "never"),
                choice_prefix="admin.set.fit_prompt."),
    SettingSpec("scoring.difficulty_scale", "difficulty", "slider", 0.5, 2.0, 0.05, "x", reversed=True),
    SettingSpec("scoring.hold_scale", "difficulty", "slider", 0.5, 2.0, 0.1, "x"),
    SettingSpec("content.hold_seconds_override", "difficulty", "optional_slider", 3.0, 60.0, 1.0, "s", on_value=10.0),
    SettingSpec("scoring.adapt_range", "difficulty", "toggle"),
    SettingSpec("app.idle_timeout_s", "flow", "slider", 10.0, 300.0, 5.0, "s"),
    SettingSpec("app.survey_enabled", "flow", "toggle"),
    SettingSpec("content.duel_rounds", "flow", "choice", choices=(1, 3, 5, 7)),
    SettingSpec("privacy.notice_required", "flow", "toggle"),
    # read by the engine when it starts: the page asks whether to restart it now (SettingsPage.restartEngine)
    SettingSpec("perception.model_size", "perception", "choice", choices=MODEL_SIZES,
                choice_prefix="admin.set.model."),
    SettingSpec("app.admin_idle_timeout_s", "admin", "slider", 30.0, 900.0, 30.0, "s"),
)


class SettingsBook:
    """Reads and writes the settings of :data:`SPECS` through a ``Config``."""

    def __init__(self, config: Any) -> None:
        self.config = config

    def specs(self) -> list[SettingSpec]:
        """The specs whose key exists in this configuration's schema (an older schema simply hides a row)."""
        if self.config is None:
            return []
        return [s for s in SPECS if s.key in self.config]

    def items(self) -> list[dict[str, Any]]:
        out = []
        for spec in self.specs():
            setting = self.config.schema[spec.key]
            value = self.config.get(spec.key)
            default = self.config.default(spec.key)
            lo, hi = spec.minimum, spec.maximum
            if setting.minimum is not None:
                lo = max(lo, float(setting.minimum))
            if setting.maximum is not None:
                hi = min(hi, float(setting.maximum))
            choices = list(spec.choices)
            if spec.key == "app.default_language":
                try:
                    choices = [c for c in self.config.get("app.languages") if isinstance(c, str)] or choices
                except Exception:  # noqa: BLE001
                    pass
            out.append({
                "key": spec.key, "group": spec.group, "control": spec.control, "min": lo, "max": hi,
                "step": spec.step, "unit": spec.unit, "choices": choices, "onValue": spec.on_value,
                "reversed": spec.reversed, "value": value, "default": default,
                "isDefault": value == default, "source": self.config.source(spec.key),
                "labelKey": spec.label_key, "descKey": spec.desc_key, "runtime": bool(setting.runtime),
                "choicePrefix": spec.choice_prefix,
            })
        return out

    def set(self, key: str, value: Any) -> tuple[bool, str, str]:
        """Validate with the schema and save. Returns ``(ok, error_key, detail)``; ``detail`` is the schema's own
        (English) explanation, shown small under the translated message."""
        from ...core.config import ConfigError, ConfigLockedError

        spec = next((s for s in SPECS if s.key == key), None)
        if spec is None or self.config is None or key not in self.config:
            return False, "admin.set.err.unknown", key
        value = self._coerce(spec, value)
        try:
            saved = self.config.update({key: value})
        except ConfigLockedError as exc:
            return False, "admin.set.err.locked", exc.problem
        except ConfigError as exc:
            return False, "admin.set.err.invalid", exc.problem
        if not saved:
            return True, "admin.set.err.not_saved", ""
        return True, "", ""

    def reset(self, key: str) -> tuple[bool, str, str]:
        if self.config is None or key not in self.config:
            return False, "admin.set.err.unknown", key
        return self.set(key, self.config.default(key))

    @staticmethod
    def _coerce(spec: SettingSpec, value: Any) -> Any:
        """QML sends numbers as floats and may send None for "off"; give the schema the type it expects."""
        if hasattr(value, "toVariant"):
            value = value.toVariant()
        if spec.control == "toggle":
            return bool(value)
        if value is None:
            return None
        if spec.control in ("slider", "optional_slider"):
            try:
                number = float(value)
            except (TypeError, ValueError):
                return value
            # snap to the control's step so the stored value is the one the slider shows
            return round(round((number - spec.minimum) / spec.step) * spec.step + spec.minimum, 4)
        if spec.control == "choice" and spec.choices and isinstance(spec.choices[0], int):
            try:
                return int(round(float(value)))
            except (TypeError, ValueError):
                return value
        return value


__all__ = ["SPECS", "GROUPS", "MODEL_SIZES", "SettingSpec", "SettingsBook"]
