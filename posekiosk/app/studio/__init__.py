"""Pose Studio: the administrator's mannequin editor for new exercises (docs/UI_DESIGN.md section 8).

An administrator with no animation training creates an exercise - any number of key poses, moves and holds,
repetitions, sides - by dragging a mannequin, capturing their own pose from the camera, and checking the compile
report (recommended facing, what the camera will see, warnings), then tries it live and saves it to the user library
with version history. There is no dataset: the saved file is compiled into a scoring program (ARCHITECTURE 9.1).

Layout of the package (APP_CONTRACT section 7):

* pure Python, tested without Qt: :mod:`.document` (the exercise being edited: key poses, beats, scoring, undo/redo
  with gesture merging, dirty state, conversion to/from :class:`posekiosk.posekit.schema.Exercise`), :mod:`.manipulate`
  (direct manipulation over :mod:`posekiosk.kinematics.ik`: drags, pins, limits, mirror, snap, angles), :mod:`.player`
  (timeline preview), :mod:`.report` (compile report model), :mod:`.library` (open / duplicate / save),
  :mod:`.presets` (starting poses and templates), :mod:`.simsupport` (the simulator's answers to the studio commands);
* Qt: :mod:`.controller` (``StudioController``, registered as the QML singleton ``Studio`` of ``Posekiosk.Native``);
* QML under ``qml/`` (``StudioRoot.qml`` and its parts), loaded by ``posekiosk/app/qml/screens/StudioScreen.qml``;
* catalogues ``i18n/ko.json`` and ``i18n/en.json`` (keys ``studio.*``).

QML API for other packages (the admin library page): ``Studio.open(id)`` opens an exercise of the library (the user's
version first) and switches to the studio; ``Studio.open("")`` switches to the studio with the start sheet (new from
a template, or open); ``Studio.newExercise(template)`` starts a new one (``hold`` | ``sides`` | ``repeat``),
``Studio.duplicateExercise(id)`` opens an unsaved copy. ``register`` stores the controller as ``ctx.studio``
(APP_CONTRACT 7.1). While the author tries the exercise, captures a pose or watches the preview - no mouse input -
the studio keeps the administrator area awake through ``ctx.admin.touch()``.

Engine commands used (APP_CONTRACT 7): ``preview_exercise {exercise}`` ~300 ms after every edit (compiled locally
against the nominal camera when no engine answers), ``capture_pose {slot?, seconds: 1}``, ``engage {track_id}``,
``start_exercise {slot: 0, exercise}`` / ``stop_exercise {slot: 0}`` and ``reload_library`` after a save.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

_log = logging.getLogger(__name__)

PACKAGE_DIR = Path(__file__).resolve().parent
QML_DIR = PACKAGE_DIR / "qml"
I18N_DIR = PACKAGE_DIR / "i18n"

#: The controller of the running application (one per process), for tests and tools.
controller: Any = None


def register(ctx: Any) -> None:
    """Create the ``Studio`` singleton and merge the studio's catalogues (called by ``application.register_extensions``)."""
    global controller
    from PySide6.QtQml import qmlRegisterSingletonInstance

    from .controller import StudioController

    i18n = getattr(ctx, "i18n", None)
    if i18n is not None and hasattr(i18n, "catalogues"):
        i18n.catalogues.add_directory(I18N_DIR)
    controller = StudioController(ctx)
    qmlRegisterSingletonInstance(StudioController, "Posekiosk.Native", 1, 0, "Studio", controller)
    try:
        ctx.studio = controller  # APP_CONTRACT 7.1: packages find each other on the context
    except AttributeError:  # a context that does not take attributes (tests)
        pass
    app = getattr(ctx, "app", None)
    if app is not None and hasattr(app, "aboutToQuit"):
        app.aboutToQuit.connect(controller.shutdown)
    _log.debug("Pose Studio registered")


__all__ = ["register", "controller", "PACKAGE_DIR", "QML_DIR", "I18N_DIR"]
