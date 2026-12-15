"""Pose kit: authored exercise files (``posekiosk.exercise/1``) and their compilation into scoring programs.

* :mod:`posekiosk.posekit.schema` - the file format as dataclasses, strict bilingual validation, canonical document form;
* :mod:`posekiosk.posekit.io` - canonical file text, load / save, content hash, library discovery, version history;
* :mod:`posekiosk.posekit.compiler` - ``compile_exercise(exercise, camera) -> CompiledExercise`` (docs/ARCHITECTURE.md 9.1);
* :mod:`posekiosk.posekit.viewplan` - recommended facing(s), acceptable ranges, the predicted runtime coverage over a
  population of visitors, and the distinguishability checks (from the start pose, and left from right) (9.1 steps 5-6).

Typical use::

    from posekiosk.posekit import load_exercise, compile_exercise
    compiled = compile_exercise(load_exercise(path), camera)      # camera=None: nominal kiosk camera
"""
from __future__ import annotations

from .compiler import CompileParams, CompileReport, CompileWarning, compile_exercise, compile_report, nominal_camera
from .io import (
    discover_library,
    dumps_exercise,
    exercise_from_dict,
    list_versions,
    load_exercise,
    loads_exercise,
    restore_version,
    save_exercise,
    source_hash,
)
from .schema import Exercise, ExerciseValidationError, ValidationIssue, parse_exercise, validate_exercise
from .viewplan import ViewParams, ViewPlan

__all__ = [
    "CompileParams", "CompileReport", "CompileWarning", "compile_exercise", "compile_report", "nominal_camera",
    "discover_library", "dumps_exercise", "exercise_from_dict", "list_versions", "load_exercise", "loads_exercise",
    "restore_version", "save_exercise", "source_hash", "Exercise", "ExerciseValidationError", "ValidationIssue",
    "parse_exercise", "validate_exercise", "ViewParams", "ViewPlan",
]
