"""The simulator's answers to the Pose Studio's engine commands (docs/APP_CONTRACT.md section 7).

``posekiosk.app.sim.SimulatedEngine`` routes these commands here, so the studio can be developed and tested without the
engine and without a camera, through exactly the protocol the engine speaks:

* ``preview_exercise {exercise}`` - compiles with :func:`posekiosk.posekit.compiler.compile_report` against the simulated
  camera and replies in the engine's layout (:func:`posekiosk.app.studio.report.preview_reply`);
* ``start_exercise {slot, exercise}`` - the studio's "try it": compiles the unsaved exercise and runs the real
  ``ExerciseRunner`` on the simulated visitor in that slot, who follows it like a careful visitor;
* ``capture_pose {slot?, seconds}`` - answers after the capture window (virtual time) with the pose of the person,
  fitted from their (noisy) metric landmarks by :func:`posekiosk.kinematics.fit.fit_pose_to_landmarks` like the engine;
* ``engage {track_id}`` - makes a person in view a player without the join gesture.

``run_studio`` scripts the ``studio`` scenario: one administrator stands in front of the camera, already engaged, and
slowly demonstrates a few poses (so "capture my pose" has something to capture) until a try-it runner takes over.

This module is a simulator plug-in: it works on the simulator's own objects (visitors, runner start, event queue).
"""
from __future__ import annotations

import logging
import math
from collections.abc import Callable
from typing import Any

import numpy as np

from ...core import protocol
from ...core.rot import qslerp
from ...kinematics.anatomy import pose_from_spec, spec_from_pose

_log = logging.getLogger(__name__)

#: Commands the simulator hands to this module (``start_exercise`` only with an inline ``exercise``).
COMMANDS: tuple[str, ...] = ("preview_exercise", "capture_pose", "engage")
#: Poses the scripted administrator of the ``studio`` scenario holds in turn (keys of ``sim.POSE_SPECS``).
DEMO_POSES: tuple[str, ...] = ("neutral", "t_pose", "side_left", "arms_up", "star", "l_up")
DEMO_HOLD_S = 6.0
CAPTURE_NOISE_M = 0.012


def handles(cmd: str, args: dict[str, Any]) -> bool:
    """True when the simulator should route this command here."""
    return cmd in COMMANDS or (cmd == "start_exercise" and isinstance(args.get("exercise"), dict))


def handle(sim: Any, msg_id: int, cmd: str, args: dict[str, Any]) -> list[bytes]:
    """Answer one command; returns the encoded replies to send now (none for a capture, which answers later)."""
    try:
        if cmd == "preview_exercise":
            return [protocol.reply(msg_id, True, preview(sim, args))]
        if cmd == "start_exercise":
            return [protocol.reply(msg_id, True, start_inline(sim, args))]
        if cmd == "engage":
            return [protocol.reply(msg_id, True, engage(sim, args))]
        if cmd == "capture_pose":
            return capture(sim, msg_id, args)
    except (KeyError, ValueError, TypeError, RuntimeError) as exc:
        return [protocol.reply(msg_id, False, error=str(exc)[:300])]
    except Exception as exc:  # noqa: BLE001 - a bad command must never stop the simulator
        _log.exception("simulated %s failed", cmd)
        return [protocol.reply(msg_id, False, error=str(exc)[:300])]
    return [protocol.reply(msg_id, False, error=f"command {cmd!r} is not supported by the simulator")]


# ---------------------------------------------------------------------------------------------------- commands
def preview(sim: Any, args: dict[str, Any]) -> dict[str, Any]:
    from ...posekit.compiler import compile_report
    from .report import preview_reply

    exercise = args.get("exercise")
    if not isinstance(exercise, dict):
        raise ValueError("preview_exercise needs an 'exercise' document")
    return preview_reply(compile_report(exercise, sim.camera))


def start_inline(sim: Any, args: dict[str, Any]) -> dict[str, Any]:
    from ...posekit.compiler import compile_exercise
    from .. import sim as simmod

    slot = int(args.get("slot", 0))
    v = sim._player(slot)
    if v is None:
        raise ValueError(f"no player in slot {slot}")
    compiled = compile_exercise(args["exercise"], sim.camera)
    ns = f"studio:{compiled.id}:"
    for key, cp in compiled.poses.items():
        simmod.POSE_SPECS[ns + key] = spec_from_pose(cp.pose)
    cycle = [(lp.kind, ns + lp.start, ns + lp.goal, float(lp.seconds), lp.side, bool(lp.returning))
             for lp in compiled.cycle]
    ex = simmod.SimExercise(compiled.id, dict(compiled.name), dict(compiled.about), compiled.category, (),
                            tuple(ns + k for k in compiled.poses), cycle, int(compiled.repetitions), compiled)
    v.posing = False
    sim._start_runner(v, ex)
    # The same plan fields as the engine's reply (legs with their planned facings, leg_count, ...; APP_CONTRACT 7.F).
    return {"exercise_id": compiled.id, **protocol.exercise_plan_fields(compiled)}


def engage(sim: Any, args: dict[str, Any]) -> dict[str, Any]:
    tid = int(args["track_id"])
    v = next((p for p in sim.visitors if p.track_id == tid and p.seen and not p.gone), None)
    if v is None:
        return {"ok": False}
    if v.engaged:
        return {"ok": True, "slot": v.slot}
    taken = {p.slot for p in sim.visitors if p.engaged}
    free = [s for s in range(2) if s not in taken]
    if not free:
        return {"ok": False}
    v.slot, v.engaged = free[0], True
    sim._pending_events.append(("player_joined", v.slot, {"track_id": tid, "stature_m": round(v.stature, 3)}))
    return {"ok": True, "slot": v.slot}


def _subject(sim: Any, slot: Any) -> Any:
    if slot is not None:
        v = sim._player(int(slot))
        if v is not None:
            return v
    seen = [v for v in sim.visitors if v.seen and not v.gone]
    if not seen:
        return None
    engaged = [v for v in seen if v.engaged]
    pool = engaged or seen
    return min(pool, key=lambda v: abs(float(v.root[0])) + 0.3 * abs(float(v.root[2]) + 2.5))


def capture(sim: Any, msg_id: int, args: dict[str, Any]) -> list[bytes]:
    seconds = float(args.get("seconds", 1.0) or 1.0)
    v = _subject(sim, args.get("slot"))
    if v is None:
        return [protocol.reply(msg_id, False, error="nobody in view")]
    due = sim.t + max(0.2, seconds)
    frames = max(1, int(round(seconds * sim.opt.fps)))

    def finish() -> list[bytes]:
        from ...kinematics.fit import fit_pose_to_landmarks

        if v not in sim.visitors or not v.seen or v.gone:
            return [protocol.reply(msg_id, False, error="the person left the camera view")]
        pts = np.asarray(v.lm_b, dtype=np.float64).copy()
        pts += sim.rng.normal(0.0, CAPTURE_NOISE_M, size=pts.shape)
        pose, residual = fit_pose_to_landmarks(pts.astype(np.float32), None, None)
        return [protocol.reply(msg_id, True, {"pose": spec_from_pose(pose), "residual": round(float(residual), 4),
                                              "frames": frames, "track_id": v.track_id})]

    defer(sim, due, finish)
    return []


def defer(sim: Any, due_t: float, make: Callable[[], list[bytes]]) -> None:
    """Send what ``make`` returns once the simulator's virtual clock reaches ``due_t``."""
    sim.deferred.append((float(due_t), make))


# ---------------------------------------------------------------------------------------------------- scenario
def run_studio(director: Any, t: float) -> None:
    """``studio`` scenario: an engaged administrator in front of the camera demonstrating poses (see the docstring)."""
    from .. import sim as simmod

    sim = director.sim
    if director.stage == "init":
        v = sim.spawn(0.0, -2.45, engaged_slot=0, stature=1.72)
        director.actors.append(v)
        director.go("demo", t)
    v = director.actors[0] if director.actors else None
    if v is None or v.gone:
        return
    if v.runner is not None:
        v.posing = False
        director.stage_t = t  # the demonstration resumes from the start when the try-it run ends
        return
    k = int(max(0.0, t - director.stage_t) // DEMO_HOLD_S) % len(DEMO_POSES)
    target = pose_from_spec(simmod.POSE_SPECS[DEMO_POSES[k]]).quat
    blend = 1.0 - math.exp(-2.2 * sim.dt)
    v.exercise_q = np.asarray(qslerp(v.exercise_q, target, np.float32(blend)), dtype=np.float32)
    v.posing = True


__all__ = ["COMMANDS", "DEMO_POSES", "handles", "handle", "preview", "start_inline", "engage", "capture", "defer",
           "run_studio"]
