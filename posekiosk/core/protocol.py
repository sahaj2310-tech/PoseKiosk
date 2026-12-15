"""Engine ↔ app message protocol (docs/ARCHITECTURE.md section 10).

One duplex, authenticated local pipe (``multiprocessing.connection``). Every message is::

    4 bytes   little-endian length N of the JSON header
    N bytes   UTF-8 JSON header: {"type": str, ...fields..., "arrays": [{"name", "dtype", "shape", "offset", "nbytes"}]}
    payload   raw little-endian array bytes, concatenated in the order of "arrays"

JSON carries the small structured part, arrays carry per-frame numeric data without text conversion. The format is
language-neutral so that content written by another team (or in another language) can consume the engine directly.
Every message type may carry arrays: frames carry landmarks, a command may carry an image (``pose_from_image``).

This module defines the codec and the catalogue of message types and field names. Field names are a contract.
"""
from __future__ import annotations

import json
import struct
from typing import Any

import numpy as np

#: Sent in ``hello`` as ``protocol``; the app logs a difference from its own (posekiosk.app.state, admin Diagnostics).
#: Raised when a field changes type or meaning (an added key does not raise it):
#: 1 - first version; 2 (2026-11-15, scoring v2) - ``start_exercise`` answers ``legs`` as the leg plan rows (a list; it
#: was the leg count, now ``leg_count``; docs/APP_CONTRACT.md 7.F); 3 (2026-11-15, NPU) - ``devices`` (status and
#: ``hello.pose``) names the pose network's device ``pose`` (it was ``landmarks``), may name ``crop`` and ``standby``,
#: and always carries ``degraded``; added with it: ``npu`` (status and ``hello.pose``), the ``engine_degraded`` event,
#: ``ms.landmarks`` / ``ms.detect`` (docs/APP_CONTRACT.md 7.E).
PROTOCOL_VERSION = 3
_LEN = struct.Struct("<I")

#: Largest app -> engine message the engine accepts (bytes, header and arrays together). The pipe itself has no limit;
#: this one protects the engine's memory and keeps a command from occupying the pipe for long. The largest legitimate
#: command, a ``pose_from_image`` photo of ``MAX_IMAGE_SIDE`` x ``MAX_IMAGE_SIDE`` RGB pixels, is about a third of it.
MAX_COMMAND_BYTES = 32 * 1024 * 1024
#: Longest side in pixels of an image a command may carry (``pose_from_image``); larger photos are scaled down first.
MAX_IMAGE_SIDE = 1920

# --------------------------------------------------------------------------------------------------------------- types
# engine → app
MSG_HELLO = "hello"  # once after connect: protocol, versions, frame ring, camera, landmark / segment names, library ids
MSG_FRAME = "frame"  # every processed camera frame: people + live exercise state (see FRAME_FIELDS)
MSG_EVENT = "event"  # discrete happenings: {"kind", "slot", "t_ns", "data"}
MSG_STATUS = "status"  # about once a second: rates, per-stage milliseconds, devices, camera health
MSG_REPLY = "reply"  # answer to a command: {"id", "ok", "data" | "error"}
MSG_LOG = "log"  # {"level", "source", "message"}
# app → engine
MSG_COMMAND = "command"  # {"id", "cmd", "args"}

ENGINE_TO_APP = (MSG_HELLO, MSG_FRAME, MSG_EVENT, MSG_STATUS, MSG_REPLY, MSG_LOG)

# Commands (the "cmd" field of a command message) and their arguments.
COMMANDS: dict[str, str] = {
    "ping": "{} -> {'t_ns'}",
    "shutdown": "{'restart': bool} -> {}",
    "set_mode": "{'mode': 'idle'|'attract'|'menu'|'calibrate'|'play'|'studio', 'screen': str?} -> {}",
    "start_exercise": "{'slot': int, 'exercise_id': str | 'exercise': exercise-file dict, 'options': {'adapt_range': "
                      "bool, 'difficulty_scale': float, 'repetitions': int, 'hold_scale': float}} -> {'exercise_id', "
                      "'legs': [{'kind', 'side', 'start', 'goal', 'seconds', 'returning', 'facing_deg', "
                      "'facing_range_deg'}], 'leg_count', 'reps', 'adapt_range', 'tolerance_scale', 'hold_scale', "
                      "'seconds', 'facing_deg', 'facing_range_deg', 'sides_distinguishable'}   difficulty_scale "
                      "multiplies the scoring.difficulty_scale setting; adapt_range=false switches range adaptation "
                      "off for this exercise (e.g. a duel); repetitions (1..20) and hold_scale (a course item's "
                      "shortening; multiplies scoring.hold_scale, ignored when content.hold_seconds_override is set) "
                      "change one run without recompiling; seconds = nominal length after them (legs[].seconds: per "
                      "leg, holds scaled); legs[].facing_deg = the facing planned for the leg (its own when the plan "
                      "turns the visitor between the sides, else the exercise's): a change from one leg to the next "
                      "is a planned turn; 'legs' was the count until 2026-11-15 (now 'leg_count')",
    "stop_exercise": "{'slot': int | None} -> {'summary': dict | None}",
    "start_identify": "{'slot': int, 'candidates': [exercise_id or 'exercise_id#key']} -> {}",
    "stop_identify": "{'slot': int | None} -> {}",
    "set_players": "{'count': 1|2} -> {}   how many participants the current mode wants",
    "release_players": "{} -> {}   forget who is engaged (back to attract)",
    "engage": "{'track_id': int} -> {'ok': bool}   make a person a player without the join gesture (touch / admin)",
    "calibrate_camera": "{'action': 'start'|'apply'|'cancel'|'reset', 'known_height_m': float?, 'known_hfov_deg': "
                        "float?, 'known_stature_m': float?} -> {'camera': dict, 'diagnostics': dict, 'applied': "
                        "bool}   while collecting (start .. apply / cancel) the engine sends 'calibration_progress' events "
                        "(EVENT_FIELDS); apply answers in its reply (no 'calibration_done' event follows) and stores "
                        "and uses the camera only when the estimate succeeded (applied=false: diagnostics.success is "
                        "false, the engine keeps its camera); reset -> {'camera': dict}",
    "set_camera": "{'device': 'auto'|index|name part?, 'mode': label or 'WxH[@FPS][:FOURCC]'?, 'rotation_deg': "
                  "0|90|180|270?, 'controls': {name: value | [value, auto]}?, 'persist': bool = true} -> "
                  "{'camera': dict, 'camera_status': dict (devices, modes, ...), 'calibration_note': str}",
    "set_zone": "{'x_min','x_max','z_min','z_max' in metres} -> {}",
    "reload_library": "{} -> {'exercises': [id]}",
    "capture_pose": "{'slot': int?, 'seconds': float = 1} -> {'pose': exercise-file pose spec, 'residual': float, "
                    "'quality': 0..1, 'warnings': [{'code', 'ko', 'en'}], 'frames': int, 'track_id': int}   studio: "
                    "fit the mannequin to the person (answered when the capture window has passed)",
    "pose_from_image": "{'mirror': bool = false} + array 'image' uint8[H, W, 3] RGB, longest side <= MAX_IMAGE_SIDE -> "
                       "{'pose': pose spec | None, 'residual': float | None, 'quality': 0..1, 'warnings': [{'code', "
                       "'ko', 'en'}], 'people': int, 'box': [x0, y0, x1, y1] | None, 'ms': float}   studio 'import "
                       "from a photo': the largest, most central person; codes no_person, several_people, cut_off, "
                       "low_confidence, not_upright; mirror=true for a mirrored selfie; the image is never stored",
    "preview_exercise": "{'exercise': exercise-file dict} -> {'compiled': {'id', 'facing_deg', 'facing_range_deg', "
                        "'legs' (as start_exercise's, authored seconds), 'poses', 'repetitions', 'pass_score', "
                        "'sides_distinguishable'}, 'warnings': [{code, ko, en, key, start, goal}], 'view', 'camera'}   "
                        "studio: compile without saving",
    "set_config": "{'path': 'dotted.key', 'value': any, 'persist': bool = false} | {'reload': true} -> {'changed': "
                  "[key]}   tell the engine about a setting the app changed (or re-read config.json)",
    "get_status": "{} -> status fields",
    "record": "{'action': 'start'|'stop'|'status', 'frames': bool = false, 'frame_every': int = 15, 'max_seconds': "
              "float = 300, 'note': str?} -> {'path': str, 'recording': summary}   admin-enabled test recording; "
              "frames=true also stores camera frames (privacy warning first); ends itself at its limits with a "
              "'recording_stopped' event",
}

# Event kinds (the "kind" field of an event message).
EVENTS: tuple[str, ...] = (
    "person_entered", "person_left", "player_joined", "player_left", "join_gesture",
    "leg_complete", "leg_timeout", "side_change", "rep_complete", "exercise_complete",
    "cannot_see", "can_see", "identify_result",
    "calibration_progress", "calibration_done",
    "camera_lost", "camera_restored", "model_changed", "engine_degraded", "recording_stopped",
)

#: The ``data`` of event kinds whose fields are fixed here (the others are described where they are raised).
EVENT_FIELDS: dict[str, str] = {
    "calibration_progress": "{samples, needed, persons, size_ratio, target_ratio, lateral_span, depth_bins, ready}: "
                            "about twice a second while calibrate_camera collects, and when a sample is accepted. "
                            "samples = stored samples of upright, still people (one per person, apparent-size bin and "
                            "lateral bin), needed = samples required; persons = distinct people among them; size_ratio "
                            "= largest / smallest apparent size of one person (scale-free proxy of the depth spread), "
                            "target_ratio = the size_ratio required; lateral_span = horizontal spread of the foot "
                            "points / image width; depth_bins = distinct apparent-size bins; ready = samples >= needed "
                            "and size_ratio >= target_ratio (posekiosk.geometry.calibration.CalibrationAccumulator."
                            "progress)",
    "calibration_done": "reserved: {camera, diagnostics} - not sent by the engine, which answers apply in its reply",
    "engine_degraded": "{reason: 'npu_lost', detail, where, devices, losses_24h, max_losses_per_day, restart_when_idle, "
                       "quarantined_from_next_start}: once per NPU loss; the frame is served by the GPU standby, and "
                       "with restart_when_idle the engine exits with code 10 after 10 s idle in attract "
                       "(docs/APP_CONTRACT.md 7.E)",
}

# Fields of a "frame" message. Per-person arrays are stacked over P people in the order of header["people"];
# per-runner arrays over R active runners in the order of header["runners"].
FRAME_FIELDS: dict[str, str] = {
    "frame_id": "int, also the id of the pixels in the frame ring",
    "t_capture_ns": "int, monotonic clock, when the camera frame arrived",
    "t_done_ns": "int, when processing finished",
    "warmup": "bool, present (true) only on frames captured before the engine had prepared the models for the frame "
              "size (start-up self-test): their latency is not the kiosk's; the latency KPI leaves them out",
    "mode": "engine mode",
    "people": "[{track_id, slot, engaged, in_zone, quality, heading, root_w[3], stature_m, bbox[4], join, hand_cursor: "
              "{x, y, active}, body_evidence}]   confirmed tracks only (past the tracker's admission gate: a body of "
              "plausible size, landmarks and a floor position in consecutive frames, posekiosk.engine.tracker); "
              "hand_cursor: 0..1 in a shoulder-anchored reach box, mirrored; active only "
              "for a raised hand (a wrist above the shoulder line plus 0.6 shoulder widths to start pointing, 0.95 to "
              "keep pointing; a hand that has just joined must come down once first)",
    "runners": "[{slot, exercise_id, leg, leg_count, kind, side, phase, score, achievement, compliance, coverage, can_see, "
               "hold_s, hold_need_s, reps, reps_total, heading, facing_ok, done, "
               "cues:[{key, element, dir[3], deg, priority}], facing_target, turning, hold_rate, view_limited, "
               "leg_time_s, leg_timeout_s}] (RunnerState.to_fields; docs/APP_CONTRACT.md 7.F)",
    "arrays.xy": "float32[P, NUM_LANDMARKS, 2] landmark pixels (unmirrored image), as used for scoring",
    "arrays.conf": "float32[P, NUM_LANDMARKS]",
    "arrays.xy_s": "float32[P, NUM_LANDMARKS, 2] One-Euro smoothed landmarks for display",
    "arrays.vxy": "float32[P, NUM_LANDMARKS, 2] landmark velocity in px/s; draw at xy_s + vxy * (t_present - t_capture)",
    "arrays.ghost_xy": "float32[R, NUM_LANDMARKS, 2] personalised goal pose at the fitted heading",
    "arrays.ghost_depth": "float32[R, NUM_LANDMARKS]",
    "arrays.seg_closeness": "float32[R, NUM_SEGMENTS]",
    "arrays.seg_active": "uint8[R, NUM_SEGMENTS]",
    "arrays.seg_z": "float32[R, NUM_SEGMENTS]",
}

STATUS_FIELDS: dict[str, str] = {
    "fps_camera": "frames per second delivered by the camera",
    "fps_pipeline": "distinct camera frames fully processed per second",
    "ms": "{pose, runners, publish, total, landmarks, detect} median milliseconds over the last frames (pose = the "
          "tracker update; landmarks / detect = the network calls inside it, detect over detection frames only)",
    "ms_p95_total": "95th percentile of frame-arrival to publish, milliseconds",
    "dropped": "camera frames skipped because a newer one arrived",
    "devices": "what runs each stage for camera frames: {'detector': 'NPU' | 'GPU (fused)' | 'GPU' | 'CPU', 'pose': ..., "
               "'crop': device of the NPU's crop graph, 'standby': warm fallback (both only while a stage runs on the "
               "NPU), 'degraded': [reasons: 'npu_lost: ...', 'npu_quarantined: ...', 'npu_quarantine_over: ...', "
               "'npu_selftest_failed: <stage>', 'npu_crop_unavailable: <stage>']}",
    "npu": "{state: active | lost | quarantined | unused, watchdog_ms, inferences, timeouts, wait_ms_p50, wait_ms_p99, "
           "lost: {t_unix, reason, where, timeout} | null, graveyard, losses_24h, max_losses_per_day, quarantined, "
           "restart_pending} (posekiosk.engine.pipeline.Engine.npu_fields)",
    "camera": "{'ok': bool, 'device': str, 'mode': str, 'exposure_locked': bool, 'exposure_lock': {wanted, state, "
              "reason}, 'controls': {name: {value, auto} | {error}}, ...} (posekiosk.perception.capture.CameraSource."
              "describe)",
    "people": "count in view / in zone / engaged",
    "memory_mb": "resident set of the engine process",
}


# --------------------------------------------------------------------------------------------------------------- codec
def encode(msg_type: str, fields: dict[str, Any] | None = None, arrays: dict[str, np.ndarray] | None = None) -> bytes:
    """Serialise one message."""
    header: dict[str, Any] = {"type": msg_type}
    if fields:
        header.update(fields)
    chunks: list[bytes] = []
    table: list[dict[str, Any]] = []
    offset = 0
    for name, arr in (arrays or {}).items():
        a = np.ascontiguousarray(arr)
        if a.dtype.byteorder == ">":
            a = a.astype(a.dtype.newbyteorder("<"))
        raw = a.tobytes()
        table.append({"name": name, "dtype": a.dtype.str, "shape": list(a.shape), "offset": offset, "nbytes": len(raw)})
        chunks.append(raw)
        offset += len(raw)
    header["arrays"] = table
    head = json.dumps(header, separators=(",", ":"), ensure_ascii=False, allow_nan=False, default=_json_default).encode("utf-8")
    return b"".join((_LEN.pack(len(head)), head, *chunks))


def decode(data: bytes | bytearray | memoryview) -> tuple[str, dict[str, Any], dict[str, np.ndarray]]:
    """Parse one message into ``(type, fields, arrays)``. Arrays are read-only views into ``data``."""
    view = memoryview(data)
    if len(view) < _LEN.size:
        raise ValueError("message too short")
    (n,) = _LEN.unpack_from(view, 0)
    start = _LEN.size
    if start + n > len(view):
        raise ValueError("truncated message header")
    header = json.loads(bytes(view[start : start + n]).decode("utf-8"))
    payload = view[start + n :]
    arrays: dict[str, np.ndarray] = {}
    for entry in header.pop("arrays", []):
        off, nbytes = int(entry["offset"]), int(entry["nbytes"])
        if off < 0 or off + nbytes > len(payload):
            raise ValueError(f"array {entry.get('name')!r} lies outside the payload")
        dtype = np.dtype(entry["dtype"])
        if dtype.hasobject:
            raise ValueError("object arrays are not allowed")
        shape = tuple(int(s) for s in entry["shape"])
        if int(np.prod(shape, dtype=np.int64)) * dtype.itemsize != nbytes:
            raise ValueError(f"array {entry.get('name')!r} has inconsistent shape and size")
        arrays[str(entry["name"])] = np.frombuffer(payload[off : off + nbytes], dtype=dtype).reshape(shape)
    msg_type = str(header.pop("type"))
    return msg_type, header, arrays


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"not JSON serialisable: {type(value).__name__}")


def command(cmd: str, args: dict[str, Any] | None = None, msg_id: int = 0,
            arrays: dict[str, np.ndarray] | None = None) -> bytes:
    """Build an app → engine command message, optionally carrying arrays (e.g. the ``image`` of ``pose_from_image``).

    Raises ``ValueError`` for an unknown command or a message larger than :data:`MAX_COMMAND_BYTES`.
    """
    if cmd not in COMMANDS:
        raise ValueError(f"unknown command {cmd!r}")
    blob = encode(MSG_COMMAND, {"id": int(msg_id), "cmd": cmd, "args": args or {}}, arrays)
    if len(blob) > MAX_COMMAND_BYTES:
        raise ValueError(f"command {cmd!r} is {len(blob)} bytes; the engine accepts at most {MAX_COMMAND_BYTES}")
    return blob


def reply(msg_id: int, ok: bool = True, data: dict[str, Any] | None = None, error: str | None = None) -> bytes:
    """Build an engine → app reply to the command with the same id."""
    fields: dict[str, Any] = {"id": int(msg_id), "ok": bool(ok)}
    if data is not None:
        fields["data"] = data
    if error is not None:
        fields["error"] = str(error)
    return encode(MSG_REPLY, fields)


def leg_plan_rows(compiled: Any, hold_scale: float = 1.0) -> list[dict[str, Any]]:
    """The cycle of a compiled exercise (``posekiosk.core.types.CompiledExercise``) as plain rows for the app - the
    ``legs`` of the ``start_exercise`` reply and of ``preview_exercise``'s ``compiled`` (docs/APP_CONTRACT.md 7.F).

    Per leg: ``kind``, ``side``, ``start`` and ``goal`` keys, nominal ``seconds`` (a hold's times ``hold_scale``),
    ``returning`` and the facing planned for it in degrees, ``facing_deg`` and ``facing_range_deg`` [lo, hi] - the leg's
    own where the plan turns the visitor between the sides (``LegPlan.facing``), else the exercise's. A change of
    ``facing_deg`` from one leg to the next is a planned turn. Shared by the engine and the app's simulators, so that
    both answer alike.
    """
    import math

    rows = []
    for p in compiled.cycle:
        facing = compiled.facing if p.facing is None else p.facing
        span = compiled.facing_range if p.facing_range is None else p.facing_range
        rows.append({
            "kind": p.kind, "side": p.side, "start": p.start, "goal": p.goal,
            "seconds": round(max(float(p.seconds), 0.0) * (hold_scale if p.kind == "hold" else 1.0), 3),
            "returning": bool(p.returning), "facing_deg": round(math.degrees(float(facing)), 1),
            "facing_range_deg": [round(math.degrees(float(v)), 1) for v in span],
        })
    return rows


def exercise_plan_fields(compiled: Any, hold_scale: float = 1.0) -> dict[str, Any]:
    """The plan fields of a ``start_exercise`` reply: ``legs`` (:func:`leg_plan_rows`), ``leg_count``, ``reps``,
    ``hold_scale``, ``seconds`` (the nominal length of the whole exercise), ``facing_deg``, ``facing_range_deg`` and
    ``sides_distinguishable``."""
    import math

    seconds = float(sum(max(float(p.seconds), 0.0) * (hold_scale if p.kind == "hold" else 1.0) for p in compiled.cycle))
    return {
        "legs": leg_plan_rows(compiled, hold_scale), "leg_count": len(compiled.cycle),
        "reps": int(compiled.repetitions), "hold_scale": float(hold_scale),
        "seconds": round(seconds * max(int(compiled.repetitions), 0), 2),
        "facing_deg": round(math.degrees(float(compiled.facing)), 1),
        "facing_range_deg": [round(math.degrees(float(v)), 1) for v in compiled.facing_range],
        "sides_distinguishable": bool(getattr(compiled, "sides_distinguishable", True)),
    }


__all__ = [
    "PROTOCOL_VERSION", "MSG_HELLO", "MSG_FRAME", "MSG_EVENT", "MSG_STATUS", "MSG_REPLY", "MSG_LOG", "MSG_COMMAND",
    "ENGINE_TO_APP", "COMMANDS", "EVENTS", "EVENT_FIELDS", "FRAME_FIELDS", "STATUS_FIELDS", "MAX_COMMAND_BYTES",
    "MAX_IMAGE_SIDE", "encode", "decode", "command", "reply", "leg_plan_rows", "exercise_plan_fields",
]
