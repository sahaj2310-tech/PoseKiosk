"""The mannequin fitted to a person, for the Pose Studio: "capture my pose" (camera) and "import from a photo".

Both studio commands answer with the same fields (posekiosk.core.protocol.COMMANDS ``capture_pose`` / ``pose_from_image``):

* ``pose`` - the exercise-file pose spec of the fitted canonical skeleton (``posekiosk.kinematics.anatomy.spec_from_pose``);
* ``residual`` - weighted RMS distance in metres between the fitted and the measured landmarks (the studio calls a
  capture good below 0.035 and poor above 0.07);
* ``quality`` 0..1 - how far the pose can be trusted: the mean confidence of the main body landmarks (head, shoulders,
  elbows, wrists, hips, knees, ankles) times a fit factor on the studio's own scale - 1 up to a residual of 3.5 cm
  ("good"), 0.5 at 7 cm (where the studio starts to call a capture "poor"), then falling as 1 / residual^2. Fits to
  BlazePose's world landmarks are seldom better than 3 cm: on the 26 deck stills the residual ran from 0.023 to 0.14 m
  (mean 0.067), highest for a head tilted far back and for hands hidden behind the body;
* ``warnings`` - ``[{code, ko, en}]`` in plain words, Korean first: ``no_person``, ``several_people``, ``cut_off``
  (body parts outside the picture), ``low_confidence``, ``not_upright``.

The fit works on BlazePose's world landmarks (metres, hip-centred) turned into the canonical body frame with the
person's heading removed (:func:`canonical_world`), exactly as for a capture. :func:`pose_from_image` runs the person
detector and the landmark model on a still RGB image with the engine's already-loaded models
(``posekiosk.perception.still``). The image is only read: it is never stored, logged or kept after the call.
"""
from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from ..core.skeleton_def import BASE_LANDMARK_NAMES, LANDMARK_INDEX, NUM_LANDMARKS
from ..perception.layouts import BLAZEPOSE_NAMES, BLAZEPOSE_TO_CANONICAL

log = logging.getLogger(__name__)

#: Landmarks whose confidence makes up ``quality`` (and decides ``low_confidence``).
CORE_LANDMARKS: tuple[str, ...] = (
    "nose", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_hip", "r_hip", "l_knee",
    "r_knee", "l_ankle", "r_ankle",
)
_CORE = np.array([LANDMARK_INDEX[n] for n in CORE_LANDMARKS], dtype=np.intp)
#: Residuals (metres) of the studio's verdicts (posekiosk.app.studio.controller): good below the first, poor above the
#: second.
GOOD_RESIDUAL_M = 0.035
POOR_RESIDUAL_M = 0.07
#: Body parts by BlazePose landmark (for "cut off" in plain words), Korean / English.
PARTS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "head": ("머리", "head", ("nose", "left_eye", "right_eye", "left_ear", "right_ear")),
    "trunk": ("몸통", "trunk", ("left_shoulder", "right_shoulder", "left_hip", "right_hip")),
    "arms": ("팔", "arms", ("left_elbow", "right_elbow")),
    "hands": ("손", "hands", ("left_wrist", "right_wrist", "left_index", "right_index")),
    "legs": ("다리", "legs", ("left_knee", "right_knee")),
    "feet": ("발", "feet", ("left_ankle", "right_ankle", "left_heel", "right_heel", "left_foot_index",
                            "right_foot_index")),
}
_PART_INDEX = {k: [BLAZEPOSE_NAMES.index(n) for n in names] for k, (_, _, names) in PARTS.items()}
#: Where the picture comes from, for the wording.
SOURCES = {"photo": ("사진", "photo"), "camera": ("카메라 화면", "camera picture")}
#: Warning texts, Korean and English (``{src}``: the picture; ``{n}``: people; ``{parts}``: body parts).
WARNINGS: dict[str, tuple[str, str]] = {
    "no_person": ("사진에서 사람을 찾지 못했어요. 몸 전체가 보이는 사진을 골라 주세요.",
                  "No person was found in the photo. Choose a photo that shows the whole body."),
    "several_people": ("사진에 {n}명이 있어요. 가장 크고 가운데에 있는 사람의 자세를 가져왔어요.",
                       "There are {n} people in the photo. The pose of the largest person nearest the centre was "
                       "used."),
    "cut_off": ("몸의 일부가 {src} 밖에 있어요({parts}). 그 부분은 짐작한 자세이니 직접 확인해 주세요.",
                "Part of the body is outside the {src} ({parts}). That part of the pose is a guess - please check "
                "it."),
    "low_confidence": ("몸의 일부가 잘 보이지 않아요(가려졌거나 흐릿해요). 가져온 자세를 확인해 주세요.",
                       "Some parts of the body are hard to make out (hidden or blurred). Please check the pose."),
    "not_upright": ("몸이 똑바로 서 있지 않거나 {src}이 돌아가 있어요. 방향을 확인해 주세요.",
                    "The person is not upright, or the {src} is turned on its side. Please check its orientation."),
}
#: Thresholds of the warnings.
LOW_CONF_MEAN = 0.6  #: mean confidence of the core landmarks in view below which ``low_confidence`` is raised ...
LOW_CONF_ANY = 0.3  #: ... or any one of them below this
TILT_MAX_DEG = 60.0  #: legs and trunk both further than this from vertical: ``not_upright``
EDGE_MARGIN = 0.01  #: landmarks this fraction of the picture size outside it count as cut off


def warning(code: str, source: str = "photo", **values: Any) -> dict[str, str]:
    """One warning ``{code, ko, en}`` in plain words."""
    ko, en = WARNINGS[code]
    src_ko, src_en = SOURCES.get(source, SOURCES["photo"])
    parts = values.pop("parts", ())
    fill_ko = dict(values, src=src_ko, parts=", ".join(PARTS[p][0] for p in parts))
    fill_en = dict(values, src=src_en, parts=", ".join(PARTS[p][1] for p in parts))
    return {"code": code, "ko": ko.format(**fill_ko), "en": en.format(**fill_en)}


def canonical_world(pl: Any, table: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """BlazePose world landmarks → canonical landmarks in the body frame, facing the camera removed.

    BlazePose world coordinates are metres, hip-centred, image-aligned: +x image right (the person's left when they face
    the camera), +y down, +z farther. Body frame: +X the person's left, +Y up, +Z the person's forward. The person's
    yaw (from the hip line) is removed so that a captured pose is stored facing forward. Returns ``(points
    float32[NUM_LANDMARKS, 3] with NaN where the model has no landmark, weights float32[NUM_LANDMARKS])``.
    """
    table = BLAZEPOSE_TO_CANONICAL if table is None else table
    pts = np.full((NUM_LANDMARKS, 3), np.nan, dtype=np.float32)
    w = np.zeros(NUM_LANDMARKS, dtype=np.float32)
    world = np.asarray(pl.world, dtype=np.float32)
    conf = np.asarray(pl.visibility, dtype=np.float32) * np.asarray(pl.presence, dtype=np.float32)
    for name, src in table.items():
        i = BASE_LANDMARK_NAMES.index(name)
        a, b = (src, src) if isinstance(src, int) else src
        p = 0.5 * (world[a] + world[b])
        pts[i] = (p[0], -p[1], -p[2])
        w[i] = min(conf[a], conf[b])
    li, ri = BASE_LANDMARK_NAMES.index("l_hip"), BASE_LANDMARK_NAMES.index("r_hip")
    hip = pts[li] - pts[ri]
    if np.all(np.isfinite(hip)) and float(np.hypot(hip[0], hip[2])) > 1e-3:
        yaw = math.atan2(float(hip[2]), float(hip[0]))  # angle of the hip line out of the +X axis, about +Y
        c, s = math.cos(yaw), math.sin(yaw)
        x, z = pts[:, 0].copy(), pts[:, 2].copy()
        pts[:, 0] = c * x + s * z
        pts[:, 2] = -s * x + c * z
    return pts, w


def cut_off_parts(xy: np.ndarray, width: int, height: int, margin: float = EDGE_MARGIN) -> list[str]:
    """Body parts with a BlazePose landmark (``float[33+, 2]`` image pixels) outside the picture, in ``PARTS`` order."""
    xy = np.asarray(xy, dtype=np.float64)
    mx, my = margin * width, margin * height
    out = []
    for part, idx in _PART_INDEX.items():
        p = xy[idx]
        if np.any(~np.isfinite(p)) or np.any((p[:, 0] < -mx) | (p[:, 0] > width + mx) | (p[:, 1] < -my)
                                             | (p[:, 1] > height + my)):
            out.append(part)
    return out


def tilts_deg(pts: np.ndarray, weights: np.ndarray) -> tuple[float | None, float | None]:
    """Angles in degrees from the vertical (+Y up in the body frame) of the legs - ankles to hips, or knees to hips when
    the ankles are not seen - and of the trunk (hips to shoulders); None where it cannot be measured."""
    def mid(a: str, b: str) -> np.ndarray | None:
        i, j = LANDMARK_INDEX[a], LANDMARK_INDEX[b]
        if min(float(weights[i]), float(weights[j])) < 0.3 or not np.isfinite(pts[[i, j]]).all():
            return None
        return 0.5 * (pts[i].astype(np.float64) + pts[j].astype(np.float64))

    def angle(axis: np.ndarray | None) -> float | None:
        if axis is None or float(np.linalg.norm(axis)) < 1e-6:
            return None
        return math.degrees(math.atan2(float(np.hypot(axis[0], axis[2])), float(axis[1])))

    hip = mid("l_hip", "r_hip")
    if hip is None:
        return None, None
    low = mid("l_ankle", "r_ankle")
    if low is None:
        low = mid("l_knee", "r_knee")
    shoulder = mid("l_shoulder", "r_shoulder")
    return (angle(None if low is None else hip - low), angle(None if shoulder is None else shoulder - hip))


def is_upright(pts: np.ndarray, weights: np.ndarray, max_deg: float = TILT_MAX_DEG) -> bool | None:
    """False when the legs and the trunk both lean more than ``max_deg`` (lying, upside down, or a picture turned on
    its side), True otherwise. One of the two may lean: a forward fold tips the trunk, a deep squat the thighs. None
    without the legs: the trunk alone cannot tell a forward fold from a picture turned on its side."""
    legs, trunk = tilts_deg(pts, weights)
    if legs is None:
        return None
    return not (legs > max_deg and (trunk is None or trunk > max_deg))


def assess(pts: np.ndarray, weights: np.ndarray, residual: float, *, xy: np.ndarray | None = None,
           image_size: tuple[int, int] | None = None, source: str = "photo") -> tuple[float, list[dict[str, str]]]:
    """``(quality, warnings)`` of a fit (module docstring); ``xy`` (BlazePose image landmarks) and ``image_size`` let it
    say which body parts lie outside the picture."""
    warnings: list[dict[str, str]] = []
    w = np.clip(np.asarray(weights, dtype=np.float64), 0.0, 1.0)
    quality = float(np.mean(w[_CORE])) * fit_factor(residual)
    parts: list[str] = []
    if xy is not None and image_size is not None:
        parts = cut_off_parts(xy, int(image_size[0]), int(image_size[1]))
        if parts:
            warnings.append(warning("cut_off", source, parts=parts))
    # confidence of what is in the picture (cut-off parts are already explained)
    hidden = {LANDMARK_INDEX[n] for p in parts for n in _canonical_names(p)}
    seen = np.array([w[i] for i in _CORE if i not in hidden])
    if seen.size and (float(seen.mean()) < LOW_CONF_MEAN or float(seen.min()) < LOW_CONF_ANY):
        warnings.append(warning("low_confidence", source))
    if is_upright(pts, w) is False:
        warnings.append(warning("not_upright", source))
    return round(float(np.clip(quality, 0.0, 1.0)), 3), warnings


def fit_factor(residual: float) -> float:
    """The fit's share of ``quality``: 1 up to ``GOOD_RESIDUAL_M``, 0.5 at ``POOR_RESIDUAL_M`` (linear in between),
    then ``0.5 (POOR / residual)^2``."""
    r = float(residual)
    if not math.isfinite(r):
        return 0.0
    if r <= GOOD_RESIDUAL_M:
        return 1.0
    if r <= POOR_RESIDUAL_M:
        return 1.0 - 0.5 * (r - GOOD_RESIDUAL_M) / (POOR_RESIDUAL_M - GOOD_RESIDUAL_M)
    return 0.5 * (POOR_RESIDUAL_M / r) ** 2


def _canonical_names(part: str) -> tuple[str, ...]:
    """Canonical landmark names of a ``PARTS`` entry (``left_knee`` -> ``l_knee``; eyes, ears and toes included)."""
    out = []
    for name in PARTS[part][2]:
        side, _, rest = name.partition("_")
        if side in ("left", "right"):
            canon = f"{side[0]}_{rest}"
            canon = {"l_index": "l_hand", "r_index": "r_hand", "l_foot_index": "l_big_toe",
                     "r_foot_index": "r_big_toe"}.get(canon, canon)
        else:
            canon = name
        if canon in LANDMARK_INDEX:
            out.append(canon)
    return tuple(out)


def fit_reply(pts: np.ndarray, weights: np.ndarray, *, xy: np.ndarray | None = None,
              image_size: tuple[int, int] | None = None, source: str = "photo") -> dict[str, Any]:
    """Fit the mannequin to canonical body-frame landmarks and describe the result: ``{pose, residual, quality,
    warnings}`` (about 50-100 ms)."""
    from ..kinematics.anatomy import spec_from_pose
    from ..kinematics.fit import fit_pose_to_landmarks

    # The world landmarks carry their own metric scale; the fit estimates stature from them.
    pose, residual = fit_pose_to_landmarks(pts, weights, None)
    quality, warnings = assess(pts, weights, float(residual), xy=xy, image_size=image_size, source=source)
    return {"pose": spec_from_pose(pose), "residual": round(float(residual), 4), "quality": quality,
            "warnings": warnings}


def check_image(image: Any, max_side: int) -> np.ndarray:
    """The ``image`` array of a ``pose_from_image`` command, or ``ValueError`` saying what is wrong with it."""
    if image is None:
        raise ValueError("pose_from_image needs an array 'image': uint8 H x W x 3, RGB")
    a = np.asarray(image)
    if a.dtype != np.uint8 or a.ndim != 3 or a.shape[2] != 3:
        raise ValueError(f"the image must be uint8 H x W x 3 (RGB), not {a.dtype} {list(a.shape)}")
    h, w = int(a.shape[0]), int(a.shape[1])
    if max(h, w) > max_side:
        raise ValueError(f"the image is {w} x {h} pixels; scale it down to at most {max_side} pixels on its longest "
                         "side")
    if min(h, w) < 32:
        raise ValueError(f"the image is {w} x {h} pixels; it is too small to find a person in")
    return a


def pose_from_image(pose_model: Any, image: np.ndarray, *, mirror: bool = False, max_people: int = 4) -> dict[str, Any]:
    """Find the people in a still RGB image and fit the mannequin to the largest, most central one.

    ``pose_model`` is the engine's ``BlazePose`` (its loaded detector and landmark model are used; nothing is compiled).
    ``mirror``: the image is a mirrored selfie (flipped before the models see it; ``box`` is given in the coordinates
    of the image as sent). Returns the reply of ``pose_from_image`` (module docstring) plus ``people``, ``box`` and
    ``ms``. The two stages of :func:`image_person` in one call.
    """
    reply, fit = image_person(pose_model, image, mirror=mirror, max_people=max_people)
    return fit() if fit is not None else reply


def image_person(pose_model: Any, image: np.ndarray, *, mirror: bool = False,
                 max_people: int = 4) -> tuple[dict[str, Any], Callable[[], dict[str, Any]] | None]:
    """The two stages of :func:`pose_from_image`, so that a caller can run the second on another thread.

    The first (this call) runs the models on the image - on the thread that owns them, about 5-40 ms - and returns
    ``(reply, fit)``. Without a person ``reply`` is complete and ``fit`` is None. Otherwise ``fit()`` - the mannequin
    fit, pure NumPy and safe on any thread, about 0.1-0.25 s - returns the complete reply. The image is not kept: the
    second stage holds only the landmarks of the person.
    """
    from ..perception.still import find_people

    t0 = time.perf_counter()
    rgb = np.ascontiguousarray(image[:, ::-1] if mirror else image, dtype=np.uint8)
    h, w = rgb.shape[:2]
    people = find_people(pose_model, rgb, max_people=max_people)
    del rgb
    reply: dict[str, Any] = {"pose": None, "residual": None, "quality": 0.0, "warnings": [], "people": len(people),
                             "box": None}

    def finish() -> dict[str, Any]:
        reply["ms"] = round((time.perf_counter() - t0) * 1e3, 1)
        log.info("pose from an image (%d x %d%s): %d person(s), quality %.2f, %s, %.0f ms", w, h,
                 ", mirrored" if mirror else "", len(people), reply["quality"],
                 [x["code"] for x in reply["warnings"]] or "no warnings", reply["ms"])
        return reply

    if not people:
        reply["warnings"] = [warning("no_person", "photo")]
        return finish(), None
    main = people[0]  # ordered by prominence: the largest, most central person first
    pts, weights = canonical_world(main.landmarks)
    xy = np.array(main.landmarks.xy, dtype=np.float32, copy=True)
    x0, y0, x1, y1 = (float(v) for v in main.box)
    if mirror:
        x0, x1 = w - x1, w - x0
    reply["box"] = [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)]

    def fit() -> dict[str, Any]:
        reply.update(fit_reply(pts, weights, xy=xy, image_size=(w, h), source="photo"))
        if len(people) > 1:
            reply["warnings"].insert(0, warning("several_people", "photo", n=len(people)))
        return finish()

    return reply, fit


__all__ = ["CORE_LANDMARKS", "PARTS", "WARNINGS", "warning", "canonical_world", "cut_off_parts", "tilts_deg",
           "is_upright", "assess", "fit_factor", "fit_reply", "check_image", "pose_from_image", "image_person"]
