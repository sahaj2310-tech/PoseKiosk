"""People in one still RGB image (the Pose Studio's "import from a photo"), with the engine's BlazePose models.

The video path finds a person once and then follows the region of interest the landmark model predicts for the next
frame. A photo has a single frame, so here every person comes from the detector (MediaPipe's static-image mode):

* detector tiles: one square over the whole picture, letterboxed (a person who fills the photo - the usual case), plus
  the short-side squares of ``detection_tiles`` (people who are small in a wide or tall picture); the detector's
  weighted non-maximum suppression merges what several tiles found;
* one landmark pass per detection (at most ``max_people``); results below the presence threshold are dropped, and two
  results that cover the same person (boxes overlapping by more than half) count once. Further passes on the region
  the first one predicts, or the median of several passes, did not fit the mannequin any better on the 26 deck stills
  (mean residual 0.067 m for one pass, 0.068 m for the median of three), so there is one.

Everything runs on the models the pipeline loaded (``BlazePose.detector`` and ``BlazePose.landmarker`` through their
RGB path; the fused graphs are compiled for the camera's NV12 frame size): never a second copy. About 40 ms for a
1920 x 1080 photo. The image is only read; nothing keeps it after the call.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .blazepose import NUM_POSE_LANDMARKS, BlazePose, PoseLandmarks, detection_tiles
from .imaging import Frame

#: Landmarks below this confidence (visibility x presence) do not count for a person's box.
BOX_MIN_CONF = 0.3


@dataclass(slots=True)
class StillPerson:
    """One person found in a still image."""

    landmarks: PoseLandmarks
    box: np.ndarray  #: float32[4] x0, y0, x1, y1 of the confident landmarks, image pixels (clipped to the image)
    area: float  #: box area / image area
    centre_dist: float  #: distance of the box centre from the image centre / half the image diagonal

    @property
    def prominence(self) -> float:
        """Larger and more central is more prominent: area, halved at the image corners."""
        return self.area * (1.0 - 0.5 * min(1.0, self.centre_dist))


def photo_tiles(width: int, height: int) -> list[tuple[float, float, float]]:
    """Detector tiles ``(x0, y0, side)`` for a photo: the whole picture letterboxed, then ``detection_tiles``."""
    side = float(max(width, height))
    tiles = [((width - side) * 0.5, (height - side) * 0.5, side)]
    if abs(width - height) >= 1:
        tiles += detection_tiles(width, height)
    return tiles


def _box(pl: PoseLandmarks, width: int, height: int) -> np.ndarray:
    xy = pl.xy[:NUM_POSE_LANDMARKS]
    conf = (pl.visibility * pl.presence)[:NUM_POSE_LANDMARKS]
    pts = xy[(conf >= BOX_MIN_CONF) & np.isfinite(xy).all(axis=1)]
    if len(pts) < 4:
        pts = pl.roi.corners()
    x0, y0 = np.clip(pts.min(axis=0), 0.0, (width, height))
    x1, y1 = np.clip(pts.max(axis=0), 0.0, (width, height))
    return np.array([x0, y0, x1, y1], dtype=np.float32)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    ix = max(0.0, min(float(a[2]), float(b[2])) - max(float(a[0]), float(b[0])))
    iy = max(0.0, min(float(a[3]), float(b[3])) - max(float(a[1]), float(b[1])))
    inter = ix * iy
    union = float((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])) - inter
    return inter / union if union > 0 else 0.0


def _person(pl: PoseLandmarks, width: int, height: int) -> StillPerson:
    box = _box(pl, width, height)
    area = float((box[2] - box[0]) * (box[3] - box[1])) / float(width * height)
    cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
    dist = math.hypot(float(cx) - 0.5 * width, float(cy) - 0.5 * height) / (0.5 * math.hypot(width, height))
    return StillPerson(pl, box, area, dist)


def find_people(pose: BlazePose, image: np.ndarray, max_people: int = 4,
                presence_threshold: float | None = None) -> list[StillPerson]:
    """Everyone BlazePose finds in ``image`` (``uint8[H, W, 3]`` RGB), the most prominent first (module docstring)."""
    image = np.ascontiguousarray(image, dtype=np.uint8)
    height, width = image.shape[:2]
    frame = Frame("rgb", image, width, height)
    threshold = float(pose.cfg.presence_threshold if presence_threshold is None else presence_threshold)
    detections = pose.detect(frame, tiles=photo_tiles(width, height))[: max(1, int(max_people))]
    if not detections:
        return []
    results = pose.landmarks(frame, [pose.roi_from_detection(d) for d in detections])
    people: list[StillPerson] = []
    for res in sorted((r for r in results if r.score >= threshold), key=lambda r: -r.score):
        person = _person(res, width, height)
        if any(_iou(person.box, other.box) > 0.5 for other in people):
            continue  # the same person found from two detections
        people.append(person)
    people.sort(key=lambda p: -p.prominence)
    return people


__all__ = ["StillPerson", "photo_tiles", "find_people", "BOX_MIN_CONF"]
