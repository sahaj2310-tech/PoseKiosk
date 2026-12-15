"""A correct visitor standing inside the acceptable facing range is measured, not withheld (ARCHITECTURE 9.2, 9.4).

Regression for the E4 re-run on scoring-v2-final: the knee-lift march's left lift was withheld ("cannot see") in 33 %
of correct goal trials because the heading fit drifted into headings where its only moving part, the far thigh, is
predicted hidden (each candidate heading used its own predicted visibility as the weights of its fit), and the
visibility tables snapped to the nearest 15 deg grid heading right at the end of the acceptable range. Correct visitors
standing inside the range were withheld in 17 / 6 / 27 / 2 % of trials on the totem, level, bar-top and 0.8 m cameras
(the quad stretch in 12 % and 15 % on the level and 0.8 m cameras).

The trial is E4's measurement (research/bench/patent/E4E5_common.py, re-stated here): the visitor stands in the leg's
goal pose; limb proportions jittered by 4 % per limb group (the runner knows them); keypoint noise 0.7 % of the
person's image height; two frames through the runner's per-frame path (a full heading sweep, then the window around
it); every landmark reported. The heading is uniform over the leg's acceptable range (camera-relative), the position
U(2.0, 3.0) m away and U(-0.25, 0.25) m to the side, moved back (at most 3.5 m) until start and goal are in the picture.
``POSEKIOSK_VERIFY_FULL=1`` runs every forward leg of the library on both cameras (the sweep's threshold: at most 5 % of
the framed visitors withheld; ``research/library_check/withheld_sweep.py`` runs the four planning cameras).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from posekiosk.core.skeleton_def import JOINT_INDEX, LANDMARK_INDEX, NUM_BASE_LANDMARKS
from posekiosk.core.types import BodyScale, Pose
from posekiosk.kinematics.fk import fill_derived_observation, pose_landmarks
from posekiosk.perception.layouts import BLAZEPOSE_TO_CANONICAL
from posekiosk.scoring.matcher import view_bearing
from posekiosk.scoring.runner import ExerciseRunner, RunnerParams, _LegRun
from posekiosk.scoring.synth import synth_observation
from tests.verify import harness as Hv
from tests.verify.test_library_chain import FULL

STATURES = (1.45, 1.60, 1.75, 1.90)
#: E4's limb groups (research/bench/patent/E4E5_common.py ``_JITTER_GROUPS``), each scaled by 1 + N(0, 4 %).
_GROUPS = {"upper_arm": ("l_elbow", "r_elbow"), "forearm": ("l_wrist", "l_hand_tip", "r_wrist", "r_hand_tip"),
           "thigh": ("l_knee", "r_knee"), "shin": ("l_ankle", "l_toe", "r_ankle", "r_toe"),
           "shoulders": ("l_clavicle", "l_shoulder", "r_clavicle", "r_shoulder"), "hips": ("l_hip", "r_hip"),
           "trunk": ("spine", "chest", "neck"), "head": ("head", "head_top")}
_PROVIDED = np.zeros(NUM_BASE_LANDMARKS, dtype=bool)
for _n in BLAZEPOSE_TO_CANONICAL:
    _PROVIDED[LANDMARK_INDEX[_n]] = True


def _scale(stature: float, rng: np.random.Generator) -> BodyScale:
    s = BodyScale.default(stature)
    js = s.joint_scale.astype(np.float64).copy()
    for joints in _GROUPS.values():
        f = 1.0 + float(np.clip(rng.normal(0.0, 0.04), -0.1, 0.1))
        for j in joints:
            js[JOINT_INDEX[j]] *= f
    s.joint_scale = js.astype(np.float32)
    lm, _ = pose_landmarks(Pose.rest().quat, s)
    s.stature_m = float(lm[LANDMARK_INDEX["head_top"], 1])
    return s


def _in_frame(q, scale, cam, root, heading) -> bool:
    xy = synth_observation(q, scale, cam, root, heading).xy[:NUM_BASE_LANDMARKS][_PROVIDED]
    m = 0.01 * max(cam.width, cam.height)
    return bool(np.all((xy[:, 0] >= m) & (xy[:, 0] <= cam.width - m) & (xy[:, 1] >= m) & (xy[:, 1] <= cam.height - m)))


def forward_legs(ex) -> list[int]:
    seen, out = set(), []
    for i, lp in enumerate(ex.cycle):
        if lp.kind == "move" and not lp.returning and (lp.start, lp.goal) not in seen:
            seen.add((lp.start, lp.goal))
            out.append(i)
    return out


def trial(ex, leg_index: int, camera: str, stature: float, seed: int) -> tuple[bool, bool, float]:
    """(seen, whole body in the picture, camera-relative heading in degrees) of one correct visitor at the goal."""
    rng = np.random.default_rng([4242, leg_index, int(stature * 100), seed])
    cam = Hv.CAMERAS[camera]
    plan = ex.cycle[leg_index]
    scale = _scale(stature, rng)
    lo, hi = ex.facing_range if plan.facing_range is None else plan.facing_range
    rel = float(lo + rng.uniform() * (hi - lo))
    dist, x = float(rng.uniform(2.0, 3.0)), float(rng.uniform(-0.25, 0.25))
    q0 = np.asarray(ex.poses[plan.start].pose.quat, dtype=np.float32)
    q1 = np.asarray(ex.poses[plan.goal].pose.quat, dtype=np.float32)
    while True:
        root = np.array([x, 0.0, -dist], dtype=np.float32)
        heading = rel + view_bearing(root)
        framed = all(_in_frame(q, scale, cam, root, heading) for q in (q0, q1))
        if framed or dist >= 3.5 - 1e-6:
            break
        dist = min(dist + 0.1, 3.5)
    sigma = 0.007 * cam.f * scale.stature_m / max(float(cam.to_camera(root + [0, 0.53 * scale.stature_m, 0])[2]), 0.2)
    runner = ExerciseRunner(ex, scale, cam, RunnerParams(prebuild=False))
    cache = runner._cache(plan)
    runner.reset()
    run = _LegRun(plan=plan, index=leg_index, rep=0, t_start=0.0, timeout=1e9, need=0.0)
    frame = None
    for k in range(2):
        obs = synth_observation(q1, scale, cam, root, heading, sigma_px=sigma)
        obs.xy[:NUM_BASE_LANDMARKS] += (sigma * rng.normal(size=(NUM_BASE_LANDMARKS, 2))).astype(np.float32)
        obs.conf[:NUM_BASE_LANDMARKS][~_PROVIDED] = 0.0
        u, v = obs.xy[:NUM_BASE_LANDMARKS, 0], obs.xy[:NUM_BASE_LANDMARKS, 1]
        outside = (u < 0) | (u > cam.width) | (v < 0) | (v > cam.height)
        obs.conf[:NUM_BASE_LANDMARKS] = np.where(outside, 0.1 * obs.conf[:NUM_BASE_LANDMARKS],
                                                 obs.conf[:NUM_BASE_LANDMARKS])
        fill_derived_observation(obs)
        frame = runner._measure(obs, root, cache, None, run, k / 12.0, 1.0 / 12.0 if k else 0.0)
    return bool(frame.best.can_see), framed, math.degrees(rel)


def test_the_knee_lift_is_measured_wherever_the_range_lets_the_visitor_stand():
    """Both lifts on both cameras, 32 visitors each. Before the fix the left lift (the far thigh) was withheld for
    7 of 32 visitors on the totem camera and 1 of 32 on the level one (8 of 128); what is left is the heading fit's
    frame-to-frame noise (p90 about 6 deg) for a visitor within a few degrees of the range's end (1 of 128)."""
    withheld, n = [], 0
    for camera in ("high", "low"):
        ex = Hv.compiled("knee_lift_march", camera)
        for leg in forward_legs(ex):
            for s in STATURES:
                for d in range(8):
                    seen, _, rel = trial(ex, leg, camera, s, d)
                    n += 1
                    if not seen:
                        withheld.append((camera, ex.cycle[leg].goal, s, d, round(rel, 1)))
    assert len(withheld) <= 0.025 * n, withheld


CASES = [(i, c) for i in Hv.LIBRARY_IDS for c in ("high", "low")] if FULL else [
    ("standing_knee_hug", "low"), ("standing_quad_stretch", "high"), ("side_lunge", "high")]


#: Visitors per stature and leg: 4 x 8 = 32, so that the one withheld visitor the test allows is at most 5 % of the
#: framed ones (with 3 per stature, 12 visitors, one was 8 %).
DRAWS = 8
MIN_FRAMED = 20


@pytest.mark.parametrize("ex_id,camera", [pytest.param(i, c, id=f"{i}-{c}") for i, c in CASES])
def test_correct_visitors_in_the_range_are_rarely_withheld(ex_id: str, camera: str):
    """At most 5 % of the framed visitors of a leg withheld (at least one allowed: the heading fit's frame-to-frame
    noise still withholds a visitor within a few degrees of the range's end now and then - and with at least
    ``MIN_FRAMED`` framed visitors that one is at most 5 % too)."""
    ex = Hv.compiled(ex_id, camera)
    for leg in forward_legs(ex):
        rows = [trial(ex, leg, camera, s, d) for s in STATURES for d in range(DRAWS)]
        framed = [seen for seen, fr, _ in rows if fr]
        withheld = len(framed) - sum(framed)
        assert len(framed) >= MIN_FRAMED, (ex_id, ex.cycle[leg].goal, camera, f"only {len(framed)} framed")
        assert withheld <= max(1, int(0.05 * len(framed))), (ex_id, ex.cycle[leg].goal, camera,
                                                              f"{withheld} of {len(framed)} withheld")


def test_the_library_sweep_draws_the_same_visitors_whatever_it_loads():
    """research/library_check/withheld_sweep.py keys each visitor by the exercise id, not by the exercise's position in
    the loaded list: a run with ``--only`` measures the visitors of the full run (it measured others, so a check of one
    exercise could not reproduce the committed result)."""
    import importlib
    import sys

    sys.path.insert(0, str(Hv.LIBRARY.parent / "research" / "library_check"))
    try:
        sweep = importlib.import_module("withheld_sweep")
    finally:
        sys.path.remove(str(Hv.LIBRARY.parent / "research" / "library_check"))
    C = sweep.C
    full = C.load_library(())
    only = C.load_library(("standing_quad_stretch",))
    assert len(full) > 1 and full.index(next(it for it in full if it.ex.id == "standing_quad_stretch")) > 0
    cam_name = "level"
    camera = sweep.CAMERAS[cam_name]
    rep = C.compile_items(only, camera)["standing_quad_stretch"]
    leg = next(lg for lg in C.distinct_legs(rep.compiled, rep) if not lg.returning)
    cam_i = list(sweep.CAMERAS).index(cam_name)
    a = sweep.trial(only[0], rep, leg, camera, cam_i, 2, 5, "range")
    b = sweep.trial(next(it for it in full if it.ex.id == "standing_quad_stretch"), rep, leg, camera, cam_i, 2, 5,
                    "range")
    assert a == b
    assert sweep.trial(only[0], rep, leg, camera, cam_i, 2, 5, "range", seed=42) != a  # the seed set matters
