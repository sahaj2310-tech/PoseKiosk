"""Pose identification from authored poses alone: the right pose among several, and an honest "I am not sure"."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from posekiosk.core.skeleton_def import NUM_SEGMENTS, SEGMENT_INDEX
from posekiosk.core.types import BodyScale, Pose
from posekiosk.kinematics.fk import pose_landmarks
from posekiosk.scoring.identify import (
    REASON_AMBIGUOUS,
    REASON_CANNOT_SEE,
    REASON_EMPTY,
    REASON_NO_MATCH,
    REASON_OK,
    IdentifyParams,
    PoseIdentifier,
    PoseRanking,
    discriminative_weights,
    identify_pose,
)
from posekiosk.scoring.matcher import heading_grid
from posekiosk.scoring.synth import synth_observation

from . import helpers as H

HEADINGS = heading_grid(0.0, 40.0, 10.0)
POSES: dict[str, Pose] = {
    "t_pose": H.arms(90),
    "hands_up": H.arms(165),
    "left_arm": H.arms(90, 0),
    "neck_left": H.neck_tilt(30),
    "side_bend": H.lean(H.arms(165, 0), 20),
}
CANDIDATES = {key: H.compiled(key, pose) for key, pose in POSES.items()}


def observe(pose: Pose, scale: BodyScale = H.SCALE, heading_deg: float = 0.0, noise: float = 0.0, seed: int = 0, drop=()):
    return synth_observation(pose.quat, scale, H.CAM, H.ROOT, math.radians(heading_deg), noise_px=noise, drop=drop,
                             rng=np.random.default_rng(seed))


@pytest.mark.parametrize("key", sorted(POSES))
def test_picks_the_right_pose_among_several(key):
    scale = BodyScale.default(1.58)
    for seed, heading_deg in enumerate((-18.0, 0.0, 12.0)):
        obs = observe(POSES[key], scale, heading_deg, noise=3.0, seed=seed)
        ranking = identify_pose(obs, CANDIDATES, H.CAM, H.ROOT, HEADINGS, scale)
        assert isinstance(ranking, list) and isinstance(ranking, PoseRanking) and len(ranking) == len(POSES)
        top_key, top_score, top_margin = ranking[0]  # entries are (key, score, margin) tuples
        assert top_key == key and ranking.accepted and ranking.best == key and ranking.reason == REASON_OK
        assert top_score > 0.9 and top_margin > 0.3
        assert [entry.score for entry in ranking] == sorted((entry.score for entry in ranking), reverse=True)
        assert all(entry.margin < 0.0 for entry in ranking[1:])
        assert ranking[1].margin == pytest.approx(ranking[1].score - top_score)
        assert abs(math.degrees(ranking.heading[key]) - heading_deg) <= 10.0 and ranking.coverage[key] > 0.8


def test_rejects_a_neutral_stance_and_poses_that_are_none_of_the_candidates():
    for pose in (H.rest(), H.arms(45), H.arms(128), H.neck_tilt(-30)):
        ranking = identify_pose(observe(pose, noise=3.0, seed=2), CANDIDATES, H.CAM, H.ROOT, HEADINGS, H.SCALE)
        assert not ranking.accepted and ranking.best is None and ranking.reason == REASON_NO_MATCH
        assert len(ranking) == len(POSES) and ranking[0].score < 0.6  # the ranking is still there for diagnostics


def test_standing_still_is_rejected_even_for_a_single_subtle_candidate():
    """A neck tilt differs from standing in two segments only: a plain weighted mean would call standing a match."""
    one = {"neck_left": CANDIDATES["neck_left"]}
    standing = identify_pose(observe(H.rest()), one, H.CAM, H.ROOT, HEADINGS, H.SCALE)
    tilted = identify_pose(observe(H.neck_tilt(30)), one, H.CAM, H.ROOT, HEADINGS, H.SCALE)
    assert not standing.accepted and standing[0].score < 0.45
    assert tilted.accepted and tilted[0].score > 0.95 and tilted[0].margin == pytest.approx(tilted[0].score)
    # Without the implicit neutral rival the same candidate would accept somebody who just stands there.
    naive = identify_pose(observe(H.rest()), one, H.CAM, H.ROOT, HEADINGS, H.SCALE, IdentifyParams(include_neutral=False))
    assert naive[0].score > 0.8


def test_a_pose_is_not_confused_with_one_that_contains_it():
    """"Left arm out" is part of the T-pose; the right arm tells them apart, in both directions."""
    pair = {"left_arm": CANDIDATES["left_arm"], "t_pose": CANDIDATES["t_pose"]}
    as_t = identify_pose(observe(H.arms(90)), pair, H.CAM, H.ROOT, HEADINGS, H.SCALE)
    as_left = identify_pose(observe(H.arms(90, 0)), pair, H.CAM, H.ROOT, HEADINGS, H.SCALE)
    assert as_t.best == "t_pose" and as_t[0].margin > 0.5
    assert as_left.best == "left_arm" and as_left[0].margin > 0.5


def test_rejects_when_the_top_two_are_too_close():
    twins = {"arms_90": H.compiled("arms_90", H.arms(90)), "arms_97": H.compiled("arms_97", H.arms(97))}
    ranking = identify_pose(observe(H.arms(93)), twins, H.CAM, H.ROOT, HEADINGS, H.SCALE)
    assert not ranking.accepted and ranking.reason == REASON_AMBIGUOUS and ranking.best is None
    assert ranking[0].score > 0.9 and ranking[0].margin < 0.1  # both match; that is exactly the problem
    # The margin is a parameter: an application that only wants "roughly this" can drop it.
    relaxed = identify_pose(observe(H.arms(93)), twins, H.CAM, H.ROOT, HEADINGS, H.SCALE, IdentifyParams(min_margin=0.0))
    assert relaxed.accepted


def test_rejects_what_it_cannot_see_and_handles_empty_input():
    hidden = ("l_shoulder", "l_elbow", "l_wrist", "l_hand", "r_shoulder", "r_elbow", "r_wrist", "r_hand")
    ranking = identify_pose(observe(H.arms(90), drop=hidden), CANDIDATES, H.CAM, H.ROOT, HEADINGS, H.SCALE)
    assert not ranking.accepted and ranking.reason in (REASON_CANNOT_SEE, REASON_NO_MATCH)
    pair = {"left_arm": CANDIDATES["left_arm"], "t_pose": CANDIDATES["t_pose"]}
    ranking = identify_pose(observe(H.arms(90), drop=hidden), pair, H.CAM, H.ROOT, HEADINGS, H.SCALE)
    assert not ranking.accepted and ranking.reason == REASON_CANNOT_SEE  # everything that tells the two apart is hidden

    nobody = identify_pose(None, CANDIDATES, H.CAM, H.ROOT, HEADINGS, H.SCALE)
    assert nobody == [] and not nobody.accepted and nobody.reason == REASON_EMPTY and nobody.best is None
    assert nobody.to_dict() == {"best": None, "accepted": False, "reason": REASON_EMPTY, "ranked": []}
    nothing = identify_pose(observe(H.arms(90)), {}, H.CAM, H.ROOT, HEADINGS, H.SCALE)
    assert nothing == [] and nothing.reason == REASON_EMPTY


def test_identifier_is_reusable_and_follows_the_body_scale():
    identifier = PoseIdentifier(list(CANDIDATES.values()), H.SCALE)  # a sequence works too: keys come from the poses
    assert identifier.keys == list(CANDIDATES)
    for key, pose in POSES.items():
        ranking = identifier.identify(observe(pose), H.CAM, H.ROOT, HEADINGS)
        assert ranking.best == key
        plain = json.loads(json.dumps(ranking.to_dict()))  # what the engine sends to the app
        assert plain["best"] == key and plain["accepted"] and [e["key"] for e in plain["ranked"]] == [e.key for e in ranking]
    small = BodyScale.default(1.35)
    for name in ("l_elbow", "r_elbow", "l_wrist", "r_wrist"):
        small.joint_scale[H.J(name)] *= 1.2
    identifier.set_scale(small)
    assert identifier.identify(observe(H.arms(165), small), H.CAM, H.ROOT, HEADINGS).best == "hands_up"
    with pytest.raises(ValueError):
        PoseIdentifier([CANDIDATES["t_pose"], CANDIDATES["t_pose"]], H.SCALE)


def test_discriminative_weights_sit_on_what_tells_two_poses_apart():
    keys = ["left_arm", "t_pose", "neck_left"]
    targets, _ = pose_landmarks(np.stack([POSES[k].quat for k in keys]), H.SCALE)
    neutral, _ = pose_landmarks(Pose.rest().quat, H.SCALE)
    comp = [CANDIDATES[k] for k in keys]
    w = discriminative_weights(targets, np.stack([c.importance for c in comp]), np.stack([c.dead for c in comp]),
                               np.stack([c.tau for c in comp]), neutral, floor_share=0.25)
    assert w.shape == (3, 4, NUM_SEGMENTS) and w.dtype == np.float32
    assert np.all(w >= 0.0) and np.allclose(w[0, 0], 0.0)  # a pose is not its own rival
    assert np.allclose(w.sum(axis=-1)[[0, 0, 0, 1, 2], [1, 2, 3, 0, 3]], 1.0, atol=1e-5)
    right_arm = [SEGMENT_INDEX[n] for n in ("r_upper_arm", "r_forearm", "r_hand")]
    left_arm = [SEGMENT_INDEX[n] for n in ("l_upper_arm", "l_forearm", "l_hand")]
    head = [SEGMENT_INDEX[n] for n in ("neck", "ear_line")]
    # left_arm vs t_pose: only the right arm differs, so it carries 1 - floor_share of the weight.
    assert float(w[0, 1, right_arm].sum()) == pytest.approx(0.75, abs=0.02) and float(w[0, 1, left_arm].sum()) < 0.05
    # left_arm vs neutral: the left arm. neck_left vs neutral: the head segments.
    assert float(w[0, 3, left_arm].sum()) == pytest.approx(0.75, abs=0.02)
    assert float(w[2, 3, head].sum()) == pytest.approx(0.75, abs=0.02)
    # Two identical poses cannot be told apart: plain importance weights.
    same = discriminative_weights(targets[[0, 0]], np.stack([comp[0].importance] * 2), np.stack([comp[0].dead] * 2),
                                  np.stack([comp[0].tau] * 2))
    assert np.allclose(same[0, 1], comp[0].importance / comp[0].importance.sum(), atol=1e-6)
