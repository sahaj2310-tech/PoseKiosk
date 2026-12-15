"""Direct manipulation of the studio mannequin over ``posekiosk.kinematics.ik`` (pure NumPy): what each handle's drag
changes, that pins hold, that limits stop drags (and are reported), symmetric editing, mirror, snap and angles."""
from __future__ import annotations

import numpy as np
import pytest

from posekiosk.app.studio import manipulate as mp
from posekiosk.app.studio import presets
from posekiosk.core.skeleton_def import END_JOINTS, JOINT_INDEX, JOINT_NAMES, LANDMARK_INDEX
from posekiosk.core.types import Pose
from posekiosk.kinematics import ik
from posekiosk.kinematics.limits import limit_violations
from posekiosk.kinematics.poseops import mirror_pose

FRONT = np.array([0.0, 0.0, -1.0])  # viewing direction of the front view (eye in front of the figure)
SIDE = np.array([-1.0, 0.0, 0.0])  # seen from the figure's left


def _changed(a: Pose, b: Pose, atol: float = 1e-6) -> set[str]:
    return {JOINT_NAMES[j] for j in range(len(JOINT_NAMES))
            if JOINT_NAMES[j] not in END_JOINTS and not np.allclose(a.quat[j], b.quat[j], atol=atol)
            and not np.allclose(a.quat[j], -b.quat[j], atol=atol)}


def _pos(pose: Pose, joint: str) -> np.ndarray:
    return ik.body_frames(pose).pos[JOINT_INDEX[joint]]


def _display(res: mp.DragResult, joint: str) -> np.ndarray:
    """Where a joint of the dragged pose is drawn (grounded position plus the display offset)."""
    return _pos(res.pose, joint) + res.offset


# ============================================================================================================ limb ends
@pytest.mark.parametrize("handle,limb_joints", [
    ("l_wrist", {"l_shoulder", "l_elbow"}), ("r_wrist", {"r_shoulder", "r_elbow"}),
])
def test_dragging_a_hand_moves_only_that_arm_and_reaches_the_target(handle: str, limb_joints: set[str]) -> None:
    pose = Pose.rest()
    drag = mp.begin_drag(pose, handle, FRONT)
    assert drag.mode == "limb_end"
    sx = 1.0 if handle.startswith("l") else -1.0
    target = drag.anchor0 + np.array([sx * 0.15, 0.35, 0.05])
    res = drag_res = mp.drag_to(drag, target)
    assert _changed(pose, res.pose) <= limb_joints
    assert np.linalg.norm(_display(res, handle) - target) < 1e-3
    assert res.limit is None and not limit_violations(res.pose)
    # The rest of the body is drawn exactly where it was (limb drags keep the pelvis in place).
    assert np.allclose(_display(drag_res, "head"), _pos(pose, "head"), atol=1e-5)


def test_drag_is_computed_from_the_gesture_start_and_returns_exactly() -> None:
    pose = presets.preset_pose("t_pose")
    drag = mp.begin_drag(pose, "l_wrist", FRONT)
    for k in np.linspace(0.0, 1.0, 12):  # wander away and back: no drift
        mp.drag_to(drag, drag.anchor0 + k * np.array([-0.2, 0.25, 0.1]))
    back = mp.drag_to(drag, drag.anchor0)
    assert np.allclose(back.pose.quat, pose.quat, atol=2e-5) or not _changed(pose, back.pose, atol=2e-4)


def test_unreachable_targets_stop_at_the_reach_and_report_a_limit() -> None:
    drag = mp.begin_drag(Pose.rest(), "l_wrist", FRONT)
    res = mp.drag_to(drag, drag.anchor0 + np.array([0.9, 0.9, 0.0]))
    assert res.limit is not None and res.limit.handle == "l_wrist"
    assert np.linalg.norm(res.limit.wanted - res.limit.achieved) > 0.1
    assert not limit_violations(res.pose)


def test_a_foot_slides_on_the_floor_and_never_sinks() -> None:
    pose = Pose.rest()
    drag = mp.begin_drag(pose, "r_ankle", FRONT)
    res = mp.drag_to(drag, drag.anchor0 + np.array([-0.12, -0.2, 0.0]))  # pushed into the floor
    assert _display(res, "r_ankle")[1] >= mp.FLOOR_ANKLE - 1e-4
    assert _changed(pose, res.pose) <= {"r_hip", "r_knee", "r_ankle"}
    lifted = mp.drag_to(drag, drag.anchor0 + np.array([0.0, 0.25, 0.1]))  # knee lift: off the floor
    assert _display(lifted, "r_ankle")[1] > 0.2


# ============================================================================================================ mid joints
def test_elbow_of_a_free_arm_points_the_upper_arm() -> None:
    pose = Pose.rest()
    drag = mp.begin_drag(pose, "l_elbow", FRONT)
    assert drag.mode == "bone"
    shoulder = _pos(pose, "l_shoulder")
    res = mp.drag_to(drag, shoulder + np.array([0.2, 0.0, 0.0]))  # straight out to the side
    d = _pos(res.pose, "l_elbow") - _pos(res.pose, "l_shoulder")
    assert d[0] / np.linalg.norm(d) > 0.98
    assert _changed(pose, res.pose) <= {"l_shoulder", "l_elbow"}


def test_elbow_of_a_pinned_hand_swivels_and_the_hand_stays() -> None:
    pose, _ = mp.snap_hand(Pose.rest(), "l", "hip")
    wrist = _pos(pose, "l_wrist")
    drag = mp.begin_drag(pose, "l_elbow", FRONT, pin_overrides={"l_arm": True})
    assert drag.mode == "swivel"
    elbow = _pos(pose, "l_elbow")
    res = mp.drag_to(drag, elbow + np.array([-0.15, 0.0, 0.0]))  # the elbow in toward the body (front view)
    assert np.linalg.norm(_pos(res.pose, "l_wrist") - wrist) < 2e-3
    assert _pos(res.pose, "l_elbow")[0] < elbow[0] - 0.03
    assert _changed(pose, res.pose) <= {"l_shoulder", "l_elbow"}


# ============================================================================================================ trunk, pelvis
def test_pelvis_drag_squats_with_both_feet_planted() -> None:
    pose = Pose.rest()
    drag = mp.begin_drag(pose, "pelvis", FRONT)
    assert drag.mode == "pelvis" and drag.pins == {"l_leg", "r_leg"}
    res = mp.drag_to(drag, drag.anchor0 + np.array([0.0, -0.12, -0.05]))
    for ankle in ("l_ankle", "r_ankle"):
        assert np.linalg.norm(_display(res, ankle) - _pos(pose, ankle)) < 2e-3  # the feet stay put on screen
    assert _display(res, "pelvis")[1] < _pos(pose, "pelvis")[1] - 0.08
    assert not limit_violations(res.pose)


def test_pelvis_drag_without_pins_is_blocked() -> None:
    drag = mp.begin_drag(Pose.rest(), "pelvis", FRONT, pin_overrides={"l_leg": False, "r_leg": False})
    res = mp.drag_to(drag, drag.anchor0 + np.array([0.0, -0.1, 0.0]))
    assert res.blocked == "no_pins" and np.allclose(res.pose.quat, Pose.rest().quat)


def test_lunge_by_pelvis_drag_over_a_pinned_stride() -> None:
    pose = presets.preset_pose("lunge")
    feet = {a: _pos(pose, a) for a in ("l_ankle", "r_ankle")}
    drag = mp.begin_drag(pose, "pelvis", SIDE)
    res = mp.drag_to(drag, drag.anchor0 + np.array([0.0, -0.04, 0.03]))
    assert drag.pins  # at least the front foot is planted
    for limb in drag.pins:
        ankle = mp.LIMB_END[limb]
        assert np.linalg.norm(_display(res, ankle) - feet[ankle]) < 3e-3


def test_chest_drag_bends_the_trunk_over_planted_feet() -> None:
    pose = Pose.rest()
    drag = mp.begin_drag(pose, "chest", SIDE)
    assert drag.mode == "spine"
    res = mp.drag_to(drag, drag.anchor0 + np.array([0.0, -0.15, 0.25]))  # fold forward
    neck_before, neck_after = _pos(pose, "neck"), _display(res, "neck")
    assert neck_after[2] > neck_before[2] + 0.08
    for ankle in ("l_ankle", "r_ankle"):
        assert np.linalg.norm(_display(res, ankle) - _pos(pose, ankle)) < 3e-3
    assert not limit_violations(res.pose)


def test_head_drag_tilts_the_neck_within_limits() -> None:
    pose = Pose.rest()
    drag = mp.begin_drag(pose, "head", FRONT)
    res = mp.drag_to(drag, drag.anchor0 + np.array([0.3, -0.3, 0.0]))  # far past the stop
    assert not limit_violations(res.pose)
    assert "neck" in _changed(pose, res.pose)
    assert _changed(pose, res.pose) <= {"pelvis", "spine", "chest", "neck", "head", "l_hip", "r_hip", "l_knee",
                                        "r_knee", "l_ankle", "r_ankle"}


# ================================================================================================================ depth
def test_depth_moves_the_handle_along_the_viewing_direction() -> None:
    pose = presets.preset_pose("t_pose")
    drag = mp.begin_drag(pose, "l_wrist", FRONT)
    res = mp.drag_to(drag, drag.depth_target(0.15))
    moved = _display(res, "l_wrist") - drag.anchor0
    assert moved[2] > 0.1 and abs(moved[1]) < 0.03


def test_ray_target_lies_on_the_view_plane_through_the_handle() -> None:
    pose = Pose.rest()
    drag = mp.begin_drag(pose, "r_wrist", FRONT, offset=np.array([0.0, 0.0, 0.0]))
    origin = drag.anchor0 + np.array([0.05, 0.1, 3.0])
    hit = drag.ray_target(origin, np.array([0.0, 0.0, -1.0]))
    assert np.allclose(hit, drag.anchor0 + np.array([0.05, 0.1, 0.0]), atol=1e-9)


# ============================================================================================================ symmetric
def test_symmetric_editing_mirrors_an_arm_drag() -> None:
    pose = Pose.rest()
    drag = mp.begin_drag(pose, "l_wrist", FRONT, symmetric=True)
    res = mp.drag_to(drag, drag.anchor0 + np.array([0.25, 0.45, 0.0]))
    l_w, r_w = _pos(res.pose, "l_wrist"), _pos(res.pose, "r_wrist")
    assert np.allclose(l_w * np.array([-1.0, 1.0, 1.0]), r_w, atol=2e-3)


def test_symmetric_trunk_edits_stay_in_the_sagittal_plane() -> None:
    drag = mp.begin_drag(Pose.rest(), "chest", FRONT, symmetric=True)
    res = mp.drag_to(drag, drag.anchor0 + np.array([0.2, -0.1, 0.0]))  # sideways pull is ignored
    assert abs(_pos(res.pose, "neck")[0] - _pos(res.pose, "pelvis")[0]) < 1e-3


# =============================================================================================================== mirror
def test_mirror_copy_and_flip() -> None:
    pose, _ = mp.snap_hand(Pose.rest(), "l", "hip")
    copied = mp.mirror_copy(pose, "l")
    l_w, r_w = _pos(copied, "l_wrist"), _pos(copied, "r_wrist")
    assert np.allclose(l_w * np.array([-1.0, 1.0, 1.0]), r_w, atol=1e-4)
    assert np.allclose(mp.mirror_copy(copied, "r").quat, copied.quat, atol=1e-6)
    flipped = mp.mirror_flip(pose)
    assert np.allclose(_pos(flipped, "r_wrist") * np.array([-1.0, 1.0, 1.0]), _pos(pose, "l_wrist"), atol=1e-4)
    assert np.allclose(mirror_pose(flipped).quat, pose.quat, atol=1e-6)
    with pytest.raises(ValueError):
        mp.mirror_copy(pose, "x")


# ================================================================================================================= snap
@pytest.mark.parametrize("target", mp.SNAP_TARGETS)
@pytest.mark.parametrize("side", ["l", "r"])
def test_snap_hand_moves_only_that_arm(side: str, target: str) -> None:
    base = presets.preset_pose("knee_lift") if target == "instep" else Pose.rest()
    pose, residual = mp.snap_hand(base, side, target)
    arms = {f"{side}_shoulder", f"{side}_elbow"}
    if target == "hand":  # a clasp the other hand cannot reach alone: both hands meet
        arms |= {"l_shoulder", "l_elbow", "r_shoulder", "r_elbow"}
    assert _changed(base, pose) <= arms
    assert not limit_violations(pose)
    if target in ("hip", "head", "hand", "elbow"):
        assert residual < 0.03, residual


def test_hands_on_hips_are_akimbo_and_a_clasp_meets_in_front() -> None:
    pose, residual = mp.snap_hand(Pose.rest(), "l", "hip")
    pose, residual_r = mp.snap_hand(pose, "r", "hip")
    assert residual < 0.01 and residual_r < 0.01
    for side, sx in (("l", 1.0), ("r", -1.0)):
        assert sx * (_pos(pose, f"{side}_elbow")[0] - _pos(pose, f"{side}_shoulder")[0]) > 0.08  # elbows out
    clasp, gap = mp.snap_hand(Pose.rest(), "l", "hand")
    fr = ik.body_frames(clasp)
    l_h, r_h = fr.landmarks[LANDMARK_INDEX["l_hand"]], fr.landmarks[LANDMARK_INDEX["r_hand"]]
    assert gap < 0.02 and np.linalg.norm(l_h - r_h) < 0.02
    assert abs(0.5 * (l_h[0] + r_h[0])) < 0.06 and min(l_h[2], r_h[2]) > 0.05  # in front, near the midline


def test_snap_behind_the_head_puts_the_palm_behind_the_ear_line() -> None:
    pose, residual = mp.snap_hand(Pose.rest(), "l", "head")
    fr = ik.body_frames(pose)
    palm = fr.landmarks[LANDMARK_INDEX["l_hand"]]
    ears = fr.landmarks[LANDMARK_INDEX["ear_mid"]]
    assert palm[2] < ears[2] and palm[1] > ears[1] - 0.02 and residual < 0.03


def test_snap_rejects_unknown_targets() -> None:
    with pytest.raises(ValueError):
        mp.snap_hand(Pose.rest(), "l", "nose")


# =============================================================================================================== angles
def test_reset_joints_and_angle_edits_are_clamped() -> None:
    pose = presets.preset_pose("arms_up")
    reset = mp.reset_joints(pose, mp.RESET_JOINTS["l_wrist"])
    assert np.allclose(reset.quat[JOINT_INDEX["l_shoulder"]], (1, 0, 0, 0))
    assert not np.allclose(reset.quat[JOINT_INDEX["r_shoulder"]], (1, 0, 0, 0))
    bent = mp.set_joint_angle(Pose.rest(), "l_elbow", "flexion", 400.0)
    lo, hi = mp.angle_limits("l_elbow", "flexion")
    assert mp.joint_angles(bent, "l_elbow")["flexion"] == pytest.approx(hi, abs=0.05)
    with pytest.raises(ValueError):
        mp.set_joint_angle(Pose.rest(), "l_elbow", "abduction", 10.0)
    rows = mp.angle_rows(bent, "l_wrist")
    assert {r["joint"] for r in rows} == {"l_shoulder", "l_elbow", "l_wrist"}
    flex = next(r for r in rows if r["joint"] == "l_elbow" and r["angle"] == "flexion")
    assert flex["atLimit"] and flex["lo"] == lo and flex["hi"] == hi


def test_every_handle_has_panel_reset_and_segment_tables() -> None:
    for h in mp.HANDLES:
        assert h in mp.PANEL_JOINTS and h in mp.RESET_JOINTS and h in mp.HANDLE_SEGMENTS
    pins = mp.effective_pins(Pose.rest(), {"l_arm": True, "r_leg": False, "nonsense": True})
    assert pins == {"l_leg", "l_arm"}
