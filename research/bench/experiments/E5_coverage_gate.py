"""E5 - The coverage gate: misleading scores with and without it, and whether its instruction helps.

research/notes/P4_prior_art_round2.md section 4.3 (E5) and section 3.3 (C5: "coverage gate: measured evidence / the
best evidence the view permits; below a threshold, show an instruction instead of a number"). Prior art found for the
*idea* of withholding: Harmonix (pause when "too much of the skeleton is occluded"), LG EP4467209A1 [0058] (full body
not recognised -> ask to adjust position), Huawei EP4604083A1 (all 17 keypoints present), Sword EP4383194A1
[0042]-[0044] (reposition request on ratio drift). The fair prior-art gate is therefore a *keypoint-count gate*:
withhold when fewer than a share kappa of the 17 COCO keypoints are detected with confidence >= c. Its thresholds are
swept and the best setting is reported (most favourable to the baseline).

Synthetic visitors (every forward leg of the library, progress u in {0, 0.5, 1}) in five scenarios:

* S0 clean - at the planned facing (+-10 deg), 2-3 m;
* S1 turned - absolute headings -90, -45, 0, 45, 90, 180 deg: limbs hidden behind the torso, motion along the line of
  sight;
* S2 dropout - at the planned facing; every provided landmark dropped with p = 0.15 / 0.30 / 0.50, or one whole limb;
* S3 truncation - too close (1.2-1.8 m) and/or off-centre (x +-0.8 m): parts of the body leave the image (product
  rule: out-of-frame landmarks keep 10 % of their confidence);
* S4 low-confidence noise - 30 % of landmarks get confidence U(0.15, 0.45) and 4x the noise.

In every scenario, self-occlusion is the actual line of sight from the camera to the synthetic body
(``posekiosk.kinematics.body_volume``), and a landmark with visibility < 0.5 is reported by one of four perception models:
``drop`` (confidence 0), ``hall_noise`` (confidence U(0.05, 0.6), position = truth + N(0, 3 % of height)),
``hall_prior`` (same confidence, position = where the landmark is in neutral standing + the same noise: the network
fills in a typical pose), ``hall_confident`` (confidence U(0.5, 0.9), position as hall_prior). Partially visible
landmarks (0.5-1) report confidence = visibility. The reported sigma_px is the nominal one for every landmark
(the perception layer does not flag hallucinations through its uncertainty; sensitivity S1h reports 3 % of height for
hallucinated landmarks instead).

Scored by the product runner (``ExerciseRunner._measure``, 3 frames) with the gate (as shipped) and without it
(``GradeParams(gate_lo=-2, gate_hi=-1)``: same achievement and compliance, gate factor 1, always displayed).

Misleading (defined before the run): a *displayed* score s with true achievement u (the slerp progress) is misleading
if |s - u| > 0.3, or u = 0 and s >= 0.70 (a pass while at baseline), or u = 1 and s < 0.70 (a fail while holding the
goal); 0.70 is the product's pass line (theta_in). A withheld score (gate closed, ``can_see`` false) is never
misleading; it is a cost, counted separately.

Instruction simulation: when the product gate is closed, the app shows "I can't see you well - take a step back"
(posekiosk/app/session/flow.py on ``cannot_see``) and the runner adds a turn cue toward the recommended facing when the
fitted heading is outside the acceptable range (``RunnerState.facing_ok``). Policies: ``as_cued`` (step back 0.5 m,
plus turn to the recommended facing with N(0, 10 deg) error if a turn cue is shown; up to 3 rounds while the gate stays
closed), ``step_only`` (up to 3 steps of 0.5 m), ``turn_only`` (one turn). Success = the gate reopens.

Usage::

    python research\\bench\\experiments\\E5_coverage_gate.py [--quick] [--no-wait]
"""
from __future__ import annotations

import ctypes
import os
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
if sys.platform == "win32":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)

import argparse  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import E4E5_common as C  # noqa: E402
from posekiosk.core.skeleton_def import (  # noqa: E402
    DERIVED_PAIRS,
    LANDMARK_INDEX,
    NUM_BASE_LANDMARKS,
    SEGMENT_CHILD,
    SEGMENT_PARENT,
)
from posekiosk.core.types import Pose  # noqa: E402

EXP = 5
U_LEVELS = (0.0, 0.5, 1.0)
N_FRAMES = 3
PERCEPTION = ("drop", "hall_noise", "hall_prior", "hall_confident")
SCENARIOS: dict[str, tuple] = {
    "S0_clean": ("planned",),
    "S1_turned": (-90, -45, 0, 45, 90, 180),
    "S2_dropout": ("p15", "p30", "p50", "limb"),
    "S3_truncation": ("close",),
    "S4_lowconf": ("lowconf",),
    "S1h_honest_sigma": (-90, -45, 0, 45, 90, 180),
}
DRAWS_FULL = {"S0_clean": 5, "S1_turned": 3, "S2_dropout": 3, "S3_truncation": 5, "S4_lowconf": 3,
              "S1h_honest_sigma": 2}
PERCEPTION_FOR = {"S1h_honest_sigma": ("hall_noise", "hall_prior")}
HALL_SD_FRAC = 0.03  #: hallucinated position error, share of the person's image height
LIMBS = {
    "l_arm": ("l_elbow", "l_wrist", "l_hand"), "r_arm": ("r_elbow", "r_wrist", "r_hand"),
    "l_leg": ("l_knee", "l_ankle", "l_heel", "l_big_toe"), "r_leg": ("r_knee", "r_ankle", "r_heel", "r_big_toe"),
    "head": ("nose", "l_eye", "r_eye", "l_ear", "r_ear"),
}
STEP_M = 0.5
MAX_ROUNDS = 3
TURN_SD_DEG = 10.0
DIST_CAP = 4.0
#: Responses to a closed gate. 'stay' is the control: no movement, the measurement is simply repeated.
POLICIES = ("as_cued", "step_only", "turn_only", "stay")
#: The coverage-only switch of the 'hard' columns: the lower bound 0.35 of the attenuation band the engine shipped when
#: E5 was first run (the ablation that showed a switch beats the band). Since scoring v2 fix 1 the product's gate is
#: itself a switch - at ``GradeParams().gate_lo`` (0.525, checked at start-up) on the judged coverage, and only when the
#: frame reported what the view shows clearly - so the 'gate' columns are the shipped switch and 'hard' is this
#: historical coverage-only reference.
HARD_LO = 0.35
SHIPPED_GATE = 0.525  #: GradeParams().gate_lo == gate_hi (the shipped switch; checked against the product at start-up)


def misleading(s: np.ndarray, u: np.ndarray) -> np.ndarray:
    s = np.asarray(s, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    return (np.abs(s - u) > 0.3) | ((u == 0.0) & (s >= C.PASS)) | ((u == 1.0) & (s < C.PASS))


# ===================================================================================================== a visitor
class Setup:
    """Everything random about one visitor configuration (shared by its three progress levels)."""

    def __init__(self, scen: str, sub, pmodel: str, rng: np.random.Generator, compiled, camera_name: str,
                 stature: float):
        self.scen, self.sub, self.pmodel, self.cam_name = scen, sub, pmodel, camera_name
        self.camera = C.CAMERAS[camera_name]
        self.scale = C.make_scale(stature, rng)
        facing = float(compiled.facing)
        self.facing = facing
        if scen in ("S1_turned", "S1h_honest_sigma"):
            self.heading = math.radians(float(sub) + rng.uniform(-5.0, 5.0))
        else:
            self.heading = facing + math.radians(rng.uniform(-10.0, 10.0))
        if scen == "S3_truncation":
            self.dist = float(rng.uniform(1.2, 1.8))
            self.x = float(rng.uniform(-0.8, 0.8))
        else:
            self.dist = float(rng.uniform(2.0, 3.0))
            self.x = float(rng.uniform(-0.25, 0.25))
        nb = NUM_BASE_LANDMARKS
        # perception randomness, fixed for the configuration (a static pose is reported consistently)
        if pmodel == "hall_confident":
            self.c_hall = rng.uniform(0.5, 0.9, size=nb)
        else:
            self.c_hall = rng.uniform(0.05, 0.6, size=nb)
        self.off_hall = rng.normal(0.0, 1.0, size=(nb, 2))
        self.rng = rng

    def draw_perturbation(self, rng: np.random.Generator) -> dict:
        """Scenario perturbation (dropout mask / low-confidence subset); redrawn after a repositioning."""
        nb = NUM_BASE_LANDMARKS
        out = {"drop": np.zeros(nb, dtype=bool), "low": np.zeros(nb, dtype=bool), "c_low": np.ones(nb)}
        if self.scen == "S2_dropout":
            if self.sub == "limb":
                limb = list(LIMBS)[int(rng.integers(0, len(LIMBS)))]
                for n in LIMBS[limb]:
                    out["drop"][LANDMARK_INDEX[n]] = True
                out["limb"] = limb
            else:
                p = {"p15": 0.15, "p30": 0.30, "p50": 0.50}[self.sub]
                out["drop"] = (rng.random(nb) < p) & C.PROVIDED
        elif self.scen == "S4_lowconf":
            out["low"] = (rng.random(nb) < 0.30) & C.PROVIDED
            out["c_low"] = rng.uniform(0.15, 0.45, size=nb)
        return out


def observe(st: Setup, q: np.ndarray, root: np.ndarray, heading: float, pert: dict, rng: np.random.Generator,
            n_frames: int = N_FRAMES) -> tuple[list, dict]:
    """Frames of the synthetic visitor under the scenario's perception model."""
    cam, scale = st.camera, st.scale
    px = C.person_px(cam, root, scale.stature_m)
    sigma = C.NOISE_FRAC * px
    vis = C.actual_visibility(q, scale, cam, root, heading)[:NUM_BASE_LANDMARKS]
    occl = (vis < 0.5) & C.PROVIDED
    partial = (vis >= 0.5) & (vis < 1.0) & C.PROVIDED
    true_xy = C.projected(q, scale, cam, root, heading)[:NUM_BASE_LANDMARKS]
    prior_xy = C.projected(Pose.rest().quat, scale, cam, root, heading)[:NUM_BASE_LANDMARKS]
    outside = ((true_xy[:, 0] < 0) | (true_xy[:, 0] > cam.width) | (true_xy[:, 1] < 0) | (true_xy[:, 1] > cam.height))
    hall = st.pmodel != "drop"
    sd_h = HALL_SD_FRAC * px
    frames = []
    for _ in range(n_frames):
        z = C.unit_noise(rng, "gauss")
        obs = C.observation(q, scale, cam, root, heading, sigma, z)  # includes layout and edge rule
        xy = obs.xy[:NUM_BASE_LANDMARKS]
        conf = obs.conf[:NUM_BASE_LANDMARKS]
        edge = np.where(outside, 0.1, 1.0)
        # self-occlusion (actual line of sight)
        conf[partial] = np.minimum(conf[partial], vis[partial] * edge[partial])
        if hall:
            src = true_xy if st.pmodel == "hall_noise" else prior_xy
            xy[occl] = (src[occl] + sd_h * st.off_hall[occl] + sigma * z[occl]).astype(np.float32)
            conf[occl] = (st.c_hall[occl] * edge[occl]).astype(np.float32)
            if st.scen == "S1h_honest_sigma":
                obs.sigma_px[:NUM_BASE_LANDMARKS][occl] = float(math.hypot(sd_h, sigma))
        else:
            conf[occl] = 0.0
        # scenario perturbations
        conf[pert["drop"]] = 0.0
        low = pert["low"] & (conf > 0)
        if low.any():
            conf[low] = (pert["c_low"][low] * edge[low]).astype(np.float32)
            xy[low] += (math.sqrt(15.0) * sigma * C.unit_noise(rng, "gauss")[low]).astype(np.float32)  # total SD 4 sigma
        conf[~C.PROVIDED] = 0.0
        C.refill(obs)
        frames.append(obs)
    last = frames[-1]
    info = {
        "n_occluded": int(occl.sum()), "n_out_of_frame": int((outside & C.PROVIDED).sum()),
        "n_dropped": int(pert["drop"].sum()), "n_lowconf": int(pert["low"].sum()),
        "frac_kp15": float((last.conf[C.COCO_IDX] >= 0.15).mean()),
        "frac_kp50": float((last.conf[C.COCO_IDX] >= 0.50).mean()),
        "occl_mask": occl,
    }
    return frames, info


def score(st: Setup, visitor: C.Visitor, leg: C.LegRef, q: np.ndarray, dist: float, heading: float, pert: dict,
          rng: np.random.Generator) -> tuple[C.PosekioskResult, dict]:
    root = np.array([st.x, 0.0, -dist], dtype=np.float32)
    frames, info = observe(st, q, root, heading, pert, rng)
    res = visitor.evaluate(leg, frames, root, ablations=("nogate",))
    act_lm = np.zeros(NUM_BASE_LANDMARKS, dtype=bool)
    for s in np.flatnonzero(res.active):
        for lm in (int(SEGMENT_PARENT[s]), int(SEGMENT_CHILD[s])):
            if lm < NUM_BASE_LANDMARKS:
                act_lm[lm] = True
            else:  # derived midpoint (shoulder_mid, hip_mid, ear_mid, eye_mid): both of its parents
                act_lm[DERIVED_PAIRS[lm - NUM_BASE_LANDMARKS]] = True
    info["n_occ_active"] = int((info["occl_mask"] & act_lm).sum())
    del info["occl_mask"]
    return res, info


# ===================================================================================================== simulation
def simulate(items, reports_by_cam, quick: bool) -> tuple[list[dict], list[dict]]:
    rows: list[dict] = []
    instr: list[dict] = []
    cams = list(C.CAMERAS)
    scen_names = list(SCENARIOS)
    draws = {k: (1 if quick else v) for k, v in DRAWS_FULL.items()}
    cfg = 0
    for sc_i, scen in enumerate(scen_names):
        if quick and scen == "S1h_honest_sigma":
            continue
        t0 = time.time()
        subs = SCENARIOS[scen]
        pmodels = PERCEPTION_FOR.get(scen, PERCEPTION)
        for ex_i, it in enumerate(items):
            for sub_i, sub in enumerate(subs):
                for p_i, pm in enumerate(pmodels):
                    for dr in range(draws[scen]):
                        rng = C.rng_for(EXP, sc_i, ex_i, sub_i, p_i, dr)
                        cam_name = cams[int(rng.integers(0, len(cams)))] if not quick else "P20_20"
                        rep = reports_by_cam[cam_name][it.ex.id]
                        compiled = rep.compiled
                        legs = [lg for lg in C.distinct_legs(compiled, rep) if not lg.returning]
                        stature = float(C.STATURES[int(rng.integers(0, len(C.STATURES)))])
                        st = Setup(scen, sub, pm, rng, compiled, cam_name, stature)
                        visitor = C.Visitor(compiled, st.scale, st.camera)
                        for leg_i, leg in enumerate(legs):
                            cfg += 1
                            pert0 = st.draw_perturbation(C.rng_for(EXP, sc_i, ex_i, sub_i, p_i, dr, leg_i, 1))
                            q0 = np.asarray(compiled.poses[leg.plan.start].pose.quat, dtype=np.float32)
                            q1 = np.asarray(compiled.poses[leg.plan.goal].pose.quat, dtype=np.float32)
                            for u in U_LEVELS:
                                q = C.pose_at(q0, q1, u)
                                frng = C.rng_for(EXP, sc_i, ex_i, sub_i, p_i, dr, leg_i, 2)  # same noise across u
                                res, info = score(st, visitor, leg, q, st.dist, st.heading, pert0, frng)
                                row = {
                                    "cfg": cfg, "scenario": scen, "sub": str(sub), "pmodel": pm,
                                    "exercise": it.ex.id, "leg": leg.leg_id, "camera": cam_name,
                                    "stature": round(st.scale.stature_m, 4), "dist": round(st.dist, 3),
                                    "x": round(st.x, 3), "heading_deg": round(math.degrees(st.heading), 2),
                                    "facing_deg": round(math.degrees(st.facing), 1),
                                    "heading_off_deg": round(math.degrees(math.atan2(math.sin(st.heading - st.facing),
                                                                                     math.cos(st.heading - st.facing))), 2),
                                    "u": u, "score": res.score, "nogate": res.extra["nogate"],
                                    "A": res.achievement, "C": res.compliance, "coverage": res.coverage,
                                    "gate": res.gate, "can_see": int(res.can_see), "critical": int(res.critical),
                                    "facing_ok": int(res.facing_ok), "fit": res.fit,
                                    "heading_err_deg": round(math.degrees(math.atan2(math.sin(res.heading - st.heading),
                                                                                     math.cos(res.heading - st.heading))), 2),
                                    "n_active": int(res.active.sum()), **info,
                                    "limb": pert0.get("limb", ""),
                                }
                                rows.append(row)
                                if not res.can_see:
                                    instr += instruct(st, visitor, leg, q, u, res, row, sc_i, ex_i, sub_i, p_i, dr,
                                                      leg_i)
        print(f"  {scen}: {time.time() - t0:.0f} s, {len(rows)} rows, {len(instr)} instruction rows", flush=True)
    return rows, instr


def instruct(st: Setup, visitor: C.Visitor, leg: C.LegRef, q: np.ndarray, u: float, res0: C.PosekioskResult,
             row0: dict, *keys) -> list[dict]:
    """Simulate the visitor following the instruction the closed gate produces (see the module docstring)."""
    out = []
    for pol_i, policy in enumerate(POLICIES):
        rng = C.rng_for(EXP, *keys, 3, int(u * 4), pol_i)
        dist, heading = st.dist, st.heading
        facing_ok = res0.facing_ok
        rounds = 1 if policy == "turn_only" else MAX_ROUNDS
        res = res0
        success_r1 = False
        turned = False
        for r in range(1, rounds + 1):
            if policy in ("as_cued", "step_only"):
                dist = min(dist + STEP_M, DIST_CAP)
            if policy == "turn_only" or (policy == "as_cued" and not facing_ok):
                heading = st.facing + math.radians(rng.normal(0.0, TURN_SD_DEG))
                turned = True
            # A detector failure (S2) or a low-confidence subset (S4) is redrawn at every new measurement, also for
            # the 'stay' control (the visitor does nothing; only time passes) - so stay measures recovery by chance.
            pert = st.draw_perturbation(rng)
            res, info = score(st, visitor, leg, q, dist, heading, pert, rng)
            facing_ok = res.facing_ok
            if r == 1:
                success_r1 = res.can_see
            if res.can_see:
                break
        disp_ok = bool(res.can_see) and not bool(misleading(np.array([res.score]), np.array([u]))[0])
        out.append({
            "cfg": row0["cfg"], "scenario": row0["scenario"], "sub": row0["sub"], "pmodel": row0["pmodel"],
            "exercise": row0["exercise"], "leg": row0["leg"], "camera": row0["camera"], "u": u, "policy": policy,
            "facing_cue_before": int(not res0.facing_ok), "turned": int(turned),
            "coverage_before": res0.coverage, "success_r1": int(success_r1), "success": int(res.can_see),
            "rounds": r, "coverage_after": res.coverage, "full_after": int(res.coverage >= 0.70),
            "score_after": res.score, "useful_after": int(disp_ok), "dist_after": round(dist, 2),
            "heading_after_deg": round(math.degrees(heading), 1),
        })
    return out


# ===================================================================================================== analysis
def cols(rows: list[dict]) -> dict[str, np.ndarray]:
    return {k: np.array([r[k] for r in rows]) for k in rows[0].keys()}


def rate(mask: np.ndarray, seed: int = 0) -> tuple[float, float, float]:
    return C.boot_ci(mask.astype(np.float64), seed=seed)


def gate_curves(d: dict, sel: np.ndarray) -> dict:
    """Withheld / misleading / useful rates of hard gates on POSEKIOSK's coverage and on prior-art keypoint counts, all
    applied to the same ungated product score."""
    s_n = d["nogate"][sel].astype(np.float64)
    u = d["u"][sel].astype(np.float64)
    mis = misleading(s_n, u)
    n = s_n.size
    out = {"coverage": [], "kp15": [], "kp50": []}
    for t in [-0.01] + list(np.round(np.arange(0.0, 0.951, 0.025), 3)):  # -0.01 = no gate (nothing withheld)
        disp = d["coverage"][sel] > t
        out["coverage"].append((float(t), float((~disp).mean()), float((disp & mis).mean()), float((disp & ~mis).mean())))
    for key, col in (("kp15", "frac_kp15"), ("kp50", "frac_kp50")):
        for kap in np.round(np.arange(0.0, 1.001, 1.0 / 17.0), 4):
            disp = d[col][sel] >= kap - 1e-9
            out[key].append((float(kap), float((~disp).mean()), float((disp & mis).mean()), float((disp & ~mis).mean())))
    out["n"] = n
    return out


def best_at_budget(curve: list[tuple], budget: float) -> tuple[float, float, float, float] | None:
    """The threshold with the lowest misleading rate whose withheld rate is within ``budget``."""
    ok = [c for c in curve if c[1] <= budget + 1e-12]
    if not ok:
        return None
    return min(ok, key=lambda c: (c[2], c[1]))


def analyse(rows: list[dict], instr: list[dict], out_dir: Path, seed: int = 11) -> dict:
    d = cols(rows)
    u = d["u"].astype(np.float64)
    can = d["can_see"].astype(bool)
    mis_p = can & misleading(d["score"], u)
    mis_n = misleading(d["nogate"], u)
    # Coverage-only switch (the historical reference, HARD_LO): withhold at or below 0.35, otherwise show the ungated
    # score - no reported-share requirement (computed here from the product's outputs).
    can_h = d["coverage"].astype(np.float64) > HARD_LO
    mis_h = can_h & misleading(d["nogate"], u)
    # Silent attenuation: the gate is open (no 'cannot see' message, no instruction) but its smoothstep factor alone
    # turns a goal that the ungated grade passes into a displayed fail.
    silent_ff = can & (u == 1.0) & (d["score"] < C.PASS) & (d["nogate"] >= C.PASS)
    # Reviewer fix (2026-11-15): with the gate open the runner still shows its turn cue when the fitted heading is outside
    # the facing range (RunnerState.facing_ok false), so only silent false fails with facing_ok are truly without a cue.
    silent_nocue = silent_ff & d["facing_ok"].astype(bool)
    end = (u == 0.0) | (u == 1.0)
    summary: dict = {"n_rows": len(rows), "n_instruction_rows": len(instr)}
    lines: list[str] = []

    # ---- Table 1: per scenario / condition --------------------------------------------------------------------------
    groups = []
    for scen in SCENARIOS:
        s_sel = d["scenario"] == scen
        if not s_sel.any():
            continue
        groups.append((scen, "all", "all", s_sel))
        for sub in SCENARIOS[scen]:
            groups.append((scen, str(sub), "all", s_sel & (d["sub"] == str(sub))))
        for pm in PERCEPTION:
            sel = s_sel & (d["pmodel"] == pm)
            if sel.any():
                groups.append((scen, "all", pm, sel))
    pert = np.isin(d["scenario"], ["S1_turned", "S2_dropout", "S3_truncation", "S4_lowconf"])
    groups.append(("S1-S4 pooled", "all", "all", pert))
    groups.append(("all (S0-S4)", "all", "all", pert | (d["scenario"] == "S0_clean")))
    tab = {}
    body = []
    for scen, sub, pm, sel in groups:
        if not sel.any():
            continue
        diff = mis_n[sel].astype(float) - mis_p[sel].astype(float)
        ent = {
            "n": int(sel.sum()),
            "coverage_mean": float(d["coverage"][sel].mean()),
            "withheld": rate(~can[sel], seed),
            "misleading_gated": rate(mis_p[sel], seed),
            "misleading_ungated": rate(mis_n[sel], seed),
            "reduction": C.boot_ci(diff, seed=seed),
            "useful_gated": rate(can[sel] & ~mis_p[sel], seed),
            "useful_ungated": rate(~mis_n[sel], seed),
            "endpoint_misleading_gated": rate(mis_p[sel & end], seed),
            "endpoint_misleading_ungated": rate(mis_n[sel & end], seed),
            "false_pass_rest_ungated": rate((d["nogate"][sel & (u == 0)] >= C.PASS), seed),
            "false_pass_rest_gated": rate(can[sel & (u == 0)] & (d["score"][sel & (u == 0)] >= C.PASS), seed),
            "false_fail_goal_ungated": rate((d["nogate"][sel & (u == 1)] < C.PASS), seed),
            "false_fail_goal_gated": rate(can[sel & (u == 1)] & (d["score"][sel & (u == 1)] < C.PASS), seed),
            "withheld_at_goal": rate(~can[sel & (u == 1)], seed),
            "silent_false_fail_at_goal": rate(silent_ff[sel & (u == 1)], seed),
            "silent_false_fail_no_turn_cue_at_goal": rate(silent_nocue[sel & (u == 1)], seed),
            "withheld_hard": rate(~can_h[sel], seed),
            "misleading_hard": rate(mis_h[sel], seed),
            "useful_hard": rate(can_h[sel] & ~mis_h[sel], seed),
            "reduction_hard": C.boot_ci(mis_n[sel].astype(float) - mis_h[sel].astype(float), seed=seed),
        }
        tab[f"{scen}|{sub}|{pm}"] = ent
        body.append([scen, sub, pm, ent["n"], f"{ent['coverage_mean']:.2f}", C.fmt_ci(ent["withheld"], 2),
                     C.fmt_ci(ent["misleading_ungated"], 2), C.fmt_ci(ent["misleading_gated"], 2),
                     C.fmt_ci(ent["reduction"], 2), f"{ent['useful_ungated'][0]:.2f}", f"{ent['useful_gated'][0]:.2f}",
                     f"{ent['withheld_hard'][0]:.2f}", C.fmt_ci(ent["misleading_hard"], 2),
                     f"{ent['useful_hard'][0]:.2f}"])
    summary["by_condition"] = tab
    lines += ["## Table 1 - misleading scores with and without the gate", "",
              "Rates are shares of all trials of the condition (a withheld score is not misleading). 'reduction' = "
              "misleading without gate minus with gate, paired on the same trials. useful = displayed and not "
              "misleading. 'gate' = the shipped gate: a withhold / show switch at judged coverage 0.525 that also needs "
              "the frame to report what the view shows clearly (scoring v2). 'hard' = the coverage signal alone as a "
              "switch at 0.35 - the lower bound of the attenuation band the engine shipped when E5 was first run (the "
              "ablation that led to the switch). 95 % bootstrap CIs.", "",
              C.md_table(["scenario", "condition", "perception", "n", "mean cov.", "withheld (gated)",
                          "misleading, no gate", "misleading, gate", "reduction", "useful, no gate",
                          "useful, gate", "withheld, hard", "misleading, hard", "useful, hard"], body), ""]
    # Reviewer addition (2026-11-15): the 'all (S0-S4)' row pools trials, so the scenario mix is S1 42 %, S2 28 %,
    # S0 12 %, S3 12 %, S4 7 % of the weight. One weight per scenario, for comparison (point estimates):
    main5 = ("S0_clean", "S1_turned", "S2_dropout", "S3_truncation", "S4_lowconf")
    eqw = {k: float(np.mean([tab[f"{s}|all|all"][k][0] for s in main5]))
           for k in ("withheld", "misleading_ungated", "misleading_gated", "misleading_hard")}
    shares = {s: float((d["scenario"] == s).sum()) / float((pert | (d["scenario"] == "S0_clean")).sum()) for s in main5}
    summary["pooled_equal_scenario_weights"] = {"rates": eqw, "trial_weight_shares": shares}
    lines += ["Pooled with one weight per scenario (reviewer addition; the 'all (S0-S4)' row above weights scenarios by "
              "their trial counts: " + ", ".join(f"{s} {shares[s]:.0%}" for s in main5) + "):", "",
              C.md_table(["pooling", "withheld (gated)", "misleading, no gate", "misleading, shipped gate",
                          "misleading, hard"],
                         [["equal scenario weights", f"{eqw['withheld']:.3f}", f"{eqw['misleading_ungated']:.3f}",
                           f"{eqw['misleading_gated']:.3f}", f"{eqw['misleading_hard']:.3f}"],
                          ["trial weights (row 'all (S0-S4)')", f"{tab['all (S0-S4)|all|all']['withheld'][0]:.3f}",
                           f"{tab['all (S0-S4)|all|all']['misleading_ungated'][0]:.3f}",
                           f"{tab['all (S0-S4)|all|all']['misleading_gated'][0]:.3f}",
                           f"{tab['all (S0-S4)|all|all']['misleading_hard'][0]:.3f}"]]), ""]

    # ---- Table 2: endpoint errors ------------------------------------------------------------------------------------
    body = []
    for key in ("S0_clean|all|all", "S1_turned|all|all", "S2_dropout|all|all", "S3_truncation|all|all",
                "S4_lowconf|all|all", "S1-S4 pooled|all|all"):
        if key not in tab:
            continue
        e = tab[key]
        body.append([key.split("|")[0], C.fmt_ci(e["false_pass_rest_ungated"], 3), C.fmt_ci(e["false_pass_rest_gated"], 3),
                     C.fmt_ci(e["false_fail_goal_ungated"], 3), C.fmt_ci(e["false_fail_goal_gated"], 3),
                     C.fmt_ci(e["withheld_at_goal"], 3), C.fmt_ci(e["silent_false_fail_at_goal"], 3),
                     C.fmt_ci(e["silent_false_fail_no_turn_cue_at_goal"], 3)])
    lines += ["## Table 2 - the two endpoint errors", "",
              "False pass = visitor still in the baseline pose but score >= 0.70; false fail = visitor holding the goal "
              "but a displayed score < 0.70 (gated: only displayed scores count; 'withheld at goal' is the price). "
              "Silent = the gate is open (no 'cannot see' message) and only its attenuation turned a passing ungated "
              "grade into a displayed fail. '... no turn cue' (reviewer addition) = of those, the ones where the runner "
              "did not show its facing cue either (facing_ok).", "",
              C.md_table(["scenario", "false pass, no gate", "false pass, gate", "false fail, no gate",
                          "false fail, gate", "withheld at goal", "silent false fail at goal",
                          "... with no turn cue either"], body), ""]

    # ---- Table 3: gating signal, POSEKIOSK coverage vs prior-art keypoint count ---------------------------------------------
    sig = {}
    body = []
    for name, sel in (("all (S0-S4)", pert | (d["scenario"] == "S0_clean")), ("S1-S4 pooled", pert),
                      ("S1_turned", d["scenario"] == "S1_turned"), ("S2_dropout", d["scenario"] == "S2_dropout"),
                      ("S3_truncation", d["scenario"] == "S3_truncation"), ("S4_lowconf", d["scenario"] == "S4_lowconf"),
                      ("S0_clean", d["scenario"] == "S0_clean")):
        if not sel.any():
            continue
        ok = ~mis_n[sel]
        ent = {}
        for sname, col in (("coverage", "coverage"), ("kp15", "frac_kp15"), ("kp50", "frac_kp50")):
            v = d[col][sel].astype(np.float64)
            ent[f"auc_{sname}"] = C.auc_ci(v[ok], v[~ok], n_boot=400, seed=seed)
        curves = gate_curves(d, sel)
        ent["curves"] = curves
        prod_w = float((~can[sel]).mean())
        prod_m = float(mis_p[sel].mean())
        ent["product"] = {"withheld": prod_w, "misleading": prod_m}
        budgets = {}
        for b in (0.05, 0.10, 0.20, 0.30, round(prod_w, 3)):
            budgets[str(b)] = {k: best_at_budget(curves[k], b) for k in ("coverage", "kp15", "kp50")}
        ent["best_at_budget"] = budgets
        sig[name] = ent
        bb = budgets[str(round(prod_w, 3))]

        def fmt(c):
            return "n/a" if c is None else f"{c[2]:.3f} (W {c[1]:.2f}, t {c[0]:.2f})"
        body.append([name, C.fmt_ci(ent["auc_coverage"]), C.fmt_ci(ent["auc_kp15"]), C.fmt_ci(ent["auc_kp50"]),
                     f"{prod_w:.3f}", f"{prod_m:.3f}", fmt(bb["coverage"]), fmt(bb["kp15"]), fmt(bb["kp50"])])
    summary["gate_signals"] = sig
    lines += ["## Table 3 - which signal knows when the number is wrong? POSEKIOSK coverage vs prior-art keypoint count", "",
              "AUC: how well each signal separates trials whose ungated score is fine from trials whose ungated score is "
              "misleading (1 = perfectly, 0.5 = not at all). Then every gate is applied as a hard threshold to the same "
              "ungated score; for the withheld budget W of the shipped gate, the lowest misleading rate each signal can "
              "reach with its best threshold (most favourable to the keypoint-count baseline). kp15 / kp50 = share of "
              "the 17 COCO keypoints with confidence >= 0.15 / 0.5 (Harmonix-, LG- and Huawei-style rules).", "",
              C.md_table(["trials", "AUC coverage", "AUC kp>=0.15", "AUC kp>=0.5", "W shipped", "M shipped",
                          "M coverage@W", "M kp15@W", "M kp50@W"], body), ""]
    body = []
    for name in ("all (S0-S4)", "S1-S4 pooled"):
        if name not in sig:
            continue
        for b in ("0.05", "0.1", "0.2", "0.3"):
            bb = sig[name]["best_at_budget"][b]
            body.append([name, b] + [("n/a" if bb[k] is None else f"{bb[k][2]:.3f} / {bb[k][3]:.3f}")
                                     for k in ("coverage", "kp15", "kp50")])
    lines += ["Misleading / useful rate at fixed withheld budgets (best threshold of each signal):", "",
              C.md_table(["trials", "budget W", "coverage", "kp>=0.15", "kp>=0.5"], body), ""]

    # ---- Table 4: what closes the gate (line of sight vs hidden landmarks) --------------------------------------------------
    clos = {}
    body = []
    for scen in ("S0_clean", "S1_turned"):
        sel = (d["scenario"] == scen) & ~can
        if not sel.any():
            continue
        no_occ_act = sel & (d["n_occ_active"] == 0)
        count_open = no_occ_act & (d["frac_kp15"] >= 1.0 - 1e-9)
        # Reviewer fix (2026-11-15): the last column used to count misleading grades among *all* closures with no
        # active landmark hidden (no_occ_act), while the table and the README read it as a subset of the count-gate-open
        # closures. Both counts are now reported, each with its own denominator.
        ent = {"closed": int(sel.sum()), "closed_no_active_landmark_hidden": int(no_occ_act.sum()),
               "of_which_count_gate_kp15_full": int(count_open.sum()),
               "of_which_ungated_misleading": int((no_occ_act & mis_n).sum()),
               "of_count_gate_open_ungated_misleading": int((count_open & mis_n).sum())}
        clos[scen] = ent
        body.append([scen, ent["closed"], ent["closed_no_active_landmark_hidden"], ent["of_which_ungated_misleading"],
                     ent["of_which_count_gate_kp15_full"], ent["of_count_gate_open_ungated_misleading"]])
    summary["closures"] = clos
    lines += ["## Table 4 - gate closures with no moving landmark hidden (motion the view cannot measure)", "",
              C.md_table(["scenario", "gate closed", "(a) no landmark of an active segment hidden",
                          "(a) and ungated score misleading", "(b) = (a) and all 17 keypoints detected (count gate open)",
                          "(b) and ungated score misleading"], body), ""]

    # ---- Table 5: following the instruction ----------------------------------------------------------------------------------
    if instr:
        e = cols(instr)
        itab = {}
        body = []
        for scen in list(SCENARIOS) + ["all"]:
            s_sel = np.ones(len(instr), dtype=bool) if scen == "all" else (e["scenario"] == scen)
            if not s_sel.any():
                continue
            itab[scen] = {}
            row = [scen, int((s_sel & (e["policy"] == "as_cued")).sum())]
            for pol in POLICIES:
                sel = s_sel & (e["policy"] == pol)
                ent = {"n": int(sel.sum()), "success_r1": rate(e["success_r1"][sel].astype(bool), seed),
                       "success": rate(e["success"][sel].astype(bool), seed),
                       "full_after": rate(e["full_after"][sel].astype(bool), seed),
                       "useful_after": rate(e["useful_after"][sel].astype(bool), seed),
                       "facing_cue_share": float(e["facing_cue_before"][sel].mean()) if sel.any() else float("nan")}
                itab[scen][pol] = ent
                if pol == "turn_only":
                    row += [C.fmt_ci(ent["success"], 2)]
                else:
                    row += [C.fmt_ci(ent["success_r1"], 2), C.fmt_ci(ent["success"], 2)]
            sel_c = s_sel & (e["policy"] == "as_cued")
            sel_s = s_sel & (e["policy"] == "stay")
            if sel_c.any() and sel_s.any() and sel_c.sum() == sel_s.sum():
                gain = e["success"][sel_c].astype(float) - e["success"][sel_s].astype(float)  # same trials, same order
                itab[scen]["as_cued_minus_stay"] = C.boot_ci(gain, seed=seed)
                row.append(C.fmt_ci(itab[scen]["as_cued_minus_stay"], 2))
            else:
                row.append("n/a")
            row.append(f"{itab[scen]['as_cued']['useful_after'][0]:.2f}")
            row.append(f"{itab[scen]['as_cued']['facing_cue_share']:.2f}")
            body.append(row)
        summary["instructions"] = itab
        lines += ["## Table 5 - does following the gate's instruction reopen it?", "",
                  "Trials where the shipped gate was closed. as_cued = step back 0.5 m, plus turn to the recommended "
                  "facing (N(0, 10 deg) error) when the runner shows a turn cue; repeated up to 3 times while the gate "
                  "stays closed. stay = control: the visitor does nothing and is measured again (up to 3 times); random "
                  "detector failures (S2) and low-confidence subsets (S4) are redrawn at every measurement, so stay is "
                  "recovery by chance. Success = coverage above the gate's lower bound afterwards; 'gain' = as cued "
                  "(<=3) minus stay (<=3), paired. useful = the score then shown is not misleading. 'turn cue' = share "
                  "of closed trials where the runner also showed a turn cue.", "",
                  C.md_table(["scenario", "n closed", "as cued, 1 round", "as cued, <=3", "step only, 1",
                              "step only, <=3", "turn only", "stay, 1", "stay, <=3", "gain vs stay",
                              "useful after (as cued)", "turn cue shown"], body), ""]

    # ---- Table 6: the gate's cost on clean trials ------------------------------------------------------------------------
    body = []
    cost = {}
    for cam in sorted(set(d["camera"].tolist())):
        sel = (d["scenario"] == "S0_clean") & (d["camera"] == cam)
        if not sel.any():
            continue
        cost[cam] = {"withheld": rate(~can[sel], seed), "withheld_at_goal": rate(~can[sel & (u == 1)], seed),
                     "mean_gate_at_goal": float(d["gate"][sel & (u == 1)].mean())}
        body.append([cam, C.fmt_ci(cost[cam]["withheld"], 3), C.fmt_ci(cost[cam]["withheld_at_goal"], 3),
                     f"{cost[cam]['mean_gate_at_goal']:.3f}"])
    per_ex = []
    for ex in sorted(set(d["exercise"].tolist())):
        sel = (d["scenario"] == "S0_clean") & (d["exercise"] == ex)
        if sel.any():
            per_ex.append([ex, f"{float((~can[sel]).mean()):.3f}", f"{float(d['coverage'][sel].mean()):.2f}",
                           f"{float(mis_n[sel].mean()):.3f}", f"{float(mis_p[sel].mean()):.3f}"])
    summary["clean_cost"] = cost
    lines += ["## Table 6 - the price of the gate on clean visitors (S0: planned facing, 2-3 m)", "",
              C.md_table(["camera", "withheld", "withheld at goal", "mean gate factor at goal"], body), "",
              C.md_table(["exercise", "withheld (S0)", "mean coverage", "misleading, no gate", "misleading, gate"],
                         per_ex), ""]
    (out_dir / "tables.md").write_text("# E5 tables (generated by E5_coverage_gate.py)\n\n" + "\n".join(lines),
                                       encoding="utf-8")
    return summary


# ===================================================================================================== main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="reduced grid, under two minutes")
    ap.add_argument("--no-wait", action="store_true", help="do not wait for library/ to be stable for 10 minutes")
    ap.add_argument("--analyse-only", action="store_true",
                    help="re-run the analysis on the saved trials.csv / instructions.csv (no simulation)")
    ap.add_argument("--out", default="", help="sub-folder of research/results/experiments/E5 for a dated re-run (the first "
                                              "run's record stays where it is)")
    args = ap.parse_args()
    t_start = time.time()
    out_dir = C.RESULTS_ROOT / "E5" / ("quick" if args.quick else "") / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.analyse_only:
        strings = {"scenario", "sub", "pmodel", "exercise", "leg", "camera", "limb", "policy"}
        rows = C.read_csv(out_dir / "trials.csv", strings)
        instr = C.read_csv(out_dir / "instructions.csv", strings)
        summary = analyse(rows, instr, out_dir)
        C.write_json(out_dir / "summary.json", summary)
        info_p = out_dir / "run_info.json"
        if info_p.exists():
            import json
            info = json.loads(info_p.read_text(encoding="utf-8"))
            info.setdefault("reanalysed", []).append({
                "at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "harness_sha256": C.harness_file_hashes([Path(__file__), Path(C.__file__)]),
                "note": "analysis re-run on the saved trials (no new simulation)"})
            C.write_json(info_p, info)
        print(f"E5 re-analysed in {time.time() - t_start:.0f} s -> {out_dir}", flush=True)
        return
    wait = {"skipped": True}
    if not args.no_wait and not args.quick:
        wait = C.wait_library_stable()
    lib_before = C.library_state()
    if args.quick:
        items = C.load_library(("neck_side_tilt", "overhead_reach", "forward_lunge_hold", "cross_body_shoulder"))
        cams = ("P20_20",)
    else:
        items = C.load_library()
        cams = tuple(C.CAMERAS)
    reports_by_cam = {cam: C.compile_items(items, C.CAMERAS[cam]) for cam in cams}
    gp = C.GradeParams()
    assert gp.gate_lo == gp.gate_hi == SHIPPED_GATE, "the product's gate changed; update SHIPPED_GATE and the README"
    check = C.self_check(next(it for it in items if it.ex.id == "neck_side_tilt"))
    prov_start = C.posekiosk_snapshot()  # the product code as executed (every module is imported by now)
    print(f"E5: {len(items)} exercises, cameras {cams}; self-check {check}", flush=True)
    rows, instr = simulate(items, reports_by_cam, args.quick)
    t_sim = time.time() - t_start
    prov_end = C.posekiosk_snapshot()
    code_changes = C.snapshot_changes(prov_start, prov_end)
    C.write_csv(out_dir / "trials.csv", rows)
    C.write_csv(out_dir / "instructions.csv", instr)
    summary = analyse(rows, instr, out_dir)
    lib_after = C.library_state()
    changed = [a["file"] for a, b in zip(lib_before, lib_after) if a["sha256"] != b["sha256"]]
    run_info = {
        "experiment": "E5 coverage gate", "date": C.DATE,
        "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t_start)),
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "quick": bool(args.quick),
        "simulation_seconds": round(t_sim, 1), "total_seconds": round(time.time() - t_start, 1),
        "library_wait": wait, "library_files_before": lib_before, "library_changed_during_run": changed,
        "harness_self_check": check,
        "exercises_used": [{"id": it.ex.id, "file": it.path.name, "sha256": it.sha256} for it in items],
        "cameras": {k: C.CAMERAS[k].to_dict() for k in cams},
        "compile_facing_deg": {cam: {eid: round(math.degrees(r.compiled.facing), 1) for eid, r in reps.items()}
                               for cam, reps in reports_by_cam.items()},
        "parameters": {"master_seed": C.MASTER_SEED, "u_levels": U_LEVELS, "frames": N_FRAMES,
                       "scenarios": {k: list(map(str, v)) for k, v in SCENARIOS.items()},
                       "draws": DRAWS_FULL, "perception_models": PERCEPTION, "hall_sd_frac": HALL_SD_FRAC,
                       "noise_frac": C.NOISE_FRAC, "statures": C.STATURES, "proportion_jitter": C.PROPORTION_JITTER,
                       "pass_line": C.PASS, "step_m": STEP_M, "max_rounds": MAX_ROUNDS, "turn_sd_deg": TURN_SD_DEG,
                       "misleading": "|s-u|>0.3 or (u=0 and s>=0.70) or (u=1 and s<0.70), displayed scores only"},
        "environment": C.environment(),
        "posekiosk_sha256": {k: v["sha256"] for k, v in prov_start.items()},
        "posekiosk_snapshot_note": "hashes taken after the imports and the self-check, before the simulation (= the code "
                               "executed); posekiosk_changed_during_run compares them with a second snapshot at the end",
        "posekiosk_mtime_at_start": {k: v["mtime"] for k, v in prov_start.items()},
        "posekiosk_changed_during_run": code_changes,
        "harness_sha256": C.harness_file_hashes([Path(__file__), Path(C.__file__)]),
    }
    C.write_json(out_dir / "run_info.json", run_info)
    C.write_json(out_dir / "summary.json", summary)
    print(f"E5 done in {time.time() - t_start:.0f} s -> {out_dir}", flush=True)
    if changed:
        print(f"WARNING: library files changed during the run: {changed}", flush=True)
    if code_changes:
        print(f"WARNING: posekiosk files changed during the run: {[c['file'] for c in code_changes]}", flush=True)


if __name__ == "__main__":
    main()
