"""E1 oracle path: every heading condition is graded with the runner cache of the compiler's plan (coverage_ref and
selection weights at 'rec'). Re-grade the main block (main camera, main model, same seeds/visitors/draws) with each
condition's own plan (a runner whose exercise facing is that condition's heading) and compare pooled AUC(goal vs 50 %).
Mode 'harness' must reproduce the published values."""
import lowprio  # noqa: F401
import json
import math
import sys
import time
from dataclasses import replace

WT = r"<repo>"
sys.path.insert(0, WT)
sys.path.insert(0, WT + r"\research\bench\experiments")
import numpy as np  # noqa: E402
import E1_common as C  # noqa: E402
import E1_grading as G  # noqa: E402
from posekiosk.posekit import CompileParams, ViewParams, compile_report, load_exercise  # noqa: E402
from posekiosk.scoring.grade import grade  # noqa: E402
from posekiosk.scoring.matcher import match_grid  # noqa: E402
from posekiosk.scoring.runner import ExerciseRunner, RunnerParams  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
OUTF = sys.argv[2] if len(sys.argv) > 2 else None
CONDS = ("rec", "rec_leg", "rec_leg_v2")
POSES = (("base", 0.0), ("u50", 0.5), ("goal", 1.0))
MODES = ("harness", "own")

exercises = []
for pth in C.library_paths():
    ex = load_exercise(pth)
    exercises.append((ex.id, ex.facing, replace(ex, facing="auto"), pth))
level_recs = {}
for ex_id, _a, ex, _p in exercises:
    rep = compile_report(ex, C.LEVEL_CAM.camera(), CompileParams(view=ViewParams(distance_m=C.LEVEL_CAM.dist_m)))
    level_recs[ex_id] = float(C.wrap_deg(math.degrees(rep.compiled.facing)))
cases = G.build_cases(exercises, C.MAIN_CAM, level_recs)
from posekiosk.posekit import viewplan as VP  # noqa: E402
_exmap = {e[0]: e[2] for e in exercises}
_vp = ViewParams(distance_m=C.MAIN_CAM.dist_m)
for case in cases:
    rep = compile_report(_exmap[case.exercise], cam if False else C.MAIN_CAM.camera(), CompileParams(view=_vp))
    view = rep.view
    H = view.headings
    in_view = np.cos(H.astype(np.float64)) >= -1e-6
    for slot in case.slots:
        for sd, lp in slot.legs.items():
            lv = next(lv for lv in view.legs if (lv.start, lv.goal) == (lp.start, lp.goal))
            g = VP.gate(VP._visitor_coverage(lv, len(H)), _vp.grade)
            robust = lv.omega * view.preference * VP._off_by_half_a_step(g.mean(axis=0))
            i2 = VP._best_index(robust, H, share=_vp.tie_share)
            if not in_view[i2]:
                feas = in_view & (g.min(axis=0) >= 0.5)
                if feas.any():
                    i2 = VP._best_index(robust, H, feas, share=_vp.tie_share)
            slot.heads[sd]["rec_leg_v2"] = float(C.wrap_deg(math.degrees(float(H[i2]))))
cam = C.MAIN_CAM.camera()
mp = RunnerParams().match
v = G.MAIN
people = G.visitors_for(v, N)
store = {m: {} for m in MODES}
covref = {m: {} for m in MODES}
t0 = time.time()
for ci_, case in enumerate(cases):
    for p in people:
        m_scale = G.matcher_scale(v, p, cam, v.model)
        root_true = np.array([p.x, 0.0, -p.dist], np.float32)
        root_m = root_true.copy()
        runner_rec = ExerciseRunner(case.one, m_scale, cam, RunnerParams())
        own = {}
        for slot in case.slots:
            side = list(slot.legs)[(1 if p.side_flip else 0) % len(slot.legs)]
            lp = slot.legs[side]
            heads = slot.heads[side]
            q0 = np.asarray(case.compiled.poses[lp.start].pose.quat, np.float32)
            q1 = np.asarray(case.compiled.poses[lp.goal].pose.quat, np.float32)
            quats, names = [], []
            for pname, u in POSES:
                rng = np.random.default_rng(G._seed("pose", p.idx, case.exercise, slot.index, pname))
                quats.append(C.perform(q0, q1, u, rng, v.pose_sd))
                names.append(pname)
            cond_psi = {c: heads[c] for c in CONDS if c in heads and np.isfinite(heads[c])}
            uniq = {}
            for c, psi in cond_psi.items():
                uniq.setdefault(round(float(C.wrap_deg(psi)), 3), []).append(c)
            psis_deg = list(uniq)
            psis = np.radians(np.array(psis_deg) + p.psi_jitter_deg).astype(np.float32)
            pb = C.pose_batch(np.stack(quats), p.scale, cam, root_true, psis)
            for mode in MODES:
                for hi, key in enumerate(psis_deg):
                    if mode == "harness":
                        runner = runner_rec
                    else:
                        runner = own.get(key)
                        if runner is None:
                            runner = ExerciseRunner(replace(case.one, facing=math.radians(key)), m_scale, cam,
                                                    RunnerParams())
                            own[key] = runner
                    cache = runner._cache(lp)
                    ig = cache.i_goal
                    vtab = cache.spec.visibility
                    spec1 = replace(cache.spec, visibility=vtab[ig:ig + 1] if vtab.shape[0] > 1 else vtab) \
                        if vtab is not None else replace(cache.spec, visibility=None, vis_headings=None)
                    targ = cache.targets[ig:ig + 1]
                    for c in uniq[key]:
                        covref[mode].setdefault((case.exercise, slot.index, c), []).append(float(cache.leg.coverage_ref))
                    for pi_, pname in enumerate(names):
                        d0 = C.draws(np.random.default_rng(G._seed("obs", p.idx, case.exercise, slot.index, pname, 0)),
                                     v.model)
                        obs = C.observe_from(pb.uv[pi_, hi], pb.depth[pi_, hi], pb.vis[pi_, hi], p.scale, cam,
                                             root_true, d0, v.model)
                        grid = match_grid(targ, spec1, obs, cam, root_m, psis[hi:hi + 1], m_scale.stature_m, mp,
                                          baseline_b=cache.baseline)
                        g = grade(grid, spec1, cache.leg, 0, 0)
                        for c in uniq[key]:
                            cell = store[mode].setdefault((case.exercise, slot.index, c, pname), np.full((2, N), np.nan))
                            cell[0, p.idx] = g.score
                            cell[1, p.idx] = 0.0 if g.can_see else 1.0
    print(f"{ci_ + 1}/{len(cases)} {case.exercise} {time.time() - t0:.0f} s", flush=True)

res = {}
for mode in MODES:
    st = store[mode]
    exs = sorted({k[0] for k in st})
    per_ex = {}
    for c in CONDS:
        vals = {}
        for ex in exs:
            slots = sorted({k[1] for k in st if k[0] == ex and k[2] == c})
            a = []
            wc = []
            for sl in slots:
                gg = st.get((ex, sl, c, "goal"))
                hh = st.get((ex, sl, c, "u50"))
                if gg is None or hh is None:
                    continue
                a.append(C.auc(gg[0], hh[0]))
                wc.append(float(np.mean(gg[1])))
            if a:
                vals[ex] = (float(np.mean(a)), float(np.mean(wc)))
        per_ex[c] = vals
    res[mode] = per_ex
    print(f"\n[{mode}] pooled AUC(goal vs 50%) and withheld at goal, mean over exercises")
    for c in CONDS:
        vv = per_ex[c]
        if vv:
            print(f"  {c:8s} n_ex {len(vv):2d} AUC {np.mean([x[0] for x in vv.values()]):.4f} withheld {np.mean([x[1] for x in vv.values()]):.4f}")
for c in CONDS[1:]:
    for mode in MODES:
        common = sorted(set(res[mode]["rec"]) & set(res[mode][c]))
        d = np.mean([res[mode]["rec"][e][0] - res[mode][c][e][0] for e in common])
        print(f"rec - {c} [{mode}] = {d:+.4f} over {len(common)} exercises")
print("\nper exercise, AUC harness -> own, withheld harness -> own:")
for c in CONDS[1:]:
    for ex in sorted(res["harness"][c]):
        a, b = res["harness"][c][ex], res["own"][c].get(ex)
        if b and (abs(a[0] - b[0]) > 0.005 or abs(a[1] - b[1]) > 0.005):
            cr_h = np.mean([x for k, xs in covref["harness"].items() if k[0] == ex and k[2] == c for x in xs])
            cr_o = np.mean([x for k, xs in covref["own"].items() if k[0] == ex and k[2] == c for x in xs])
            print(f"  {c:8s} {ex:28s} AUC {a[0]:.3f} -> {b[0]:.3f}  withheld {a[1]:.3f} -> {b[1]:.3f}  coverage_ref {cr_h:.2f} -> {cr_o:.2f}")
if OUTF:
    with open(OUTF, "w", encoding="utf-8") as f:
        json.dump({m: {c: res[m][c] for c in CONDS} for m in MODES}, f, indent=1)

