"""Per-leg planner baseline: the harness's leg_opt (Omega_leg x preference, v1 objective) against a per-leg optimum
computed with the v2 planner's own objective (fidelity x half-step-robust mean coverage gate, tie_share, screen in view)."""
import lowprio  # noqa: F401
import math
import sys

WT = r"<repo>"
sys.path.insert(0, WT)
sys.path.insert(0, WT + r"\research\bench\experiments")
import numpy as np  # noqa: E402
import E1_common as C  # noqa: E402
from E1_viewplan import forward_legs  # noqa: E402
from posekiosk.posekit import CompileParams, ViewParams, compile_report, load_exercise  # noqa: E402
from posekiosk.posekit import viewplan as VP  # noqa: E402

cs = C.MAIN_CAM
cam = cs.camera()
params = CompileParams(view=ViewParams(distance_m=cs.dist_m))
p = params.view if hasattr(params, "view") else ViewParams()
for path in C.library_paths():
    ex = load_exercise(path)
    rep = compile_report(ex, cam, params)
    view = rep.view
    comp = rep.compiled
    rec = C.wrap_deg(math.degrees(comp.facing))
    H = view.headings
    pref = view.preference
    in_view = np.cos(H.astype(np.float64)) >= -1e-6
    out = []
    for lp in forward_legs(comp):
        lv = next((lv for lv in view.legs if (lv.start, lv.goal) == (lp.start, lp.goal)), None)
        if lv is None:
            continue
        i1 = VP._best_index((lv.omega * pref).astype(np.float32), H)
        cov = VP._visitor_coverage(lv, len(H))
        g = VP.gate(cov, p.grade)
        gm = g.mean(axis=0)
        robust = lv.omega * pref * VP._off_by_half_a_step(gm)
        i2 = VP._best_index(robust, H, share=p.tie_share)
        if not in_view[i2]:
            feas = in_view & (g.min(axis=0) >= 0.5)
            if feas.any():
                i2 = VP._best_index(robust, H, feas, share=p.tie_share)
        d1 = C.wrap_deg(math.degrees(float(H[i1])))
        d2 = C.wrap_deg(math.degrees(float(H[i2])))
        # gate at harness leg_opt and at rec
        ir = VP._nearest_index(H, comp.facing if lp.facing is None else lp.facing)
        out.append(f"{lp.side}:{lp.start}>{lp.goal} legopt(v1obj)={d1:+.0f} [gate {gm[i1]:.2f}] v2obj={d2:+.0f} [gate {gm[i2]:.2f}] rec gate {gm[ir]:.2f}")
    print(f"{ex.id}: rec {rec:+.0f} per_side={view.per_side}")
    for s in out:
        print("   ", s)
