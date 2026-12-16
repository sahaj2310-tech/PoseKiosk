import lowprio  # noqa: F401
import csv
import sys
import numpy as np

ORIG = r"<repo>\research\results\experiments\E5\trials.csv"
FIN = r"<repo>\research\results\experiments\E5\final_4f5ab85\trials.csv"
PASS = 0.70


def load(p):
    with open(p, encoding="utf-8") as f:
        r = list(csv.DictReader(f))
    return r


def arr(rows, k, f=float):
    return np.array([f(r[k]) if r[k] != "" else np.nan for r in rows])


def mis(s, u):
    return (np.abs(s - u) > 0.3) | ((u == 0) & (s >= PASS)) | ((u == 1) & (s < PASS))


o, n = load(ORIG), load(FIN)
print("rows", len(o), len(n))
key = ("cfg", "scenario", "sub", "pmodel", "exercise", "leg", "camera", "stature", "dist", "x", "heading_deg", "u")
ko = [tuple(r[k] for k in key) for r in o]
kn = [tuple(r[k] for k in key) for r in n]
print("design identical (cfg..heading,u):", ko == kn)
if ko != kn:
    so, sn = set(ko), set(kn)
    print(" only orig", len(so - sn), "only final", len(sn - so))
    diff = [i for i in range(min(len(ko), len(kn))) if ko[i] != kn[i]]
    print(" first diffs", diff[:5])
    for i in diff[:3]:
        print("  o", ko[i]); print("  n", kn[i])
# facing differences
fo = arr(o, "facing_deg"); fn = arr(n, "facing_deg")
print("facing_deg differs in", int(np.sum(fo != fn)), "rows")

for name, rows in (("orig", o), ("final", n)):
    scen = np.array([r["scenario"] for r in rows])
    main = scen != "S1h_honest_sigma"
    u = arr(rows, "u"); s = arr(rows, "score"); g = arr(rows, "nogate"); can = arr(rows, "can_see").astype(bool)
    cov = arr(rows, "coverage")
    u, s, g, can, cov = u[main], s[main], g[main], can[main], cov[main]
    N = main.sum()
    mn = mis(g, u); mg = can & mis(s, u)
    wh = ~can
    print(f"\n[{name}] N={N}")
    print(f" misleading no gate {mn.mean():.4f}; gated {mg.mean():.4f}; withheld {wh.mean():.4f}")
    print(f" useful no gate {1-mn.mean():.4f}; gated {(can & ~mis(s,u)).mean():.4f}")
    print(f" misleading among displayed (gated) {mg.sum()/can.sum():.4f}; no gate {mn.mean():.4f}")
    print(f" of withheld: ungated misleading {(wh & mn).sum()/wh.sum():.4f}  (fine scores withheld = {(wh & ~mn).mean():.4f} of all)")
    # hard coverage-only switch at 0.35
    h = cov >= 0.35
    print(f" hard 0.35: withheld {(~h).mean():.4f} misleading {(h & mn).mean():.4f}")
    # budget matched: coverage threshold with withheld fraction equal W
    for W in (0.249, 0.30, 0.367):
        thr = np.quantile(cov, W)
        op = cov > thr
        print(f" coverage switch at budget {W:.3f}: thr {thr:.3f} withheld {(~op).mean():.4f} misleading(ungated label) {(op & mn).mean():.4f}")
    # goal trials
    goal = u == 1.0
    sff = goal & can & (g >= PASS) & (s < PASS)
    dff = goal & can & (s < PASS)
    print(f" goal trials {goal.sum()}: silent false fail {sff.sum()} ({sff.sum()/goal.sum():.4f}); displayed false fail {dff.sum()/goal.sum():.4f}; withheld at goal {(goal & ~can).sum()/goal.sum():.4f}; nogate false fail {(goal & (g < PASS)).sum()/goal.sum():.4f}")
    # identical score when open?
    if name == "final":
        d = np.abs(s - g)[can]
        print(f" |score - nogate| when gate open: max {d.max():.4f}, >1e-3: {(d>1e-3).sum()}")
    # rest trials false pass
    rest = u == 0
    print(f" false pass rest: nogate {((g >= PASS) & rest).sum()/rest.sum():.4f} gated {((s >= PASS) & rest & can).sum()/rest.sum():.4f}")
    # per scenario
    sc = scen[main]
    for S in sorted(set(sc)):
        m = sc == S
        print(f"   {S}: mis nogate {mn[m].mean():.3f} gated {mg[m].mean():.3f} withheld {wh[m].mean():.3f}")
