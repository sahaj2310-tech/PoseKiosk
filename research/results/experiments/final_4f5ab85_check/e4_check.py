import lowprio  # noqa: F401
import csv
import numpy as np

P = {
    "orig": r"<repo>\research\results\experiments\E4\trials_main.csv",
    "v2final": r"<repo>\research\results\experiments\E4\rerun_scoring-v2-final\trials_main.csv",
    "final": r"<repo>\research\results\experiments\E4\final_4f5ab85\trials_main.csv",
}
STR = {"variant", "exercise", "leg", "side", "camera"}


def load(p):
    with open(p, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    d = {}
    for k in rows[0]:
        if k in STR:
            d[k] = np.array([r[k] for r in rows])
        else:
            d[k] = np.array([float(r[k]) if r[k] not in ("",) else np.nan for r in rows])
    return d


def auc(pos, neg):
    pos = np.asarray(pos, float); neg = np.asarray(neg, float)
    allv = np.concatenate([pos, neg])
    from scipy.stats import rankdata
    r = rankdata(allv)
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


D = {}
for name, p in P.items():
    try:
        D[name] = load(p)
    except FileNotFoundError:
        print("missing", name)
key = ("variant", "cfg", "exercise", "leg", "side", "camera", "stature", "heading_off_deg", "dist", "x", "u", "in_frame")
if "orig" in D and "final" in D:
    a, b = D["orig"], D["final"]
    print("rows", len(a["u"]), len(b["u"]))
    same = all(np.array_equal(a[k], b[k]) for k in key)
    print("design identical:", same)
    for k in key:
        if not np.array_equal(a[k], b[k]):
            print(" differs:", k, int(np.sum(a[k] != b[k])))
    print("facing differs", int(np.sum(a["facing_deg"] != b["facing_deg"])))
for name, d in D.items():
    main = (d["probe"] == 0) & (d["returning"] == 0) & (d["in_frame"] == 1)
    u = d["u"]; s = d["posekiosk"]; can = d["can_see"].astype(bool)
    rest = main & (u == 0); goal = main & (u == 1); half = main & (u == 0.5)
    print(f"\n[{name}] n rest {rest.sum()} goal {goal.sum()}")
    print(f" mean rest {s[rest].mean():.4f}; rest withheld {(~can[rest]).mean():.4f}; mean rest among shown {s[rest & can].mean():.4f}; mean rest nogate {d['posekiosk_nogate'][rest].mean():.4f}")
    print(f" goal pass {(s[goal] >= 0.7).mean():.4f}; goal withheld {(~can[goal]).mean():.4f}; half pass {(s[half] >= 0.7).mean():.4f}")
    print(f" AUC goal vs rest {auc(s[goal], s[rest]):.4f}")
    exs = sorted(set(d["exercise"][main]))
    per = {e: auc(s[goal & (d['exercise'] == e)], s[rest & (d['exercise'] == e)]) for e in exs}
    lo = min(per, key=per.get)
    print(f" lowest exercise AUC {lo} {per[lo]:.4f}; n above 0.5 rest {sum(s[rest & (d['exercise']==e)].mean() > 0.5 for e in exs)}")
    print(f" MAE {np.abs(s[main]-u[main]).mean():.4f}")
    kl = goal & (d["exercise"] == "knee_lift") & (d["side"] == "left")
    if kl.sum() == 0:
        kl = goal & np.char.startswith(d["exercise"].astype(str), "knee") & (d["side"] == "left")
    print(f" knee lift left goal n {kl.sum()}: pass {(s[kl] >= 0.7).mean():.4f} withheld {(~can[kl]).mean():.4f}")
    if kl.sum():
        w = kl & ~can
        print("  withheld heading_off_deg:", np.round(d["heading_off_deg"][w], 1)[:40])
        print("  withheld heading_err_deg:", np.round(d["heading_err_deg"][w], 1)[:40])
        print("  facing_deg of knee-lift left:", sorted(set(d["facing_deg"][kl].tolist())))
        print("  all heading_off range:", d["heading_off_deg"][kl].min(), d["heading_off_deg"][kl].max())
        sh = kl & can
        print("  shown heading_off abs max", np.abs(d["heading_off_deg"][sh]).max(), " withheld heading_off abs min", np.abs(d["heading_off_deg"][w]).min() if w.sum() else None)
        print("  withheld cameras", {c: int(np.sum(d['camera'][w] == c)) for c in set(d['camera'][w])})
        print("  withheld coverage", np.round(d["coverage"][w], 2)[:30])
    print(" exercises:", exs if name == "final" else "")
