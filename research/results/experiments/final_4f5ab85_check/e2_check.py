import lowprio  # noqa: F401
import csv
from collections import Counter
import numpy as np

ORIG = r"<repo>\research\results\experiments\E2\observations.csv"
FIN = r"<repo>\research\results\experiments\E2\final_4f5ab85\observations.csv"
DESIGN = ("cond", "group", "seed", "leg", "exercise", "cls", "u", "profile", "stature", "pitch", "cam_h", "distance",
          "lateral", "dpsi")


def load(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


o, n = load(ORIG), load(FIN)
print("rows", len(o), len(n))
ko = [tuple(r[k] for k in DESIGN) for r in o]
kn = [tuple(r[k] for k in DESIGN) for r in n]
print("design identical:", ko == kn)
fd = Counter(r["leg"] for a, r in zip(o, n) if a["facing"] != r["facing"])
print("facing differs by leg:", dict(fd))
for a, r in zip(o, n):
    if a["facing"] != r["facing"]:
        print("  e.g.", r["leg"], a["facing"], "->", r["facing"]); break
# baselines identical on legs whose facing did not change?
moved = set(fd)
for col in ("L0_mean", "L3_mean", "D6_rms", "A0_rms"):
    nd = sum(1 for a, r in zip(o, n) if a["leg"] not in moved and a[col] != r[col])
    nd2 = sum(1 for a, r in zip(o, n) if a["leg"] in moved and a[col] != r[col])
    print(f" {col}: differs on unmoved legs {nd}, on moved legs {nd2}")
print("conds", Counter(r["cond"] for r in n).most_common(40))
print("groups", Counter(r["group"] for r in n).most_common(20))


def fr(rows, col, sel, thr=0.70):
    g = [float(r[col]) for r in rows if sel(r) and r["cls"] == "goal" and r[col] != ""]
    return np.mean(np.array(g) < thr), len(g)


for name, rows in (("orig", o), ("final", n)):
    for cond in ("calib", "ref", "reference"):
        if any(r["cond"] == cond for r in rows):
            for col in ("posekiosk_true", "posekiosk_est"):
                v, k = fr(rows, col, lambda r, c=cond: r["cond"] == c)
                print(f"[{name}] cond={cond} {col} FR@0.70 = {v:.4f} (n={k})")
