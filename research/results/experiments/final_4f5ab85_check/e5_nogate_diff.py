import lowprio  # noqa: F401
import csv
import numpy as np
FIN = r"<repo>\research\results\experiments\E5\final_4f5ab85\trials.csv"
rows = list(csv.DictReader(open(FIN, encoding="utf-8")))
rows = [r for r in rows if r["scenario"] != "S1h_honest_sigma"]
f = lambda k: np.array([float(r[k]) if r[k] != "" else np.nan for r in rows])
u, s, g, can = f("u"), f("score"), f("nogate"), f("can_see").astype(bool)
mis = lambda x: (np.abs(x - u) > 0.3) | ((u == 0) & (x >= 0.7)) | ((u == 1) & (x < 0.7))
N = len(rows)
print("N", N, "open", can.sum())
print("misleading nogate, all trials: %.4f" % mis(g).mean())
print("open trials: misleading if the nogate grade were shown: %.4f of all; shown grade: %.4f of all" % ((can & mis(g)).mean(), (can & mis(s)).mean()))
print("withheld trials misleading under nogate: %.4f of all" % ((~can) & mis(g)).mean())
d = np.abs(s - g)
print("open trials with |score-nogate|>1e-3: %d; of them score<nogate %d, score>nogate %d" % ((can & (d > 1e-3)).sum(), (can & (s < g - 1e-3)).sum(), (can & (s > g + 1e-3)).sum()))
print("open trials: misleading status differs: %d (nogate mis & shown ok %d; nogate ok & shown mis %d)" % ((can & (mis(g) != mis(s))).sum(), (can & mis(g) & ~mis(s)).sum(), (can & ~mis(g) & mis(s)).sum()))
sc = np.array([r["scenario"] for r in rows])
for S in sorted(set(sc)):
    m = sc == S
    print(S, "open&diff>1e-3: %d of open %d" % ((m & can & (d > 1e-3)).sum(), (m & can).sum()))
