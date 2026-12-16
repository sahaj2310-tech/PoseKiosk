"""E6 adversarial verification, part 8: does the naive quiz comparator even need the installed camera?

Builds, from the same compiled key poses, (a) the naive 2D displacement measures of ``E6_verify_quiz`` through a
*different* camera (the level hip-height camera and the steep camera), and (b) a fully camera-free version: both poses
at default proportions viewed orthographically from the front (u = X, v = -Y), mean / max COCO-17 displacement in
statures. Each is correlated with the confusion measured with the kiosk camera (E6's 200 visitors), with a two-way
(poses x visitors) bootstrap of the difference to ``D_cam``.

Run: ``python research/bench/experiments/E6_verify_quiz_ortho.py``. Writes ``verify/quiz_ortho.md``.
"""
from __future__ import annotations

import E6_common as C  # noqa: I001

import itertools

import numpy as np

import E6_quiz as Q
import E6_verify_quiz as VQ
from posekiosk.core.types import BodyScale
from posekiosk.kinematics.fk import pose_landmarks

OUT = C.RESULTS_DIR / "verify"


def ortho_measures() -> tuple[list[str], dict[str, np.ndarray]]:
    u = Q.Universe("kiosk")  # only for the compiled poses and groups; no camera is used below
    scale = BodyScale.default(1.70)
    xy = {}
    for k in u.keys:
        for c in u.groups[k]:
            lm, _ = pose_landmarks(np.asarray(u.pose(c).pose.quat, np.float32), scale)
            xy[c] = lm[:, :2] * np.array([1.0, -1.0], np.float32) / 1.70
    K = len(u.keys)
    out = {"ortho_mean": np.full((K, K), np.nan), "ortho_max": np.full((K, K), np.nan)}
    for i, j in itertools.permutations(range(K), 2):
        vals = []
        for g in u.groups[u.keys[j]]:
            d = np.linalg.norm(xy[u.keys[i]][VQ.COCO17] - xy[g][VQ.COCO17], axis=-1)
            vals.append((float(d.mean()), float(d.max())))
        out["ortho_mean"][i, j] = min(v[0] for v in vals)
        out["ortho_max"][i, j] = min(v[1] for v in vals)
    return u.keys, out


def main() -> None:
    d = np.load(C.RESULTS_DIR / "quiz_kiosk" / "outcomes.npz")
    pairs = np.asarray(d["pairs"], int)
    keys = [str(k) for k in d["keys"]]
    conf = (d["outcome"] == 1).astype(float)
    cp = conf.mean(0).max(1)
    rp = d["rank_err"].astype(float).mean(0).max(1)
    mp = d["margin"].astype(float).mean(0).min(1)
    meas = {"D_cam (kiosk)": VQ.pair_level(d["D_cam"], pairs)}
    for cam in ("kiosk", "level", "steep"):
        k2, nv = VQ.naive_measures(cam)
        assert k2 == keys
        meas[f"n2d_mean ({cam} camera)"] = VQ.pair_level(nv["n2d_mean"], pairs)
        meas[f"n2d_vis_max ({cam} camera)"] = VQ.pair_level(nv["n2d_vis_max"], pairs)
    k3, ov = ortho_measures()
    assert k3 == keys
    meas["ortho_mean (no camera)"] = VQ.pair_level(ov["ortho_mean"], pairs)
    meas["ortho_max (no camera)"] = VQ.pair_level(ov["ortho_max"], pairs)
    n_ref = int((meas["D_cam (kiosk)"] >= 3.0).sum())
    st = {n: VQ.stats_for(x, cp, rp, mp, n_ref) for n, x in meas.items()}
    tw = VQ.two_way_diff(meas, conf, pairs, len(keys), "D_cam (kiosk)", 1000, 23)
    lines = ["# E6 verification: naive quiz comparators through other cameras and without any camera", "",
             "Confusion measured with the kiosk camera (E6 run, 200 visitors). Two-way = bootstrap over poses and visitors.", "",
             "| measure | Spearman vs confusion | vs rank error | vs margin | AUC | precision top-n | two-way 95 % AUC | D_cam minus this (two-way 95 %): Spearman / AUC |",
             "|---|---|---|---|---|---|---|---|"]
    for n, s in st.items():
        t = tw[n]
        dd = (f"[{t['ref_minus_this_spearman_95'][0]:+.3f}, {t['ref_minus_this_spearman_95'][1]:+.3f}] / "
              f"[{t['ref_minus_this_auc_95'][0]:+.3f}, {t['ref_minus_this_auc_95'][1]:+.3f}]") if "ref_minus_this_auc_95" in t else "-"
        lines.append(f"| {n} | {s['spearman_conf']:+.3f} | {s['spearman_rank']:+.3f} | {s['spearman_margin']:+.3f} | {s['auc']:.3f} | "
                     f"{100 * s['precision_top_nref']:.1f} % | [{t['auc_95'][0]:.3f}, {t['auc_95'][1]:.3f}] | {dd} |")
    C.write_json(OUT / "quiz_ortho.json", {"stats": st, "two_way": tw, "n_ref": n_ref})
    (OUT / "quiz_ortho.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
