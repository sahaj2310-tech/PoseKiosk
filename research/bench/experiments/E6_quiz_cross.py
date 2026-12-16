"""E6 quiz, cross-camera check: is the compile-time distinguishability *camera-specific*?

Reads the outcomes of ``E6_quiz.py`` runs made with different installation cameras (``quiz_<camera>/outcomes.npz``)
and correlates the confusion measured with camera M against the compile-time measure computed for camera P, for every
(M, P). If the measure is tied to the installation camera, the matching camera (P = M) should predict at least as well
as a mismatched one. Spearman correlations at pair level (pair minimum of the measure vs worse direction of the
measured quantity) with 95 % intervals from a bootstrap over visitors.

Run: ``python research/bench/experiments/E6_quiz_cross.py`` (after the quiz runs; seconds).
"""
from __future__ import annotations

import E6_common as C  # noqa: I001

import numpy as np

from E6_quiz import spearman_rows

CAMS = ("kiosk", "steep", "level")


def load(cam: str):
    p = C.RESULTS_DIR / f"quiz_{cam}" / "outcomes.npz"
    return np.load(p, allow_pickle=False) if p.exists() else None


def main() -> None:
    data = {c: load(c) for c in CAMS}
    data = {c: d for c, d in data.items() if d is not None}
    if len(data) < 2:
        print("need at least two quiz runs")
        return
    ref_keys = None
    for c, d in data.items():
        keys = [str(k) for k in d["keys"]]
        if ref_keys is None:
            ref_keys = keys
        elif keys != ref_keys:
            raise SystemExit(f"key lists differ between runs ({c})")
    out = {"cameras": list(data), "rows": []}
    lines = ["| measured with | predictor computed for | Spearman vs rank error | vs confusion | vs margin |", "|---|---|---|---|---|"]
    for m, dm in data.items():
        pairs = dm["pairs"]
        pi, pj = pairs[:, 0], pairs[:, 1]
        V = dm["outcome"].shape[0]
        W = C.boot_weights(V, 1000, 5).astype(np.float64)
        meas = {
            "rank_error": dm["rank_err"].astype(np.float64),
            "confusion": (dm["outcome"] == 1).astype(np.float64),
            "margin": dm["margin"].astype(np.float64),
        }
        for p, dp in data.items():
            dcam = dp["D_cam"]
            x = np.minimum(dcam[pi, pj], dcam[pj, pi])
            row = {"measured": m, "predictor": p}
            cells = []
            for name in ("rank_error", "confusion", "margin"):
                arr = meas[name]
                how = np.min if name == "margin" else np.max
                y = how(arr.mean(0), axis=-1)
                yb = how(np.einsum("bv,vpd->bpd", W, arr) / V, axis=-1)
                r = C.ci(C.spearman(x, y), spearman_rows(x, yb))
                row[name] = r
                cells.append(f"{r[0]:.3f} [{r[1]:.3f}, {r[2]:.3f}]")
            out["rows"].append(row)
            lines.append(f"| {m} | {p} | " + " | ".join(cells) + " |")
        d3 = dm["D_3d"]
        x3 = np.minimum(d3[pi, pj], d3[pj, pi])
        cells = []
        row = {"measured": m, "predictor": "view-independent D_3d"}
        for name in ("rank_error", "confusion", "margin"):
            arr = meas[name]
            how = np.min if name == "margin" else np.max
            y = how(arr.mean(0), axis=-1)
            yb = how(np.einsum("bv,vpd->bpd", W, arr) / V, axis=-1)
            r = C.ci(C.spearman(x3, y), spearman_rows(x3, yb))
            row[name] = r
            cells.append(f"{r[0]:.3f} [{r[1]:.3f}, {r[2]:.3f}]")
        out["rows"].append(row)
        lines.append(f"| {m} | (view-independent D_3d) | " + " | ".join(cells) + " |")
    # agreement of the measure between cameras
    names = list(data)
    agree = []
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            da, db = data[names[a]], data[names[b]]
            pairs = da["pairs"]
            pi, pj = pairs[:, 0], pairs[:, 1]
            xa = np.minimum(da["D_cam"][pi, pj], da["D_cam"][pj, pi])
            xb = np.minimum(db["D_cam"][pi, pj], db["D_cam"][pj, pi])
            agree.append({"a": names[a], "b": names[b], "spearman": C.spearman(xa, xb),
                          "pairs_flagged_a_only": int(((xa < 3) & (xb >= 3)).sum()),
                          "pairs_flagged_b_only": int(((xb < 3) & (xa >= 3)).sum())})
    out["measure_agreement"] = agree
    # discordant pairs: flagged (D < 3) for one camera only. Camera-specific prediction means such pairs are more
    # often confused when measured with the camera that flags them than with the other one.
    disc = []
    for a in range(len(names)):
        for b in range(len(names)):
            if a == b:
                continue
            da, db = data[names[a]], data[names[b]]
            pairs = da["pairs"]
            pi, pj = pairs[:, 0], pairs[:, 1]
            xa = np.minimum(da["D_cam"][pi, pj], da["D_cam"][pj, pi])
            xb = np.minimum(db["D_cam"][pi, pj], db["D_cam"][pj, pi])
            sel = (xa < 3.0) & (xb >= 3.0)
            if not sel.any():
                continue
            ra = da["rank_err"].astype(float).mean(0).max(-1)
            rb = db["rank_err"].astype(float).mean(0).max(-1)
            ca = (da["outcome"] == 1).astype(float).mean(0).max(-1)
            cb = (db["outcome"] == 1).astype(float).mean(0).max(-1)
            # bootstrap: the two runs have independent visitors, so each is resampled on its own
            wa = C.boot_weights(da["rank_err"].shape[0], 1000, 31 + a).astype(np.float64)
            wb = C.boot_weights(db["rank_err"].shape[0], 1000, 41 + b).astype(np.float64)
            xa_r = da["rank_err"][:, sel, :].astype(np.float64)
            xb_r = db["rank_err"][:, sel, :].astype(np.float64)
            ba = (np.einsum("bv,vpd->bpd", wa, xa_r) / xa_r.shape[0]).max(-1).mean(-1)
            bb = (np.einsum("bv,vpd->bpd", wb, xb_r) / xb_r.shape[0]).max(-1).mean(-1)
            diff_ci = C.ci(float(ra[sel].mean() - rb[sel].mean()), ba - bb)
            # reference: the same difference over the pairs both cameras agree on (general error level of each
            # set-up), and the difference-in-differences on the same replicates
            con = ~(((xa < 3.0) & (xb >= 3.0)) | ((xb < 3.0) & (xa >= 3.0)))
            ca_r = da["rank_err"][:, con, :].astype(np.float64)
            cb_r = db["rank_err"][:, con, :].astype(np.float64)
            bca = (np.einsum("bv,vpd->bpd", wa, ca_r) / ca_r.shape[0]).max(-1).mean(-1)
            bcb = (np.einsum("bv,vpd->bpd", wb, cb_r) / cb_r.shape[0]).max(-1).mean(-1)
            ref_est = float(ra[con].mean() - rb[con].mean())
            ref_ci = C.ci(ref_est, bca - bcb)
            did_ci = C.ci(float(ra[sel].mean() - rb[sel].mean()) - ref_est, (ba - bb) - (bca - bcb))
            disc.append({"flagged_only_for": names[a], "not_for": names[b], "n_pairs": int(sel.sum()),
                         "rank_err_difference": diff_ci, "rank_err_difference_concordant_pairs": ref_ci,
                         "difference_in_differences": did_ci,
                         "rank_err_measured_with_flagging_camera": float(ra[sel].mean()),
                         "rank_err_measured_with_other_camera": float(rb[sel].mean()),
                         "confusion_with_flagging_camera": float(ca[sel].mean()),
                         "confusion_with_other_camera": float(cb[sel].mean()),
                         "pairs_more_rank_errors_with_flagging_camera": int((ra[sel] > rb[sel]).sum()),
                         "pairs_fewer": int((ra[sel] < rb[sel]).sum())})
    out["discordant_pairs"] = disc
    C.write_json(C.RESULTS_DIR / "quiz_cross_camera.json", out)
    md = "\n".join(lines) + "\n\nAgreement of D_cam between cameras: " + "; ".join(
        f"{g['a']} vs {g['b']}: Spearman {g['spearman']:.3f}, pairs below 3 only for {g['a']}: {g['pairs_flagged_a_only']}, "
        f"only for {g['b']}: {g['pairs_flagged_b_only']}" for g in agree)
    md += ("\n\nPairs flagged (D_cam < 3) for one camera only - mean worse-direction rank error measured with the flagging "
           "camera vs with the other camera:\n\n| flagged only for | not for | pairs | rank error, flagging camera | "
           "rank error, other camera | difference (pp, 95 % CI) | same difference over concordant pairs | "
           "difference-in-differences | confusion, flagging / other | pairs worse with flagging camera / better |\n"
           "|---|---|---|---|---|---|---|---|---|---|\n" + "\n".join(
               f"| {d['flagged_only_for']} | {d['not_for']} | {d['n_pairs']} | {100 * d['rank_err_measured_with_flagging_camera']:.1f} % | "
               f"{100 * d['rank_err_measured_with_other_camera']:.1f} % | {100 * d['rank_err_difference'][0]:.1f} "
               f"[{100 * d['rank_err_difference'][1]:.1f}, {100 * d['rank_err_difference'][2]:.1f}] | "
               f"{100 * d['rank_err_difference_concordant_pairs'][0]:.1f} [{100 * d['rank_err_difference_concordant_pairs'][1]:.1f}, "
               f"{100 * d['rank_err_difference_concordant_pairs'][2]:.1f}] | {100 * d['difference_in_differences'][0]:.1f} "
               f"[{100 * d['difference_in_differences'][1]:.1f}, {100 * d['difference_in_differences'][2]:.1f}] | "
               f"{100 * d['confusion_with_flagging_camera']:.1f} / "
               f"{100 * d['confusion_with_other_camera']:.1f} % | {d['pairs_more_rank_errors_with_flagging_camera']} / {d['pairs_fewer']} |"
               for d in disc))
    (C.RESULTS_DIR / "quiz_cross_camera.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
