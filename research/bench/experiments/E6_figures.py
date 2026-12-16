"""Figures of the E6 lab record (static PNG, light mode), drawn from the saved results; tables in README are the
table view. Palette: the validated 4-slot categorical order (blue, orange, aqua, yellow); every series also has its own
marker shape and a direct label, because two slots sit below 3:1 contrast on the light surface.

Run: ``python research/bench/experiments/E6_figures.py`` (after E6_wall.py and E6_quiz.py).
"""
from __future__ import annotations

import E6_common as C  # noqa: I001

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SERIES = {  # fixed order: slot 1..4
    "posekiosk_P": ("#2a78d6", "o", "POSEKIOSK (product path)"),
    "iou_fixed": ("#eb6834", "s", "IoU, fixed 1.70 m opening"),
    "iou_height": ("#1baf7a", "^", "IoU, opening scaled to height"),
    "iou_body": ("#eda100", "D", "IoU, opening in exact body"),
}
BANDS = ((1.10, 1.25), (1.25, 1.40), (1.40, 1.55), (1.55, 1.70), (1.70, 1.85), (1.85, 1.95))


def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def wall_figure(variant: str = "main") -> None:
    p = C.RESULTS_DIR / f"wall_{variant}" / "summary.json"
    if not p.exists():
        print("no", p)
        return
    s = json.loads(p.read_text(encoding="utf-8"))
    pr = s["pass_rates"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, gridspec_kw={"width_ratios": [6, 3.4]})
    fig.patch.set_facecolor(SURFACE)
    for ax, prop, cells in ((axes[0], "Adult proportions", range(0, 6)), (axes[1], "Child proportions", range(6, 9))):
        _style(ax)
        xs_all = []
        ends = []
        for k, (m, (col, mk, label)) in enumerate(SERIES.items()):
            if m not in pr:
                continue
            xs, ys, lo, hi = [], [], [], []
            for ci in cells:
                band = BANDS[ci if ci < 6 else ci - 6]
                r = pr[m]["correct"]["by_cell"][str(ci)]
                if r is None:
                    continue
                xs.append(0.5 * (band[0] + band[1]) + (k - 1.5) * 0.008)
                ys.append(100 * r["rate"])
                lo.append(max(0.0, 100 * (r["rate"] - r["lo"])))
                hi.append(max(0.0, 100 * (r["hi"] - r["rate"])))
            xs_all += xs
            ax.errorbar(xs, ys, yerr=[lo, hi], color=col, marker=mk, markersize=7, linewidth=2, capsize=0,
                        elinewidth=1.2, markeredgecolor=SURFACE, markeredgewidth=1.0, label=label)
            if prop.startswith("Adult"):
                ends.append([ys[-1], xs[-1], label, col])
        if ends:  # direct labels at the right end, spread so that they never overlap, with a leader in the series colour
            ends.sort(key=lambda e: e[0])
            ys_lab = [e[0] for e in ends]
            for i in range(1, len(ys_lab)):
                ys_lab[i] = max(ys_lab[i], ys_lab[i - 1] + 6.5)
            shift = max(0.0, ys_lab[-1] - 101.0)
            ys_lab = [y - shift for y in ys_lab]
            for i in range(len(ys_lab) - 2, -1, -1):
                ys_lab[i] = min(ys_lab[i], ys_lab[i + 1] - 6.5)
            for (y_end, x_end, label, col), y_lab in zip(ends, ys_lab):
                ax.annotate(label, xy=(x_end, y_end), xytext=(1.975, y_lab), textcoords="data", va="center",
                            fontsize=8.5, color=INK2,
                            arrowprops={"arrowstyle": "-", "color": col, "lw": 1.0, "shrinkA": 0, "shrinkB": 4})
        ax.set_title(prop, color=INK, fontsize=11, loc="left")
        ax.set_xlabel("stature (m)", color=INK2, fontsize=9.5)
        ax.set_ylim(-2, 104)
    axes[0].set_xlim(1.12, 2.32)
    axes[0].set_xticks([1.2, 1.4, 1.6, 1.8])
    axes[1].set_xlim(1.12, 1.58)
    axes[0].set_ylabel("correct performers who pass (%)", color=INK2, fontsize=9.5)
    axes[1].legend(loc="lower right", fontsize=8, frameon=False, labelcolor=INK2)
    cam = "landscape 1920x1080 camera" if variant != "portrait" else "camera mounted on its side (1080x1920)"
    fig.suptitle(f"Pose wall, {cam}: pass rate of correct performers by stature (95 % Wilson intervals; IoU at its pooled best threshold)",
                 color=INK, fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout()
    out = C.RESULTS_DIR / f"wall_{variant}" / "fig_wall_pass_by_stature.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    print("wrote", out)

    # false passes: dot plot, one row per kind of wrong performance
    st = s["stats"]
    rows = (("pass_partial", "partial (30-60 % of the way)"), ("fp_still", "standing still"),
            ("fp_mirror", "mirror image (wrong side)"), ("fp_other", "another wall pose"))
    fig, ax = plt.subplots(figsize=(9, 3.6))
    fig.patch.set_facecolor(SURFACE)
    _style(ax)
    for k, (m, (col, mk, label)) in enumerate(SERIES.items()):
        if m not in st:
            continue
        for r_i, (key, _) in enumerate(rows):
            est, lo, hi = st[m][key]
            y = r_i + (k - 1.5) * 0.17
            ax.errorbar([100 * est], [y], xerr=[[max(0.0, 100 * (est - lo))], [max(0.0, 100 * (hi - est))]], color=col, marker=mk,
                        markersize=7, linewidth=0, elinewidth=1.4, markeredgecolor=SURFACE, markeredgewidth=1.0,
                        label=label if r_i == 0 else None)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[1] for r in rows], color=INK2, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("share that passes the wall (%), cluster-bootstrap 95 % CI", color=INK2, fontsize=9.5)
    ax.set_xlim(-2, 100)
    ax.legend(loc="lower right", fontsize=8, frameon=False, labelcolor=INK2)
    ax.set_title("Pose wall: performances that should not pass", color=INK, fontsize=11, loc="left")
    fig.tight_layout()
    out = C.RESULTS_DIR / f"wall_{variant}" / "fig_wall_false_passes.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    print("wrote", out)


def quiz_figure(camera: str = "kiosk") -> None:
    p = C.RESULTS_DIR / f"quiz_{camera}" / "outcomes.npz"
    if not p.exists():
        print("no", p)
        return
    d = np.load(p)
    pairs = d["pairs"]
    pi, pj = pairs[:, 0], pairs[:, 1]
    rank = d["rank_err"].astype(float).mean(0).max(-1) * 100
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    fig.patch.set_facecolor(SURFACE)
    for ax, key, title in ((axes[0], "D_cam", "compile-time measure for this camera (D_cam)"),
                           (axes[1], "D_3d", "view-independent measure (D_3d)")):
        _style(ax)
        x = np.minimum(d[key][pi, pj], d[key][pj, pi])
        ax.scatter(x, rank, s=22, color="#2a78d6", alpha=0.55, edgecolors="none")
        ax.axvline(3.0, color=MUTED, linewidth=1.0, linestyle="--")
        ax.annotate("compiler threshold 3", (3.0, 96), xytext=(4, 0), textcoords="offset points", fontsize=8, color=INK2)
        ax.set_xlabel(title + ", tolerance scales", color=INK2, fontsize=9.5)
        ax.set_xlim(left=-0.3)
    axes[0].set_ylabel("rival ranked first, worse direction (%)", color=INK2, fontsize=9.5)
    axes[0].set_ylim(-2, 100)
    fig.suptitle(f"Quiz pairs ({len(pairs)}): predicted distinguishability vs measured identification errors, camera '{camera}'",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    out = C.RESULTS_DIR / f"quiz_{camera}" / "fig_quiz_predicted_vs_measured.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    wall_figure("main")
    wall_figure("portrait")
    quiz_figure("kiosk")
