"""Patent experiment E1: three static figures for the lab record (the README's tables are their table view).

* ``E1_fig1_omega.png`` - the compiler's per-heading objective Omega(psi) for six exercises at the main kiosk camera and at
  the chest-height level camera (same nominal visitor distance and field of view), with the recommended headings and
  the plane-rule headings marked;
* ``E1_fig2_pooled.png`` - pooled AUC(goal vs 50 %) and gate-closure rate at the goal, by heading rule (95 % CI);
* ``E1_fig3_per_exercise.png`` - per exercise, AUC(goal vs 50 %) of the compiler's heading minus the frontal heading and
  minus the plane rule (PCA, as the task defines it), 95 % CI.

Colours: the validated reference palette of the dataviz method (slots 1-2 blue / orange for identity; blue / red with a
neutral grey for the sign of a difference), checked with its validator in light mode. Light surface only (static PNG).

Run:  .venv\\Scripts\\python.exe research\\bench\\experiments\\E1_figures.py
"""
from __future__ import annotations

import ctypes
import os

ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "2"

import csv  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RES = Path(__file__).resolve().parents[3] / "research" / "results" / "patent" / "E1" / os.environ.get("POSEKIOSK_PATENT_RUN", "")
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, RED = "#2a78d6", "#eb6834", "#e34948"
MAIN, LEVEL = "kiosk_h2.0_p25_f90_d2.5", "level_h1.3_p0_f90_d2.5"
LABEL = {"rec": "compiler recommendation", "rec_leg": "planner per leg (not shipped)", "front": "frontal (0 deg)",
         "plane_a": "plane rule, PCA (task definition)", "axis_a": "plane rule, rotation axis",
         "plane_b": "PCA, other sign", "axis_b": "axis, other sign",
         "plane_best": "plane rule, best variant (hindsight)", "levelrec": "level camera's recommendation"}


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
        ax.spines[s].set_linewidth(1.0)
    ax.tick_params(colors=MUTED, labelcolor=INK2, labelsize=8, length=3, width=1)
    ax.grid(True, color=GRID, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)


def read(p: Path) -> list[dict]:
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fig1() -> None:
    curves = json.loads((RES / "viewplan" / "E1_omega_curves.json").read_text(encoding="utf-8"))
    summ = {s["exercise"]: s for s in json.loads((RES / "viewplan" / "E1_exercise_summary.json").read_text(encoding="utf-8"))}
    exs = ["forward_lunge_hold", "standing_knee_hug", "standing_quad_stretch", "knee_lift_march", "crossed_leg_fold",
           "wide_fold_clasp"]
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.4), sharex=True, sharey=True, facecolor=SURFACE)
    for ax, ex in zip(axes.flat, exs):
        style(ax)
        for cam, col, name in ((MAIN, BLUE, "kiosk 2.0 m, 25 deg down"), (LEVEL, ORANGE, "level 1.3 m, 0 deg")):
            c = curves[f"{cam}|{ex}"]
            h = np.array(c["headings_deg"], dtype=float)
            o = np.array(c["omega"], dtype=float)
            order = np.argsort(h)
            hh, oo = h[order], o[order]
            hh = np.concatenate((hh, [180.0]))
            oo = np.concatenate((oo, [oo[0]]))  # -180 == 180
            ax.plot(hh, oo, color=col, linewidth=2, solid_joinstyle="round", solid_capstyle="round", label=name, zorder=3)
            i = int(np.argmax(np.where(np.isfinite(o), o, -1)))
            rec = float(summ[ex]["rec_main"] if cam == MAIN else summ[ex]["rec_level"])
            j = int(np.argmin(np.abs(((h - rec) + 180) % 360 - 180)))
            ax.plot([rec], [o[j]], marker="o", markersize=8, color=col, markeredgecolor=SURFACE, markeredgewidth=2,
                    zorder=4)
        for k, psi in enumerate(sorted({round(float(summ[ex]["plane_psi_a"])), round(float(summ[ex]["axis_psi_a"]))})):
            ax.axvline(psi, color=MUTED, linewidth=1, zorder=2)
            ax.text(psi + 3, 0.97 - 0.08 * k, "plane rule" if k == 0 else "axis rule", color=MUTED, fontsize=7,
                    va="top", ha="left")
        ax.set_title(ex.replace("_", " "), fontsize=9, color=INK, loc="left")
        ax.set_xlim(-180, 180)
        ax.set_ylim(0, 1.0)
        ax.set_xticks([-180, -90, 0, 90, 180])
    for ax in axes[1]:
        ax.set_xlabel("visitor heading psi (deg; + = turned to own left)", fontsize=8, color=INK2)
    for ax in axes[:, 0]:
        ax.set_ylabel("Omega(psi)", fontsize=8, color=INK2)
    h1, l1 = axes.flat[0].get_legend_handles_labels()
    fig.legend(h1, l1, loc="upper right", ncol=2, frameon=False, fontsize=8, labelcolor=INK2)
    fig.suptitle("Compiler view-planning objective by heading: kiosk vs level camera (dot = recommended heading)",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(RES / "E1_fig1_omega.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig2() -> None:
    pooled = [r for r in read(RES / "grading" / "E1_grading_pooled.csv")
              if r["camera"] == MAIN and r["variant"] == "main" and r["path"] == "oracle"]
    order = ["rec", "rec_leg", "levelrec", "plane_best", "plane_a", "axis_a", "plane_b", "axis_b", "front"]
    rows = [next(r for r in pooled if r["cond"] == c) for c in order if any(r["cond"] == c for r in pooled)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True, facecolor=SURFACE,
                                 gridspec_kw={"width_ratios": [1.2, 1]})
    y = np.arange(len(rows))[::-1]
    for ax, key, xl, scale in ((a1, "auc_goal_u50", "AUC, goal vs 50 % of the excursion (higher = better)", 1.0),
                               (a2, "gate_closed_goal", "gate closed at the goal pose, % of visitors (lower = better)", 100.0)):
        style(ax)
        ax.grid(True, axis="x")
        ax.grid(False, axis="y")
        for yi, r in zip(y, rows):
            v, lo, hi = (float(r[key]) * scale, float(r[key + "_lo"]) * scale, float(r[key + "_hi"]) * scale)
            col = BLUE if r["cond"] == "rec" else MUTED
            ax.plot([lo, hi], [yi, yi], color=col, linewidth=2, solid_capstyle="round", zorder=3)
            ax.plot([v], [yi], marker="o", markersize=8, color=col, markeredgecolor=SURFACE, markeredgewidth=2, zorder=4)
            ax.text(hi + (0.004 if scale == 1.0 else 0.4), yi, f"{v:.3f}" if scale == 1.0 else f"{v:.1f}",
                    va="center", ha="left", fontsize=7, color=INK2)
        ax.set_xlabel(xl, fontsize=8, color=INK2)
    a1.set_yticks(y)
    a1.set_yticklabels([LABEL[r["cond"]] for r in rows], fontsize=8, color=INK2)
    a1.set_xlim(0.82, 0.97)
    a2.set_xlim(0, 20)
    fig.suptitle(f"Grading accuracy by heading rule, main kiosk camera (2.0 m, 25 deg down), 18 exercises, "
                 f"N = 200 synthetic visitors, 95 % bootstrap CI", x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(RES / "E1_fig2_pooled.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig3() -> None:
    diffs = [r for r in read(RES / "grading" / "E1_grading_differences.csv")
             if r["camera"] == MAIN and r["variant"] == "main" and r["path"] == "oracle" and r["scope"] != "pooled"]
    exs = sorted({r["scope"] for r in diffs})
    comps = [("rec-front", "compiler minus frontal"), ("rec-plane_a", "compiler minus plane rule (PCA)"),
             ("rec-axis_a", "compiler minus plane rule (rotation axis)")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 6.2), sharey=True, facecolor=SURFACE)
    y = np.arange(len(exs))[::-1]
    for ax, (comp, title) in zip(axes, comps):
        style(ax)
        ax.grid(True, axis="x")
        ax.grid(False, axis="y")
        ax.axvline(0, color=AXIS, linewidth=1, zorder=2)
        for yi, ex in zip(y, exs):
            r = next((x for x in diffs if x["scope"] == ex and x["comparison"] == comp), None)
            if r is None:
                continue
            v, lo, hi = float(r["d_auc_goal_u50"]), float(r["d_auc_goal_u50_lo"]), float(r["d_auc_goal_u50_hi"])
            col = BLUE if lo > 0 else (RED if hi < 0 else MUTED)
            ax.plot([lo, hi], [yi, yi], color=col, linewidth=2, solid_capstyle="round", zorder=3)
            ax.plot([v], [yi], marker="o", markersize=7, color=col, markeredgecolor=SURFACE, markeredgewidth=2, zorder=4)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlim(-0.4, 0.55)
        ax.set_xlabel("difference in AUC, goal vs 50 %", fontsize=8, color=INK2)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([e.replace("_", " ") for e in exs], fontsize=8, color=INK2)
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], color=BLUE, marker="o", linewidth=2, label="compiler better (CI excludes 0)"),
               Line2D([0], [0], color=RED, marker="o", linewidth=2, label="rule better (CI excludes 0)"),
               Line2D([0], [0], color=MUTED, marker="o", linewidth=2, label="no detectable difference")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False, fontsize=8,
               labelcolor=INK2)
    fig.suptitle("Per exercise: AUC(goal vs 50 %) of the compiler's heading minus each rule, main kiosk camera, 95 % CI",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(RES / "E1_fig3_per_exercise.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main() -> int:
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans", "sans-serif"]
    fig1()
    fig2()
    fig3()
    print("figures written to", RES)
    return 0


if __name__ == "__main__":
    sys.exit(main())
