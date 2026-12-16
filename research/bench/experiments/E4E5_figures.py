"""Figures of patent experiments E4 and E5 (static PNGs for the lab records; the tables are the table view).

Reads ``research/results/experiments/E4/summary.json`` and ``E5/summary.json`` (or the ``quick`` runs with ``--quick``) and
writes ``fig_*.png`` next to them. Colours: the validated reference categorical palette (slots 1-4, light mode),
checked with the dataviz validator (adjacent pairs, and all pairs for the three-series dot plot); text in ink tokens.

Usage::

    python research\\bench\\experiments\\E4E5_figures.py [--quick]
"""
from __future__ import annotations

import ctypes
import os
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
if sys.platform == "win32":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "research" / "results" / "patent"

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
S1, S2, S3, S4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 9, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED, "axes.facecolor": SURFACE,
    "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE, "axes.titlecolor": INK, "text.color": INK,
    "legend.frameon": False, "legend.labelcolor": INK2,
})


def _axes_style(ax, grid_axis: str = "x") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(AXIS)
    ax.spines["bottom"].set_color(AXIS)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def fig_rest(summary: dict, out: Path) -> None:
    rest = summary["rest_by_exercise"]
    series = [("posekiosk", "POSEKIOSK grade (product)", S1), ("cos2d_all", "2D bone-direction cosine, all segments", S2),
              ("oks17", "OKS, COCO-17", S3)]
    ex = sorted(rest["cos2d_all"], key=lambda e: rest["cos2d_all"][e][0])
    fig, ax = plt.subplots(figsize=(7.2, 0.28 * len(ex) + 1.6), dpi=150)
    _axes_style(ax, "x")
    ax.axvline(0.5, color=MUTED, linewidth=1.0)
    for key, label, col in series:
        xs = [rest[key][e][0] for e in ex]
        ax.scatter(xs, range(len(ex)), s=64, color=col, edgecolors=SURFACE, linewidths=1.5, zorder=3, label=label)
    top = len(ex) - 1
    for key, label, col in series:  # direct labels on the top row, where the three dots are far apart
        x = rest[key][ex[top]][0]
        ax.annotate(label.split(",")[0].replace("POSEKIOSK grade (product)", "POSEKIOSK"), (x, top), xytext=(0, 9),
                    textcoords="offset points", ha="center", va="bottom", fontsize=8, color=INK2)
    ax.set_yticks(range(len(ex)))
    ax.set_yticklabels(ex, color=INK2)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.7, len(ex) + 0.4)
    ax.set_xlabel("mean score while standing still in the leg's start pose (0 = nothing done)")
    n_on = summary["n_exercises_rest_above_0p5"]
    fig.suptitle("Score for doing nothing, per library exercise", x=0.015, y=0.993, ha="left", va="top",
                 fontsize=10, color=INK)
    fig.text(0.015, 0.962, f"Exercises above 0.5: POSEKIOSK {n_on['posekiosk'][0]}, bone cosine {n_on['cos2d_all'][0]}, "
             f"OKS {n_on['oks17'][0]} (of {len(ex)})", ha="left", va="top", fontsize=8.5, color=INK2)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.008, 0.935), ncol=3, fontsize=8,
               handletextpad=0.3, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(out)
    plt.close(fig)


def fig_progress(summary: dict, out: Path) -> None:
    prog = summary["progress"]
    us = [0.0, 0.25, 0.5, 0.75, 1.0]
    series = [("posekiosk", "POSEKIOSK grade (product)", S1), ("cos2d_all", "2D bone cosine, all segments", S2),
              ("oks17", "OKS, COCO-17", S3), ("cos2d_all_kc", "2D bone cosine + POSEKIOSK baseline correction", S4)]
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    _axes_style(ax, "y")
    ax.plot([0, 100], [0, 1], color=AXIS, linewidth=1.0, zorder=1)
    ax.text(31, 0.335, "score = progress", rotation=math.degrees(math.atan2(1.0, 100.0)), rotation_mode="anchor",
            transform_rotates_text=True, color=MUTED, fontsize=8, ha="left", va="bottom")
    for key, label, col in series:
        ys = [prog[key][str(u)][0] for u in us]
        lo = [prog[key][str(u)][1] for u in us]
        hi = [prog[key][str(u)][2] for u in us]
        xs = [100 * u for u in us]
        ax.fill_between(xs, lo, hi, color=col, alpha=0.10, linewidth=0)
        ax.plot(xs, ys, color=col, linewidth=2.0, solid_capstyle="round", solid_joinstyle="round", zorder=3,
                label=label)
        ax.scatter(xs, ys, s=64, color=col, edgecolors=SURFACE, linewidths=1.5, zorder=4)
    for key, text in (("cos2d_all", "2D bone cosine"), ("oks17", "OKS")):  # the two that stand apart at the start
        ax.annotate(text, (0, prog[key]["0.0"][0]), xytext=(8, 7), textcoords="offset points", fontsize=8,
                    color=INK2)
    ax.set_xticks([100 * u for u in us])
    ax.set_xticklabels(["0 %\n(start pose)", "25 %", "50 %", "75 %", "100 %\n(goal)"])
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlim(-4, 104)
    ax.set_ylabel("mean score (library, forward legs)")
    ax.set_title("Score along the movement (95 % CI bands)", loc="left", fontsize=10)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.2), ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_tradeoff(summary: dict, out: Path, key: str = "all (S0-S4)") -> None:
    sig = summary["gate_signals"][key]
    curves = sig["curves"]
    series = [("coverage", "POSEKIOSK coverage (hard threshold)", S1), ("kp15", "keypoint count, conf >= 0.15", S2),
              ("kp50", "keypoint count, conf >= 0.5", S3)]
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    _axes_style(ax, "y")
    for name, label, col in series:
        pts = sorted({(round(c[1], 4), round(c[2], 4)) for c in curves[name]})
        # lower envelope: for each withheld level the best misleading rate reachable (most favourable)
        xs, ys, best = [], [], 1.0
        for w, m in pts:
            best = min(best, m)
            xs.append(100 * w)
            ys.append(100 * best)
        ax.plot(xs, ys, color=col, linewidth=2.0, drawstyle="steps-post", label=label, zorder=3)
    p = sig["product"]
    ax.scatter([100 * p["withheld"]], [100 * p["misleading"]], s=64, color=INK, marker="D", edgecolors=SURFACE,
               linewidths=1.5, zorder=5)
    ax.annotate("shipped gate\n(soft, 0.35-0.70)", (100 * p["withheld"], 100 * p["misleading"]), xytext=(8, 4),
                textcoords="offset points", fontsize=8, color=INK2)
    no_gate = 100 * curves["coverage"][0][2]
    ax.annotate("no gate", (0, no_gate), xytext=(4, 6), textcoords="offset points", fontsize=8, color=INK2)
    ax.set_xlim(0, 60)
    ax.set_ylim(0, None)
    ax.set_xlabel("scores withheld (% of trials)")
    ax.set_ylabel("misleading scores shown (% of trials)")
    ax.set_title(f"Which signal should withhold the score? ({key}, n = {curves['n']})", loc="left", fontsize=10)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    sub = "quick" if args.quick else ""
    e4 = RES / "E4" / sub
    e5 = RES / "E5" / sub
    if (e4 / "summary.json").exists():
        s4 = json.loads((e4 / "summary.json").read_text(encoding="utf-8"))
        fig_rest(s4, e4 / "fig_rest_scores.png")
        fig_progress(s4, e4 / "fig_progress.png")
        print("E4 figures written", flush=True)
    if (e5 / "summary.json").exists():
        s5 = json.loads((e5 / "summary.json").read_text(encoding="utf-8"))
        fig_tradeoff(s5, e5 / "fig_gate_tradeoff.png")
        print("E5 figure written", flush=True)


if __name__ == "__main__":
    main()
