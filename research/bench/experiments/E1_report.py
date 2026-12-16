"""Patent experiment E1: turn the result files of E1_viewplan.py and E1_grading.py into markdown tables.

Reads research/results/experiments/E1/{viewplan,grading}/ and writes research/results/experiments/E1/E1_tables.md (the tables the
README quotes). No computation of the method happens here; only formatting of the stored metrics.

Run:  .venv\\Scripts\\python.exe research\\bench\\experiments\\E1_report.py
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

RES = Path(__file__).resolve().parents[3] / "research" / "results" / "patent" / "E1" / os.environ.get("POSEKIOSK_PATENT_RUN", "")
G = RES / "grading"
V = RES / "viewplan"
LABEL = {"rec": "compiler (rec)", "front": "frontal 0", "plane_a": "plane rule PCA", "plane_b": "PCA, other sign",
         "axis_a": "plane rule axis", "axis_b": "axis, other sign", "anat_1": "side-on +90", "anat_2": "side-on -90",
         "levelrec": "rec of level cam", "rec_leg": "planner per leg", "plane_best": "plane rule, best (hindsight)"}
ORDER = ("rec", "rec_leg", "front", "plane_a", "plane_b", "axis_a", "axis_b", "anat_1", "anat_2", "plane_best", "levelrec")


def read(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f3(x) -> str:
    try:
        return f"{float(x):.3f}"
    except (TypeError, ValueError):
        return "-"


def ci(r: dict, k: str, digits: int = 3) -> str:
    if r.get(k, "") in ("", None):
        return "-"
    v, lo, hi = float(r[k]), float(r[k + "_lo"]), float(r[k + "_hi"])
    return f"{v:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def sig(r: dict, k: str) -> str:
    """Mark a difference whose 95 % CI excludes 0."""
    if r.get(k, "") in ("", None):
        return ""
    lo, hi = float(r[k + "_lo"]), float(r[k + "_hi"])
    return " *" if (lo > 0 or hi < 0) else ""


def main() -> int:
    md: list[str] = []
    meta = json.loads((G / "E1_grading_meta.json").read_text(encoding="utf-8"))
    main_cam = meta["main_camera"]
    pooled = read(G / "E1_grading_pooled.csv")
    diffs = read(G / "E1_grading_differences.csv")
    byex = read(G / "E1_grading_by_exercise.csv")
    side = read(G / "E1_grading_by_side.csv") if (G / "E1_grading_by_side.csv").exists() else []
    conds_present = [c for c in ORDER if any(r["cond"] == c for r in pooled if r["camera"] == main_cam and r["variant"] == "main")]

    def P(cam: str, var: str, path: str, cond: str) -> dict | None:
        for r in pooled:
            if (r["camera"], r["variant"], r["path"], r["cond"]) == (cam, var, path, cond):
                return r
        return None

    def D(cam: str, var: str, path: str, scope: str, comp: str) -> dict | None:
        for r in diffs:
            if (r["camera"], r["variant"], r["path"], r["scope"], r["comparison"]) == (cam, var, path, scope, comp):
                return r
        return None

    # ---------------------------------------------------------------- T1 pooled metrics
    md.append(f"### T1. Pooled grading metrics, main camera {main_cam}, oracle-heading path, N = {meta['n_main']} visitors\n")
    md.append("Mean over the 18 exercises (equal weight; legs averaged within an exercise); 95 % percentile bootstrap CI over "
              "visitors in brackets. 'gate closed' = coverage <= 0.35 at the goal pose; 'pass' = live score >= 0.70.\n")
    md.append("| heading rule | AUC goal vs baseline | AUC goal vs 50 % | Spearman rho (5 levels) | gate closed at goal | "
              "pass at goal | pass at 50 % | AUC goal vs wrong side | AUC goal vs other exercise |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for c in conds_present:
        r = P(main_cam, "main", "oracle", c)
        if r is None:
            continue
        md.append(f"| {LABEL[c]} ({r['n_exercises']} ex.) | {ci(r, 'auc_goal_base')} | {ci(r, 'auc_goal_u50')} | "
                  f"{ci(r, 'spearman')} | {ci(r, 'gate_closed_goal')} | {ci(r, 'pass_goal')} | {ci(r, 'fp_u50')} | "
                  f"{ci(r, 'auc_goal_mirror')} | {ci(r, 'auc_goal_other')} |")
    # ---------------------------------------------------------------- T2 pooled differences
    md.append("\n### T2. Pooled differences, compiler recommendation minus each other rule (main camera, oracle path)\n")
    md.append("Positive = the compiler's heading grades better (for 'gate closed', negative = better). * = 95 % CI excludes 0. "
              "d_z = paired effect size of the per-visitor separation (goal score minus 50 % score).\n")
    md.append("| comparison | exercises | d AUC goal vs 50 % | d AUC goal vs baseline | d Spearman | d gate closed at goal | "
              "d pass at goal | d AUC goal vs wrong side | d_z separation |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for c in conds_present:
        if c == "rec":
            continue
        r = D(main_cam, "main", "oracle", "pooled", f"rec-{c}")
        if r is None:
            continue
        md.append(f"| rec - {LABEL[c]} | {r['n_exercises']} | {ci(r, 'd_auc_goal_u50')}{sig(r, 'd_auc_goal_u50')} | "
                  f"{ci(r, 'd_auc_goal_base')}{sig(r, 'd_auc_goal_base')} | {ci(r, 'd_spearman')}{sig(r, 'd_spearman')} | "
                  f"{ci(r, 'd_gate_closed_goal')}{sig(r, 'd_gate_closed_goal')} | {ci(r, 'd_pass_goal')}{sig(r, 'd_pass_goal')} | "
                  f"{ci(r, 'd_auc_goal_mirror')}{sig(r, 'd_auc_goal_mirror')} | {f3(r.get('dz_separation'))} |")
    # ---------------------------------------------------------------- T3 per exercise
    md.append("\n### T3. Per exercise: AUC(goal vs 50 %) by heading rule, main camera, oracle path (95 % CI)\n")
    rec_by = {(r["exercise"]): r for r in byex if r["camera"] == main_cam and r["variant"] == "main"
              and r["path"] == "oracle" and r["cond"] == "rec"}
    cols = [c for c in ("rec", "rec_leg", "front", "plane_a", "axis_a", "plane_best", "levelrec") if c in conds_present]
    md.append("| exercise | " + " | ".join(LABEL[c] for c in cols) + " |")
    md.append("|---|" + "---|" * len(cols))
    for ex in sorted(rec_by):
        cells = []
        for c in cols:
            r = next((x for x in byex if x["camera"] == main_cam and x["variant"] == "main" and x["path"] == "oracle"
                      and x["exercise"] == ex and x["cond"] == c), None)
            cells.append(ci(r, "auc_goal_u50", 2) if r else "-")
        md.append(f"| {ex} | " + " | ".join(cells) + " |")
    md.append("\n### T4. Per exercise: differences rec minus frontal / plane rule (PCA) / plane rule (axis) / best plane "
              "variant / level-camera rec (main camera, oracle path)\n")
    md.append("d AUC(goal vs 50 %) [95 % CI], * = CI excludes 0; 'gate' = d gate-closed rate at the goal (negative = rec "
              "closes the gate less often).\n")
    comps = [c for c in ("front", "plane_a", "axis_a", "plane_best", "levelrec", "rec_leg") if c in conds_present]
    md.append("| exercise | " + " | ".join(f"rec - {LABEL[c]}" for c in comps) + " |")
    md.append("|---|" + "---|" * len(comps))
    for ex in sorted(rec_by):
        cells = []
        for c in comps:
            r = D(main_cam, "main", "oracle", ex, f"rec-{c}")
            if r is None:
                cells.append("-")
                continue
            cells.append(f"{ci(r, 'd_auc_goal_u50', 2)}{sig(r, 'd_auc_goal_u50')}; gate {float(r['d_gate_closed_goal']):+.2f}")
        md.append(f"| {ex} | " + " | ".join(cells) + " |")
    # gate closure per exercise
    md.append("\n### T5. Per exercise: gate closed at the goal pose (share of visitors) and mean goal score, main camera\n")
    gcols = [c for c in ("rec", "front", "plane_a", "axis_a", "anat_1", "anat_2") if c in conds_present]
    md.append("| exercise | " + " | ".join(f"{LABEL[c]}: gate closed / mean goal" for c in gcols) + " |")
    md.append("|---|" + "---|" * len(gcols))
    for ex in sorted(rec_by):
        cells = []
        for c in gcols:
            r = next((x for x in byex if x["camera"] == main_cam and x["variant"] == "main" and x["path"] == "oracle"
                      and x["exercise"] == ex and x["cond"] == c), None)
            cells.append(f"{float(r['gate_closed_goal']):.2f} / {float(r['mean_goal']):.2f}" if r else "-")
        md.append(f"| {ex} | " + " | ".join(cells) + " |")
    # ---------------------------------------------------------------- T6 runner path
    md.append(f"\n### T6. Product runner path (ExerciseRunner, heading searched, 3 frames), main camera, N = {meta['n_sens']}\n")
    md.append("| heading rule | AUC goal vs baseline | AUC goal vs 50 % | Spearman rho (3 levels) | gate closed at goal |")
    md.append("|---|---|---|---|---|")
    for c in ("rec", "front", "plane_a", "axis_a", "plane_best"):
        r = P(main_cam, "main", "runner", c)
        if r:
            md.append(f"| {LABEL[c]} | {ci(r, 'auc_goal_base')} | {ci(r, 'auc_goal_u50')} | {ci(r, 'spearman')} | "
                      f"{ci(r, 'gate_closed_goal')} |")
    md.append("\n| comparison (runner path) | d AUC goal vs 50 % | d AUC goal vs baseline | d gate closed at goal |")
    md.append("|---|---|---|---|")
    for c in ("front", "plane_a", "axis_a", "plane_best"):
        r = D(main_cam, "main", "runner", "pooled", f"rec-{c}")
        if r:
            md.append(f"| rec - {LABEL[c]} | {ci(r, 'd_auc_goal_u50')}{sig(r, 'd_auc_goal_u50')} | "
                      f"{ci(r, 'd_auc_goal_base')}{sig(r, 'd_auc_goal_base')} | "
                      f"{ci(r, 'd_gate_closed_goal')}{sig(r, 'd_gate_closed_goal')} |")
    # ---------------------------------------------------------------- T7 sensitivity
    md.append(f"\n### T7. Sensitivity of the pooled result (main camera, oracle path, N = {meta['n_sens']}, poses baseline / 50 % / goal)\n")
    md.append("d AUC(goal vs 50 %) [95 % CI], * = CI excludes 0. The first row is the full main run (N = 200, 7 poses, 10 "
              "heading rules; its 'best plane' picks among 6 rule variants). Every other row is the reduced design (N = 100, "
              "the first 100 of the same visitors, rules rec / frontal / PCA / axis; 'best plane' picks between PCA and "
              "axis only), so compare rows on the first four columns.\n")
    md.append("| variant | note | AUC rec | rec - frontal | rec - plane PCA | rec - plane axis | rec - best plane (hindsight) | gate closed at goal: rec / frontal / PCA / axis |")
    md.append("|---|---|---|---|---|---|---|---|")
    variants = [v for v in meta["variants"]]
    for v in variants:
        name = v["name"]
        path = "oracle"
        r0 = P(main_cam, name, path, "rec")
        if r0 is None:
            continue
        cells = [ci(r0, "auc_goal_u50")]
        for c in ("front", "plane_a", "axis_a", "plane_best"):
            r = D(main_cam, name, path, "pooled", f"rec-{c}")
            cells.append(f"{ci(r, 'd_auc_goal_u50')}{sig(r, 'd_auc_goal_u50')}" if r else "-")
        gates = []
        for c in ("rec", "front", "plane_a", "axis_a"):
            r = P(main_cam, name, path, c)
            gates.append(f"{float(r['gate_closed_goal']):.2f}" if r else "-")
        md.append(f"| {name} | {v['note']} | " + " | ".join(cells) + " | " + " / ".join(gates) + " |")
    # ---------------------------------------------------------------- T8 alternative cameras
    md.append("\n### T8. Other kiosk installations (oracle path, N = 200, poses baseline / 50 % / goal / wrong side)\n")
    md.append("| camera | heading rule | AUC goal vs 50 % | gate closed at goal | d AUC(goal vs 50 %) rec - rule | d gate closed |")
    md.append("|---|---|---|---|---|---|")
    for cam in meta["alt_cameras"]:
        for c in ("rec", "rec_leg", "front", "plane_a", "axis_a", "plane_best", "levelrec"):
            r = P(cam, "main", "oracle", c)
            if r is None:
                continue
            d = D(cam, "main", "oracle", "pooled", f"rec-{c}") if c != "rec" else None
            md.append(f"| {cam} | {LABEL[c]} | {ci(r, 'auc_goal_u50')} | {ci(r, 'gate_closed_goal')} | "
                      f"{(ci(d, 'd_auc_goal_u50') + sig(d, 'd_auc_goal_u50')) if d else '-'} | "
                      f"{(ci(d, 'd_gate_closed_goal') + sig(d, 'd_gate_closed_goal')) if d else '-'} |")
    # ---------------------------------------------------------------- T9 per side
    if side:
        md.append("\n### T9. Alternating exercises, each side separately (main camera, oracle path; even visitors = first "
                  "side, odd = second; N = 100 per side)\n")
        md.append("| exercise | side | rec: psi / AUC g-50 / gate | planner per leg: psi / AUC / gate | plane PCA: psi / AUC / gate | "
                  "plane axis: psi / AUC / gate |")
        md.append("|---|---|---|---|---|---|")
        keys = sorted({(r["exercise"], r["slot"], r["side"]) for r in side})
        for ex, sl, sd in keys:
            def cell(c: str) -> str:
                r = next((x for x in side if (x["exercise"], x["slot"], x["side"], x["cond"]) == (ex, sl, sd, c)), None)
                if r is None:
                    return "-"
                return f"{float(r['psi_cond_deg']):.0f} / {float(r['auc_goal_u50']):.2f} / {float(r['gate_closed_goal']):.2f}"
            md.append(f"| {ex} | {sd} | {cell('rec')} | {cell('rec_leg')} | {cell('plane_a')} | {cell('axis_a')} |")
    # ---------------------------------------------------------------- T10 like-for-like: planner per leg vs the rules
    md.append("\n### T10. Planner per leg (rec_leg) minus each rule, main camera, oracle path (both are per side)\n")
    md.append("| comparison | d AUC goal vs 50 % | d AUC goal vs baseline | d Spearman | d gate closed at goal | d pass at goal | d_z |")
    md.append("|---|---|---|---|---|---|---|")
    for c in ("rec", "front", "plane_a", "plane_b", "axis_a", "axis_b", "anat_1", "anat_2", "plane_best", "levelrec"):
        r = D(main_cam, "main", "oracle", "pooled", f"rec_leg-{c}")
        if r is None:
            continue
        md.append(f"| rec_leg - {LABEL[c]} | {ci(r, 'd_auc_goal_u50')}{sig(r, 'd_auc_goal_u50')} | "
                  f"{ci(r, 'd_auc_goal_base')}{sig(r, 'd_auc_goal_base')} | {ci(r, 'd_spearman')}{sig(r, 'd_spearman')} | "
                  f"{ci(r, 'd_gate_closed_goal')}{sig(r, 'd_gate_closed_goal')} | {ci(r, 'd_pass_goal')}{sig(r, 'd_pass_goal')} | "
                  f"{f3(r.get('dz_separation'))} |")
    md.append("\nPer exercise, rec_leg minus plane rule (PCA) and minus plane rule (axis), d AUC(goal vs 50 %):\n")
    md.append("| exercise | rec_leg - PCA | rec_leg - axis | rec_leg - best rule (hindsight) |")
    md.append("|---|---|---|---|")
    for ex in sorted(rec_by):
        cells = []
        for c in ("plane_a", "axis_a", "plane_best"):
            r = D(main_cam, "main", "oracle", ex, f"rec_leg-{c}")
            cells.append(f"{ci(r, 'd_auc_goal_u50', 2)}{sig(r, 'd_auc_goal_u50')}" if r else "-")
        md.append(f"| {ex} | " + " | ".join(cells) + " |")
    # ---------------------------------------------------------------- provenance
    vmeta = json.loads((V / "E1_viewplan_meta.json").read_text(encoding="utf-8")) if (V / "E1_viewplan_meta.json").exists() else {}
    md.append("\n### P1. Exercise files used (library/, SHA-256 at run time)\n")
    md.append("| exercise id | deck | file | SHA-256 | authored facing | same file in both runs |")
    md.append("|---|---|---|---|---|---|")
    vfiles = {e["file"]: e.get("sha256") for e in vmeta.get("exercises", [])}
    for e in meta["exercises"]:
        same = "yes" if vfiles.get(e["file"]) == e["sha256"] else "NO"
        md.append(f"| {e['id']} | {e['deck'] or '-'} | {e['file']} | `{e['sha256']}` | {e['authored_facing']} | {same} |")
    others = {k: v for k, v in meta["library"].items() if not k.endswith(".exercise.json")}
    for k, v in others.items():
        md.append(f"| (not used) | - | {k} | `{v['sha256']}` | - | - |")
    # Hashes are taken at the end of a run; a file modified after the run started would be mis-recorded. The start of
    # each run = modification time of its meta file minus its runtime; every loaded file must be older than that.
    import datetime as _dt
    root = Path(__file__).resolve().parents[3]  # project root (RES may be a dated re-run sub-folder of E1)

    def start_of(meta_path: Path, m: dict) -> float:
        return meta_path.stat().st_mtime - float(m.get("runtime_s", 0.0))

    g_start = start_of(G / "E1_grading_meta.json", meta)
    v_start = start_of(V / "E1_viewplan_meta.json", vmeta) if vmeta else g_start

    def mtime_ok(rel: str, start: float) -> str:
        p = root / rel
        if not p.exists():
            return "missing"
        t = p.stat().st_mtime
        stamp = _dt.datetime.fromtimestamp(t).strftime("%H:%M:%S")
        return f"{stamp} ok" if t < start else f"{stamp} **MODIFIED DURING RUN**"

    md.append("\n### P2. posekiosk/ source files loaded by the runs (SHA-256; no git history exists)\n")
    md.append(f"Run starts: viewplan {_dt.datetime.fromtimestamp(v_start):%Y-%m-%d %H:%M:%S}, grading "
              f"{_dt.datetime.fromtimestamp(g_start):%Y-%m-%d %H:%M:%S} (local). Last column: file modification time and "
              "whether it predates the start of every run that loaded it.\n")
    md.append("| file | SHA-256 | loaded by | modified |")
    md.append("|---|---|---|---|")
    gsha = meta.get("posekiosk_sha256", {})
    vsha = vmeta.get("posekiosk_sha256", {})
    for k in sorted(set(gsha) | set(vsha)):
        start = min(g_start if k in gsha else 1e18, v_start if k in vsha else 1e18)
        if k in gsha and k in vsha and gsha[k] != vsha[k]:
            md.append(f"| {k} | grading `{gsha[k]}` / viewplan `{vsha[k]}` (CHANGED BETWEEN RUNS) | both | {mtime_ok(k, start)} |")
        else:
            who = "both" if (k in gsha and k in vsha) else ("grading" if k in gsha else "viewplan")
            md.append(f"| {k} | `{gsha.get(k) or vsha.get(k)}` | {who} | {mtime_ok(k, start)} |")
    md.append("\n### P3. Harness files (SHA-256 recorded by the runs; modification time)\n")
    for k, v in sorted({**vmeta.get("harness_sha256", {}), **meta.get("harness_sha256", {})}.items()):
        md.append(f"* `{k}`: `{v}` ({mtime_ok(k, min(g_start, v_start))})")
    md.append(f"\nEnvironment: {json.dumps(meta['env'])}")
    md.append(f"\nRun times: viewplan {vmeta.get('runtime_s')} s, grading {meta.get('runtime_s')} s.")
    out = RES / "E1_tables.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
