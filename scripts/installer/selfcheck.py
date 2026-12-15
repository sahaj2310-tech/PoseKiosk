"""POSEKIOSK post-install self-check - no camera needed, nothing written outside a temporary folder.

Run with the installed environment's interpreter, isolated (-I), for example::

    C:\\POSEKIOSK\\.venv\\Scripts\\python.exe -I -X faulthandler C:\\POSEKIOSK\\installer\\selfcheck.py --root C:\\POSEKIOSK

Checks (each PASS / WARN / FAIL):
  1. interpreter: CPython 3.13, running from a venv;
  2. imports of the runtime set (numpy, openvino, PySide6 Qt modules the kiosk uses, shiboken6, comtypes) and that
     openvino_telemetry is NOT installed;
  3. models: SHA-256 of every file listed in models\\ov\\MODEL_MANIFEST.json, and every IR readable by OpenVINO;
  4. OpenVINO devices (CPU, GPU, NPU) with their full names;
  5. engine start-up self-test: the BlazePose networks compiled on the kiosk devices (NPU first, GPU standby) exactly
     as the engine does at start-up - device self-tests, crop and parity self-tests for 1920x1080 NV12 frames - then
     one detection pass and one landmark pass on a synthetic frame. No OpenVINO model cache is used (cache_dir None:
     the GPU cache must never be enabled, and nothing is written);
  6. configuration: config\\default.json in step with the schema (python -m posekiosk.core.config --check);
  7. supervisor plan (python -m posekiosk.supervisor --dry-run, temporary data folder);
  8. application smoke test: the kiosk app on the built-in simulator renders one frame to a PNG and exits (Qt, QML,
     fonts, the stripped PySide6 set); temporary data folder, muted.

Exit code 0 when nothing FAILed (WARN allowed), 1 otherwise. --json writes the full report.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata as md
import json
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import traceback

RESULTS: list[dict] = []


def record(name: str, status: str, detail: str, **extra) -> None:
    RESULTS.append({"check": name, "status": status, "detail": detail, **extra})
    print(f"[{status:4}] {name}: {detail}", flush=True)


def run_check(name: str, fn, *args) -> None:
    try:
        fn(*args)
    except Exception as exc:  # noqa: BLE001 - every failure becomes a FAIL line, the run goes on
        record(name, "FAIL", f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def child_env(data_dir: pathlib.Path) -> dict:
    env = dict(os.environ)
    for k in ("PYTHONHOME", "PYTHONPATH", "PYTHONSTARTUP"):
        env.pop(k, None)
    env.update(POSEKIOSK_DATA_DIR=str(data_dir), POSEKIOSK_DATA_ROOT=str(data_dir), PYTHONNOUSERSITE="1", PYTHONUTF8="1")
    return env


# ---------------------------------------------------------------------------------------------------------- checks
def check_interpreter() -> None:
    v = sys.version_info
    in_venv = sys.prefix != sys.base_prefix
    detail = f"{platform.python_implementation()} {platform.python_version()} ({sys.executable}); venv {in_venv}; base {sys.base_prefix}"
    ok = platform.python_implementation() == "CPython" and (v.major, v.minor) == (3, 13) and in_venv
    record("interpreter", "PASS" if ok else "FAIL", detail)


def check_imports() -> None:
    modules = ["numpy", "openvino", "shiboken6", "PySide6", "PySide6.QtCore", "PySide6.QtGui", "PySide6.QtQml",
               "PySide6.QtQuick", "PySide6.QtMultimedia", "PySide6.QtTextToSpeech", "comtypes"]
    failed = []
    for m in modules:
        try:
            importlib.import_module(m)
        except Exception as exc:  # noqa: BLE001
            failed.append(f"{m} ({type(exc).__name__}: {exc})")
    versions = {}
    for d in ("numpy", "openvino", "PySide6-Essentials", "PySide6-Addons", "shiboken6", "comtypes"):
        try:
            versions[d] = md.version(d)
        except md.PackageNotFoundError:
            versions[d] = "MISSING"
    telemetry = True
    try:
        md.version("openvino-telemetry")
    except md.PackageNotFoundError:
        telemetry = False
    if failed:
        record("imports", "FAIL", "; ".join(failed), versions=versions)
    elif telemetry or "MISSING" in versions.values():
        record("imports", "FAIL", f"versions {versions}; openvino-telemetry installed: {telemetry}", versions=versions)
    else:
        record("imports", "PASS", ", ".join(f"{k} {v}" for k, v in versions.items()) + "; openvino-telemetry absent",
               versions=versions)


def check_models(root: pathlib.Path) -> None:
    model_dir = root / "models" / "ov"
    manifest = model_dir / "MODEL_MANIFEST.json"
    if not manifest.exists():
        record("models", "FAIL", f"{manifest} missing")
        return
    data = json.loads(manifest.read_text(encoding="utf-8"))
    bad = []
    for item in data["files"]:
        p = model_dir / item["name"]
        if not p.exists():
            bad.append(f"{item['name']} missing")
        elif p.stat().st_size != item["bytes"] or sha256(p) != item["sha256"].lower():
            bad.append(f"{item['name']} differs")
    import openvino as ov

    core = ov.Core()
    unreadable = []
    for xml in sorted(model_dir.glob("*.xml")):
        try:
            core.read_model(str(xml))
        except Exception as exc:  # noqa: BLE001
            unreadable.append(f"{xml.name}: {exc}")
    if bad or unreadable:
        record("models", "FAIL", "; ".join(bad + unreadable))
    else:
        record("models", "PASS", f"{len(data['files'])} files match MODEL_MANIFEST.json (SHA-256); "
                                 f"{len(list(model_dir.glob('*.xml')))} IR models readable")


def check_devices() -> list[str]:
    import openvino as ov

    core = ov.Core()
    devices = [str(d) for d in core.available_devices]
    names = {}
    for d in devices:
        try:
            names[d] = str(core.get_property(d, "FULL_DEVICE_NAME"))
        except Exception as exc:  # noqa: BLE001
            names[d] = f"? ({exc})"
    detail = f"OpenVINO {ov.get_version()}; " + "; ".join(f"{d}: {n}" for d, n in names.items())
    base = {d.split(".")[0] for d in devices}
    missing = [d for d in ("CPU", "GPU", "NPU") if d not in base]
    status = "PASS" if not missing else ("FAIL" if "CPU" in missing else "WARN")
    if missing:
        detail += f"; MISSING: {', '.join(missing)} (update the Intel graphics / NPU driver)"
    record("openvino_devices", status, detail, devices=names)
    return devices


def check_engine(root: pathlib.Path, devices: list[str]) -> None:
    sys.path.insert(0, str(root))
    import numpy as np

    from posekiosk.perception import blazepose as B
    from posekiosk.perception.imaging import Frame

    base = {d.split(".")[0] for d in devices}
    want = "NPU" if "NPU" in base else ("GPU" if "GPU" in base else "CPU")
    # The pose model the kiosk will run: the shipped default of config\default.json (perception.model_size).
    variant = "heavy"
    try:
        cfg = json.loads((root / "config" / "default.json").read_text(encoding="utf-8"))
        size = str(cfg.get("perception", {}).get("model_size", variant))
        variant = size if size in ("lite", "full", "heavy") else variant
    except (OSError, ValueError):
        pass
    t0 = time.perf_counter()
    pose = B.BlazePose(B.BlazePoseConfig(model_dir=root / "models" / "ov", variant=variant, detector_device=want,
                                         landmark_device=want, cache_dir=None))
    t_compile = time.perf_counter() - t0
    w, h = 1920, 1080
    device_path = pose.prepare_for(w, h)
    t_prepare = time.perf_counter() - t0 - t_compile
    frame = Frame("nv12", B.smooth_nv12_probe(w, h, seed=11), w, h, frame_id=1)
    t1 = time.perf_counter()
    dets = pose.detect(frame)
    lms = pose.landmarks(frame, [B.Roi(w / 2, h / 2, 0.8 * h, 0.0)])
    t_infer = (time.perf_counter() - t1) * 1e3
    finite = all(np.isfinite(lm.xy).all() for lm in lms) and len(lms) == 1
    stages = pose.stage_devices()
    desc = pose.describe()
    detail = (f"variant {variant}; detector {stages.get('detector')}, pose {stages.get('pose')}, crop {stages.get('crop', '-')}, "
              f"standby {stages.get('standby', '-')}; degraded {stages.get('degraded') or 'none'}; device crops {device_path}; "
              f"compile {t_compile:.1f} s, prepare 1920x1080 {t_prepare:.1f} s, first detect+landmarks {t_infer:.0f} ms; "
              f"{len(dets)} detection(s) on the synthetic noise frame (any number is fine)")
    if not finite:
        status = "FAIL"
        detail += "; landmark output not finite"
    elif want != "NPU" or stages.get("degraded") or stages.get("detector") != "NPU" or stages.get("pose") != "NPU":
        status = "WARN"
        detail += "; the kiosk runs, but not on the NPU as configured (see the self-test report in the JSON)"
    else:
        status = "PASS"
    record("engine_selftest", status, detail, stage_devices=stages, describe=desc)
    del pose


def check_config(root: pathlib.Path, tmp: pathlib.Path) -> None:
    r = subprocess.run([sys.executable, "-X", "faulthandler", "-m", "posekiosk.core.config", "--check"], cwd=str(root),
                       env=child_env(tmp / "cfg"), capture_output=True, text=True, timeout=120)
    out = (r.stdout + r.stderr).strip().splitlines()
    record("config", "PASS" if r.returncode == 0 else "WARN", (out[-1] if out else "") + f" (exit {r.returncode})")


def check_supervisor(root: pathlib.Path, tmp: pathlib.Path) -> None:
    d = tmp / "sup"
    r = subprocess.run([sys.executable, "-X", "faulthandler", "-m", "posekiosk.supervisor", "--data-dir", str(d), "--dry-run"],
                       cwd=str(root), env=child_env(d), capture_output=True, text=True, timeout=120)
    issues = None
    try:
        issues = json.loads(r.stdout).get("config_issues")
    except Exception:  # noqa: BLE001
        pass
    ok = r.returncode == 0 and issues == []
    record("supervisor_plan", "PASS" if ok else "FAIL",
           f"--dry-run exit {r.returncode}; config issues {issues}" + ("" if ok else f"; {r.stderr.strip()[-400:]}"))


def check_app(root: pathlib.Path, tmp: pathlib.Path) -> None:
    d = tmp / "app"
    shot = tmp / "app_shot.png"
    cmd = [sys.executable, "-X", "faulthandler", "-m", "posekiosk.app", "--sim", "attract", "--preview", "360x1030",
           "--mute", "--shot", str(shot), "--shot-delay", "4"]
    t0 = time.perf_counter()
    try:
        r = subprocess.run(cmd, cwd=str(root), env=child_env(d), capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired:
        record("app_smoke", "FAIL", "the app did not exit within 180 s")
        return
    took = time.perf_counter() - t0
    size = shot.stat().st_size if shot.exists() else 0
    ok = r.returncode == 0 and size > 1000
    tail = (r.stderr or r.stdout).strip()[-600:]
    record("app_smoke", "PASS" if ok else "FAIL",
           f"simulator 'attract' rendered a {size} byte PNG in {took:.1f} s (exit {r.returncode})" + ("" if ok else f"; {tail}"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=r"C:\POSEKIOSK", help="install root (contains posekiosk, models, .venv)")
    ap.add_argument("--json", help="write the full report here")
    ap.add_argument("--skip-app", action="store_true", help="no application smoke test (no window)")
    ap.add_argument("--skip-engine", action="store_true", help="no engine start-up self-test")
    a = ap.parse_args()
    root = pathlib.Path(a.root).resolve()
    os.chdir(root)
    print(f"POSEKIOSK self-check - root {root}, {time.strftime('%Y-%m-%d %H:%M:%S')}, computer {platform.node()}", flush=True)
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="posekiosk_selfcheck_"))
    devices: list[str] = []
    try:
        run_check("interpreter", check_interpreter)
        run_check("imports", check_imports)
        run_check("models", check_models, root)
        try:
            devices = check_devices()
        except Exception as exc:  # noqa: BLE001
            record("openvino_devices", "FAIL", f"{type(exc).__name__}: {exc}")
        if not a.skip_engine:
            run_check("engine_selftest", check_engine, root, devices)
        run_check("config", check_config, root, tmp)
        run_check("supervisor_plan", check_supervisor, root, tmp)
        if not a.skip_app:
            run_check("app_smoke", check_app, root, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    fails = [r["check"] for r in RESULTS if r["status"] == "FAIL"]
    warns = [r["check"] for r in RESULTS if r["status"] == "WARN"]
    verdict = "FAIL" if fails else ("PASS with warnings" if warns else "PASS")
    print(f"SELF-CHECK {verdict}" + (f" - failed: {', '.join(fails)}" if fails else "")
          + (f" - warnings: {', '.join(warns)}" if warns else ""), flush=True)
    if a.json:
        report = {"root": str(root), "computer": platform.node(), "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                  "verdict": verdict, "results": RESULTS}
        pathlib.Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(a.json).write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
