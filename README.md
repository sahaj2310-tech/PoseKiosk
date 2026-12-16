# PoseKiosk

An offline, single-camera interactive stretching kiosk. A camera on top of a portrait display estimates the
skeletons of the people in front of it on the device, and the kiosk guides and scores stretching exercises in real
time. Raw camera frames are never stored.

> **License: source-available, not open source.** This code is published under the
> [PolyForm Strict License 1.0.0](LICENSE): you may read it and use it for non-commercial purposes, but you may not
> distribute it or make changes or new works based on it. For any other use, ask the author for written permission.

## What it does

- **Guided stretching course.** Exercises are shown by a 3D coach, and a target "ghost" is drawn in the visitor's own
  body proportions.
- **Two-player duel**, each player scored in their own crop of the camera image.
- **Pose Wall**, a motion game in which a wall with a body-shaped opening approaches the player.
- **Pose Studio**, an administrator's stickman editor for authoring new exercises without recording any pose data.
- **Administrator area** behind a PIN: camera and floor calibration, play zone, display fit, settings and records.
- **Korean-first user interface** with a complete English switch.

## How it works

- **Three processes.** A *supervisor* starts and watches an *engine* (camera, pose estimation, tracking, scoring)
  and an *app* (PySide6 / Qt Quick user interface). They talk over a local named-pipe protocol and a shared-memory
  NV12 frame ring.
- **Pose estimation.** BlazePose GHUM 3D (detector and landmark networks) runs on OpenVINO, on the Intel NPU, with a
  GPU standby and a CPU reference self-test at start-up.
- **Camera-aware scoring.** Exercises authored on a 3D mannequin are compiled against a calibrated model of the
  installed camera (`posekiosk/posekit`). Each visitor is then scored by reprojecting the goal pose in their own
  body scale at their floor position (`posekiosk/scoring`, `posekiosk/kinematics`, `posekiosk/geometry`).
- **Privacy.** Only landmarks, scores and events are kept, in a local SQLite database.

```
posekiosk/
  supervisor/  process supervision, heartbeats, maintenance
  engine/      capture, perception pipeline, tracking, body fit, scoring service
  perception/  camera capture (Media Foundation), BlazePose on OpenVINO
  posekit/     exercise schema, compiler and view planning
  scoring/     matcher, grading, coverage gate, hold/repetition runner
  kinematics/  forward/inverse kinematics, anatomy and joint limits
  geometry/    camera and floor calibration, filters
  app/         Qt Quick UI: visitor screens, games, Pose Studio, admin area
  core/ data/ platform/
library/       the built-in exercises (*.exercise.json) and courses
config/        built-in default configuration and kiosk provisioning description
scripts/       development run, installer build, kiosk lock-down (Windows)
tests/         pytest suite
```

## Requirements

- Windows 11, Python 3.13 (python.org build)
- Intel Core Ultra (NPU) recommended. The engine falls back to the GPU or the CPU when no NPU is found.
- A USB camera. Nothing is hard-coded: cameras are enumerated and the setup is calibrated in the admin area.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-runtime.txt
.\.venv\Scripts\python.exe -m pip install pytest scipy
```

The pose networks are **not included** in this repository. The engine expects the BlazePose GHUM 3D models,
converted to OpenVINO IR, in `models/ov/`: `blazepose_detector` and `blazepose_{lite,full,heavy}_landmarks`
(`.xml` and `.bin`). The original models are published by Google MediaPipe under the Apache 2.0 license.

## Running

```powershell
# simulator: the user interface with synthetic visitors, no camera and no models needed
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\run_dev.ps1 -Mode app -Sim duel

# full system in a window (camera and models required); development data goes to .\var
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\run_dev.ps1
```

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Tests that need the NPU, a camera, the pose models or local recordings skip themselves when those are missing.
A few tests are tied to the original development setup: they check that machine's CPU core count and monitor,
need a project `.venv`, or read documents and research scripts that are not part of this repository. Expect
them to fail on other machines.

## Author

Sahaj Sinha.

Copyright (c) 2026 Sahaj Sinha. All rights not expressly granted by the [license](LICENSE) are reserved.

## Experiments

`research/bench/` holds the evaluation harness (E1–E6 in `experiments/`, plus the body-scale, NPU and stability benches), and `research/results/` holds the result files of the final run (`final_4f5ab85`) behind the tables of the paper. Per-trial raw files larger than 3 MB are omitted; they can be regenerated with the harness. Run scripts from the repository root with the project installed.
