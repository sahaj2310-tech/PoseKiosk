PoseKiosk - offline installer (English)
AI 인체 골격 추정 인터랙티브 교육 디바이스
====================================================================================================

Version
  package     : @@ZIPNAME@@ (built @@BUILD_DATE@@)
  git commit  : @@COMMIT@@ (@@COMMIT_DATE@@)
@@OVERLAY@@
  Python      : CPython @@PYTHON@@ 64-bit (official python.org installer, included)
  OpenVINO    : @@OPENVINO@@     PySide6 (Qt): @@PYSIDE6@@     NumPy: @@NUMPY@@
  details     : VERSION.txt; file integrity: MANIFEST.sha256

This package installs the POSEKIOSK program and its runtime on kiosk PCs of the same configuration, without internet.
(Korean instructions, the primary version: README_INSTALL.ko.txt)


1. Requirements
----------------------------------------------------------------------------------------------------
  - A PC of the same configuration: GMKtec K17 (Intel Core Ultra 5 226V, Arc 130V GPU, Intel AI Boost NPU, 16 GB),
    Windows 11 Pro 24H2 or later (build 26100+), 64-bit.
  - An administrator account (one "Yes" in the Windows prompt).
  - At least 5 GB free on C: (10 GB recommended).
  - No internet needed: Python, the package wheels and the AI models are all included.
  - Graphics / NPU drivers ideally as on the original PC (the Intel drivers Windows Update installs).
  - Camera and the 79-inch portrait display are not needed for the installation (set up afterwards).


2. Installing
----------------------------------------------------------------------------------------------------
  1) Copy the zip to the kiosk PC, preferably with a USB stick.
     If it came through a web browser or e-mail: right-click the zip > Properties > tick "Unblock" > OK.
  2) "Extract All" to a local folder (for example C:\Temp\@@ZIPBASE@@). Do not run it from inside the zip or from a
     network drive.
  3) Double-click INSTALL.cmd in the extracted folder and answer "Yes" in the Windows prompt.
  4) The installation takes about 5-10 minutes and ends with the self-check result and the next steps. Press a key
     to close the window.
  5) To upgrade later, run INSTALL.cmd of the newer package. The kiosk data (C:\ProgramData\POSEKIOSK) is kept.

  Logs: C:\ProgramData\POSEKIOSK-Install\logs\install_<time>.log and selfcheck_<time>.json


3. What the installer does
----------------------------------------------------------------------------------------------------
  1) Pre-flight: elevation, 64-bit Windows, free space, SHA-256 of the whole package (MANIFEST.sha256), removes the
     Mark-of-the-Web from the package files, checks that no POSEKIOSK process is running.
  2) Python: uses an existing all-users python.org Python 3.13 signed by the Python Software Foundation; otherwise it
     checks the signature of the bundled python-@@PYTHON@@-amd64.exe and installs it silently for all users
     (C:\Program Files\Python313; no PATH change, no file associations, no py launcher).
  3) Upgrade: the previous program folders are moved aside and deleted once the new version is in place.
  4) Runs scripts\deploy_env.ps1 offline: a fresh C:\POSEKIOSK\.venv; the six pinned packages (numpy, openvino,
     PySide6-Essentials, PySide6-Addons, shiboken6, comtypes); removal of GPL-only / unused Qt parts (with a manifest);
     OpenVINO telemetry opt-out; program copy (posekiosk, config, library, models\ov, scripts, docs); licence texts and
     THIRD_PARTY_NOTICES.txt; signature report (C:\POSEKIOSK\deploy\). The previous .venv is renamed .venv.old-<time>;
     only the newest of those is kept (for rollback).
  5) Copies VERSION.txt, these instructions and installer\ (selfcheck.py, uninstall.ps1, UNINSTALL.cmd) to C:\POSEKIOSK.
  6) Shortcuts (desktop of the installing administrator + Start menu folder "POSEKIOSK"):
       - POSEKIOSK 실행 (Run POSEKIOSK)     runs the application: full screen as at the kiosk sign-in; stop it with the admin PIN
       - POSEKIOSK 키오스크 (창 모드)   kiosk in a window (camera, data C:\ProgramData\POSEKIOSK) - for setup and calibration
       - POSEKIOSK 시뮬레이터           simulator, no camera (own per-user data in %LOCALAPPDATA%\POSEKIOSK\simulator)
       - (Start menu only) POSEKIOSK 자가 진단 (self-check)
  7) Self-check (no camera): Python and package imports, model SHA-256, OpenVINO devices (CPU/GPU/NPU), engine
     start-up self-test (models compiled and self-tested on the NPU and GPU, inference on a synthetic frame), the
     configuration file, the supervisor plan, one app frame rendered with the simulator. PASS / WARN / FAIL.


4. What it does NOT do
----------------------------------------------------------------------------------------------------
  - No kiosk lock-down (kiosk account, auto-logon, shell, policies): that is done by a person at handover
    (section 5 below, docs\HANDOVER.md section 5).
  - No protected vault (C:\POSEKIOSK-Vault) and no vault task.
  - Does not change Smart App Control, Defender, BitLocker or Windows settings.
  - Does not connect to the internet or upload anything.
  - No camera calibration, play zone or admin PIN (done in the admin area on first start).
  - Never deletes or changes C:\ProgramData\POSEKIOSK (settings, calibration, exercises, records, logs).


5. Next steps after installing (docs\HANDOVER.md)
----------------------------------------------------------------------------------------------------
  1) Give the administrator account a password: Settings > Accounts > Sign-in options > Password.
     (It is the escape hatch of the lock-down - Shift at sign-in. Tier 2 is refused without it.)
  2) Status (elevated PowerShell):
       powershell -NoProfile -ExecutionPolicy Bypass -File C:\POSEKIOSK\scripts\kiosk_status.ps1
  3) Connect the camera and display; use "POSEKIOSK 키오스크 (창 모드)" to set up the camera, calibration and play zone
     (guide section 3).
  4) Kiosk lock-down. Easiest: double-click C:\POSEKIOSK\scripts\POSEKIOSK_Kiosk_Lockdown.cmd > "Yes" (read
     POSEKIOSK_Kiosk_Lockdown_README.txt next to it and set the administrator password of 1) first; it shows the plan,
     asks, then applies). By hand, exactly in the order of guide section 5.3 (elevated PowerShell; always start the scripts with
     "powershell -NoProfile -ExecutionPolicy Bypass -File", Windows refuses a bare .ps1 path by default):
       powershell -NoProfile -ExecutionPolicy Bypass -File C:\POSEKIOSK\scripts\kiosk_apply.ps1 -Tier 2
            (dry run, changes nothing)
       powershell -NoProfile -ExecutionPolicy Bypass -File C:\POSEKIOSK\scripts\kiosk_apply.ps1 -Tier 2 -Apply
            (type the confirmation sentence; kiosk password 12+ chars)
     sign in once as kiosk and out -> the same command again -> Autologon (manual) -> Smart App Control off
     (section 6) -> restart -> check the Shift escape hatch -> offline start test (5.5). Tier 3 only after rehearsing
     the recovery.
  5) Protected vault if wanted (guide 5.7):
       powershell -NoProfile -ExecutionPolicy Bypass -File C:\POSEKIOSK\scripts\vault_setup.ps1
  Undo (dry run first, then with -Apply):
       powershell -NoProfile -ExecutionPolicy Bypass -File C:\POSEKIOSK\scripts\kiosk_undo.ps1


6. Smart App Control
----------------------------------------------------------------------------------------------------
  - Owner decision (2026-11-14): no code signing; Smart App Control is switched off at handover, by a person in the
    Windows Security app (the scripts only read the state; guide 5.4):
      Start > "Windows Security" > App & browser control > Smart App Control settings > Off.
    Treat it as permanent: switching it back on is not guaranteed.
  - The installation itself works with Smart App Control on: Python, OpenVINO and Qt are signed. About 20 unsigned
    NumPy files are admitted by cloud reputation, so on a PC with Smart App Control on, install and self-check while
    online. Blocked offline, the self-check "imports" FAILs with WinError 4551.
  - Signature report: C:\POSEKIOSK\deploy\unsigned_binaries.txt


7. Troubleshooting
----------------------------------------------------------------------------------------------------
  - No Windows prompt / nothing happens: right-click INSTALL.cmd > Run as administrator.
  - "Missing installer\install.ps1": started from inside the zip. Extract everything to a local folder first.
  - "package damaged": the copy is corrupt. Copy the zip again and extract it again.
  - "POSEKIOSK is running": stop the kiosk with the admin PIN or sign the kiosk user out, then run again.
  - "Python did not end up installed for all users": the same Python version is already installed for this user only.
    Remove "Python 3.13.x (64-bit)" in Settings > Apps > Installed apps and run INSTALL.cmd again.
  - deploy_env.ps1 failed: read the "FAILED:" line in the log. The previous files are in C:\POSEKIOSK\.old-app-<time> and
    C:\POSEKIOSK\.venv.old-<time>. Fix the cause and run INSTALL.cmd again.
  - Self-check openvino_devices WARN (no NPU or GPU): check the Intel Arc graphics and "Intel(R) AI Boost" (neural
    processor) drivers in Device Manager. The engine keeps working on GPU / CPU.
  - Self-check engine_selftest WARN: the NPU failed its self-test and the GPU is used. Match the driver versions of the
    original PC. On FAIL send the traceback from selfcheck_<time>.json to the developer.
  - Self-check app_smoke FAIL: likely a graphics driver problem; re-run "POSEKIOSK 자가 진단" from the Start menu.
  - Run only the self-check again: Start menu > POSEKIOSK > POSEKIOSK 자가 진단 (self-check).
  - Problems in operation: docs\HANDOVER.md section 7 (Troubleshooting), logs in C:\ProgramData\POSEKIOSK\log\.
  - Never enable an OpenVINO GPU model cache (it silently corrupts models with this driver). The program caches NPU /
    CPU models only, under C:\ProgramData\POSEKIOSK.


8. Uninstalling
----------------------------------------------------------------------------------------------------
  Double-click UNINSTALL.cmd (in this package or in C:\POSEKIOSK\installer\) -> "Yes".
  Removes C:\POSEKIOSK and the shortcuts. The kiosk data C:\ProgramData\POSEKIOSK is deleted only if you choose D (and type
  the confirmation sentence). If the kiosk lock-down is applied, undo it first with kiosk_undo.ps1 -Apply.
  Python 3.13 stays installed (remove it in Settings > Apps if wanted).


9. Package contents
----------------------------------------------------------------------------------------------------
  INSTALL.cmd / UNINSTALL.cmd     install / uninstall (one administrator prompt)
  README_INSTALL.ko.txt / .en.txt these instructions
  VERSION.txt / MANIFEST.sha256   version and commit / SHA-256 of every file
  installer\                      install.ps1, uninstall.ps1, selfcheck.py
  app\                            the program (git commit @@COMMIT_SHORT@@) + models\ov (AI models, MODEL_MANIFEST.json)
  python\                         python.org Python @@PYTHON@@ installer (PSF-signed)
  wheelhouse\                     the six pinned packages (cp313, win_amd64)
  licence_texts\                  LGPL-3.0, GPL-3.0, LGPL-2.1 (gnu.org)
