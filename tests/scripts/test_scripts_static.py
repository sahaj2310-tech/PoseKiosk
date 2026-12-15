"""Static and dry-run checks of the handover scripts in ``scripts/`` (R6 section 12, docs/ARCHITECTURE.md 13.5).

Standard library only. Windows only (the scripts drive Windows PowerShell 5.1).

What is verified:

* every ``.ps1`` / ``.psm1`` parses with ``[System.Management.Automation.Language.Parser]::ParseFile`` in a
  Windows PowerShell child process, and is ASCII or carries a UTF-8 BOM (PowerShell 5.1 reads BOM-less files in the
  ANSI code page);
* a default invocation of ``kiosk_apply.ps1`` is a dry run that changes nothing: the registry values of every HKLM
  target, the full ``powercfg`` output, the POSEKIOSK scheduled tasks, the local accounts, the Defender scan preferences,
  the journal and the desktop undo launcher are snapshotted before and after;
* ``-Apply`` without the typed confirmation, and Tier 3 without ``-RehearsedRecovery``, are refused without changes;
* the journal engine restores exactly, including "value / key did not exist", and the undo is idempotent - exercised
  only on the throw-away key ``HKCU\\Software\\POSEKIOSK-Test`` (deleted again afterwards);
* every action in ``config/kiosk_provisioning.json`` has an undo, bilingual descriptions and evidence flags, the
  tiers contain what R6 / the task prescribe, and a configuration that targets Smart App Control is rejected;
* no script or configuration disables Smart App Control, Defender real-time protection or BitLocker;
* ``requirements-runtime.txt`` lists only allow-listed, pinned packages (pinned to the development venv);
* ``run_kiosk.ps1``, ``run_dev.ps1``, ``deploy_env.ps1`` dry runs and ``kiosk_status.ps1`` JSON work.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
CONFIG = ROOT / "config" / "kiosk_provisioning.json"
REQUIREMENTS = ROOT / "requirements-runtime.txt"
TEST_KEY = r"Software\POSEKIOSK-Test"
POWERSHELL = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"

ALLOWED_PACKAGES = {"numpy", "openvino", "pyside6-essentials", "pyside6-addons", "shiboken6", "comtypes"}
FORBIDDEN_PACKAGES = {"opencv-python", "opencv-contrib-python", "scipy", "psutil", "pillow", "numba", "llvmlite",
                      "mediapipe", "onnxruntime", "onnx", "nncf", "openvino-telemetry", "pyside6", "pyside6-webengine",
                      "pyside6-pdf", "matplotlib", "torch", "tensorflow"}
SCAN_SCHEDULING_PREFS = {"DisableCpuThrottleOnIdleScans", "ScanAvgCPULoadFactor", "EnableLowCpuPriority",
                         "ScanParameters", "ScanScheduleDay", "ScanScheduleQuickScanTime", "ScanScheduleTime",
                         "DisableCatchupQuickScan", "DisableCatchupFullScan", "ScanOnlyIfIdleEnabled"}
STATUSES = {"applied", "not applied", "differs", "deferred", "unknown", "manual step pending", "not present"}

if sys.platform == "win32":
    import winreg
else:  # pragma: no cover
    winreg = None  # type: ignore[assignment]


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name.lower())


def run_ps_file(script: Path, *args: str, timeout: float = 300) -> subprocess.CompletedProcess[str]:
    cmd = [str(POWERSHELL), "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(script), *args]
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
                          cwd=str(ROOT))


def run_ps_command(command: str, timeout: float = 300) -> subprocess.CompletedProcess[str]:
    cmd = [str(POWERSHELL), "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", command]
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
                          cwd=str(ROOT))


def load_config() -> dict:
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def script_files() -> list[Path]:
    return sorted(list(SCRIPTS.glob("*.ps1")) + list(SCRIPTS.glob("*.psm1")))


# ------------------------------------------------------------------------------------------------- registry helpers
def _hive(name: str):
    return {"HKLM": winreg.HKEY_LOCAL_MACHINE, "HKCU": winreg.HKEY_CURRENT_USER}[name]


def read_value(hive: str, path: str, name: str):
    """(exists, type, data) of a registry value, 64-bit view; ('nokey', None, None) when the key is absent."""
    try:
        with winreg.OpenKey(_hive(hive), path, 0, winreg.KEY_READ | winreg.KEY_WOW64_64KEY) as key:
            try:
                data, typ = winreg.QueryValueEx(key, name)
                return (True, typ, data)
            except FileNotFoundError:
                return (False, None, None)
    except FileNotFoundError:
        return ("nokey", None, None)
    except PermissionError:
        return ("denied", None, None)


def key_exists(hive: str, path: str) -> bool:
    try:
        with winreg.OpenKey(_hive(hive), path, 0, winreg.KEY_READ | winreg.KEY_WOW64_64KEY):
            return True
    except FileNotFoundError:
        return False


def delete_tree(hive: str, path: str) -> None:
    """Delete a key and its subkeys (only ever called for HKCU\\Software\\POSEKIOSK-Test)."""
    assert hive == "HKCU" and path.startswith(TEST_KEY), "refusing to delete anything but the test key"
    try:
        with winreg.OpenKey(_hive(hive), path, 0, winreg.KEY_ALL_ACCESS | winreg.KEY_WOW64_64KEY) as key:
            while True:
                try:
                    sub = winreg.EnumKey(key, 0)
                except OSError:
                    break
                delete_tree(hive, path + "\\" + sub)
        winreg.DeleteKeyEx(_hive(hive), path, winreg.KEY_WOW64_64KEY, 0)
    except FileNotFoundError:
        pass


def registry_targets(config: dict) -> list[tuple[str, str, str]]:
    out = []
    for action in config["actions"]:
        if action["kind"] in ("registry", "manual"):
            for item in list(action["items"]) + list(action.get("snapshot", [])):
                if item["hive"] == "HKLM":
                    out.append(("HKLM", item["path"], item["name"]))
    out.append(("HKLM", r"SYSTEM\CurrentControlSet\Control\Power", "HibernateEnabled"))
    out.append(("HKLM", r"SYSTEM\CurrentControlSet\Control\Power", "HibernateEnabledDefault"))
    return out


SNAPSHOT_PS = r"""
$ErrorActionPreference = 'Continue'
$o = [ordered]@{}
$o.powercfg_query = (& powercfg.exe /query | Out-String)
$o.powercfg_qh = (& powercfg.exe /qh SCHEME_CURRENT | Out-String)
$o.active_scheme = (& powercfg.exe /getactivescheme | Out-String)
$o.tasks = @(try { Get-ScheduledTask -TaskPath '\POSEKIOSK\' -ErrorAction Stop | ForEach-Object { $_.TaskName + '|' + $_.State } } catch { @() })
$o.users = @(Get-LocalUser | ForEach-Object { $_.Name + '|' + $_.Enabled })
try { $mp = Get-MpPreference -ErrorAction Stop; $o.mp = [ordered]@{}; foreach ($n in 'DisableCpuThrottleOnIdleScans','ScanAvgCPULoadFactor','EnableLowCpuPriority','ScanParameters','ScanScheduleDay','ScanScheduleQuickScanTime','DisableCatchupQuickScan','DisableCatchupFullScan','DisableRealtimeMonitoring') { $o.mp[$n] = [string]$mp.$n } } catch { $o.mp = 'unreadable' }
$o.desktop_undo = Test-Path -LiteralPath (Join-Path ([Environment]::GetFolderPath('Desktop')) 'POSEKIOSK kiosk undo.cmd')
$j = 'C:\ProgramData\POSEKIOSK-Provisioning\journal.json'
$o.journal = if (Test-Path -LiteralPath $j) { (Get-Item -LiteralPath $j).LastWriteTimeUtc.ToString('o') } else { 'absent' }
$o.provisioning_dir = Test-Path -LiteralPath 'C:\ProgramData\POSEKIOSK-Provisioning'
$o.posekiosk_root = Test-Path -LiteralPath 'C:\POSEKIOSK'
$o | ConvertTo-Json -Depth 4 -Compress
"""


def system_snapshot(config: dict) -> dict:
    proc = run_ps_command(SNAPSHOT_PS)
    assert proc.returncode == 0, proc.stderr
    snap = json.loads(proc.stdout.strip().splitlines()[-1])
    snap["registry"] = {f"{h}\\{p}\\{n}": repr(read_value(h, p, n)) for h, p, n in registry_targets(config)}
    return snap


def make_config(actions: list[dict], phrase: str = "APPLY TEST ON {computer}", undo: str = "UNDO TEST ON {computer}") -> dict:
    base = load_config()
    cfg = {k: v for k, v in base.items() if k != "actions"}
    cfg["confirmation"] = {"apply": phrase, "undo": undo}
    cfg["actions"] = actions
    return cfg


def hkcu_action(action_id: str, items: list[dict]) -> dict:
    return {
        "id": action_id, "tier": 1, "risk": "low", "verified": True,
        "evidence": "unit test of the journal engine on HKCU\\Software\\POSEKIOSK-Test",
        "description": {"ko": "테스트 동작", "en": "test action"},
        "apply": "write test values", "read": "read test values", "undo": "journal restore",
        "kind": "registry", "items": items,
    }


@unittest.skipUnless(sys.platform == "win32" and POWERSHELL.exists(), "Windows PowerShell 5.1 required")
class ScriptsStaticTest(unittest.TestCase):
    maxDiff = None

    # ------------------------------------------------------------------------------------------------- parsing
    def test_every_script_parses(self):
        files = script_files()
        expected = {"kiosk_apply.ps1", "kiosk_undo.ps1", "kiosk_status.ps1", "kiosk_common.psm1", "run_kiosk.ps1",
                    "run_dev.ps1", "deploy_env.ps1", "offline_trust_test.ps1"}
        self.assertTrue(expected <= {f.name for f in files}, files)
        listing = ";".join("'" + str(f).replace("'", "''") + "'" for f in files)
        command = (
            "$r = [ordered]@{}; foreach ($f in @(" + listing + ")) { $t = $null; $e = $null; "
            "[void][System.Management.Automation.Language.Parser]::ParseFile($f, [ref]$t, [ref]$e); "
            "$r[$f] = @($e | ForEach-Object { '{0}: {1}' -f $_.Extent.StartLineNumber, $_.Message }) }; "
            "$r | ConvertTo-Json -Depth 3 -Compress"
        )
        proc = run_ps_command(command)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        result = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(set(result), {str(f) for f in files})
        errors = {k: v for k, v in result.items() if v}
        self.assertEqual(errors, {}, "PowerShell parse errors")

    def test_scripts_are_ascii_or_utf8_with_bom(self):
        for f in script_files():
            raw = f.read_bytes()
            if raw.startswith(b"\xef\xbb\xbf"):
                raw[3:].decode("utf-8")
                continue
            try:
                raw.decode("ascii")
            except UnicodeDecodeError as exc:
                self.fail(f"{f.name}: non-ASCII without a UTF-8 BOM (PowerShell 5.1 would misread it): {exc}")

    def test_no_wmic_and_no_pipeline_chain_operators(self):
        for f in script_files():
            text = f.read_text(encoding="utf-8-sig")
            code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
            self.assertNotRegex(code, r"(?i)\bwmic(\.exe)?\b", f.name)
            self.assertNotRegex(code, r"(?m)^[^'\"#]*\s&&\s", f.name)

    # ------------------------------------------------------------------------------------------------- dry run
    def test_default_apply_is_a_dry_run_that_changes_nothing(self):
        config = load_config()
        before = system_snapshot(config)
        proc = run_ps_file(SCRIPTS / "kiosk_apply.ps1", "-Lang", "en")
        after = system_snapshot(config)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("DRY RUN", proc.stdout)
        self.assertIn("Nothing was changed", proc.stdout)
        for action in config["actions"]:
            if action["tier"] == 1 and not action.get("optional"):
                self.assertIn(action["id"], proc.stdout)
        self.assertEqual(before, after, "a default kiosk_apply.ps1 run changed system state")

    def test_apply_without_confirmation_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "cfg.json"
            journal = Path(tmp) / "journal.json"
            item = {"hive": "HKCU", "path": TEST_KEY + r"\Refused", "name": "V", "type": "DWORD", "value": 1}
            cfg.write_text(json.dumps(make_config([hkcu_action("refused_action", [item])])), encoding="utf-8")
            try:
                proc = run_ps_file(SCRIPTS / "kiosk_apply.ps1", "-ConfigPath", str(cfg), "-JournalPath", str(journal),
                                   "-InstallRoot", str(ROOT), "-Apply", "-ConfirmationText", "yes", "-Lang", "en")
                self.assertEqual(proc.returncode, 5, proc.stdout + proc.stderr)
                self.assertIn("does not match", proc.stdout)
                self.assertFalse(key_exists("HKCU", TEST_KEY + r"\Refused"))
                self.assertFalse(journal.exists())
            finally:
                delete_tree("HKCU", TEST_KEY)

    def test_tier3_apply_needs_rehearsal_switch(self):
        proc = run_ps_file(SCRIPTS / "kiosk_apply.ps1", "-Tier", "3", "-Apply", "-ConfirmationText", "x",
                           "-JournalPath", str(Path(tempfile.gettempdir()) / "posekiosk-never-written.json"))
        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
        self.assertIn("RehearsedRecovery", proc.stdout)

    def test_protected_targets_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            for item in (
                {"hive": "HKLM", "path": r"SYSTEM\CurrentControlSet\Control\CI\Policy", "name": "VerifiedAndReputablePolicyState", "type": "DWORD", "value": 0},
                {"hive": "HKLM", "path": r"SOFTWARE\Policies\Microsoft\Windows Defender\Real-Time Protection", "name": "DisableRealtimeMonitoring", "type": "DWORD", "value": 1},
                {"hive": "HKLM", "path": r"SOFTWARE\Policies\Microsoft\FVE", "name": "X", "type": "DWORD", "value": 1},
            ):
                cfg = Path(tmp) / "bad.json"
                cfg.write_text(json.dumps(make_config([hkcu_action("bad_action", [item])])), encoding="utf-8")
                proc = run_ps_file(SCRIPTS / "kiosk_apply.ps1", "-ConfigPath", str(cfg), "-Lang", "en")
                self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
                self.assertIn("protected", proc.stdout)
            mp = hkcu_action("bad_mp", [{"name": "DisableRealtimeMonitoring", "value": True}])
            mp["kind"] = "mppreference"
            cfg = Path(tmp) / "bad_mp.json"
            cfg.write_text(json.dumps(make_config([mp])), encoding="utf-8")
            proc = run_ps_file(SCRIPTS / "kiosk_apply.ps1", "-ConfigPath", str(cfg), "-Lang", "en")
            self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)

    def test_escape_hatches_can_never_be_written(self):
        winlogon = r"SOFTWARE\Microsoft\Windows NT\CurrentVersion\Winlogon"
        with tempfile.TemporaryDirectory() as tmp:
            for item in (
                {"hive": "HKLM", "path": winlogon, "name": "IgnoreShiftOverride", "type": "SZ", "value": "1"},
                {"hive": "HKLM", "path": winlogon, "name": "Userinit", "type": "SZ", "value": "x.exe"},
                {"hive": "HKLM", "path": winlogon, "name": "Shell", "type": "SZ", "value": "x.exe"},
                {"hive": "HKLM", "path": r"SOFTWARE\Microsoft\Windows\CurrentVersion\Policies\System", "name": "Shell", "type": "SZ", "value": "x.exe"},
                {"hive": "KIOSK", "path": r"Software\Microsoft\Windows\CurrentVersion\Policies\Explorer", "name": "NoLogoff", "type": "DWORD", "value": 1},
            ):
                with self.subTest(name=item["name"], path=item["path"]):
                    cfg = Path(tmp) / "bad.json"
                    cfg.write_text(json.dumps(make_config([hkcu_action("bad_action", [item])])), encoding="utf-8")
                    proc = run_ps_file(SCRIPTS / "kiosk_apply.ps1", "-ConfigPath", str(cfg), "-Lang", "en")
                    self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
                    self.assertIn("protected", proc.stdout)
            # a manual action may READ Smart App Control's state, but never snapshot it (undo would write it back)
            manual = load_config()
            sac = next(a for a in manual["actions"] if a["id"] == "smart_app_control_off")
            bad = json.loads(json.dumps(sac))
            bad["snapshot"] = [dict(bad["items"][0])]
            cfg = Path(tmp) / "bad_manual.json"
            cfg.write_text(json.dumps(make_config([bad])), encoding="utf-8")
            proc = run_ps_file(SCRIPTS / "kiosk_apply.ps1", "-ConfigPath", str(cfg), "-Lang", "en")
            self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
            self.assertIn("protected", proc.stdout)

    def test_corrupt_journal_falls_back_to_bak(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "cfg.json"
            journal = Path(tmp) / "journal.json"
            item = {"hive": "HKCU", "path": TEST_KEY + r"\Never", "name": "V", "type": "DWORD", "value": 1}
            cfg.write_text(json.dumps(make_config([hkcu_action("recovered", [item])])), encoding="utf-8")
            entry = {"seq": 1, "time": "2026-11-14T00:00:00", "run_id": "x", "action": "recovered", "tier": 1,
                     "kind": "registry", "state": "applied", "note": "", "undone_time": None, "user": "x",
                     "target": {"hive": "HKCU", "sid": None, "path": TEST_KEY + r"\Never", "name": "V", "created_keys": []},
                     "before": {"exists": False, "key_existed": False, "kind": None, "data": None},
                     "after": {"exists": True, "kind": "DWord", "data": 1}}
            (Path(tmp) / "journal.json.bak").write_text(json.dumps({"schema": 1, "entries": [entry]}), encoding="utf-8")
            journal.write_bytes(b"\x00" * 64)  # what a power cut can leave behind a rename
            proc = run_ps_file(SCRIPTS / "kiosk_undo.ps1", "-ConfigPath", str(cfg), "-JournalPath", str(journal))
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertIn("1 to restore", proc.stdout)
            self.assertEqual(journal.read_bytes(), b"\x00" * 64, "a dry run must not rewrite the journal")
            (Path(tmp) / "journal.json.bak").write_text("{broken", encoding="utf-8")
            proc = run_ps_file(SCRIPTS / "kiosk_undo.ps1", "-ConfigPath", str(cfg), "-JournalPath", str(journal))
            self.assertNotEqual(proc.returncode, 0, proc.stdout)
            self.assertIn("unreadable", proc.stdout + proc.stderr)
        self.assertFalse(key_exists("HKCU", TEST_KEY + r"\Never"))

    def test_launcher_file_is_written_in_the_oem_code_page_or_refused(self):
        import ctypes
        oem = f"cp{ctypes.windll.kernel32.GetOEMCP()}"
        computer = os.environ["COMPUTERNAME"]
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "cfg.json"
            journal = Path(tmp) / "journal.json"
            target = Path(tmp) / "한글 폴더" / "undo.cmd"
            target.parent.mkdir()
            content = ["@echo off", r'"C:\키오스크\run.cmd"']
            action = hkcu_action("oem_file", [{"path": str(target), "content": content}])
            action["kind"] = "file"
            cfg.write_text(json.dumps(make_config([action])), encoding="utf-8")
            proc = run_ps_file(SCRIPTS / "kiosk_apply.ps1", "-ConfigPath", str(cfg), "-JournalPath", str(journal),
                               "-InstallRoot", str(ROOT), "-Apply", "-ConfirmationText", f"APPLY TEST ON {computer}", "-Lang", "en")
            try:
                expected = ("\r\n".join(content) + "\r\n").encode(oem)
            except UnicodeEncodeError:
                expected = None
            if expected is None:
                self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
                self.assertIn("OEM code page", proc.stdout)
                self.assertFalse(target.exists(), "an unrepresentable path must never be written as '?'")
            else:
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertEqual(target.read_bytes(), expected)
                proc = run_ps_file(SCRIPTS / "kiosk_undo.ps1", "-ConfigPath", str(cfg), "-JournalPath", str(journal),
                                   "-Apply", "-ConfirmationText", f"UNDO TEST ON {computer}")
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertFalse(target.exists())

    def test_powercfg_reader_is_shape_checked(self):
        module = str(SCRIPTS / "kiosk_common.psm1").replace("'", "''")
        command = (
            f"Import-Module '{module}' -Force -DisableNameChecking; "
            "$a = Read-PosekioskPowerSetting SUB_VIDEO VIDEOIDLE; "
            "$b = Read-PosekioskPowerSetting SUB_VIDEO 00000000-0000-0000-0000-000000000001; "
            "$q = (& powercfg.exe /qh SCHEME_CURRENT SUB_VIDEO VIDEOIDLE | Out-String); "
            "[pscustomobject]@{ a = $a.Exists; ac = $a.Ac; b = $b.Exists; raw = $q } | ConvertTo-Json -Compress"
        )
        proc = run_ps_command(command)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        r = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertTrue(r["a"])
        self.assertFalse(r["b"])
        hexes = re.findall(r":\s*0x([0-9a-fA-F]+)\s*$", r["raw"], re.M)
        self.assertEqual(r["ac"], int(hexes[-2], 16), "the AC index is the second-to-last index line")

    # ------------------------------------------------------------------------------------------- journal round trip
    def test_journal_apply_undo_roundtrip_on_throwaway_hkcu_key(self):
        computer = os.environ["COMPUTERNAME"]
        delete_tree("HKCU", TEST_KEY)
        try:
            with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, TEST_KEY + r"\Existing", 0,
                                    winreg.KEY_ALL_ACCESS | winreg.KEY_WOW64_64KEY) as key:
                winreg.SetValueEx(key, "Keep", 0, winreg.REG_SZ, "old")
                winreg.SetValueEx(key, "Other", 0, winreg.REG_DWORD, 5)
            items = [
                {"hive": "HKCU", "path": TEST_KEY + r"\Existing", "name": "Keep", "type": "SZ", "value": "new"},
                {"hive": "HKCU", "path": TEST_KEY + r"\Existing", "name": "Other", "type": "DWORD", "value": 6},
                {"hive": "HKCU", "path": TEST_KEY + r"\Existing", "name": "Exp", "type": "EXPAND_SZ", "value": r"%TEMP%\posekiosk"},
                {"hive": "HKCU", "path": TEST_KEY + r"\New\Deep", "name": "Big", "type": "DWORD", "value": 4294967295},
            ]
            with tempfile.TemporaryDirectory() as tmp:
                cfg = Path(tmp) / "cfg.json"
                journal = Path(tmp) / "journal.json"
                new_file = Path(tmp) / "new.cmd"
                old_file = Path(tmp) / "old.cmd"
                old_file.write_bytes(b"previous\r\n")
                file_action = hkcu_action("roundtrip_file", [
                    {"path": str(new_file), "content": ["@echo off", "rem {computer}"]},
                    {"path": str(old_file), "content": ["replaced"]},
                ])
                file_action["kind"] = "file"
                cfg.write_text(json.dumps(make_config([hkcu_action("roundtrip", items), file_action])), encoding="utf-8")
                common = ["-ConfigPath", str(cfg), "-JournalPath", str(journal), "-InstallRoot", str(ROOT), "-Lang", "en"]

                proc = run_ps_file(SCRIPTS / "kiosk_apply.ps1", *common, "-Apply", "-ConfirmationText", f"APPLY TEST ON {computer}")
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertEqual(read_value("HKCU", TEST_KEY + r"\Existing", "Keep"), (True, winreg.REG_SZ, "new"))
                self.assertEqual(read_value("HKCU", TEST_KEY + r"\Existing", "Other"), (True, winreg.REG_DWORD, 6))
                self.assertEqual(read_value("HKCU", TEST_KEY + r"\Existing", "Exp"), (True, winreg.REG_EXPAND_SZ, r"%TEMP%\posekiosk"))
                self.assertEqual(read_value("HKCU", TEST_KEY + r"\New\Deep", "Big"), (True, winreg.REG_DWORD, 4294967295))
                self.assertEqual(new_file.read_bytes(), f"@echo off\r\nrem {computer}\r\n".encode("ascii"))
                self.assertEqual(old_file.read_bytes(), b"replaced\r\n")
                data = json.loads(journal.read_text(encoding="utf-8"))
                self.assertEqual(len([e for e in data["entries"] if e["kind"] == "file"]), 2)
                entries = [e for e in data["entries"] if e["kind"] == "registry"]
                self.assertEqual(len(entries), 4)
                self.assertTrue(all(e["state"] == "applied" for e in entries))
                by_name = {e["target"]["name"]: e for e in entries}
                self.assertEqual(by_name["Keep"]["before"], {"exists": True, "key_existed": True, "kind": "String", "data": "old"})
                self.assertEqual(by_name["Other"]["before"]["data"], 5)
                self.assertFalse(by_name["Exp"]["before"]["exists"])
                self.assertFalse(by_name["Big"]["before"]["exists"])
                self.assertEqual(by_name["Big"]["target"]["created_keys"], [TEST_KEY + r"\New", TEST_KEY + r"\New\Deep"])

                # idempotent apply: nothing differs, nothing new journaled
                proc = run_ps_file(SCRIPTS / "kiosk_apply.ps1", *common, "-Apply", "-ConfirmationText", f"APPLY TEST ON {computer}")
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertEqual(len(json.loads(journal.read_text(encoding="utf-8"))["entries"]), 6)

                # undo dry run changes nothing
                proc = run_ps_file(SCRIPTS / "kiosk_undo.ps1", "-ConfigPath", str(cfg), "-JournalPath", str(journal))
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertIn("Dry run", proc.stdout)
                self.assertEqual(read_value("HKCU", TEST_KEY + r"\Existing", "Keep"), (True, winreg.REG_SZ, "new"))

                # wrong confirmation: refused
                proc = run_ps_file(SCRIPTS / "kiosk_undo.ps1", "-ConfigPath", str(cfg), "-JournalPath", str(journal),
                                   "-Apply", "-ConfirmationText", "no")
                self.assertEqual(proc.returncode, 5, proc.stdout + proc.stderr)

                proc = run_ps_file(SCRIPTS / "kiosk_undo.ps1", "-ConfigPath", str(cfg), "-JournalPath", str(journal),
                                   "-Apply", "-ConfirmationText", f"UNDO TEST ON {computer}")
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertEqual(read_value("HKCU", TEST_KEY + r"\Existing", "Keep"), (True, winreg.REG_SZ, "old"))
                self.assertEqual(read_value("HKCU", TEST_KEY + r"\Existing", "Other"), (True, winreg.REG_DWORD, 5))
                self.assertEqual(read_value("HKCU", TEST_KEY + r"\Existing", "Exp"), (False, None, None))
                self.assertFalse(key_exists("HKCU", TEST_KEY + r"\New"), "keys created by apply must be removed")
                self.assertFalse(new_file.exists(), "a file that did not exist must be deleted again")
                self.assertEqual(old_file.read_bytes(), b"previous\r\n")
                self.assertTrue(all(e["state"] == "undone" for e in json.loads(journal.read_text(encoding="utf-8"))["entries"]))

                # idempotent undo
                proc = run_ps_file(SCRIPTS / "kiosk_undo.ps1", "-ConfigPath", str(cfg), "-JournalPath", str(journal),
                                   "-Apply", "-ConfirmationText", f"UNDO TEST ON {computer}")
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertIn("Nothing to undo", proc.stdout)
                self.assertEqual(read_value("HKCU", TEST_KEY + r"\Existing", "Keep"), (True, winreg.REG_SZ, "old"))
        finally:
            delete_tree("HKCU", TEST_KEY)
        self.assertFalse(key_exists("HKCU", TEST_KEY))

    # ------------------------------------------------------------------------------------------------- config
    def test_every_action_has_undo_bilingual_text_and_evidence(self):
        config = load_config()
        ids = [a["id"] for a in config["actions"]]
        self.assertEqual(len(ids), len(set(ids)), "duplicate ids")
        hangul = re.compile(r"[\uac00-\ud7a3]")
        for a in config["actions"]:
            with self.subTest(action=a["id"]):
                self.assertRegex(a["id"], r"^[a-z0-9_]+$")
                self.assertIn(a["tier"], (1, 2, 3))
                self.assertIn(a["risk"], ("low", "medium", "high"))
                self.assertRegex(a["description"]["ko"], hangul, "Korean description required")
                self.assertRegex(a["description"]["en"], r"[A-Za-z]{3}", "English description required")
                for field in ("apply", "read", "undo", "evidence"):
                    self.assertTrue(str(a.get(field, "")).strip(), f"'{field}' missing")
                self.assertIsInstance(a["verified"], bool)
                self.assertRegex(a["evidence"], r"\[(P|M|S|I|U)", "evidence must carry R6 tags")
                if not a["verified"]:
                    self.assertTrue(re.search(r"\[(I|U)", a["evidence"]), "unverified actions must say what is unverified")
                self.assertTrue(a["items"], "no items")
                if a["tier"] == 3:
                    self.assertTrue(a.get("rehearse_first"), "tier 3 must be rehearse-first")
                if a["kind"] == "manual":
                    for f in ("steps", "undo_steps"):
                        self.assertRegex(" ".join(a[f]["ko"]), hangul)
                        self.assertTrue(a[f]["en"])
                if a["kind"] == "registry":
                    for it in a["items"]:
                        self.assertIn(it["hive"], ("HKLM", "KIOSK"), "production actions never target the admin's HKCU")
                        self.assertIn(it["type"], ("DWORD", "QWORD", "SZ", "EXPAND_SZ", "MULTI_SZ", "BINARY"))
                        self.assertIn("value", it)
                if a["kind"] == "mppreference":
                    self.assertTrue({it["name"] for it in a["items"]} <= SCAN_SCHEDULING_PREFS)

    def test_tier_contents_follow_the_plan(self):
        tiers = {a["id"]: a["tier"] for a in load_config()["actions"]}
        expected = {
            1: ["power_timeouts", "power_buttons_lid_wake", "power_usb_suspend", "windows_update_schedule",
                "windows_update_notifications_off", "maintenance_window", "defender_scan_schedule",
                "kiosk_notifications_off", "kiosk_tips_off", "kiosk_accessibility_hotkeys", "wer_localdumps",
                "escape_hatch_undo_shortcut"],
            2: ["kiosk_account", "autologon_sysinternals", "kiosk_supervisor_task", "nightly_restart_task", "korean_speech"],
            3: ["kiosk_custom_shell", "kiosk_strict_interruptions"],
        }
        for tier, names in expected.items():
            for n in names:
                self.assertEqual(tiers.get(n), tier, n)
        config = load_config()
        task = next(a for a in config["actions"] if a["id"] == "kiosk_supervisor_task")
        self.assertIn("run_kiosk.ps1", task["apply"])
        shell = next(a for a in config["actions"] if a["id"] == "kiosk_custom_shell")
        self.assertEqual(shell["items"][0]["hive"], "KIOSK", "the custom shell is per-user only")
        autologon = next(a for a in config["actions"] if a["id"] == "autologon_sysinternals")
        self.assertEqual(autologon["kind"], "manual", "Autologon is never downloaded or run by the script")
        # Owner decision (PROJECT_CONTEXT 7.8): Smart App Control off at handover, by the operator, verified only.
        sac = next(a for a in config["actions"] if a["id"] == "smart_app_control_off")
        self.assertEqual((sac["tier"], sac["kind"]), (2, "manual"))
        self.assertFalse(sac.get("snapshot"), "the scripts never write Smart App Control state, not even on undo")
        self.assertEqual([(i["path"], i["name"], i["value"]) for i in sac["items"]],
                         [(r"SYSTEM\CurrentControlSet\Control\CI\Policy", "VerifiedAndReputablePolicyState", "0")])
        self.assertNotIn("bootstatuspolicy", json.dumps(config).lower(), "IgnoreAllFailures would remove the WinRE escape")

    # ------------------------------------------------------------------------------------------------- never touch
    def test_nothing_disables_smart_app_control_defender_or_bitlocker(self):
        write_verb = r"(Set-ItemProperty|New-ItemProperty|Remove-ItemProperty|reg(\.exe)?['\"]?\s+(add|delete)|\.SetValue\(|Write-PosekioskRegValue)"
        patterns = [
            r"(?i)DisableRealtimeMonitoring\s*\$?true|Set-MpPreference[^\n]*-DisableRealtimeMonitoring",
            r"(?i)DisableAntiSpyware|DisableAntiVirus|DisableBehaviorMonitoring|DisableIOAVProtection|DisableOnAccessProtection",
            r"(?i)" + write_verb + r"[^\n]*(VerifiedAndReputable|\\CI\\Policy)",
            r"(?i)manage-bde|Disable-BitLocker|Suspend-BitLocker|Clear-BitLockerAutoUnlock",
            r"(?i)citool(\.exe)?[^\n]*(-rp\b|--remove-policy|-up\b|--update-policy)",
            r"(?i)Set-MpPreference[^\n]*-(MAPSReporting|SubmitSamplesConsent|DisableBlockAtFirstSeen|ExclusionPath|ExclusionProcess)",
        ]
        files = script_files() + [CONFIG]
        for f in files:
            text = f.read_text(encoding="utf-8-sig")
            for pat in patterns:
                self.assertIsNone(re.search(pat, text), f"{f.name} matches forbidden pattern {pat}")
            for line in text.splitlines():
                if "Set-MpPreference" in line:
                    for flag in re.findall(r"-(Disable\w+)", line):
                        self.assertIn(flag, {"DisableCpuThrottleOnIdleScans", "DisableCatchupQuickScan", "DisableCatchupFullScan"},
                                      f"{f.name}: {line.strip()}")

    # ------------------------------------------------------------------------------------------------- requirements
    def test_requirements_runtime_contains_only_allow_listed_pinned_packages(self):
        pins = {}
        for raw in REQUIREMENTS.read_text(encoding="utf-8").splitlines():
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            m = re.fullmatch(r"([A-Za-z0-9][A-Za-z0-9._-]*)==([A-Za-z0-9.+!-]+)", line)
            self.assertIsNotNone(m, f"not pinned with ==: {raw!r}")
            pins[_norm(m.group(1))] = m.group(2)
        self.assertTrue(set(pins) <= ALLOWED_PACKAGES, set(pins) - ALLOWED_PACKAGES)
        self.assertFalse(set(pins) & FORBIDDEN_PACKAGES)
        self.assertTrue({"numpy", "openvino", "pyside6-essentials", "comtypes"} <= set(pins))
        self.assertEqual({_norm(p) for p in load_config()["deploy"]["allowed_packages"]}, ALLOWED_PACKAGES)
        site = ROOT / ".venv" / "Lib" / "site-packages"
        if site.is_dir():
            installed = {}
            for d in site.glob("*.dist-info"):
                m = re.fullmatch(r"(.+?)-([^-]+)\.dist-info", d.name)
                if m:
                    installed[_norm(m.group(1))] = m.group(2)
            for name, version in pins.items():
                self.assertEqual(installed.get(name), version, f"{name} is not pinned to the dev venv version")

    # ------------------------------------------------------------------------------------------------- other scripts
    def test_run_and_deploy_scripts_dry_runs(self):
        posekiosk_root_before = Path(r"C:\POSEKIOSK").exists()
        proc = run_ps_file(SCRIPTS / "run_kiosk.ps1", "-DryRun")
        self.assertIn(proc.returncode, (0, 21), proc.stdout + proc.stderr)
        self.assertIn("posekiosk.supervisor", proc.stdout)
        self.assertIn("POSEKIOSK_DATA_DIR", proc.stdout)
        self.assertIn("DRY RUN", proc.stdout)

        proc = run_ps_file(SCRIPTS / "run_dev.ps1", "-Mode", "direct", "-DryRun")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("-m posekiosk.engine", proc.stdout)
        self.assertRegex(proc.stdout, r"-m posekiosk\.app --preview")
        proc = run_ps_file(SCRIPTS / "run_dev.ps1", "-DryRun")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

        proc = run_ps_file(SCRIPTS / "deploy_env.ps1", "-Target", r"C:\POSEKIOSK-dry-run-test")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("DRY RUN", proc.stdout)
        self.assertFalse(Path(r"C:\POSEKIOSK-dry-run-test").exists())
        self.assertEqual(Path(r"C:\POSEKIOSK").exists(), posekiosk_root_before)

        proc = run_ps_file(SCRIPTS / "offline_trust_test.ps1")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("-Phase Record", proc.stdout)

    def test_kiosk_status_reports_every_action_as_json(self):
        config = load_config()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "status.json"
            proc = run_ps_file(SCRIPTS / "kiosk_status.ps1", "-OutFile", str(out), "-Json")
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            report = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual([a["id"] for a in report["actions"]], [a["id"] for a in config["actions"]])
        for a in report["actions"]:
            self.assertIn(a["status"], STATUSES, a)
        for key in ("smart_app_control", "code_integrity", "unexpected_shutdowns", "cameras", "displays",
                    "pending_reboot", "preflight", "journal"):
            self.assertIn(key, report)
        self.assertIn(report["code_integrity"]["days"], (7,))


if __name__ == "__main__":
    unittest.main()
