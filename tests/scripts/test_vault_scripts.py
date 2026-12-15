"""Checks of the protected-vault scripts and the morning launcher (scripts/vault_sync.ps1, vault_setup.ps1,
admin_setup.ps1; owner decisions 2026-11-15, scripts/README.md section 10).

Standard library only; Windows only. Nothing here needs elevation and nothing touches C:\\POSEKIOSK-Vault, the scheduled
tasks or Windows settings: every vault is a temporary folder, ``-Apply`` of vault_setup / admin_setup is only ever run
to see it refused when the test process is not elevated.

What is verified:

* the three scripts parse, carry a UTF-8 BOM (they contain Korean), and vault_sync.ps1 has no deletion flag in its
  code (no /PURGE, /MIR, /MOV, --prune, gc, reflog expire) and removes nothing but dated retention folders and its own
  temporary list file;
* dry runs write nothing; a vault inside the project is refused;
* a full round trip on a throw-away repository: every branch and tag mirrored, untracked files copied, exclusions
  respected, a live WAL database snapshotted consistently; then a deleted branch, a hard reset, an emptied and a
  deleted file and a new database row - the vault keeps the branch, the old commit (reflog), the deleted file and the
  previous file content (superseded), and adds a second database snapshot; git fsck is clean;
* retention removes only dated folders older than the limit and always keeps the 7 newest;
* a held lock makes a second run exit 16 without doing anything;
* vault_setup.ps1 / admin_setup.ps1 dry runs, -Status, -Undo and the refusal of -Apply without elevation; the
  Windows Update action skipped by the launcher exists in the provisioning configuration.
"""
from __future__ import annotations

import ctypes
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
VAULT_SYNC = SCRIPTS / "vault_sync.ps1"
VAULT_SETUP = SCRIPTS / "vault_setup.ps1"
ADMIN_SETUP = SCRIPTS / "admin_setup.ps1"
CONFIG = ROOT / "config" / "kiosk_provisioning.json"
POWERSHELL = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
GIT = shutil.which("git")


def run_ps(script: Path, *args: str, timeout: float = 600) -> subprocess.CompletedProcess[str]:
    cmd = [str(POWERSHELL), "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(script), *args]
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
                          stdin=subprocess.DEVNULL)


def git(*args: str, cwd: Path | None = None) -> str:
    env = dict(os.environ, GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL="NUL")
    proc = subprocess.run([GIT, "-c", "user.name=test", "-c", "user.email=test@example.invalid", "-c", "core.autocrlf=false",
                           "-c", "init.defaultBranch=main", *args],
                          cwd=str(cwd) if cwd else None, capture_output=True, text=True, encoding="utf-8", env=env)
    if proc.returncode != 0:
        raise AssertionError(f"git {' '.join(args)}: {proc.stderr}")
    return proc.stdout


def refs(git_dir_args: list[str], cwd: Path | None = None) -> dict[str, str]:
    out = git(*git_dir_args, "for-each-ref", "--format=%(objectname) %(refname)", cwd=cwd)
    return {line.split(" ", 1)[1]: line.split(" ", 1)[0] for line in out.splitlines() if line.strip()}


def is_elevated() -> bool:
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:  # pragma: no cover
        return False


def code_tokens(script: Path) -> str:
    """The script without comments (PowerShell tokenizer), so documentation may name what the code must not do."""
    command = (
        "$t = [System.Management.Automation.PSParser]::Tokenize([System.IO.File]::ReadAllText('"
        + str(script).replace("'", "''") + "'), [ref]$null); "
        "($t | Where-Object { $_.Type -ne 'Comment' } | ForEach-Object { $_.Content }) -join \"`n\""
    )
    proc = subprocess.run([str(POWERSHELL), "-NoProfile", "-NonInteractive", "-Command", command], capture_output=True,
                          text=True, encoding="utf-8", errors="replace", timeout=120)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


@unittest.skipUnless(sys.platform == "win32" and POWERSHELL.exists(), "Windows PowerShell 5.1 required")
class VaultScriptsStaticTest(unittest.TestCase):
    maxDiff = None

    def test_scripts_exist_parse_and_have_a_bom(self):
        for script in (VAULT_SYNC, VAULT_SETUP, ADMIN_SETUP):
            with self.subTest(script=script.name):
                raw = script.read_bytes()
                self.assertTrue(raw.startswith(b"\xef\xbb\xbf"), "Korean text needs a UTF-8 BOM for PowerShell 5.1")
                raw[3:].decode("utf-8")
                path = str(script).replace("'", "''")
                proc = subprocess.run([str(POWERSHELL), "-NoProfile", "-NonInteractive", "-Command",
                                       f"$e = $null; [void][System.Management.Automation.Language.Parser]::ParseFile('{path}', [ref]$null, [ref]$e); @($e).Count"],
                                      capture_output=True, text=True, timeout=120)
                self.assertEqual(proc.stdout.strip().splitlines()[-1], "0", proc.stdout + proc.stderr)

    def test_vault_sync_code_never_deletes_project_data(self):
        code = code_tokens(VAULT_SYNC)
        tokens = {line.strip().lower() for line in code.splitlines() if line.strip()}
        # robocopy deletion switches and git commands / options that delete refs or objects, as separate arguments
        forbidden = {"/purge", "/mir", "/mov", "/move", "--prune", "--prune-tags", "--mirror", "prune", "gc", "repack",
                     "expire", "update-ref", "--force"}
        self.assertEqual(tokens & forbidden, set(), "vault_sync.ps1 passes a deleting switch or git command")
        for pattern in (r"(?i)/(PURGE|MIR|MOVE?)\b", r"(?i)(?<![\w-])--prune\b", r"(?i)reflog\s+(expire|delete)"):
            self.assertIsNone(re.search(pattern, code), f"vault_sync.ps1 code matches forbidden pattern {pattern}")
        # the only deletions: dated retention folders and the script's own temporary robocopy list
        removes = [line for line in code.splitlines() if line.strip() == "Remove-Item"]
        self.assertEqual(len(removes), 2, "Remove-Item appears exactly twice (retention, temporary list)")
        text = VAULT_SYNC.read_text(encoding="utf-8-sig")
        for needle in ("+refs/heads/*:refs/heads/*", "+refs/tags/*:refs/tags/*", "--no-prune",
                       "'core.logAllRefUpdates' = 'always'", "'gc.reflogExpire' = 'never'",
                       "'gc.reflogExpireUnreachable' = 'never'", "'gc.pruneExpire' = 'never'"):
            self.assertIn(needle, text)
        for name in (".git", ".venv", "__pycache__", r".claude\worktrees", r"research\tmp", r"var\sim"):
            self.assertIn(name, text)

    def test_vault_setup_judges_icacls_by_its_failure_count(self):
        # icacls /C can exit 0 while "Failed processing N files" (measured 2026-11-15)
        text = VAULT_SETUP.read_text(encoding="utf-8-sig")
        self.assertEqual(text.count("if ($r.ExitCode -ne 0 -or $r.Failed -gt 0)"), 2)
        self.assertIn("'/inheritance:r', '/grant:r'", text)
        self.assertIn("'/setowner', \"*$SidAdmins\"", text)
        self.assertIn("-UserId 'SYSTEM' -LogonType ServiceAccount", text)

    def test_skipped_kiosk_action_exists(self):
        config = json.loads(CONFIG.read_text(encoding="utf-8"))
        tiers = {a["id"]: a["tier"] for a in config["actions"]}
        self.assertEqual(tiers.get("windows_update_schedule"), 1)
        self.assertIn("@('windows_update_schedule')", ADMIN_SETUP.read_text(encoding="utf-8-sig"))

    # ------------------------------------------------------------------------------------------------ dry runs
    def test_dry_runs_write_nothing_and_unsafe_layouts_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            src.mkdir()
            if GIT:
                git("init", "--quiet", str(src))
            else:
                (src / ".git").mkdir()
            (src / "a.txt").write_text("a", encoding="utf-8")
            vault = Path(tmp) / "vault"
            proc = run_ps(VAULT_SYNC, "-SourceRoot", str(src), "-VaultRoot", str(vault), "-DataRoot", str(Path(tmp) / "none"))
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertIn("DRY RUN", proc.stdout)
            self.assertFalse(vault.exists(), "a dry run must not create the vault")

            # Every run names a missing data root: otherwise the real C:\ProgramData\POSEKIOSK of an installed kiosk on the
            # test PC would be read (and its database copied into the temporary vault), changing the exit code.
            none = str(Path(tmp) / "none")
            proc = run_ps(VAULT_SYNC, "-SourceRoot", str(src), "-VaultRoot", str(src / "vault"), "-DataRoot", none, "-Apply")
            self.assertEqual(proc.returncode, 32, proc.stdout + proc.stderr)
            self.assertFalse((src / "vault").exists())
            proc = run_ps(VAULT_SYNC, "-SourceRoot", str(Path(tmp) / "missing"), "-VaultRoot", str(vault), "-DataRoot", none,
                          "-Apply")
            self.assertEqual(proc.returncode, 32, proc.stdout + proc.stderr)
            proc = run_ps(VAULT_SYNC, "-SourceRoot", str(src), "-VaultRoot", str(vault), "-DataRoot", none, "-Steps",
                          "everything")
            self.assertEqual(proc.returncode, 32, proc.stdout + proc.stderr)

            proc = run_ps(VAULT_SETUP, "-SourceRoot", str(src), "-VaultRoot", str(vault))
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertIn("Dry run", proc.stdout)
            self.assertIn(str(vault / "bin" / "vault_sync.ps1") + '" -Apply', proc.stdout,
                          "the SYSTEM task must run the protected copy in <vault>\\bin, never the project's script")
            for extra in (["-Status"], ["-Undo"], ["-Interim"]):
                proc = run_ps(VAULT_SETUP, "-SourceRoot", str(src), "-VaultRoot", str(vault), *extra)
                self.assertEqual(proc.returncode, 0, f"{extra}: {proc.stdout}{proc.stderr}")
            proc = run_ps(ADMIN_SETUP, "-SourceRoot", str(ROOT), "-VaultRoot", str(vault), "-NoPause")
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertIn("DRY RUN", proc.stdout)
            self.assertIn("-Skip windows_update_schedule", proc.stdout)
            if not is_elevated():
                proc = run_ps(VAULT_SETUP, "-SourceRoot", str(src), "-VaultRoot", str(vault), "-Apply", "-NoRunNow")
                self.assertEqual(proc.returncode, 4, proc.stdout + proc.stderr)
                proc = run_ps(ADMIN_SETUP, "-SourceRoot", str(ROOT), "-VaultRoot", str(vault), "-Apply", "-NoPause", "-NoPrompt")
                self.assertEqual(proc.returncode, 4, proc.stdout + proc.stderr)
            self.assertFalse(vault.exists(), "dry runs and refusals must not create the vault")

    # ------------------------------------------------------------------------------------------------ round trip
    @unittest.skipUnless(GIT, "git required")
    def test_round_trip_keeps_deleted_branches_files_and_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, vault = Path(tmp) / "src", Path(tmp) / "vault"
            src.mkdir()
            git("init", "--quiet", str(src))
            (src / "a.txt").write_text("alpha v1", encoding="utf-8")
            (src / "b.txt").write_text("beta", encoding="utf-8")
            (src / "한글.txt").write_text("가나다 v1", encoding="utf-8")
            git("add", "-A", cwd=src)
            git("commit", "--quiet", "-m", "one", cwd=src)
            first = git("rev-parse", "HEAD", cwd=src).strip()
            git("tag", "v1", cwd=src)
            (src / "a.txt").write_text("alpha v2", encoding="utf-8")
            git("commit", "--quiet", "-am", "two", cwd=src)
            second = git("rev-parse", "HEAD", cwd=src).strip()
            git("checkout", "--quiet", "-b", "feature", cwd=src)
            (src / "c.txt").write_text("feature only", encoding="utf-8")
            git("add", "c.txt", cwd=src)
            git("commit", "--quiet", "-m", "three", cwd=src)
            feature = git("rev-parse", "HEAD", cwd=src).strip()
            git("checkout", "--quiet", "main", cwd=src)
            (src / "u.txt").write_text("untracked work", encoding="utf-8")
            for excluded in (r"var\sim\s.txt", r"research\tmp\t.txt", r".venv\v.txt", r"pkg\__pycache__\p.pyc"):
                p = src / excluded
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("excluded", encoding="utf-8")
            (src / "var").mkdir(exist_ok=True)
            db = sqlite3.connect(str(src / "var" / "posekiosk.sqlite"))  # stays open: a live WAL database
            try:
                db.execute("PRAGMA journal_mode=WAL")
                db.execute("CREATE TABLE t (v TEXT)")
                db.execute("INSERT INTO t VALUES ('row1')")
                db.commit()
                common = ["-SourceRoot", str(src), "-VaultRoot", str(vault), "-DataRoot", str(Path(tmp) / "no-data-root"), "-Apply"]

                proc = run_ps(VAULT_SYNC, *common)
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                bare = vault / "git" / "posekiosk.git"
                self.assertEqual(refs([f"--git-dir={bare}"]), {k: v for k, v in refs([], cwd=src).items()},
                                 "every branch and tag mirrored")
                tree = vault / "files" / "working-tree"
                for name in ("a.txt", "b.txt", "u.txt", "한글.txt"):
                    self.assertTrue((tree / name).is_file(), name)
                for excluded in (r"var\sim", r"research\tmp", ".venv", r"pkg\__pycache__", ".git"):
                    self.assertFalse((tree / excluded).exists(), excluded)
                self.assertFalse((tree / "var" / "posekiosk.sqlite").exists(), "live databases go to db\\, not the file copy")
                snaps = sorted(vault.glob(r"db/*/*/project/var/posekiosk.sqlite"))
                self.assertEqual(len(snaps), 1)
                with closing(sqlite3.connect(str(snaps[0]))) as s:
                    self.assertEqual(s.execute("SELECT v FROM t").fetchall(), [("row1",)])
                self.assertFalse(Path(str(snaps[0]) + "-wal").exists(), "a snapshot is one self-contained file")
                summary = json.loads((vault / "logs" / "last_run.json").read_text(encoding="utf-8"))
                self.assertEqual(summary["exit_code"], 0)

                # what an accident looks like
                time.sleep(1.1)
                git("branch", "--quiet", "-D", "feature", cwd=src)
                git("reset", "--quiet", "--hard", first, cwd=src)
                (src / "한글.txt").write_text("", encoding="utf-8")
                (src / "b.txt").unlink()
                db.execute("INSERT INTO t VALUES ('row2')")
                db.commit()

                proc = run_ps(VAULT_SYNC, *common)
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                vrefs = refs([f"--git-dir={bare}"])
                self.assertEqual(vrefs["refs/heads/feature"], feature, "a branch deleted in the project stays in the vault")
                self.assertEqual(vrefs["refs/heads/main"], first, "forced update follows the project")
                self.assertEqual(vrefs["refs/tags/v1"], first)
                self.assertIn(second, git(f"--git-dir={bare}", "reflog", "show", "--format=%H", "refs/heads/main"),
                              "the rewritten commit stays reachable through the vault's reflog")
                git(f"--git-dir={bare}", "cat-file", "-e", second)
                self.assertTrue((tree / "b.txt").is_file(), "a file deleted in the project stays in the vault")
                self.assertEqual((tree / "한글.txt").read_text(encoding="utf-8"), "")
                kept = list(vault.glob("files/superseded/*/*/working-tree/한글.txt"))
                self.assertEqual(len(kept), 1, "the previous content of an overwritten file is kept")
                self.assertEqual(kept[0].read_text(encoding="utf-8"), "가나다 v1")
                old_a = [p.read_text(encoding="utf-8") for p in vault.glob("files/superseded/*/*/working-tree/a.txt")]
                self.assertEqual(old_a, ["alpha v2"])
                snaps = sorted(vault.glob(r"db/*/*/project/var/posekiosk.sqlite"))
                self.assertEqual(len(snaps), 2, "a changed database gets a new snapshot")
                with closing(sqlite3.connect(str(snaps[-1]))) as s:
                    self.assertEqual(s.execute("SELECT v FROM t ORDER BY v").fetchall(), [("row1",), ("row2",)])
                git(f"--git-dir={bare}", "fsck", "--full", "--strict", "--no-progress")
                config = git(f"--git-dir={bare}", "config", "--local", "--list").lower()
                for kv in ("core.logallrefupdates=always", "gc.reflogexpire=never", "gc.reflogexpireunreachable=never",
                           "gc.pruneexpire=never", "fetch.prune=false"):
                    self.assertIn(kv, config)

                # unchanged database: no third snapshot; retention keeps the 7 newest dated folders
                for day in range(1, 10):
                    (vault / "db" / f"2020-01-0{day}").mkdir(parents=True)
                proc = run_ps(VAULT_SYNC, *common[:-1], "-Steps", "db", "-Apply")
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertEqual(len(sorted(vault.glob(r"db/*/*/project/var/posekiosk.sqlite"))), 2)
                real = [p for p in (vault / "db").iterdir() if re.fullmatch(r"\d{4}-\d{2}-\d{2}", p.name) and not p.name.startswith("2020")]
                left = sorted(p.name for p in (vault / "db").iterdir() if p.name.startswith("2020"))
                keep = 7 - len(real)
                self.assertEqual(left, [f"2020-01-0{d}" for d in range(10 - keep, 10)], "only expired folders beyond the 7 newest go")
                self.assertTrue((src / "a.txt").exists() and (src / "var" / "posekiosk.sqlite").exists(), "the project is never touched")
            finally:
                db.close()

    # ------------------------------------------------------------------------------------------------ trust (review 2026-11-15)
    @unittest.skipUnless(GIT, "git required")
    def test_files_planted_in_the_vault_before_protection_are_never_used(self):
        """Until vault_setup protects it, any user can write the vault. A hook, an include.path, a commondir or an
        alternates file put there must never be run or read by the (SYSTEM) sync."""
        with tempfile.TemporaryDirectory() as tmp:
            src, vault = Path(tmp) / "src", Path(tmp) / "vault"
            src.mkdir()
            git("init", "--quiet", str(src))
            (src / "a.txt").write_text("a", encoding="utf-8")
            git("add", "-A", cwd=src)
            git("commit", "--quiet", "-m", "one", cwd=src)
            common = ["-SourceRoot", str(src), "-VaultRoot", str(vault), "-DataRoot", str(Path(tmp) / "none"), "-Steps", "git", "-Apply"]
            proc = run_ps(VAULT_SYNC, *common)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            bare, snap = vault / "git" / "posekiosk.git", vault / "git" / "snapshot.git"
            marker = Path(tmp) / "HOOK_RAN.txt"
            hook = f"#!/bin/sh\necho ran > '{marker.as_posix()}'\n"
            for hooks in (vault / "bin" / "no-hooks", bare / "hooks", snap / "hooks"):
                hooks.mkdir(parents=True, exist_ok=True)
                for name in ("reference-transaction", "post-update", "pre-receive"):
                    (hooks / name).write_text(hook, encoding="utf-8", newline="\n")
            evil = Path(tmp) / "evil.config"
            evil.write_text("[posekiosk]\n\tplanted = yes\n", encoding="utf-8")
            with open(bare / "config", "a", encoding="utf-8", newline="\n") as f:
                f.write(f"[include]\n\tpath = {evil.as_posix()}\n[core]\n\talternateRefsCommand = echo\n")
            (snap / "commondir").write_text(str(Path(tmp) / "elsewhere"), encoding="utf-8")
            (bare / "objects" / "info").mkdir(parents=True, exist_ok=True)
            (bare / "objects" / "info" / "alternates").write_text(str(Path(tmp) / "elsewhere" / "objects"), encoding="utf-8")
            git("commit", "--quiet", "--allow-empty", "-m", "two", cwd=src)

            proc = run_ps(VAULT_SYNC, *common)
            self.assertEqual(proc.returncode, 8, "planted files are reported (bit 8) and the copy still succeeds: " + proc.stdout + proc.stderr)
            self.assertFalse(marker.exists(), "a planted hook ran")
            config = (bare / "config").read_text(encoding="utf-8")
            self.assertNotIn("include", config)
            self.assertNotIn("alternateRefsCommand", config)
            self.assertIn("logAllRefUpdates = always", config)
            self.assertEqual(len(list(snap.glob("commondir.untrusted-*"))), 1)
            self.assertEqual(len(list((bare / "objects" / "info").glob("alternates.untrusted-*"))), 1)
            self.assertEqual(refs([f"--git-dir={bare}"])["refs/heads/main"], git("rev-parse", "HEAD", cwd=src).strip())
            proc = run_ps(VAULT_SYNC, *common)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertFalse(marker.exists())

    @unittest.skipUnless(GIT, "git required")
    def test_refs_moved_into_packed_refs_still_reach_the_vault(self):
        """git pack-refs (gc, maintenance) deletes loose ref files; the snapshot's stale copy must not hide the new commit."""
        with tempfile.TemporaryDirectory() as tmp:
            src, vault = Path(tmp) / "src", Path(tmp) / "vault"
            src.mkdir()
            git("init", "--quiet", str(src))
            git("commit", "--quiet", "--allow-empty", "-m", "one", cwd=src)
            git("branch", "side", cwd=src)
            common = ["-SourceRoot", str(src), "-VaultRoot", str(vault), "-DataRoot", str(Path(tmp) / "none"), "-Steps", "git", "-Apply"]
            self.assertEqual(run_ps(VAULT_SYNC, *common).returncode, 0)
            git("commit", "--quiet", "--allow-empty", "-m", "two", cwd=src)
            git("branch", "--quiet", "-f", "side", "HEAD", cwd=src)
            git("pack-refs", "--all", cwd=src)
            self.assertFalse((src / ".git" / "refs" / "heads" / "main").exists())
            proc = run_ps(VAULT_SYNC, *common)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            head = git("rev-parse", "HEAD", cwd=src).strip()
            vrefs = refs([f"--git-dir={vault / 'git' / 'posekiosk.git'}"])
            self.assertEqual(vrefs["refs/heads/main"], head)
            self.assertEqual(vrefs["refs/heads/side"], head)

    @unittest.skipUnless(GIT, "git required")
    def test_junction_roots_are_refused_and_a_missing_project_still_copies_the_data_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src, vault, data, secret = tmp / "src", tmp / "vault", tmp / "data", tmp / "secret"
            src.mkdir()
            git("init", "--quiet", str(src))
            (src / "keep.txt").write_text("v1", encoding="utf-8")
            data.mkdir()
            (data / "config.json").write_text("{}", encoding="utf-8")
            secret.mkdir()
            (secret / "secret.txt").write_text("not for the vault", encoding="utf-8")
            link = tmp / "linked-data"
            subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(secret)], check=True, capture_output=True)
            proc = run_ps(VAULT_SYNC, "-SourceRoot", str(src), "-VaultRoot", str(vault), "-DataRoot", f"{data},{link}", "-Steps", "files", "-Apply")
            self.assertEqual(proc.returncode, 8, "a junction data root is reported: " + proc.stdout + proc.stderr)
            self.assertTrue((vault / "files" / "data-root" / "data-root" / "config.json").is_file())
            self.assertEqual(list(vault.rglob("secret.txt")), [], "a junction data root was followed")

            # the project loses its .git: its files are still copied (the vault knows this project), git is reported
            shutil.rmtree(src / ".git")
            (src / "keep.txt").write_text("v2", encoding="utf-8")
            proc = run_ps(VAULT_SYNC, "-SourceRoot", str(src), "-VaultRoot", str(vault), "-DataRoot", str(data), "-Apply")
            self.assertEqual(proc.returncode & 1, 1, proc.stdout + proc.stderr)
            self.assertEqual((vault / "files" / "working-tree" / "keep.txt").read_text(encoding="utf-8"), "v2")

            # the project folder disappears: nothing in the vault changes, the data root is still copied, exit bit 32
            shutil.rmtree(src)
            (data / "new.txt").write_text("after the project vanished", encoding="utf-8")
            proc = run_ps(VAULT_SYNC, "-SourceRoot", str(src), "-VaultRoot", str(vault), "-DataRoot", str(data), "-Apply")
            self.assertEqual(proc.returncode & 32, 32, proc.stdout + proc.stderr)
            self.assertTrue((vault / "files" / "working-tree" / "keep.txt").is_file())
            self.assertTrue((vault / "files" / "data-root" / "data-root" / "new.txt").is_file())

            # a project folder that is a junction is refused too (here: pointing at the secret folder)
            junction_src = tmp / "linked-src"
            subprocess.run(["cmd", "/c", "mklink", "/J", str(junction_src), str(secret)], check=True, capture_output=True)
            proc = run_ps(VAULT_SYNC, "-SourceRoot", str(junction_src), "-VaultRoot", str(tmp / "vault2"), "-DataRoot", str(data), "-Apply")
            self.assertEqual(proc.returncode & 32, 32, proc.stdout + proc.stderr)
            self.assertEqual(list((tmp / "vault2").rglob("secret.txt")), [])

    def test_idle_wal_database_gets_no_files_created_next_to_it(self):
        """A reader that is not the writer must not leave -shm / -wal files (they would belong to SYSTEM) beside it."""
        with tempfile.TemporaryDirectory() as tmp:
            src, vault = Path(tmp) / "src", Path(tmp) / "vault"
            (src / ".git").mkdir(parents=True)
            (src / "var").mkdir()
            db_path = src / "var" / "posekiosk.sqlite"
            with closing(sqlite3.connect(str(db_path))) as db:
                db.execute("PRAGMA journal_mode=WAL")
                db.execute("CREATE TABLE t (v TEXT)")
                db.execute("INSERT INTO t VALUES ('idle')")
                db.commit()
            self.assertFalse(Path(str(db_path) + "-wal").exists())
            proc = run_ps(VAULT_SYNC, "-SourceRoot", str(src), "-VaultRoot", str(vault), "-DataRoot", str(Path(tmp) / "none"), "-Steps", "db", "-Apply")
            if "SQLite backup API via" not in proc.stdout:
                self.skipTest("no PSF-signed python.org interpreter here: the backup API path is not used")
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertEqual(sorted(p.name for p in (src / "var").iterdir()), ["posekiosk.sqlite"])
            snaps = list(vault.glob("db/*/*/project/var/posekiosk.sqlite"))
            self.assertEqual(len(snaps), 1)
            with closing(sqlite3.connect(str(snaps[0]))) as s:
                self.assertEqual(s.execute("SELECT v FROM t").fetchall(), [("idle",)])

    def test_superseded_versions_are_kept_forever_but_not_for_same_content_or_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, vault = Path(tmp) / "src", Path(tmp) / "vault"
            (src / ".git").mkdir(parents=True)
            (src / "var" / "ov_cache").mkdir(parents=True)
            (src / "var" / "ov_cache" / "blob.bin").write_bytes(b"cache")
            (src / "code.py").write_text("v1", encoding="utf-8")
            (src / "same.txt").write_text("same", encoding="utf-8")
            (src / "app.log").write_text("line1\n", encoding="utf-8")
            common = ["-SourceRoot", str(src), "-VaultRoot", str(vault), "-DataRoot", str(Path(tmp) / "none"), "-Steps", "files", "-Apply"]
            self.assertEqual(run_ps(VAULT_SYNC, *common).returncode, 0)
            self.assertFalse((vault / "files" / "working-tree" / "var" / "ov_cache").exists(), "caches are not copied")
            old = vault / "files" / "superseded" / "2020-01-01"
            old.mkdir(parents=True)
            for day in range(2, 10):
                (vault / "files" / "superseded" / f"2020-01-0{day}").mkdir()
            time.sleep(1.1)
            (src / "code.py").write_text("v2", encoding="utf-8")
            (src / "same.txt").write_text("same", encoding="utf-8")  # rewritten, identical bytes
            (src / "app.log").write_text("line1\nline2\n", encoding="utf-8")
            proc = run_ps(VAULT_SYNC, *common)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            kept = {p.name for p in vault.glob("files/superseded/*/*/working-tree/*")}
            self.assertEqual(kept, {"code.py"})
            self.assertTrue(old.exists(), "previous file versions are kept forever by default")
            self.assertEqual((vault / "files" / "working-tree" / "app.log").read_text(encoding="utf-8"), "line1\nline2\n")
            proc = run_ps(VAULT_SYNC, *common[:-1], "-SupersededKeepDays", "30", "-Apply")
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertFalse(old.exists(), "-SupersededKeepDays opts in to thinning them out")

    def test_low_disk_applies_database_retention_then_copies_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, vault = Path(tmp) / "src", Path(tmp) / "vault"
            (src / ".git").mkdir(parents=True)
            (src / "a.txt").write_text("a", encoding="utf-8")
            for day in range(1, 10):
                (vault / "db" / f"2020-01-0{day}").mkdir(parents=True)
            proc = run_ps(VAULT_SYNC, "-SourceRoot", str(src), "-VaultRoot", str(vault), "-DataRoot", str(Path(tmp) / "none"),
                          "-MinFreeGB", "100000", "-Apply")
            self.assertEqual(proc.returncode & 32, 32, proc.stdout + proc.stderr)
            self.assertFalse((vault / "files").exists(), "nothing is copied when the disk stays below the minimum")
            self.assertEqual(sorted(p.name for p in (vault / "db").iterdir()), [f"2020-01-0{d}" for d in range(3, 10)])
            summary = json.loads((vault / "logs" / "last_run.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["exit_code"] & 32, 32)

    def test_a_held_lock_means_busy_and_nothing_done(self):
        from ctypes import wintypes
        with tempfile.TemporaryDirectory() as tmp:
            src, vault = Path(tmp) / "src", Path(tmp) / "vault"
            (src / ".git").mkdir(parents=True)
            vault.mkdir()
            create = ctypes.windll.kernel32.CreateFileW
            create.restype = wintypes.HANDLE
            create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
            handle = create(str(vault / "vault_sync.lock"), 0xC0000000, 0, None, 4, 0x80, None)  # no sharing
            self.assertNotEqual(handle, wintypes.HANDLE(-1).value)
            try:
                proc = run_ps(VAULT_SYNC, "-SourceRoot", str(src), "-VaultRoot", str(vault), "-Steps", "files", "-Apply")
                self.assertEqual(proc.returncode, 16, proc.stdout + proc.stderr)
                self.assertFalse((vault / "files").exists())
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)


if __name__ == "__main__":
    unittest.main()
