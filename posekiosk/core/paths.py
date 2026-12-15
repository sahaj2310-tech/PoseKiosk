"""Where the kiosk reads and writes files (docs/ARCHITECTURE.md sections 12 and 14).

There are exactly two roots.

* The **project root** holds what ships with the software and is never written at run time: ``library\\`` (built-in
  exercises and courses), ``config\\default.json`` (built-in defaults) and ``models\\`` (downloaded networks).
* The **data root** holds everything the kiosk writes: user configuration, database, logs, the compiled-model cache,
  admin-authored exercises, recordings and exports. It defaults to ``<project>\\var``; the environment variable
  ``POSEKIOSK_DATA_DIR`` or an explicit argument overrides it (the explicit argument wins). A relative override is taken
  relative to the project root, not to the current directory, because a supervised process cannot rely on its
  working directory. Nothing is written outside the data root.

Typical use at process start::

    paths = Paths.resolve(args.data_dir)      # or get_paths() for the environment / default
    set_paths(paths)                          # optional: make it the process-wide default
    configure_logging("engine", paths.log_dir)
    config = load_config(paths)

Accessors under the data root create the directory they return (or the parent of the file they return) on demand and
never raise: when a directory cannot be created the problem is logged once and the path is returned anyway, so the
caller's own error handling decides how to degrade. Accessors for built-in locations create nothing.

The module also holds the helpers every writer of a small state file needs on an unattended Windows machine:
:func:`atomic_write_text` / :func:`atomic_write_bytes` (a power cut never leaves a torn file),
:func:`read_bytes_retry` (a virus scanner holding a file for a moment is waited out) and
:func:`interprocess_lock` (two processes do not interleave a read-modify-write).
"""
from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import IO

#: Environment variable that overrides the data root.
ENV_DATA_DIR = "POSEKIOSK_DATA_DIR"
#: Name of the default data root inside the project root.
DATA_DIR_NAME = "var"
#: The directory that contains ``posekiosk\\``, ``config\\``, ``library\\`` and ``models\\``.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

_log = logging.getLogger(__name__)
_reported: set[str] = set()
_reported_lock = threading.Lock()


def resolve_data_root(
    data_dir: str | os.PathLike[str] | None = None,
    *,
    project_root: str | os.PathLike[str] | None = None,
    environ: Mapping[str, str] | None = None,
) -> Path:
    """Decide where runtime data lives, without touching the file system.

    Precedence: ``data_dir`` argument, then ``POSEKIOSK_DATA_DIR`` in ``environ`` (default: the process environment),
    then ``<project root>\\var``. Blank values are ignored; surrounding quotes are removed; ``~`` and environment
    variables are expanded; a relative path is relative to the project root.
    """
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    chosen = _clean(os.fspath(data_dir)) if data_dir is not None else ""
    if not chosen:
        env = os.environ if environ is None else environ
        chosen = _clean(env.get(ENV_DATA_DIR) or "")
    if not chosen:
        return root / DATA_DIR_NAME
    path = Path(os.path.expandvars(os.path.expanduser(chosen)))
    if not path.is_absolute():
        path = root / path
    return Path(os.path.normpath(path))


@dataclass(frozen=True, slots=True)
class Paths:
    """Typed access to every location the kiosk uses. Immutable; cheap to pass around and to compare."""

    project_root: Path  #: read-only software root
    data_root: Path  #: the single writable root

    @classmethod
    def resolve(
        cls,
        data_dir: str | os.PathLike[str] | None = None,
        *,
        project_root: str | os.PathLike[str] | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> Paths:
        """Build the locations for this process (see :func:`resolve_data_root` for the precedence rules)."""
        root = Path(project_root) if project_root is not None else PROJECT_ROOT
        return cls(root, resolve_data_root(data_dir, project_root=root, environ=environ))

    # ------------------------------------------------------------------ built-in, read-only (never created here)
    @property
    def default_config_file(self) -> Path:
        """``config\\default.json``: the documented built-in defaults."""
        return self.project_root / "config" / "default.json"

    @property
    def builtin_library_dir(self) -> Path:
        """``library\\``: exercises and courses that ship with the software."""
        return self.project_root / "library"

    @property
    def models_dir(self) -> Path:
        """``models\\``: downloaded pose and detection networks (read-only at run time)."""
        return self.project_root / "models"

    # ------------------------------------------------------------------ data root (created on demand)
    @property
    def data_dir(self) -> Path:
        """The data root itself."""
        return _ensure_dir(self.data_root)

    @property
    def config_file(self) -> Path:
        """``config.json``: user overrides of the configuration (only values that differ from the defaults)."""
        return self.data_file("config.json")

    @property
    def database_file(self) -> Path:
        """``posekiosk.sqlite``: sessions, attempts, performance samples, surveys. Never images."""
        return self.data_file("posekiosk.sqlite")

    @property
    def log_dir(self) -> Path:
        """``log\\``: one rotating log per process plus the supervisor health log."""
        return self.data_subdir("log")

    @property
    def model_cache_dir(self) -> Path:
        """``cache\\openvino\\``: compiled-model blobs; pass it to OpenVINO as ``CACHE_DIR``. Safe to delete."""
        return self.data_subdir("cache", "openvino")

    @property
    def user_library_dir(self) -> Path:
        """``library\\`` under the data root: exercises and courses authored by an administrator."""
        return self.data_subdir("library")

    @property
    def recordings_dir(self) -> Path:
        """``recordings\\``: message-stream recordings made by an administrator for a test session."""
        return self.data_subdir("recordings")

    @property
    def exports_dir(self) -> Path:
        """``exports\\``: CSV exports and KPI reports."""
        return self.data_subdir("exports")

    @property
    def state_dir(self) -> Path:
        """``state\\``: small machine-written state that must survive a restart (lock-out counters and the like)."""
        return self.data_subdir("state")

    @property
    def admin_lock_file(self) -> Path:
        """``state\\admin_lock.json``: failed admin PIN attempts and the current lock-out."""
        return self.data_file("state", "admin_lock.json")

    def data_subdir(self, *parts: str) -> Path:
        """A directory below the data root, created if missing: ``paths.data_subdir("cache", "openvino", key)``.

        Every part must be a single plain name; anything that could leave the data root raises ``ValueError``.
        """
        return _ensure_dir(self._below_data_root(parts))

    def data_file(self, *parts: str) -> Path:
        """A file path below the data root; its parent directory is created if missing, the file itself is not."""
        path = self._below_data_root(parts)
        _ensure_dir(path.parent)
        return path

    def describe(self) -> dict[str, str]:
        """Every location as text, for the start-up log and the diagnostics page. Creates nothing."""
        root = self.data_root
        return {
            "project_root": str(self.project_root),
            "default_config_file": str(self.default_config_file),
            "builtin_library_dir": str(self.builtin_library_dir),
            "models_dir": str(self.models_dir),
            "data_root": str(root),
            "config_file": str(root / "config.json"),
            "database_file": str(root / "posekiosk.sqlite"),
            "log_dir": str(root / "log"),
            "model_cache_dir": str(root / "cache" / "openvino"),
            "user_library_dir": str(root / "library"),
            "recordings_dir": str(root / "recordings"),
            "exports_dir": str(root / "exports"),
            "state_dir": str(root / "state"),
            "admin_lock_file": str(root / "state" / "admin_lock.json"),
        }

    def _below_data_root(self, parts: tuple[str, ...]) -> Path:
        if not parts:
            raise ValueError("at least one path part is required")
        for part in parts:
            if not isinstance(part, str) or part in ("", ".", "..") or any(ch in part for ch in "/\\:\x00"):
                raise ValueError(f"not a plain file or directory name: {part!r}")
        return self.data_root.joinpath(*parts)


# ----------------------------------------------------------------------------------------------- process-wide default
_default_lock = threading.Lock()
_default_paths: Paths | None = None


def get_paths() -> Paths:
    """The locations of this process: what :func:`set_paths` installed, else resolved from the environment once."""
    global _default_paths
    with _default_lock:
        if _default_paths is None:
            _default_paths = Paths.resolve()
        return _default_paths


def set_paths(paths: Paths | None) -> None:
    """Install the process-wide locations (``None`` forgets them, so the next :func:`get_paths` resolves afresh)."""
    global _default_paths
    with _default_lock:
        _default_paths = paths


# ----------------------------------------------------------------------------------------------------- file helpers
def ensure_dir(path: str | os.PathLike[str]) -> Path:
    """Create ``path`` (and parents) if missing and return it. Never raises: a failure is logged once per path."""
    return _ensure_dir(Path(path))


def read_bytes_retry(path: str | os.PathLike[str], attempts: int = 7) -> bytes:
    """Read a whole file, waiting out a program that holds it for a moment (virus scanner, another writer).

    A missing file raises ``FileNotFoundError`` at once. Any other ``OSError`` is retried after 10, 20, 40 ... ms
    and raised only after the last attempt (about 0.6 s in all with the default).
    """
    source = Path(path)
    delay = 0.01
    for attempt in range(max(attempts, 1)):
        try:
            return source.read_bytes()
        except FileNotFoundError:
            raise
        except OSError:
            if attempt >= attempts - 1:
                raise
            time.sleep(delay)
            delay *= 2.0
    raise AssertionError("unreachable")  # pragma: no cover


def atomic_write_bytes(path: str | os.PathLike[str], data: bytes) -> None:
    """Replace ``path`` with ``data`` so that a reader sees either the old file or the new one, never a torn one.

    The bytes go to a temporary file in the same directory, are flushed to the device, and the temporary file is
    then renamed over the target. A crash or power cut at any moment leaves the previous file intact. Raises
    ``OSError`` when the write is impossible; the target is untouched in that case.
    """
    target = Path(path)
    temporary = target.with_name(f"{target.name}.{os.getpid()}-{threading.get_ident()}.tmp")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(temporary, "wb") as handle:
            handle.write(data)
            handle.flush()
            try:
                os.fsync(handle.fileno())
            except OSError:  # not every file system can flush; the rename below is still atomic
                pass
        _replace(temporary, target)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def atomic_write_text(path: str | os.PathLike[str], text: str, encoding: str = "utf-8") -> None:
    """Text variant of :func:`atomic_write_bytes` (newlines are written exactly as given)."""
    atomic_write_bytes(path, text.encode(encoding))


@contextmanager
def interprocess_lock(path: str | os.PathLike[str], timeout_s: float = 2.0) -> Iterator[bool]:
    """Serialise a read-modify-write of ``path`` across processes: ``with interprocess_lock(file) as held: ...``.

    The lock is an operating-system lock on the companion file ``<path>.lock`` (which is left in place, empty), so
    it disappears with the process that holds it - there is no stale lock to clean up after a crash. The lock is
    advisory: it only excludes code that takes it too. The block always runs: ``held`` is False when the lock could
    not be obtained within ``timeout_s`` (or the lock file cannot be opened), and the caller proceeds unprotected
    rather than not at all. Not re-entrant: do not nest it for the same path.
    """
    handle = None
    held = False
    try:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        handle = open(target.with_name(target.name + ".lock"), "a+b")
        deadline = time.monotonic() + max(0.0, timeout_s)
        while True:
            try:
                _lock_handle(handle, True)
                held = True
                break
            except OSError:
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.005)
    except OSError:
        pass
    try:
        yield held
    finally:
        if handle is not None:
            try:
                if held:
                    _lock_handle(handle, False)
            except OSError:
                pass
            finally:
                handle.close()


# ------------------------------------------------------------------------------------------------------------ private
def _clean(text: str) -> str:
    return text.strip().strip("\"'").strip()


def _ensure_dir(path: Path) -> Path:
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        key = str(path)
        with _reported_lock:
            first_time = key not in _reported
            _reported.add(key)
        if first_time:
            _log.error("cannot create directory %s: %s", path, exc)
    return path


def _lock_handle(handle: IO[bytes], lock: bool) -> None:
    """Take (without waiting) or release the lock on the first byte of an open lock file; OSError if it is taken."""
    if os.name == "nt":
        import msvcrt

        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK if lock else msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(handle.fileno(), (fcntl.LOCK_EX | fcntl.LOCK_NB) if lock else fcntl.LOCK_UN)


def _replace(source: Path, target: Path, attempts: int = 6) -> None:
    """``os.replace`` that waits out a reader which holds the target open for a moment (virus scanner, editor)."""
    delay = 0.01
    for attempt in range(attempts):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(delay)
            delay *= 2.0


__all__ = [
    "ENV_DATA_DIR", "DATA_DIR_NAME", "PROJECT_ROOT", "Paths", "resolve_data_root", "get_paths", "set_paths",
    "ensure_dir", "read_bytes_retry", "atomic_write_bytes", "atomic_write_text", "interprocess_lock",
]
