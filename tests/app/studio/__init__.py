"""Tests of the Pose Studio package (``posekiosk.app.studio``): the document model, direct manipulation, the compile report
and the timeline preview without Qt, and the studio screen headless (offscreen platform, software scene graph)."""
from __future__ import annotations


def drain_workers(timeout: float = 10.0) -> None:
    """Wait for the studio's background jobs (threads ``studio-*``) to end and deliver their results.

    Call it while the test still holds its ``StudioController``. A job's thread keeps the controller alive until it
    ends; if that thread dropped the last reference, the controller would be deleted on the worker thread while the
    job's queued result still waits in the GUI thread's event queue - an access violation in a later test's event
    loop (seen once in a full run). The application keeps one controller for its whole life, so this is a test
    concern only.
    """
    import threading
    import time

    from tests.app import spin

    end = time.monotonic() + timeout
    for thread in [t for t in threading.enumerate() if t.name.startswith("studio-")]:
        thread.join(max(0.0, end - time.monotonic()))
    spin(0.05)
