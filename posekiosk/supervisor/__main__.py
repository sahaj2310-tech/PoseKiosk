"""``python -m posekiosk.supervisor``: run the kiosk (see :mod:`posekiosk.supervisor.supervisor` and ``--help``)."""
from __future__ import annotations

from .supervisor import main

if __name__ == "__main__":
    raise SystemExit(main())
