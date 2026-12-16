"""Run a patent harness with the first-version or the v2 body-scale estimator (before/after comparison).

The harnesses (research/bench/experiments) and their analysis are used unchanged. This wrapper only

1. replaces the ``BodyEstimator`` class the harness imported (``E2_harness``, ``E6_wall``,
   ``E6_body_estimator_check``) by the frozen first version (``legacy_body_v1``, with the floor locator of its time,
   ``legacy_floor_v1``, as ``PersonLocator``) or the product's current one, also in
   spawned worker processes (E6's pool initialiser is wrapped), and
2. redirects the harness's output folder to ``research/results/body_scale_v2/<variant>/`` so that the committed patent
   results are never overwritten.

Usage (from the repository root)::

    python research/bench/body_scale/run_patent.py legacy E2 --no-wait
    python research/bench/body_scale/run_patent.py v2 E2 --no-wait
    python research/bench/body_scale/run_patent.py v2 E6wall --variant main --visitors 80 --arms POS --ablate-every 1
    python research/bench/body_scale/run_patent.py v2 E6check

Everything after the harness name is passed to the harness's own command line.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for _p in (str(ROOT), str(ROOT / "research" / "bench" / "patent"), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_ENV = "POSEKIOSK_BODY_ESTIMATOR_VARIANT"


def _estimator_class(variant: str):
    if variant == "legacy":
        import legacy_body_v1

        return legacy_body_v1.BodyEstimator
    if variant == "v2":
        from posekiosk.engine.body import BodyEstimator

        return BodyEstimator
    raise SystemExit(f"unknown estimator variant {variant!r} (legacy | v2)")


def _patch(variant: str) -> None:
    cls = _estimator_class(variant)
    loc_cls = None
    if variant == "legacy":  # the first version is the product of ffafbec: its estimator with its floor locator
        import legacy_floor_v1

        loc_cls = legacy_floor_v1.PersonLocator
    for name in ("E2_harness", "E6_wall", "E6_body_estimator_check", "E6_quiz"):
        mod = sys.modules.get(name)
        if mod is not None and hasattr(mod, "BodyEstimator"):
            mod.BodyEstimator = cls
        if mod is not None and loc_cls is not None and hasattr(mod, "PersonLocator"):
            mod.PersonLocator = loc_cls


def _wall_init(settings) -> None:
    """E6 wall pool initialiser: patch the estimator in this (possibly spawned) process, then run the original."""
    import E6_wall

    _patch(os.environ[_ENV])
    orig = getattr(E6_wall, "_orig_init", None) or E6_wall._init
    orig(settings)


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    variant, harness, rest = sys.argv[1], sys.argv[2], sys.argv[3:]
    _estimator_class(variant)  # validate
    os.environ[_ENV] = variant
    out = ROOT / "research" / "results" / "body_scale_v2" / variant
    out.mkdir(parents=True, exist_ok=True)
    if harness == "E2":
        import E2_harness as H

        H.RESULTS_DIR = out
        import E2_personalisation as E2

        _patch(variant)
        sys.argv = ["E2_personalisation.py", *rest]
        return int(E2.main() or 0)
    if harness == "E6wall":
        import E6_common as C6

        C6.RESULTS_DIR = out / "E6"
        C6.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        import E6_wall

        E6_wall._orig_init = E6_wall._init
        E6_wall._init = _wall_init
        _patch(variant)
        sys.argv = ["E6_wall.py", *rest]
        E6_wall.main()
        return 0
    if harness == "E6check":
        import E6_common as C6

        C6.RESULTS_DIR = out / "E6"
        C6.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        import E6_body_estimator_check as chk

        _patch(variant)
        sys.argv = ["E6_body_estimator_check.py", *rest]
        chk.main()
        return 0
    raise SystemExit(f"unknown harness {harness!r} (E2 | E6wall | E6check)")


if __name__ == "__main__":
    raise SystemExit(main())
