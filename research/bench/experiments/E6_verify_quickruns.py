"""E6 adversarial verification, part 4: re-run the original ``--quick`` modes and compare with the saved quick outputs.

Runs ``E6_wall.py --quick`` and ``E6_quiz.py --quick`` unchanged, but with their output folder redirected to
``research/results/experiments/E6/verify/quick_rerun/`` (so the original ``wall_main_quick`` / ``quiz_kiosk_quick`` folders
the README cites are not overwritten), times them, and compares the new raw outputs with the saved ones.

Run: ``python research/bench/experiments/E6_verify_quickruns.py``.
"""
from __future__ import annotations

import E6_common as C  # noqa: I001 - first

import csv
import sys
import time

import numpy as np

ORIG = C.RESULTS_DIR
C.RESULTS_DIR = ORIG / "verify" / "quick_rerun"  # E6_wall / E6_quiz read C.RESULTS_DIR at call time

import E6_quiz  # noqa: E402
import E6_wall  # noqa: E402


def _rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = []
    t = time.time()
    sys.argv = ["E6_wall.py", "--quick"]
    E6_wall.main()
    t_wall = time.time() - t
    a, b = _rows(ORIG / "wall_main_quick" / "trials.csv"), _rows(C.RESULTS_DIR / "wall_main_quick" / "trials.csv")
    same = sum(1 for x, y in zip(a, b) if x == y)
    out.append(f"E6_wall.py --quick: {t_wall:.0f} s; {same} of {len(a)} saved trials identical in every field "
               f"(new run has {len(b)} trials).")
    t = time.time()
    sys.argv = ["E6_quiz.py", "--quick"]
    E6_quiz.main()
    t_quiz = time.time() - t
    d0 = np.load(ORIG / "quiz_kiosk_quick" / "outcomes.npz")
    d1 = np.load(C.RESULTS_DIR / "quiz_kiosk_quick" / "outcomes.npz")
    # equal_nan: the measure matrices carry NaN on their diagonal (a pose is not its own rival)
    eq = {k: bool(np.array_equal(d0[k], d1[k], equal_nan=d0[k].dtype.kind == "f")) for k in d0.files}
    out.append(f"E6_quiz.py --quick: {t_quiz:.0f} s; arrays identical to the saved quick run: {eq}.")
    (C.RESULTS_DIR / "quick_rerun.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
