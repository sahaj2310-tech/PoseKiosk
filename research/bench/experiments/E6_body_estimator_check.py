"""Evidence for finding F1 of the E6 record: the product's body-scale estimator on noise-free and noisy synthetic data.

A person of default proportions stands still (neutral) at three distances in front of the nominal kiosk camera
(1.9 m, 20 deg down, 75 deg wide); 45 frames (E6's 3 s body check at 15 fps) are fed to
``posekiosk.geometry.floor.PersonLocator`` and
``posekiosk.engine.body.BodyEstimator`` exactly as ``posekiosk.engine.tracker`` does. Reported: each learnt segment length as a
ratio to the true one (1.000 = unbiased), the stature estimate and the floor-point error.

Run: ``python research/bench/experiments/E6_body_estimator_check.py`` (seconds). Writes ``body_estimator_check.md``.
"""
from __future__ import annotations

import E6_common as C  # noqa: I001

import numpy as np

from posekiosk.core.types import BodyScale, Pose
from posekiosk.engine.body import _DEFAULT_UNIT, _MEASURED, BodyEstimator
from posekiosk.geometry.floor import PersonLocator
from posekiosk.posekit.compiler import nominal_camera
from posekiosk.scoring.synth import synth_observation


def main() -> None:
    cam = nominal_camera()
    lines = ["| distance m | noise px | stature m | estimated stature | floor-point error m | "
             + " | ".join(_MEASURED) + " |", "|---|---|---|---|---|" + "---|" * len(_MEASURED)]
    rows = []
    for d in (2.0, 2.6, 3.2):
        for noise in (0.0, 2.0, 5.0):
            for stature in (1.2, 1.7):
                scale = BodyScale.default(stature)
                root = np.array([0.0, 0.0, -d], np.float32)
                rng = np.random.default_rng(1)
                loc, be = PersonLocator(), BodyEstimator()
                last = None
                for i in range(45):  # the 3 s body check of E6 (45 frames at 15 fps): full evidence
                    obs = synth_observation(Pose.rest().quat, scale, cam, root, 0.0, noise_px=noise, rng=rng,
                                            sigma_px=max(noise, 1.0))
                    last = loc.update(obs, cam, be.scale, i / 15)
                    if last.valid:  # (final re-run: the body-scale v2 tracker call)
                        be.observe(obs, cam, last.depth_m, last.stature_m, root_w=last.root_w, t_s=i / 15)
                        if be.person_changed:
                            loc.reset()
                lens = be.lengths()
                rel = {k: lens[k] / (_DEFAULT_UNIT[k] * stature) for k in _MEASURED}
                err = float(np.linalg.norm((last.root_w - root)[[0, 2]]))
                rows.append({"distance": d, "noise_px": noise, "stature": stature, "est_stature": float(loc.stature_m),
                             "root_err_m": err, "evidence": be.evidence, **rel})
                lines.append(f"| {d:.1f} | {noise:.0f} | {stature:.2f} | {loc.stature_m:.3f} | {err:.3f} | "
                             + " | ".join(f"{rel[k]:.3f}" for k in _MEASURED) + " |")
    md = ("Ratios learnt / true after 45 frames of neutral standing (evidence blend "
          f"{rows[0]['evidence']:.2f}; 1.000 = unbiased).\n\n" + "\n".join(lines))
    (C.RESULTS_DIR / "body_estimator_check.md").write_text(md, encoding="utf-8")
    C.write_json(C.RESULTS_DIR / "body_estimator_check.json", {"rows": rows, "posekiosk_sha256": C.posekiosk_files_used(),
                                                               "environment": C.environment()})
    print(md)


if __name__ == "__main__":
    main()
