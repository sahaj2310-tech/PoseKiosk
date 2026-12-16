"""Scene brightness of the running engine's camera, as numbers only (not pytest).

    python research/bench/stability/luma_probe.py --data-dir var/stability3 --out <res>/luma.csv [--interval 10]
        [--until-file <res>/orchestrator.done]

Attaches read-only to the engine's frame ring (its name from the engine log line "ring posekiosk_frames_..."), and every
--interval seconds writes the mean luma (Y, 0-255) of the newest frame and the share of pixels below 32 and above 224.
The frame itself is dropped at once: no image, crop or thumbnail is stored. Used to tell a dark (lights-off) room from
a lit one when the empty-room phantom check sees detections.
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from posekiosk.core.frames import FrameRing  # noqa: E402


def ring_name(data: pathlib.Path) -> str | None:
    name = None
    for ln in open(data / "log" / "engine.log", encoding="utf-8", errors="replace"):
        m = re.search(r"ring (posekiosk_frames_\d+_\d+)", ln)
        if m:
            name = m.group(1)
    return name


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--interval", type=float, default=10.0)
    ap.add_argument("--until-file", type=pathlib.Path, default=None)
    ap.add_argument("--max-min", type=float, default=60.0)
    a = ap.parse_args()
    name = ring_name(a.data_dir.resolve())
    ring = FrameRing.attach(name)
    new = not a.out.exists()
    t0 = time.monotonic()
    with open(a.out, "a", encoding="utf-8") as f:
        if new:
            f.write(f"# ring {name} {ring.width}x{ring.height}x{ring.channels}\n")
            f.write("t_local,t_unix,frame_id,luma_mean,share_lt32,share_gt224\n")
        while time.monotonic() - t0 < a.max_min * 60:
            got = ring.read_latest()
            if got is not None:
                frame, meta = got
                y = frame[: min(frame.shape[0], 1080), :, 0] if frame.ndim == 3 else frame[:1080]
                y = y[::4, ::4].astype(np.float32)  # every 4th pixel is plenty for a mean
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},{time.time():.1f},{meta.frame_id},{y.mean():.1f},"
                        f"{(y < 32).mean():.4f},{(y > 224).mean():.4f}\n")
                f.flush()
                del frame, y, got
            if a.until_file is not None and a.until_file.exists():
                break
            time.sleep(a.interval)
    ring.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
