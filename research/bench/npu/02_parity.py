"""Step 1: numeric parity of NPU / GPU / CPU-f16 against a CPU FP32 reference, on the replay frames and on
photometric + geometric variations of them.

Graphs per model (each compared with the SAME graph compiled for CPU FP32):
* plain   - the network alone; the crop is the product's NumPy warp (``Frame.warp``)    [detector + landmarks]
* fused   - the product's NV12 + GridSample graph (``build_fused_*``)                    [detector + landmarks]
* tiles   - NV12 -> Slice + Interpolate tiles, batch 3 (this study, ``graphs.py``)       [detector only]

Noise floor ("landmark noise level"): CPU FP32 on the same scene with a fresh sensor-noise realisation (Gaussian,
sigma 2 DN on luma) and the region of interest moved by half a pixel - the change a stationary visitor sees from one
camera frame to the next. A device fails when it moves results further than that.

Output: research/results/npu/02_parity.json
"""
from __future__ import annotations

import math
import sys
import time

import numpy as np
import openvino as ov

from common import DET_XML, H, W, B, Frame, compile_model, env_info, lm_xml, load_replay, load_snapshot, pct, save
from graphs import build_tile_detector, unbatch_detector

VARIANT = sys.argv[1] if len(sys.argv) > 1 else "full"
core = ov.Core()
rng = np.random.default_rng(20261115)
t_start = time.perf_counter()

# ------------------------------------------------------------------------------------------------------ frames
replay = load_replay()


def nv12_variant(data: np.ndarray, kind: str, seed: int = 0) -> np.ndarray:
    y = data[: W * H].reshape(H, W).astype(np.float32)
    uv = data[W * H:].reshape(H // 2, W // 2, 2).astype(np.float32)
    r = np.random.default_rng(seed)
    if kind == "orig":
        return data
    if kind == "bright06":
        y = (y - 16.0) * 0.6 + 16.0
    elif kind == "bright14":
        y = (y - 16.0) * 1.4 + 16.0
    elif kind == "contrast06":
        y = (y - 128.0) * 0.6 + 128.0
        uv = (uv - 128.0) * 0.6 + 128.0
    elif kind == "noise6":
        y = y + r.normal(0.0, 6.0, y.shape)
    elif kind == "noise2":  # noise floor: one more sensor-noise realisation
        y = y + r.normal(0.0, 2.0, y.shape)
    elif kind == "hflip":
        y = y[:, ::-1]
        uv = uv[:, ::-1, :]
    else:
        raise ValueError(kind)
    out = np.concatenate((np.clip(np.rint(y), 0, 255).astype(np.uint8).reshape(-1),
                          np.clip(np.rint(uv), 0, 255).astype(np.uint8).reshape(-1)))
    return np.ascontiguousarray(out)


PHOTO = ["orig", "bright06", "bright14", "contrast06", "noise6", "hflip"]
frames: dict[str, Frame] = {}
for name, fr in replay.items():
    for i, kind in enumerate(PHOTO):
        frames[f"{name}/{kind}"] = Frame("nv12", nv12_variant(fr.data, kind, seed=i + 1), W, H)
    frames[f"{name}/noise2"] = Frame("nv12", nv12_variant(fr.data, "noise2", seed=99), W, H)
frames["synthetic/smooth"] = Frame("nv12", np.ascontiguousarray(B.smooth_nv12_probe(W, H)), W, H)

# ------------------------------------------------------------------------------------------------------ compile
DEVICES_PLAIN = {"CPU-f32": ("CPU", {"INFERENCE_PRECISION_HINT": "f32"}),
                 "CPU-f16": ("CPU", {"INFERENCE_PRECISION_HINT": "f16"}),
                 "GPU-f16": ("GPU", {}),
                 "NPU-f16": ("NPU", {}),
                 "NPU-turbo": ("NPU", {"NPU_TURBO": True})}
#: NV12-input graphs are not run on the NPU: every one of them hangs it (ZE_RESULT_ERROR_DEVICE_LOST, see
#: 01b_npu_graph_runs.json / 01c_npu_crash_bisect.json), so only CPU FP32 (reference) and GPU are compared for them.
DEVICES_FUSED = {"CPU-f32": ("CPU", {"INFERENCE_PRECISION_HINT": "f32"}), "GPU-f16": ("GPU", {})}
tiles = B.detection_tiles(W, H)


def comp(model, devs):
    out = {}
    for k, (d, extra) in devs.items():
        t0 = time.perf_counter()
        try:
            c = compile_model(core, model, d, extra)
            out[k] = (c, c.create_infer_request())
            print(f"compiled {k} in {time.perf_counter() - t0:.2f} s", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"compile {k} FAILED: {str(exc).splitlines()[-1][:200]}", flush=True)
    return out


print("compiling...", flush=True)
det_plain = comp(core.read_model(str(DET_XML)), DEVICES_PLAIN)
det_fused = comp(B.build_fused_detector(core, DET_XML, H, W), DEVICES_FUSED)
det_tiles = comp(build_tile_detector(core, DET_XML, H, W, tiles, batch=True), DEVICES_FUSED)
lm_plain = comp(core.read_model(str(lm_xml(VARIANT))), {k: v for k, v in DEVICES_PLAIN.items()})
lm_fused = comp(B.build_fused_landmarks(core, lm_xml(VARIANT), H, W), DEVICES_FUSED)


def outs(req, feed):
    req.infer(feed)
    return [req.get_output_tensor(k).data.copy() for k in range(len(req.model_outputs))]


def nv12_tensor(fr: Frame) -> np.ndarray:
    return np.asarray(fr.data, dtype=np.uint8).reshape(1, H * 3 // 2, W, 1)


# ------------------------------------------------------------------------------------------------------ detector
anchors = B.ssd_anchors()


def tile_matrix(x0, y0, side):
    k = side / B.DETECTOR_SIZE
    return np.array([[k, 0.0, x0], [0.0, k, y0]], dtype=np.float32)


def det_geoms():
    """Standard tiles plus zoomed versions (person larger / smaller in the 224 input)."""
    g = []
    for (x0, y0, side) in tiles:
        cx, cy = x0 + side / 2, y0 + side / 2
        for s in (1.0, 0.8, 1.25):
            sd = side * s
            g.append((f"t{int(x0)}x{s}", cx - sd / 2, cy - sd / 2, sd))
    return g


GEOMS = det_geoms()


def decode_tile(raw_boxes, raw_scores, x0, y0, side, min_score=0.5):
    sc, bx, kp = B.decode_detections(raw_boxes, raw_scores, anchors, min_score)
    return sc, bx * side + np.array([x0, y0, x0, y0], np.float32), kp * side + np.array([x0, y0], np.float32)


def merge(parts):
    sc = [p[0] for p in parts if p[0].size]
    if not sc:
        return []
    return B.weighted_nms(np.concatenate(sc), np.concatenate([p[1] for p in parts if p[0].size]),
                          np.concatenate([p[2] for p in parts if p[0].size]), 0.3, 4)


def match(ref, test):
    """Greedy IoU matching of two detection lists [(score, box, kp)]: matched pairs, missed, extra."""
    pairs, used = [], set()
    for rs, rb, rk in ref:
        best, bi = 0.0, -1
        for j, (ts, tb, tk) in enumerate(test):
            if j in used:
                continue
            iou = float(B._iou(rb, tb[None])[0])
            if iou > best:
                best, bi = iou, j
        if bi >= 0 and best > 0.3:
            used.add(bi)
            ts, tb, tk = test[bi]
            pairs.append({"iou": best, "dscore": abs(ts - rs), "kp_px": float(np.linalg.norm(tk - rk, axis=1).max()),
                          "box_h": float(rb[3] - rb[1])})
    return pairs, len(ref) - len(pairs), len(test) - len(used)


def raw_metrics(ref, test):
    """Relative L2 of raw outputs + logit differences on anchors the reference finds likely (sigmoid > 0.1)."""
    rb, rs = ref[0].reshape(-1), ref[1].reshape(-1)
    tb, ts = test[0].reshape(-1), test[1].reshape(-1)
    strong = 1.0 / (1.0 + np.exp(-np.clip(rs, -80, 80))) > 0.1
    return {"rel_boxes": float(np.linalg.norm(tb - rb) / (np.linalg.norm(rb) + 1e-9)),
            "rel_scores": float(np.linalg.norm(ts - rs) / (np.linalg.norm(rs) + 1e-9)),
            "dlogit_strong_max": float(np.abs(ts - rs)[strong].max()) if strong.any() else 0.0,
            "nan": bool(np.isnan(ts).any() or np.isnan(tb).any())}


det_results: dict = {"tile_level": {}, "frame_level": {}}
# per-frame, per-graph product-level detections: {graph/dev: {frame: [dets]}}
frame_dets: dict[str, dict[str, list]] = {}
tile_pairs: dict[str, list] = {}
tile_raw: dict[str, list] = {}
tile_flips: dict[str, list] = {}

print("detector parity...", flush=True)
for fname, fr in frames.items():
    tensor = nv12_tensor(fr)
    per_geom_plain = {}
    for gname, x0, y0, side in GEOMS:
        rgb = fr.warp(tile_matrix(x0, y0, side), B.DETECTOR_SIZE, B.DETECTOR_SIZE, replicate=False, fill=0.0)
        x = (rgb / 127.5 - 1.0)[None].astype(np.float32)
        grid = B.sampling_grid(B.Roi(x0 + side / 2, y0 + side / 2, side, 0.0), W, H, B.DETECTOR_SIZE)
        res = {f"plain/{k}": outs(r, {0: x}) for k, (c, r) in det_plain.items()}
        res.update({f"fused/{k}": outs(r, {"frame": tensor, "grid": grid}) for k, (c, r) in det_fused.items()})
        per_geom_plain[gname] = (res, x0, y0, side)
        for key, o in res.items():
            graph, dev = key.split("/")
            if dev == "CPU-f32":
                continue
            ref = res[f"{graph}/CPU-f32"]
            tile_raw.setdefault(key, []).append(raw_metrics(ref, o))
            pr, missed, extra = match(merge([decode_tile(*ref[:2], x0, y0, side)]), merge([decode_tile(*o[:2], x0, y0, side)]))
            tile_pairs.setdefault(key, []).extend(pr)
            tile_flips.setdefault(key, []).append(missed + extra)
    # cross-graph reference difference (CPU fused vs CPU plain): how much the crop implementation alone changes
    for gname, (res, x0, y0, side) in per_geom_plain.items():
        tile_raw.setdefault("fused-vs-plain/CPU-f32", []).append(raw_metrics(res["plain/CPU-f32"], res["fused/CPU-f32"]))
    # frame-level (product detect(): standard tiles only, merged)
    std = [g for g in GEOMS if g[0].endswith("x1.0")]
    for key in per_geom_plain[std[0][0]][0]:
        frame_dets.setdefault(key, {})[fname] = merge(
            [decode_tile(*per_geom_plain[g[0]][0][key][:2], g[1], g[2], g[3]) for g in std])
    for k, (c, r) in det_tiles.items():
        o = outs(r, {"frame": tensor})
        bx, bs = unbatch_detector(o[0], len(tiles)), unbatch_detector(o[1], len(tiles))
        parts = [decode_tile(bx[i], bs[i], *tiles[i]) for i in range(len(tiles))]
        frame_dets.setdefault(f"tiles/{k}", {})[fname] = merge(parts)
        if k == "CPU-f32":
            continue
        # tile-level raw on the batch
        refo = outs(det_tiles["CPU-f32"][1], {"frame": tensor})
        tile_raw.setdefault(f"tiles/{k}", []).append(raw_metrics(refo, o))

for key in tile_raw:
    rows = tile_raw[key]
    det_results["tile_level"][key] = {
        "rel_boxes": pct([r["rel_boxes"] for r in rows]), "rel_scores": pct([r["rel_scores"] for r in rows]),
        "dlogit_strong_max": pct([r["dlogit_strong_max"] for r in rows]), "nan_inputs": sum(r["nan"] for r in rows),
        "iou": pct([p["iou"] for p in tile_pairs.get(key, [])], (1, 5, 50)),
        "dscore": pct([p["dscore"] for p in tile_pairs.get(key, [])]),
        "kp_px_224": pct([p["kp_px"] / p["box_h"] * 224 if p["box_h"] > 0 else 0 for p in tile_pairs.get(key, [])]),
        "set_changes": int(sum(tile_flips.get(key, []))), "inputs": len(rows)}

# frame level: each graph/device vs the same graph on CPU f32; noise floor = CPU f32 plain on noise2 vs orig
for key, per in frame_dets.items():
    graph, dev = key.split("/")
    if dev == "CPU-f32":
        continue
    ref = frame_dets[f"{graph}/CPU-f32"]
    pairs, flips, counts = [], 0, []
    for fname in per:
        pr, missed, extra = match(ref[fname], per[fname])
        pairs += pr
        flips += missed + extra
        counts.append((fname, len(ref[fname]), len(per[fname])))
    det_results["frame_level"][key] = {"iou": pct([p["iou"] for p in pairs], (1, 5, 50)),
                                       "dscore": pct([p["dscore"] for p in pairs]),
                                       "kp_px": pct([p["kp_px"] for p in pairs]), "people_set_changes": flips,
                                       "frames": len(per)}
noise_pairs, noise_flips = [], 0
for name in replay:
    for graph in ("plain", "fused", "tiles"):
        ref = frame_dets[f"{graph}/CPU-f32"]
        pr, m_, e_ = match(ref[f"{name}/orig"], ref[f"{name}/noise2"])
        noise_pairs += pr
        noise_flips += m_ + e_
det_results["frame_level"]["NOISE-FLOOR(CPU-f32 orig vs noise2)"] = {
    "iou": pct([p["iou"] for p in noise_pairs], (1, 5, 50)), "dscore": pct([p["dscore"] for p in noise_pairs]),
    "kp_px": pct([p["kp_px"] for p in noise_pairs]), "people_set_changes": noise_flips}
det_results["people_per_frame_ref"] = {f: len(v) for f, v in frame_dets["plain/CPU-f32"].items()}
det_results["people_per_frame_ref_fused"] = {f: len(v) for f, v in frame_dets["fused/CPU-f32"].items()}
print("detector done", round(time.perf_counter() - t_start, 1), "s", flush=True)

# ------------------------------------------------------------------------------------------------------ landmarks
# base regions of interest: CPU FP32 product-level detections on the original replay frames, then one tracking step
ref_lm_req = lm_plain["CPU-f32"][1]


def lm_input(fr: Frame, roi: B.Roi) -> np.ndarray:
    return (fr.warp(roi.matrix(B.LANDMARK_SIZE), B.LANDMARK_SIZE, B.LANDMARK_SIZE, replicate=True) / 255.0)[None].astype(np.float32)


def decode(o, roi):
    return B.decode_landmarks(o[0], o[1], o[3], o[4], roi, refine=True)


people = []  # (replay name, roi)
for name in replay:
    for score, box, kp in frame_dets["plain/CPU-f32"][f"{name}/orig"]:
        roi = B.Roi.from_points(kp[0], kp[1])
        res = decode(outs(ref_lm_req, {0: lm_input(frames[f"{name}/orig"], roi)}), roi)
        if res.score >= 0.5:
            people.append((name, res.next_roi))
print("people for landmark parity:", len(people), flush=True)


def mirrored(roi: B.Roi) -> B.Roi:
    return B.Roi(W - roi.cx, roi.cy, roi.size, -roi.rotation)


cases = []  # (label, frame key, roi, noise frame key, noise roi)
for pi, (name, base) in enumerate(people):
    for dx in (-0.06, 0.0, 0.06):
        for dy in (-0.06, 0.0, 0.06):
            for sc in (0.9, 1.0, 1.12):
                for rot in (-12.0, 0.0, 12.0):
                    if (dx, dy) != (0.0, 0.0) and (sc, rot) != (1.0, 0.0):
                        continue  # shifts x (scale, rotation) cross terms are left out: 9 + 9 - 1 = 17 geometries
                    roi = B.Roi(base.cx + dx * base.size, base.cy + dy * base.size, base.size * sc,
                                base.rotation + math.radians(rot))
                    cases.append((f"p{pi}/geo{dx:+.2f},{dy:+.2f},{sc},{rot:+.0f}", f"{name}/orig", roi))
    for kind in PHOTO[1:]:
        roi = mirrored(base) if kind == "hflip" else base
        cases.append((f"p{pi}/{kind}", f"{name}/{kind}", roi))
print("landmark cases:", len(cases), flush=True)

BODY = slice(0, 33)


def lm_compare(ref: B.PoseLandmarks, got: B.PoseLandmarks) -> dict:
    vis = ref.visibility[BODY] > 0.5
    e = np.linalg.norm(got.xy[BODY] - ref.xy[BODY], axis=1) / ref.roi.size  # fraction of the ROI side
    e_aux = np.linalg.norm(got.xy[33:39] - ref.xy[33:39], axis=1) / ref.roi.size
    w = np.linalg.norm(got.world[BODY] - ref.world[BODY], axis=1) * 1000.0  # mm
    return {"err_vis": e[vis].tolist(), "err_all": e.tolist(), "err_aux": e_aux.tolist(),
            "px_vis": (e[vis] * ref.roi.size).tolist(),
            "dvis": np.abs(got.visibility[BODY] - ref.visibility[BODY]).tolist(),
            "dpres": np.abs(got.presence[BODY] - ref.presence[BODY]).tolist(),
            "dscore": abs(got.score - ref.score), "world_mm": w[vis].tolist(),
            "score_flip": bool((got.score >= 0.5) != (ref.score >= 0.5) and abs(ref.score - 0.5) > 0.05),
            "vis_flips": int(np.sum(((got.visibility[BODY] > 0.5) != vis)
                                    & (np.abs(ref.visibility[BODY] - 0.5) > 0.05))),
            "nan": bool(np.isnan(got.xy).any() or np.isnan(got.world).any()),
            "next_roi_shift": float(math.hypot(got.next_roi.cx - ref.next_roi.cx, got.next_roi.cy - ref.next_roi.cy) / ref.roi.size),
            "next_roi_scale": float(abs(got.next_roi.size / ref.next_roi.size - 1.0)),
            "per_landmark": e.tolist()}


acc: dict[str, list] = {}
print("landmark parity...", flush=True)
for label, fkey, roi in cases:
    fr = frames[fkey]
    x = lm_input(fr, roi)
    tensor = nv12_tensor(fr)
    grid = B.sampling_grid(roi, W, H)
    ref_plain = decode(outs(lm_plain["CPU-f32"][1], {0: x}), roi)
    ref_fused = decode(outs(lm_fused["CPU-f32"][1], {"frame": tensor, "grid": grid}), roi)
    for k, (c, r) in lm_plain.items():
        if k != "CPU-f32":
            acc.setdefault(f"plain/{k}", []).append(lm_compare(ref_plain, decode(outs(r, {0: x}), roi)))
    for k, (c, r) in lm_fused.items():
        if k != "CPU-f32":
            acc.setdefault(f"fused/{k}", []).append(
                lm_compare(ref_fused, decode(outs(r, {"frame": tensor, "grid": grid}), roi)))
    acc.setdefault("fused-vs-plain/CPU-f32", []).append(lm_compare(ref_plain, ref_fused))
    # noise floor: next camera frame of a stationary visitor = new sensor noise + half-pixel ROI motion
    if fkey.endswith("/orig"):
        nfr = frames[fkey.replace("/orig", "/noise2")]
        nroi = B.Roi(roi.cx + 0.5, roi.cy + 0.5, roi.size, roi.rotation)
        acc.setdefault("NOISE-FLOOR/CPU-f32", []).append(
            lm_compare(ref_plain, decode(outs(lm_plain["CPU-f32"][1], {0: lm_input(nfr, nroi)}), nroi)))
        acc.setdefault("NOISE-FLOOR-sensor-only/CPU-f32", []).append(
            lm_compare(ref_plain, decode(outs(lm_plain["CPU-f32"][1], {0: lm_input(nfr, roi)}), roi)))


def summarise(rows):
    cat = lambda key: [v for r in rows for v in r[key]]  # noqa: E731
    per_lm = np.array([r["per_landmark"] for r in rows])
    return {"cases": len(rows),
            "err_vis_frac": pct(cat("err_vis")), "err_all_frac": pct(cat("err_all")), "err_aux_frac": pct(cat("err_aux")),
            "px_vis": pct(cat("px_vis")), "dvis": pct(cat("dvis")), "dpres": pct(cat("dpres")),
            "dscore": pct([r["dscore"] for r in rows]), "world_mm": pct(cat("world_mm")),
            "score_flips": int(sum(r["score_flip"] for r in rows)), "vis_flips": int(sum(r["vis_flips"] for r in rows)),
            "nan_cases": int(sum(r["nan"] for r in rows)),
            "next_roi_shift_frac": pct([r["next_roi_shift"] for r in rows]),
            "next_roi_scale": pct([r["next_roi_scale"] for r in rows]),
            "worst_landmarks_p95": {str(i): round(float(v), 5) for i, v in
                                    sorted(enumerate(np.percentile(per_lm, 95, axis=0)), key=lambda t: -t[1])[:6]}}


lm_results = {k: summarise(v) for k, v in acc.items()}
noise = lm_results["NOISE-FLOOR/CPU-f32"]

# ------------------------------------------------------------------------------------------------------ verdicts
METRICS = [("err_vis_frac", "p50"), ("err_vis_frac", "p95"), ("err_all_frac", "p95"), ("err_aux_frac", "p95"),
           ("dvis", "p95"), ("dpres", "p95"), ("world_mm", "p95"), ("dscore", "p95"), ("next_roi_shift_frac", "p95")]
#: absolute tolerances below which a difference does not count even when the noise floor is smaller (the pose
#: presence score saturates at 1.0, so its frame-to-frame change is ~0)
FLOORS = {"err_vis_frac": 1e-4, "err_all_frac": 1e-4, "err_aux_frac": 1e-4, "dvis": 1e-3, "dpres": 1e-3,
          "world_mm": 1.0, "dscore": 0.01, "next_roi_shift_frac": 1e-4}
verdicts = {}
for key, s in lm_results.items():
    if key.startswith("NOISE"):
        continue
    ratios = {f"{m}.{q}": round(s[m][q] / max(noise[m][q], FLOORS[m]), 3) for m, q in METRICS}
    ok = all(v <= 1.0 for v in ratios.values()) and s["nan_cases"] == 0 and s["score_flips"] == 0
    verdicts[key] = {"pass": ok, "ratio_to_noise": ratios, "max_ratio": max(ratios.values())}

nf = det_results["frame_level"]["NOISE-FLOOR(CPU-f32 orig vs noise2)"]
for key, s in det_results["frame_level"].items():
    if key.startswith("NOISE"):
        continue
    ok = (s["people_set_changes"] == 0 and s["iou"].get("p1", 1.0) >= nf["iou"].get("p1", 1.0) - 1e-9
          and s["dscore"].get("p95", 0) <= nf["dscore"].get("p95", 0) and s["kp_px"].get("p95", 0) <= nf["kp_px"].get("p95", 0))
    verdicts[f"detector/{key}"] = {"pass": bool(ok), "iou_p1": s["iou"].get("p1"), "dscore_p95": s["dscore"].get("p95"),
                                   "kp_px_p95": s["kp_px"].get("p95"), "people_set_changes": s["people_set_changes"],
                                   "noise": {"iou_p1": nf["iou"].get("p1"), "dscore_p95": nf["dscore"].get("p95"),
                                             "kp_px_p95": nf["kp_px"].get("p95")}}

result = {"env": env_info(core), "load": load_snapshot(), "variant": VARIANT, "frames": list(frames),
          "geometries_detector": [g[0] for g in GEOMS], "landmark_cases": len(cases), "people": len(people),
          "detector": det_results, "landmarks": lm_results, "verdicts": verdicts,
          "elapsed_s": round(time.perf_counter() - t_start, 1)}
save(f"02_parity_{VARIANT}.json", result)
for k, v in verdicts.items():
    print(("PASS " if v["pass"] else "FAIL ") + k, {kk: vv for kk, vv in v.items() if kk != "pass"})
