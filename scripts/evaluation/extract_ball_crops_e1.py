"""Extract native 4K ball crops for the sub-pixel diameter experiment (E1).

Research tool for docs/ball_depth_pnp_research.md. Read-only on inputs (the
model-output cache is opened with ``mode=ro``); writes one ``.npz`` per video
into a new directory. Runs no model.

For every observed (not interpolated / reconstructed) ball centre of a
finished analysis inside a human rally window (first contact - 10 frames to
last contact + 30) the crop around the centre is cut from the decoded frame.
Crop half-size is 1.25 x the longer side of the matching cached detector box
(at least 32 px). The cached raw boxes of both ``ball_primary`` stages
(imgsz 1280 and 1920) are stored with it: they are the box-size baseline.

``--align-check N`` decodes the first N selected frames with their neighbours
and prints where the moving blob is for frame offsets -1/0/+1, to verify that
the annotation frame index equals the decoded frame index.

    python scripts/evaluation/extract_ball_crops_e1.py --help
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PRE, POST = 10, 30


def load_boxes(cache_dir: Path):
    db = sqlite3.connect(f"file:{(cache_dir / 'outputs.sqlite3').as_posix()}?mode=ro", uri=True)
    stages = {}
    for item, body in db.execute("SELECT item, body FROM outputs WHERE stage='stage_manifests' AND item LIKE 'ball_primary:%'"):
        spec = json.loads(zlib.decompress(body))["spec"]
        stages[item] = spec["settings"]["imgsz"]
    out = {}
    for stage, imgsz in stages.items():
        boxes = {}
        for item, body in db.execute("SELECT item, body FROM outputs WHERE stage=?", (stage,)):
            boxes[int(item)] = json.loads(zlib.decompress(body))
        if boxes:
            out[imgsz] = (stage, boxes)
    db.close()
    return out


def nearest_box(cands, c):
    best, bd = None, 1e9
    for b in cands or []:
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        d = np.hypot(cx - c[0], cy - c[1])
        if d < bd:
            best, bd = b, d
    return best, bd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stems", nargs="+", default=["Khe4P8QcJkg_5_4k", "j0gRhgFCgIs_4_4k", "j3BO9GgUFBI_3_4k"])
    ap.add_argument("--analyses-dir", type=Path, default=ROOT / "results/gold_ball_size_capture_20261109_v1")
    ap.add_argument("--gold-dir", type=Path, default=ROOT / "data/full_video_gold")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--max-frames", type=int, default=0, help="pilot: stop after N selected frames")
    ap.add_argument("--align-check", type=int, default=0)
    a = ap.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)

    for stem in a.stems:
        out = a.output_dir / f"{stem}_crops.npz"
        if out.exists() and not a.align_check:
            sys.exit(f"refusing to overwrite {out}")
        ann_path = next((a.analyses_dir / stem).glob("*_annotations.json"))
        ann = json.loads(ann_path.read_text(encoding="utf-8"))
        ev = json.loads((a.gold_dir / stem / "derived_7d09206_v2" / "events_enriched.json").read_text(encoding="utf-8"))["events"]
        by = defaultdict(list)
        for e in ev:
            if e.get("rally_id"):
                by[e["rally_id"]].append(e["frame"])
        windows = [(min(v) - PRE, max(v) + POST) for v in by.values()]
        obs = {}
        for fr in ann["frames"]:
            b = fr.get("ball")
            if b is None or fr.get("ball_interp") or fr.get("ball_reconstructed") or fr.get("ball_out_of_frame"):
                continue
            f = int(fr["f"])
            if any(lo <= f <= hi for lo, hi in windows):
                obs[f] = (float(b[0]), float(b[1]))
        sel = sorted(obs)
        if a.max_frames:
            sel = sel[: a.max_frames]
        cache_dir = Path(ann["model_cache"]["directory"])
        boxes = load_boxes(cache_dir)
        print(stem, "selected frames", len(sel), "box stages", {k: len(v[1]) for k, v in boxes.items()}, flush=True)

        # which stage did the analysis use? median distance centre -> nearest box
        for imgsz, (_, bx) in boxes.items():
            ds = [nearest_box(bx.get(f), obs[f])[1] for f in sel[:2000]]
            ds = np.array([d for d in ds if d < 1e8])
            print(f"  imgsz {imgsz}: match {len(ds)}/{min(len(sel), 2000)}, median dist {np.median(ds):.2f} px, p90 {np.percentile(ds, 90):.2f}")

        cap = cv2.VideoCapture(ann["original_video_path"])
        if a.align_check:
            bg = cv2.imread(str(ROOT / f"results/ball_depth_e0_20261211_v1/{stem}_background.png")).astype(np.float32)
            # fast frames: large centre motion
            fast = [f for f in sel if f - 1 in obs and f + 1 in obs and np.hypot(obs[f + 1][0] - obs[f - 1][0], obs[f + 1][1] - obs[f - 1][1]) > 30]
            want = set(); checks = fast[:: max(1, len(fast) // a.align_check)][: a.align_check]
            for f in checks:
                want |= {f - 1, f, f + 1}
            frames = {}; idx = 0
            while idx <= max(want):
                if not cap.grab():
                    break
                if idx in want:
                    frames[idx] = cap.retrieve()[1].astype(np.float32)
                idx += 1
            res = defaultdict(list)
            for f in checks:
                c = obs[f]
                for off in (-1, 0, 1):
                    im = frames.get(f + off)
                    if im is None:
                        continue
                    x0, y0 = int(c[0]) - 24, int(c[1]) - 24
                    diff = np.abs(im[y0:y0 + 49, x0:x0 + 49] - bg[y0:y0 + 49, x0:x0 + 49]).sum(2)
                    yy, xx = np.unravel_index(np.argmax(cv2.GaussianBlur(diff, (9, 9), 0)), diff.shape)
                    res[off].append(np.hypot(xx - 24, yy - 24))
            for off in (-1, 0, 1):
                print(f"  align offset {off:+d}: median blob distance {np.median(res[off]):.1f} px over {len(res[off])}")
            continue

        crops, meta = [], []
        want = set(sel); idx = 0; last = max(sel)
        while idx <= last:
            if not cap.grab():
                print("  decode ended early at", idx); break
            if idx in want:
                im = cap.retrieve()[1]
                c = obs[idx]
                rec = {"f": idx, "cx": c[0], "cy": c[1]}
                size = 0.0
                for imgsz, (_, bx) in boxes.items():
                    b, d = nearest_box(bx.get(idx), c)
                    if b is not None and d < 25:
                        rec[f"box{imgsz}"] = [round(v, 3) for v in b]
                        size = max(size, b[2] - b[0], b[3] - b[1])
                h = int(max(32, round(1.25 * size))) if size else 48
                x0, y0 = int(round(c[0])) - h, int(round(c[1])) - h
                pad = np.zeros((2 * h + 1, 2 * h + 1, 3), np.uint8)
                xa, ya = max(0, x0), max(0, y0); xb, yb = min(im.shape[1], x0 + 2 * h + 1), min(im.shape[0], y0 + 2 * h + 1)
                pad[ya - y0:yb - y0, xa - x0:xb - x0] = im[ya:yb, xa:xb]
                rec.update(x0=x0, y0=y0, h=h)
                crops.append(pad); meta.append(rec)
                if len(crops) % 1000 == 0:
                    print("  ", len(crops), "crops", flush=True)
            idx += 1
        arr = np.empty(len(crops), dtype=object); arr[:] = crops
        np.savez_compressed(out, crops=arr, meta=json.dumps({"stem": stem, "analysis": str(ann_path), "records": meta,
                                                             "box_stages": {str(k): v[0] for k, v in boxes.items()}}))
        print(stem, "saved", len(crops), "->", out, flush=True)


if __name__ == "__main__":
    main()
