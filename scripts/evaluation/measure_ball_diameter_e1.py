"""Sub-pixel ball diameter from native 4K crops (E1).

Research tool for docs/ball_depth_pnp_research.md. Reads the crops written by
``extract_ball_crops_e1.py``, the E0 camera and per-video background; writes one
JSON per video. Runs no model.

Forward model per crop, fitted to the background difference ``|I - BG|``:

* the ball is a sphere; in undistorted normalised coordinates its image is the
  exact cone conic ``(w.x)^2 = cos^2(a) |x|^2`` (``w`` = ray to the ball
  centre, ``a`` = angular radius), so the radial stretch off the optical axis
  is modelled, not ignored;
* motion blur = the fraction of the exposure a pixel is covered while the
  conic slides along a straight segment of length ``L`` px, direction ``phi``;
* a Gaussian PSF ``sigma``; ``model = A * coverage + B``.

Lens distortion is linearised over the crop (E0 k1/k2). The reported
``d_eq_px = f * D / Z`` is the equivalent diameter the ball would have at the
principal point, i.e. directly comparable with ``f * 0.21 / Z`` from a flight
fit. Pixels inside player boxes are excluded from the residual and the crop is
flagged; it is a measurement of video pixels, never a label.

    python scripts/evaluation/measure_ball_diameter_e1.py --help
"""

from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]
SS = 2  # supersampling


def normalise(cam, uv):
    uv = np.atleast_2d(np.asarray(uv, float))
    xd, yd = (uv[:, 0] - cam["cx"]) / cam["f"], (uv[:, 1] - cam["cy"]) / cam["f"]
    x, y = xd.copy(), yd.copy()
    for _ in range(8):
        r2 = x * x + y * y; d = 1 + cam["k1"] * r2 + cam["k2"] * r2 * r2; x, y = xd / d, yd / d
    return np.c_[x, y]


def fit_crop(task):
    crop, bg, weight, x0, y0, cam, init = task
    H, W = crop.shape[:2]
    D = np.abs(crop.astype(np.float32) - bg.astype(np.float32)).mean(2)
    if cam.get("close", True):
        # dark seams match a brown wall; grey closing fills them, outer edge stays
        k = max(3, int(round(2 * cam["f"] * np.tan(init[2]) / 4)) | 1)
        D = cv2.morphologyEx(D, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    if (weight > 0).sum() < 50:
        return {"error": "masked"}
    pc =np.array([x0 + W / 2, y0 + H / 2])
    n0 = normalise(cam, pc)[0]
    Jn = np.c_[normalise(cam, pc + [1, 0])[0] - n0, normalise(cam, pc + [0, 1])[0] - n0]  # d(norm)/d(px)
    jj, ii = np.meshgrid((np.arange(W * SS) + 0.5) / SS - 0.5, (np.arange(H * SS) + 0.5) / SS - 0.5)
    P = np.stack([x0 + jj - pc[0], y0 + ii - pc[1]], -1).reshape(-1, 2)
    XN = n0 + P @ Jn.T  # normalised coords of supersampled pixels
    X = np.c_[XN, np.ones(len(XN))]
    b0 = (X * X).sum(1)
    w_mask = weight > 0

    def render(p):
        uc, vc, alpha, L, phi, sig, A, B = p
        cn = n0 + Jn @ (np.array([uc, vc]) - pc)
        w = np.r_[cn, 1.0]; w /= np.linalg.norm(w)
        m = Jn @ (L * np.array([np.cos(phi), np.sin(phi)])); m3 = np.r_[m, 0.0]
        c2 = np.cos(alpha) ** 2
        a0 = X @ w; a1 = m3 @ w; b1 = X @ m3; b2 = m3 @ m3
        A2 = a1 * a1 - c2 * b2; B1 = 2 * (c2 * b1 - a0 * a1); C0 = a0 * a0 - c2 * b0
        disc = B1 * B1 - 4 * A2 * C0
        cov = np.zeros(len(X))
        ok = (disc > 0) & (a0 > 0)
        sq = np.sqrt(np.where(ok, disc, 0.0))
        r1 = (-B1 - sq) / (2 * A2); r2 = (-B1 + sq) / (2 * A2)
        lo = np.maximum(np.minimum(r1, r2), -0.5); hi = np.minimum(np.maximum(r1, r2), 0.5)
        cov[ok] = np.clip(hi - lo, 0, 1)[ok]
        img = cov.reshape(H * SS, W * SS).astype(np.float32)
        img = cv2.GaussianBlur(img, (0, 0), max(sig * SS, 0.3))
        img = img.reshape(H, SS, W, SS).mean((1, 3))
        return A * img + B

    def res(p):
        return ((render(p) - D) * weight)[w_mask]

    ring = D[weight > 0]
    noise = float(1.4826 * np.median(np.abs(ring - np.median(ring)))) + 1.0
    p0 = np.array(init, float)
    p0[6] = max(np.percentile(D[H // 2 - 3:H // 2 + 4, W // 2 - 3:W // 2 + 4], 50) - np.median(ring), 5.0)
    p0[7] = float(np.median(ring))
    # blur / ghost runs along the trajectory: direction within 20 deg of the
    # centre velocity, length at most 1.5 x the per-frame displacement
    lb = [p0[0] - 12, p0[1] - 12, 3.0 / cam["f"], 0.05, init[4] - 0.35, 0.4, 0.0, -50]
    ub = [p0[0] + 12, p0[1] + 12, 60.0 / cam["f"], 3 * init[3] + 3, init[4] + 0.35, 2.5, 255.0, 120]
    p0 = np.clip(p0, np.array(lb) + 1e-9, np.array(ub) - 1e-9)
    try:
        sol = least_squares(res, p0, bounds=(lb, ub), loss="soft_l1", f_scale=noise, x_scale="jac",
                            diff_step=[1e-3] * 8, max_nfev=200)
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}
    p = sol.x
    cn = n0 + Jn @ (p[:2] - pc); w = np.r_[cn, 1.0]; w /= np.linalg.norm(w)
    r = sol.fun
    out = {"uc": p[0], "vc": p[1], "alpha": p[2], "L": p[3], "phi": p[4], "sigma": p[5], "A": p[6], "B": p[7],
           "d_eq_px": 2 * cam["f"] * np.sin(p[2]) / w[2], "rms": float(np.sqrt(np.mean(r * r))), "noise": noise,
           "snr": p[6] / noise, "nfev": int(sol.nfev), "status": int(sol.status),
           "masked_frac": float(1 - w_mask.mean())}
    # local uncertainty of d_eq from the Jacobian (robust-scaled)
    try:
        J = sol.jac; s2 = float(np.sum(r * r) / max(len(r) - 8, 1))
        cov = np.linalg.pinv(J.T @ J) * s2
        out["d_eq_sigma_px"] = float(2 * cam["f"] * np.cos(p[2]) / w[2] * np.sqrt(max(cov[2, 2], 0)))
    except Exception:  # noqa: BLE001
        out["d_eq_sigma_px"] = None
    return {k: (round(float(v), 5) if isinstance(v, (float, np.floating)) else v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stems", nargs="+", default=["Khe4P8QcJkg_5_4k", "j0gRhgFCgIs_4_4k", "j3BO9GgUFBI_3_4k"])
    ap.add_argument("--crops-dir", type=Path, required=True)
    ap.add_argument("--camera-dir", type=Path, default=ROOT / "results/ball_depth_e0_20261211_v1")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--max-crops", type=int, default=0)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--no-close", action="store_true", help="fit the raw difference map")
    a = ap.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    for stem in a.stems:
        out = a.output_dir / f"{stem}_diameter.json"
        if out.exists():
            sys.exit(f"refusing to overwrite {out}")
        z = np.load(a.crops_dir / f"{stem}_crops.npz", allow_pickle=True)
        crops = z["crops"]; meta = json.loads(str(z["meta"]))
        recs = meta["records"]
        cj = json.loads((a.camera_dir / f"{stem}_camera.json").read_text())["variants"]["main"]
        cam = {"f": cj["focal_px"], "k1": cj["k1"], "k2": cj["k2"], "cx": cj["principal_point"][0], "cy": cj["principal_point"][1], "close": not a.no_close}
        bg_full = cv2.imread(str(a.camera_dir / f"{stem}_background.png"))
        ann = json.loads(Path(meta["analysis"]).read_text(encoding="utf-8"))
        poses = {int(fr["f"]): [p["bb"] for p in (fr.get("poses") or []) if p.get("bb")] for fr in ann["frames"]}
        centres = {r["f"]: (r["cx"], r["cy"]) for r in recs}
        idx = range(len(recs)) if not a.max_crops else range(0, len(recs), max(1, len(recs) // a.max_crops))
        tasks, keep = [], []
        for i in idx:
            r = recs[i]; crop = crops[i]; h = r["h"]; x0, y0 = r["x0"], r["y0"]
            S = 2 * h + 1
            bg = np.zeros_like(crop)
            xa, ya = max(0, x0), max(0, y0); xb, yb = min(3840, x0 + S), min(2160, y0 + S)
            bg[ya - y0:yb - y0, xa - x0:xb - x0] = bg_full[ya:yb, xa:xb]
            weight = np.zeros((S, S), np.float32)
            yy, xx = np.mgrid[0:S, 0:S]
            weight[(xx - h) ** 2 + (yy - h) ** 2 <= h * h] = 1.0
            weight[:ya - y0, :] = 0; weight[yb - y0:, :] = 0; weight[:, :xa - x0] = 0; weight[:, xb - x0:] = 0
            overlap = False
            for bb in poses.get(r["f"], []):
                bx0, by0, bx1, by1 = [int(round(v)) for v in bb]
                if bx1 < x0 or bx0 > x0 + S or by1 < y0 or by0 > y0 + S:
                    continue
                overlap = True
                weight[max(0, by0 - y0):max(0, by1 - y0), max(0, bx0 - x0):max(0, bx1 - x0)] = 0
            f = r["f"]
            prv, nxt = centres.get(f - 1), centres.get(f + 1)
            if prv and nxt:
                v = (np.array(nxt) - np.array(prv)) / 2
            elif nxt:
                v = np.array(nxt) - np.array([r["cx"], r["cy"]])
            elif prv:
                v = np.array([r["cx"], r["cy"]]) - np.array(prv)
            else:
                v = np.array([1.0, 0.0])
            sp = float(np.hypot(*v))
            box = r.get("box1920") or r.get("box1280")
            rad = (max(box[2] - box[0], box[3] - box[1]) / 2) if box else 14.0
            init = [r["cx"], r["cy"], np.arctan(max(rad - 1.0, 4.0) / cam["f"]), max(0.5 * sp, 0.5),
                    float(np.arctan2(v[1], v[0])), 1.0, 0.0, 0.0]
            tasks.append((crop, bg, weight, x0, y0, cam, init))
            keep.append((i, overlap, sp))
        print(stem, "fitting", len(tasks), flush=True)
        with Pool(a.workers) as pool:
            fits = pool.map(fit_crop, tasks, chunksize=16)
        rows = []
        for (i, overlap, sp), fit in zip(keep, fits):
            r = recs[i]
            row = {"f": r["f"], "cx": r["cx"], "cy": r["cy"], "speed_px": round(sp, 2), "pose_overlap": overlap,
                   "box1280": r.get("box1280"), "box1920": r.get("box1920")}
            row.update(fit); rows.append(row)
        out.write_text(json.dumps({"schema": "ball_diameter_e1_v1", "label_source": "derived", "verified": False,
                                   "stem": stem, "camera": cam, "rows": rows}, indent=0))
        d = np.array([x.get("d_eq_px", np.nan) for x in rows], float)
        print(stem, "done", len(rows), "median d_eq", np.nanmedian(d), flush=True)


if __name__ == "__main__":
    main()
