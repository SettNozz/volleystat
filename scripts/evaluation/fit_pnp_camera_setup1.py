"""Full camera calibration (focal length, lens distortion, pose) for ``setup_1``.

Research tool for the ball-depth work (docs/ball_depth_pnp_research.md, step E0).
It is not used by the pipeline and changes no existing calibration.

The court floor alone cannot fix the focal length for this low end-on camera,
so the fit combines floor lines with points above the floor (PnP with an
unknown focal length):

* traced on a background median of the video (players removed): the near end
  line (y = +9 m), the near part of the left sideline (x = -4.5 m), and the
  orange hall line near the camera (straight, used only for distortion);
* read by hand on the Khe4 background at 4x zoom, moved to other videos by the
  measured image shift: both antennas where they cross the top band of the
  net, the right antenna tip (the left antenna is clamped lower), the bottom
  band at both antennas, and both post bases.

Unknowns: focal length, radial k1/k2, rotation, translation, net height and
the two post offsets. The principal point is fixed at the image centre. The
net height is fitted, not assumed. The four court corners of ``setup_1``
(drawn on a 1280x720 frame) are not fitted by default: they are used as a
check, and their far-corner x positions turn out wrong.

World frame follows build_setup_calibration.py: x across (image-left -4.5),
y along the court (far end line -9, net 0, near end line +9), z up.

    python scripts/evaluation/fit_pnp_camera_setup1.py --help
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares

ANTENNA_X = 4.55   # antennas sit on the outer edge of the 5 cm side bands
TOP_BAND = 0.035   # centre of the 7 cm top band below the net height
BOTTOM_BAND = 0.975  # centre of the 5 cm bottom band below the net height
ANTENNA_TIP = 0.80   # antenna above the top of the net
BALL_D = 0.21

# Hand-read points on the Khe4P8QcJkg_5_4k background median (px, sigma px).
MANUAL = {
    "tapeL": ((1343.7, 836.5), 2.0), "tapeR": ((2684.5, 853.0), 2.0),
    "antTopL": ((1343.7, 734.5), 3.0), "antTopR": ((2684.5, 730.0), 3.0),
    "botL": ((1342.0, 985.0), 3.0), "botR": ((2678.0, 990.0), 3.0),
    "postL": ((1188.0, 1197.0), 4.0), "postR": ((2815.0, 1205.0), 6.0),
}
SETUP_FAR = {"farL": ((1512.87, 1125.33), 3.0), "farR": ((2434.32, 1125.15), 3.0)}


def background(video: Path, n: int = 21) -> np.ndarray:
    dur = float(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(video)]))
    frames = []
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(1, n + 1):
            out = Path(tmp) / f"f{i}.png"
            t = 60 + (dur - 120) * i / (n + 1)
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{t:.2f}", "-i", str(video),
                            "-frames:v", "1", str(out)], check=True)
            frames.append(cv2.imread(str(out)))
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def trace(g, p0, p1, half=12, step=6, mode="dark", along=3, min_contrast=5):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    length = np.linalg.norm(p1 - p0); t = (p1 - p0) / length; nrm = np.array([-t[1], t[0]])
    offs = np.arange(-half, half + 0.5, 0.5); pts = []
    for s in np.arange(0, length, step):
        c = p0 + t * s; prof = 0
        for a in np.linspace(-along, along, 2 * along + 1):
            q = c + t * a + offs[:, None] * nrm
            prof = prof + map_coordinates(g, [q[:, 1], q[:, 0]], order=1)
        val = -prof if mode == "dark" else prof
        i = int(np.argmax(val))
        if val[i] - np.median(val) < min_contrast * (2 * along + 1) or i < 1 or i > len(offs) - 2:
            continue
        a_, b_, c_ = val[i - 1], val[i], val[i + 1]; den = a_ - 2 * b_ + c_
        pts.append(c + (offs[i] + (0.25 * (a_ - c_) / den if den else 0)) * nrm)
    return np.array(pts)


def robust_line(pts):
    keep = np.ones(len(pts), bool)
    for _ in range(4):
        m = pts[keep].mean(axis=0); d = np.linalg.svd(pts[keep] - m)[2][0]
        r = (pts - m) @ np.array([-d[1], d[0]])
        keep = np.abs(r) < 3 * (1.4826 * np.median(np.abs(r[keep])) + 1e-3) + 0.2
    return keep


def orange_line(img):
    o = img[..., 2].astype(np.float32) - img[..., 1].astype(np.float32); pts = []
    for x in range(0, img.shape[1], 8):
        col = o[1690:1800, x]; i = int(np.argmax(col))
        if col[i] > 60 and 3 <= i < 107:
            w = np.clip(col[i - 3:i + 4] - 30, 0, None)
            pts.append((x, 1690 + i - 3 + (w * np.arange(7)).sum() / w.sum()))
    return np.array(pts)


class Camera:
    """p = [f, k1, k2, rvec(3), tvec(3), net_h, post_xl, post_xr]"""

    def __init__(self, cx, cy):
        self.cx, self.cy = cx, cy

    @staticmethod
    def _cam(P, p):
        R, _ = cv2.Rodrigues(p[3:6])
        # the setup frame is mirrored (image-left = -x seen from +y): flip x for a right-handed camera
        return (np.asarray(P, float) * [-1, 1, 1]) @ R.T + p[6:9]

    def project(self, P, p):
        Pc = self._cam(P, p); x, y = Pc[:, 0] / Pc[:, 2], Pc[:, 1] / Pc[:, 2]
        r2 = x * x + y * y; d = 1 + p[1] * r2 + p[2] * r2 * r2
        return np.c_[self.cx + p[0] * x * d, self.cy + p[0] * y * d], Pc[:, 2]

    def undistort(self, pts, p):
        xd, yd = (pts[:, 0] - self.cx) / p[0], (pts[:, 1] - self.cy) / p[0]; x, y = xd.copy(), yd.copy()
        for _ in range(6):
            r2 = x * x + y * y; d = 1 + p[1] * r2 + p[2] * r2 * r2; x, y = xd / d, yd / d
        return np.c_[x, y]

    def line_res(self, p, pts, P0, P1, sig):
        A = self._cam([P0, P1], p); a, b = A[0, :2] / A[0, 2], A[1, :2] / A[1, 2]
        d = b - a; n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        return ((self.undistort(pts, p) - a) @ n) * p[0] / sig


def world_points(p):
    h = p[9]
    return {"tapeL": [-ANTENNA_X, 0, h - TOP_BAND], "tapeR": [ANTENNA_X, 0, h - TOP_BAND],
            "antTopL": [-ANTENNA_X, 0, h + ANTENNA_TIP], "antTopR": [ANTENNA_X, 0, h + ANTENNA_TIP],
            "botL": [-ANTENNA_X, 0, h - BOTTOM_BAND], "botR": [ANTENNA_X, 0, h - BOTTOM_BAND],
            "postL": [-p[10], 0, 0], "postR": [p[11], 0, 0], "farL": [-4.5, -9, 0], "farR": [4.5, -9, 0]}


def fit(cam, lines, manual, names):
    nb, ls, orl, y_or = lines

    def res(p):
        r = [cam.line_res(p, nb, [-6, 9, 0], [8, 9, 0], 0.8),
             cam.line_res(p, ls, [-4.5, 9, 0], [-4.5, -2, 0], 1.2),
             cam.line_res(p, orl, [-12, p[12], 0], [12, p[12], 0], 0.8)]
        W = world_points(p); Q, _ = cam.project([W[n] for n in names], p)
        r += [(q - manual[n][0]) / manual[n][1] for n, q in zip(names, Q)]
        return np.concatenate(r)

    C0 = np.array([-1.0, 14.0, 1.3]); fwd = np.array([0, -1, -0.03]); fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1]); right /= np.linalg.norm(right); down = np.cross(fwd, right)
    R0 = np.array([right, down, fwd]); rv = cv2.Rodrigues(R0)[0].ravel(); tv = -R0 @ (C0 * [-1, 1, 1])
    lo = np.r_[800, -1, -1, [-np.inf] * 6, 1.5, 4.5, 4.5, 9.5]; hi = np.r_[6000, 1, 1, [np.inf] * 6, 3.2, 7.5, 7.5, 16]
    best = None
    for f0 in (1800, 2600):
        sol = least_squares(res, np.r_[f0, 0, 0, rv, tv, 2.3, 5.2, 5.2, 13.0], bounds=(lo, hi),
                            loss="soft_l1", f_scale=2.0, max_nfev=3000)
        if best is None or sol.cost < best.cost:
            best = sol
    dof = max(1, len(best.fun) - len(best.x))
    cov = np.linalg.pinv(best.jac.T @ best.jac) * max(1.0, 2 * best.cost / dof)
    return best, np.sqrt(np.diag(cov))


def summarise(cam, sol, sd, manual, names, lines):
    p = sol.x; R, _ = cv2.Rodrigues(p[3:6]); C = (-R.T @ p[6:9]) * [-1, 1, 1]
    _, Z = cam.project([[0, 0, 1.5]], p)
    chk = {k: [-4.5 if k.endswith("L") else 4.5, -9, 0] for k in SETUP_FAR}
    Qc, _ = cam.project(list(chk.values()) + [[0, 0, 0], [0, -9, 0]], p)
    Qm, _ = cam.project([world_points(p)[n] for n in names], p)
    return {
        "focal_px": round(float(p[0]), 1), "focal_sigma_px": round(float(sd[0]), 1),
        "principal_point": [cam.cx, cam.cy], "k1": float(p[1]), "k2": float(p[2]),
        "rvec": p[3:6].tolist(), "tvec": p[6:9].tolist(),
        "camera_position_m": np.round(C, 3).tolist(), "camera_behind_near_end_line_m": round(float(C[1] - 9), 3),
        "net_height_m": round(float(p[9]), 3), "net_height_sigma_m": round(float(sd[9]), 3),
        "depth_to_net_centre_m": round(float(Z[0]), 3),
        "ball_diameter_at_net_px": round(BALL_D * float(p[0]) / float(Z[0]), 2),
        "centre_line_row_at_image_centre": round(float(Qc[2, 1]), 1),
        "far_end_line_centre_row": round(float(Qc[3, 1]), 1),
        "setup_far_corners_check": {k: {"setup_px": list(SETUP_FAR[k][0]), "model_px": np.round(q, 1).tolist()}
                                    for k, q in zip(chk, Qc[:2])},
        "point_residuals_px": {n: round(float(np.hypot(*(q - manual[n][0]))), 2) for n, q in zip(names, Qm)},
        "traced_points": {"near_end_line": len(lines[0]), "left_sideline": len(lines[1]), "orange_line": len(lines[2])},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--background", type=Path, help="cached background median PNG (written if missing)")
    ap.add_argument("--shift", type=float, nargs=2, default=None,
                    help="image shift of this video vs Khe4 (default: phase correlation against --reference)")
    ap.add_argument("--reference", type=Path, help="Khe4 background PNG for the automatic shift")
    ap.add_argument("--use-setup-far-corners", action="store_true", help="also fit the setup_1 far corners")
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()

    if a.background and a.background.exists():
        bg = cv2.imread(str(a.background))
    else:
        bg = background(a.video)
        if a.background:
            a.background.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(a.background), bg)
    g = bg.astype(np.float32).mean(axis=2)
    if a.shift is not None:
        shift = np.array(a.shift)
    elif a.reference:
        ref = cv2.imread(str(a.reference)).astype(np.float32).mean(axis=2)
        shift = np.array(cv2.phaseCorrelate(ref, g)[0])
    else:
        shift = np.zeros(2)

    nb = trace(g, np.array([420, 1586]) + shift, np.array([3780, 1580]) + shift, half=10); nb = nb[robust_line(nb)][::3]
    ls = trace(g, np.array([345, 1583]) + shift, np.array([715, 1408]) + shift, half=12); ls = ls[robust_line(ls)][::2]
    orl = orange_line(bg); orl = orl[robust_line(orl)][::3]
    lines = (nb, ls, orl, None)

    manual = {k: (np.array(v) + shift, s) for k, (v, s) in {**MANUAL, **SETUP_FAR}.items()}
    cam = Camera(bg.shape[1] / 2, bg.shape[0] / 2)
    variants = {
        "main": [n for n in MANUAL if n != "antTopL"],
        "with_left_antenna_tip": list(MANUAL),
        "with_setup_far_corners": [n for n in MANUAL if n != "antTopL"] + list(SETUP_FAR),
    }
    out = {"schema": "pnp_camera_fit_v1", "video": str(a.video), "image_shift_vs_khe4_px": shift.round(2).tolist(),
           "assumptions": {"antenna_x_m": ANTENNA_X, "top_band_centre_below_net_m": TOP_BAND,
                           "bottom_band_centre_below_net_m": BOTTOM_BAND, "antenna_tip_above_net_m": ANTENNA_TIP,
                           "principal_point": "image centre", "distortion": "radial k1, k2"},
           "label_source": "derived", "verified": False, "variants": {}}
    for name, names in variants.items():
        if name == "with_setup_far_corners" and not a.use_setup_far_corners:
            continue
        sol, sd = fit(cam, lines, manual, names)
        out["variants"][name] = summarise(cam, sol, sd, manual, names, lines)
        v = out["variants"][name]
        print(f"{name}: f {v['focal_px']} +/- {v['focal_sigma_px']} px, net h {v['net_height_m']} m, "
              f"camera {v['camera_position_m']} ({v['camera_behind_near_end_line_m']} m behind), "
              f"ball at net {v['ball_diameter_at_net_px']} px, centre line row {v['centre_line_row_at_image_centre']}")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
