"""Can metric player height separate teammates? (diagnostic, no inference)

For each saved analysis: build the world -> image court homography from
``court_corners``, recover a pinhole camera (principal point at the image
centre, square pixels) whose focal length makes the projected net tape match
the observed tape at ``net_height_m``, then measure, for standing poses only,
the metric height of the shoulder midpoint above the floor at the ankle
position. Stature ~ shoulder height / 0.818.

Reports per-frame noise, per-tracklet medians, per-roster-ID spread and how
often a tracklet's height picks its own automatic roster ID among teammates.
Reads annotations only; writes a fresh output directory.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

WORLD = np.array([(-4.5, -9.0), (4.5, -9.0), (4.5, 9.0), (-4.5, 9.0)])
SHOULDER_TO_STATURE = 0.818
L_SH, R_SH, L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN = 5, 6, 11, 12, 13, 14, 15, 16


def dlt(world, image):
    rows = []
    for (wx, wy), (ix, iy) in zip(world, image):
        rows.append([wx, wy, 1, 0, 0, 0, -ix * wx, -ix * wy])
        rows.append([0, 0, 0, wx, wy, 1, -iy * wx, -iy * wy])
    h = np.linalg.solve(np.array(rows, float), np.asarray(image, float).reshape(-1))
    return np.append(h, 1.0).reshape(3, 3)


def project(P, X):
    v = P @ X
    return v[:2] / v[2]


def camera_for_focal(H, f, cx, cy):
    """3x4 projection whose floor plane equals H, for focal f (pixels)."""
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    A = np.linalg.solve(K, H)
    lam = 2.0 / (np.linalg.norm(A[:, 0]) + np.linalg.norm(A[:, 1]))
    if lam * A[2, 2] < 0:
        lam = -lam
    r1, r2 = lam * A[:, 0], lam * A[:, 1]
    r3 = np.cross(r1, r2)
    r3 /= np.linalg.norm(r3)
    p3 = K @ r3 / lam
    P = np.column_stack([H[:, 0], H[:, 1], p3, H[:, 2]])
    floor = project(P, np.array([0, 0, 0, 1.0]))
    if project(P, np.array([0, 0, 1, 1.0]))[1] > floor[1]:  # +z must go up in the image
        P[:, 2] = -p3
    ortho = abs(float(np.dot(r1, r2))) + abs(np.linalg.norm(A[:, 0]) / np.linalg.norm(A[:, 1]) - 1)
    return P, ortho


def fit_camera(a):
    H = dlt(WORLD, a["court_corners"])
    w, h = a["frame_width"], a["frame_height"]
    cx, cy = w / 2.0, h / 2.0
    net_h = float(a.get("net_height_m") or 2.43)
    floor_c = project(np.column_stack([H[:, 0], H[:, 1], np.zeros(3), H[:, 2]]), np.array([0, 0, 0, 1.0]))
    tape_y = float(a["net_tape_top"] if a.get("net_tape_top") is not None else a["net_y"])
    if a.get("net_floor_left") and a.get("net_floor_right"):
        (x1, y1), (x2, y2) = a["net_floor_left"], a["net_floor_right"]
        floor_line_y = y1 + (floor_c[0] - x1) / (x2 - x1) * (y2 - y1)
    else:
        floor_line_y = None
    best = None
    for f in np.geomspace(0.2 * w, 8 * w, 4000):
        P, ortho = camera_for_focal(H, f, cx, cy)
        y = project(P, np.array([0, 0, net_h, 1.0]))[1]
        err = abs(y - tape_y)
        if best is None or err < best[0]:
            best = (err, f, P, ortho)
    err, f, P, ortho = best
    return {"H": H, "P": P, "focal": f, "tape_err_px": err, "ortho": ortho, "net_h": net_h,
            "floor_centre_y_H": float(floor_c[1]), "floor_line_y": floor_line_y, "tape_y": tape_y,
            "net_px": (floor_line_y or floor_c[1]) - tape_y}


def knee_angle(kp, hip, knee, ankle):
    a, b, c = kp[hip, :2], kp[knee, :2], kp[ankle, :2]
    u, v = a - b, c - b
    return np.degrees(np.arccos(np.clip(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9), -1, 1)))


def standing_height(pose, cam, w, h, conf=0.5):
    kp = np.asarray(pose["kp"], float)
    if kp.shape != (17, 3):
        return None
    need = [L_SH, R_SH, L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN]
    if np.any(kp[need, 2] < conf):
        return None
    x1, y1, x2, y2 = pose["bb"]
    if x1 < 4 or y1 < 4 or x2 > w - 4 or y2 > h - 4:
        return None
    if min(knee_angle(kp, L_HIP, L_KN, L_AN), knee_angle(kp, R_HIP, R_KN, R_AN)) < 160:
        return None
    sh, hip, an = kp[[L_SH, R_SH], :2].mean(0), kp[[L_HIP, R_HIP], :2].mean(0), kp[[L_AN, R_AN], :2].mean(0)
    torso = sh - hip
    if abs(torso[0]) > 0.35 * abs(torso[1]) or torso[1] >= 0:
        return None
    leg = an[1] - hip[1]
    if leg <= 0 or abs(kp[L_AN, 1] - kp[R_AN, 1]) > 0.2 * leg:
        return None
    Hinv = np.linalg.inv(cam["H"])
    g = Hinv @ np.array([an[0], an[1], 1.0])
    X, Y = g[0] / g[2], g[1] / g[2]
    if abs(X) > 6 or abs(Y) > 13:
        return None
    P = cam["P"]
    base = P @ np.array([X, Y, 0, 1.0])
    y = sh[1]
    height = (y * base[2] - base[1]) / (P[1, 2] - y * P[2, 2])
    return {"shoulder_m": float(height), "stature_m": float(height / SHOULDER_TO_STATURE), "X": float(X), "Y": float(Y)}


def analyse(path, min_frames):
    a = json.loads(Path(path).read_bytes())
    cam = fit_camera(a)
    w, h = a["frame_width"], a["frame_height"]
    per_track = defaultdict(list)
    for fr in a["frames"]:
        for pose in fr.get("poses") or []:
            pid = pose.get("player_id")
            if not pid or pose.get("team_id") != "observed_team":
                continue
            est = standing_height(pose, cam, w, h)
            if est and 1.0 < est["stature_m"] < 2.4:
                per_track[(pose["id"], pid)].append((fr["f"], est["stature_m"], est["Y"]))
    tracks = []
    for (raw, pid), rows in per_track.items():
        if len(rows) < min_frames:
            continue
        s = np.array([r[1] for r in rows])
        tracks.append({"raw_id": raw, "player_id": pid, "n": len(rows), "median": float(np.median(s)),
                       "iqr": float(np.subtract(*np.percentile(s, [75, 25]))), "mean_depth_y": float(np.mean([r[2] for r in rows])),
                       "first_frame": rows[0][0]})
    return a, cam, per_track, tracks


def summarise(name, cam, per_track, tracks):
    by_id = defaultdict(list)
    for t in tracks:
        by_id[t["player_id"]].append(t)
    frames_by_id = defaultdict(list)
    for (raw, pid), rows in per_track.items():
        frames_by_id[pid] += [r[1] for r in rows]
    ids = {pid: {"tracklets": len(ts), "frames": len(frames_by_id[pid]),
                 "median_m": float(np.median(frames_by_id[pid])),
                 "tracklet_medians": sorted(round(t["median"], 3) for t in ts)}
           for pid, ts in sorted(by_id.items())}
    # within-ID tracklet spread vs between-ID spread
    resid = [t["median"] - ids[t["player_id"]]["median_m"] for t in tracks]
    within = float(np.std(resid)) if resid else None
    between = float(np.std([v["median_m"] for v in ids.values()])) if ids else None
    # leave-one-tracklet-out nearest-height ID among teammates
    correct = total = 0
    for i, t in enumerate(tracks):
        refs = {}
        for pid in ids:
            vals = [u["median"] for j, u in enumerate(tracks) if j != i and u["player_id"] == pid]
            if vals:
                refs[pid] = float(np.median(vals))
        if t["player_id"] not in refs or len(refs) < 2:
            continue
        total += 1
        correct += min(refs, key=lambda p: abs(refs[p] - t["median"])) == t["player_id"]
    # depth bias: residual per frame vs court depth
    ys, rs = [], []
    for (raw, pid), rows in per_track.items():
        if pid in ids:
            for _, s, y in rows:
                ys.append(abs(y)); rs.append(s - ids[pid]["median_m"])
    slope = float(np.polyfit(ys, rs, 1)[0]) if len(ys) > 10 else None
    frame_noise = float(np.median([np.std([r[1] for r in rows]) for rows in per_track.values() if len(rows) >= 5]))
    out = {"camera": {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in cam.items()
                      if k not in {"H", "P"}},
           "ids": ids, "tracklets": len(tracks), "within_id_tracklet_sd_m": within,
           "between_id_sd_m": between, "frame_sd_within_tracklet_m": frame_noise,
           "loo_tracklet_nearest_id": {"correct": correct, "total": total,
                                       "chance": (1.0 / max(1, len(ids)))},
           "depth_bias_m_per_m": slope}
    print(f"\n== {name}: focal {cam['focal']:.0f}px tape err {cam['tape_err_px']:.1f}px ortho {cam['ortho']:.3f} "
          f"floor(H) {cam['floor_centre_y_H']:.0f} floor(line) {cam['floor_line_y']} tape {cam['tape_y']:.0f}")
    for pid, v in ids.items():
        print(f"  {pid:4} tracklets {v['tracklets']:3d} frames {v['frames']:5d} median {v['median_m']:.3f} "
              f"tracklets {v['tracklet_medians'][:12]}")
    print(f"  frame sd {frame_noise:.3f}  tracklet sd within ID {within:.3f}  between IDs {between:.3f}  "
          f"LOO nearest-ID {correct}/{total} (chance {1 / max(1, len(ids)):.2f})  depth bias {slope}")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--annotations", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--min-frames", type=int, default=10)
    args = p.parse_args()
    if args.output.exists():
        raise SystemExit("Choose a fresh output directory")
    args.output.mkdir(parents=True)
    summary = {}
    for path in args.annotations:
        a, cam, per_track, tracks = analyse(path, args.min_frames)
        name = Path(path).name.replace("_annotations.json", "")
        summary[name] = summarise(name, cam, per_track, tracks)
        (args.output / f"{name}_tracklets.json").write_text(json.dumps(tracks, indent=1))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
