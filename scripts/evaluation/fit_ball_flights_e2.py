"""Fit 3D ball flights between human contacts with a calibrated camera (E2).

Research tool for docs/ball_depth_pnp_research.md. Read-only on inputs; writes
one JSON report. Runs no model.

Inputs per video:
* camera: ``results/ball_depth_e0_20261211_v1/<stem>_camera.json`` (E0 fit),
  or a fixed-focal refit made with ``--refit-focal``;
* ball centres: observed points of a finished analysis (interpolated,
  reconstructed and missing frames are dropped);
* contacts: human ``events_enriched.json`` of ``data/full_video_gold``.

Each flight between two consecutive human contacts of one rally (plus a short
flight after the last contact) is fitted with gravity and quadratic drag
(``dv/dt = g - k|v|v``). The no-drag fit is linear in the start position and
velocity and gives the start; the drag model is then refined on pixel error
with a robust loss.

The contact depth is read from the end of the incoming flight and the start of
the outgoing one, each extrapolated to the contact frame and weighted by its
covariance. World frame as in E0: near end line y = +9, net y = 0, z up, so a
contact with y > 0 is on the camera (near, ``team_b``) side.

The side labels of ``data/contact_team_gold_v1`` are only scored, never used
to choose anything.

    python scripts/evaluation/fit_ball_flights_e2.py --help
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]
G = np.array([0.0, 0.0, -9.81])
KD = 0.035          # quadratic drag, 1/m (Volley3D)
SUB = 6             # integration sub-steps per frame
MARGIN = 2          # frames skipped next to each contact
MIN_POINTS = 8
MAX_RMS_PX = 6.0
TAIL_FRAMES = 30    # outgoing flight after the last contact of a rally


class Camera:
    def __init__(self, cam: dict, width: float, height: float):
        self.f, self.k1, self.k2 = cam["focal_px"], cam["k1"], cam["k2"]
        self.cx, self.cy = cam.get("principal_point", [width / 2, height / 2])
        self.R, _ = cv2.Rodrigues(np.array(cam["rvec"], float)); self.t = np.array(cam["tvec"], float)
        self.M = np.diag([-1.0, 1.0, 1.0])  # setup frame is mirrored, see fit_pnp_camera_setup1.py

    def to_cam(self, P):
        return (np.asarray(P, float) @ self.M) @ self.R.T + self.t

    def project(self, P):
        Pc = self.to_cam(P); x, y = Pc[..., 0] / Pc[..., 2], Pc[..., 1] / Pc[..., 2]
        r2 = x * x + y * y; d = 1 + self.k1 * r2 + self.k2 * r2 * r2
        return np.stack([self.cx + self.f * x * d, self.cy + self.f * y * d], -1)

    def normalise(self, uv):
        uv = np.asarray(uv, float); xd, yd = (uv[:, 0] - self.cx) / self.f, (uv[:, 1] - self.cy) / self.f
        x, y = xd.copy(), yd.copy()
        for _ in range(6):
            r2 = x * x + y * y; d = 1 + self.k1 * r2 + self.k2 * r2 * r2; x, y = xd / d, yd / d
        return np.c_[x, y]

    def floor_point(self, uv):
        q = self.normalise([uv])[0]; Rw = self.M @ self.R.T  # camera -> world direction
        C = -(self.R.T @ self.t) @ self.M
        d = Rw @ np.array([q[0], q[1], 1.0]); s = -C[2] / d[2]
        return C + s * d


def simulate(theta, ts, kd=KD):
    """theta (B, 6) -> positions (B, len(ts), 3); ts start at 0, frame spacing."""
    theta = np.atleast_2d(theta); p = theta[:, :3].copy(); v = theta[:, 3:].copy()
    out = np.empty((theta.shape[0], len(ts), 3)); out[:, 0] = p
    for i in range(1, len(ts)):
        h = (ts[i] - ts[i - 1]) / SUB
        for _ in range(SUB):
            a = G - kd * np.linalg.norm(v, axis=1, keepdims=True) * v
            v = v + a * h; p = p + v * h
        out[:, i] = p
    return out


def linear_init(cam, ts, uv):
    """No-drag projectile: (r1 - x r3)·P(t) = x t3 - t1 is linear in p0, v0."""
    q = cam.normalise(uv); Rm = cam.R @ cam.M  # world -> camera rotation including mirror
    rows, rhs = [], []
    for (x, y), t in zip(q, ts):
        for k, c in ((0, x), (1, y)):
            a = Rm[k] - c * Rm[2]
            rows.append(np.r_[a, a * t]); rhs.append(c * cam.t[2] - cam.t[k] - a @ (0.5 * G * t * t))
    sol, *_ = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)
    return sol


def fit_flight(cam, frames, uv, fps, kd=KD):
    ts = (frames - frames[0]) / fps; uv = np.asarray(uv, float)
    full_ts = ts
    theta0 = linear_init(cam, ts, uv)

    def res(theta):
        return (cam.project(simulate(theta, full_ts, kd)[0]) - uv).ravel()

    def jac(theta):
        eps = np.array([1e-4] * 3 + [1e-3] * 3)
        B = np.vstack([theta] + [theta + np.eye(6)[i] * eps[i] for i in range(6)])
        P = simulate(B, full_ts, kd); Q = cam.project(P).reshape(7, -1)
        return ((Q[1:] - Q[0]) / eps[:, None]).T

    sol = least_squares(res, theta0, jac=jac, loss="soft_l1", f_scale=3.0, max_nfev=60)
    r = sol.fun.reshape(-1, 2); rms = float(np.sqrt(np.mean(np.sum(r * r, 1))))
    sig = max(rms / np.sqrt(2), 1.0)
    J = sol.jac; cov = np.linalg.pinv(J.T @ J) * sig * sig
    return sol.x, cov, rms


def position_at(theta, cov, dt, kd=KD):
    """Position at time dt (s, may be negative) after the flight start, and its covariance."""
    n = max(2, int(abs(dt) * 120) + 2); ts = np.linspace(0, dt, n)  # dt < 0 integrates backwards
    eps = np.array([1e-4] * 3 + [1e-3] * 3)
    B = np.vstack([theta] + [theta + np.eye(6)[i] * eps[i] for i in range(6)])
    P = simulate_signed(B, ts, kd)[:, -1]
    Jp = ((P[1:] - P[0]) / eps[:, None]).T
    return P[0], Jp @ cov @ Jp.T


def simulate_signed(theta, ts, kd):
    theta = np.atleast_2d(theta); p = theta[:, :3].copy(); v = theta[:, 3:].copy()
    out = np.empty((theta.shape[0], len(ts), 3)); out[:, 0] = p
    for i in range(1, len(ts)):
        h = ts[i] - ts[i - 1]
        a = G - kd * np.linalg.norm(v, axis=1, keepdims=True) * v
        v = v + a * h; p = p + v * h
        out[:, i] = p
    return out


def observed_ball(ann_path: Path):
    frames = json.loads(ann_path.read_text())["frames"]; obs = {}
    for fr in frames:
        b = fr.get("ball")
        if b is None or fr.get("ball_interp") or fr.get("ball_reconstructed") or fr.get("ball_out_of_frame"):
            continue
        obs[int(fr["f"])] = (float(b[0]), float(b[1]))
    return obs


def contacts(events_path: Path):
    ev = json.loads(events_path.read_text())["events"]; by = defaultdict(list)
    for e in ev:
        if e.get("rally_id"):
            by[e["rally_id"]].append(e)
    for r in by.values():
        r.sort(key=lambda e: e["frame"])
    return by


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stems", nargs="+", default=["Khe4P8QcJkg_5_4k", "j0gRhgFCgIs_4_4k", "j3BO9GgUFBI_3_4k"])
    ap.add_argument("--camera-dir", type=Path, default=ROOT / "results/ball_depth_e0_20261211_v1")
    ap.add_argument("--camera-variant", default="main")
    ap.add_argument("--focal-override", type=str, default=None,
                    help="use <stem>_camera_f<N>.json written by check_pnp_camera_player_height.py --save")
    ap.add_argument("--analyses-dir", type=Path, default=ROOT / "results/gold_ball_size_capture_20261109_v1")
    ap.add_argument("--gold-dir", type=Path, default=ROOT / "data/full_video_gold")
    ap.add_argument("--labels", type=Path, default=ROOT / "data/contact_team_gold_v1/labels.json")
    ap.add_argument("--drag", type=float, default=KD)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    if a.output.exists():
        sys.exit(f"refusing to overwrite {a.output}")

    labels = json.loads(a.labels.read_text())["labels"]
    report = {"schema": "ball_flight_fit_e2_v1", "label_source": "derived", "verified": False,
              "drag_per_m": a.drag, "camera_variant": a.camera_variant, "focal_override": a.focal_override,
              "videos": {}}
    for stem in a.stems:
        cam_file = a.camera_dir / (f"{stem}_camera_f{a.focal_override}.json" if a.focal_override else f"{stem}_camera.json")
        cj = json.loads(cam_file.read_text())
        cam = Camera(cj["variants"][a.camera_variant] if "variants" in cj else cj, 3840, 2160)
        ann = next((a.analyses_dir / stem).glob("*_annotations.json"), None) or a.analyses_dir / f"{stem}_annotations.json"
        fps = json.loads(ann.read_text())["fps"]
        obs = observed_ball(ann)
        rallies = contacts(a.gold_dir / stem / "derived_7d09206_v2" / "events_enriched.json")
        flights = []
        for rid, evs in rallies.items():
            bounds = [(evs[i], evs[i + 1]["frame"]) for i in range(len(evs) - 1)] + [(evs[-1], evs[-1]["frame"] + TAIL_FRAMES)]
            for e0, f_end in bounds:
                fa, fb = e0["frame"] + MARGIN, f_end - MARGIN
                fr = np.array([f for f in range(fa, fb + 1) if f in obs])
                rec = {"rally": rid, "from_frame": e0["frame"], "to_frame": f_end, "from_type": e0["event_type"],
                       "n": int(len(fr))}
                if len(fr) < MIN_POINTS:
                    rec["status"] = "too_few_points"; flights.append(rec); continue
                uv = np.array([obs[f] for f in fr])
                try:
                    theta, cov, rms = fit_flight(cam, fr.astype(float), uv, fps, a.drag)
                except Exception as exc:  # noqa: BLE001 - research report keeps going
                    rec["status"] = f"fit_failed: {exc}"; flights.append(rec); continue
                rec.update(status="ok" if rms <= MAX_RMS_PX else "high_rms", rms_px=round(rms, 2),
                           first_frame=int(fr[0]), last_frame=int(fr[-1]))
                p_from, c_from = position_at(theta, cov, (e0["frame"] - fr[0]) / fps, a.drag)
                p_to, c_to = position_at(theta, cov, (f_end - fr[0]) / fps, a.drag)
                rec["at_from"] = {"xyz": np.round(p_from, 3).tolist(), "sigma": np.round(np.sqrt(np.diag(c_from)), 3).tolist()}
                rec["at_to"] = {"xyz": np.round(p_to, 3).tolist(), "sigma": np.round(np.sqrt(np.diag(c_to)), 3).tolist()}
                # net crossing: height where the fitted path passes y = 0
                P = simulate(theta, (np.arange(fr[0], fb + 1) - fr[0]) / fps, a.drag)[0]
                cross = np.where(np.sign(P[:-1, 1]) != np.sign(P[1:, 1]))[0]
                if len(cross):
                    i = cross[0]; w = P[i, 1] / (P[i, 1] - P[i + 1, 1]); rec["net_cross_z"] = round(float(P[i, 2] + w * (P[i + 1, 2] - P[i, 2])), 3)
                flights.append(rec)
        # contact depth
        by_from = {(f["rally"], f["from_frame"]): f for f in flights}
        by_to = {(f["rally"], f["to_frame"]): f for f in flights}
        rows = []
        for rid, evs in rallies.items():
            for e in evs:
                est = []
                for src, f in (("incoming", by_to.get((rid, e["frame"]))), ("outgoing", by_from.get((rid, e["frame"])))):
                    if f and f.get("status") == "ok":
                        side = f["at_to"] if src == "incoming" else f["at_from"]
                        est.append((src, side["xyz"][1], max(side["sigma"][1], 0.05), side["xyz"][2]))
                key = f"{stem}:{e['frame']}:"
                lab = next((v["team"] for k, v in labels.items() if k.startswith(key)), None)
                row = {"frame": e["frame"], "type": e["event_type"], "human_team_side": e.get("team_side"),
                       "label": lab, "estimates": [{"source": s, "y": round(y, 3), "sigma_y": round(sg, 3), "z": round(z, 3)} for s, y, sg, z in est]}
                if est:
                    w = np.array([1 / s ** 2 for _, _, s, _ in est]); ys = np.array([y for _, y, _, _ in est])
                    row["y"] = round(float((w * ys).sum() / w.sum()), 3); row["sigma_y"] = round(float(1 / np.sqrt(w.sum())), 3)
                    row["z"] = round(float(np.mean([z for *_, z in est])), 3)
                    row["side"] = "team_b" if row["y"] > 0 else "team_a"
                rows.append(row)
        report["videos"][stem] = {"camera": str(cam_file), "analysis": str(ann), "observed_ball_frames": len(obs),
                                  "flights": flights, "contacts": rows}
        ok = sum(f.get("status") == "ok" for f in flights)
        print(f"{stem}: flights {len(flights)}, ok {ok}, contacts {len(rows)}, with depth {sum('y' in r for r in rows)}")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
