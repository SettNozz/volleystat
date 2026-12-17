"""Check and use the E1 ball diameter: calibration on flights, joint fits, side.

Research tool for docs/ball_depth_pnp_research.md. Read-only on inputs; writes
JSON reports in the E2 format (so ``summary_e2_by_label.py`` scores them on the
same human labels). Runs no model.

1. Calibration without labels: every E2 flight (centres only, human contact
   bounds) predicts ``d_pred = f * 0.21 / Z`` per frame. A robust line
   ``d_meas = a * d_pred + b`` is fitted leave-one-video-out (a: scale, b: edge
   / PSF inflation); residual spread says how precise one frame is.
2. Variants written as ``e1_<name>.json``:
   * ``centres``: E2 reproduction (sanity);
   * ``joint``: flight fit on centres + calibrated size, same bounds;
   * ``joint_short``: same, but flights with >= 4 points are allowed when they
     have >= 3 good sizes (blocks, quick sets);
   * ``box_joint`` / ``box_joint_short``: the same with the cached detector box
     (imgsz 1280, longer side) as the size, i.e. the same-centres box baseline.
3. Size-only side per contact (no flight model): median depth of the nearest
   good sizes on each side of the contact; written as ``e1_sizeonly_<src>.json``.

    python scripts/evaluation/evaluate_ball_diameter_e1.py --help
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fit_ball_flights_e2 as e2  # noqa: E402

D_BALL = 0.21


def good_fit(r, args):
    return ("d_eq_px" in r and r.get("status", 0) > 0 and r["snr"] >= args.min_snr
            and (args.allow_pose_overlap or not r["pose_overlap"]) and r["masked_frac"] < 0.6
            and 6 < r["d_eq_px"] < 150 and r["alpha"] * r.get("_f", 1) < 59.5
            and (r.get("d_eq_sigma_px") or 0) < args.max_size_sigma)


def box_size(r):
    b = r.get("box1280") or r.get("box1920")  # j3B has only the 1920 stage cached
    return None if not b else max(b[2] - b[0], b[3] - b[1])


def cam_depth(cam, P):
    return cam.to_cam(P)[..., 2]


def ray_point(cam, uv, Z):
    q = cam.normalise([uv])[0]; Pc = np.array([q[0] * Z, q[1] * Z, Z])
    return ((Pc - cam.t) @ cam.R) @ cam.M


def fit_joint(cam, frames, uv, sizes, fps, sig_px, sig_d, theta0=None, kd=e2.KD):
    """Centres (px) + sizes (calibrated d_eq px, NaN = missing)."""
    ts = (frames - frames[0]) / fps
    if theta0 is None:
        theta0 = e2.linear_init(cam, ts, uv)
        if len(frames) < 8 and np.isfinite(sizes).sum() >= 3:  # short: start depth from size
            k = np.where(np.isfinite(sizes))[0]
            P = [ray_point(cam, uv[i], cam.f * D_BALL / sizes[i]) for i in k]
            P = np.array(P); tt = ts[k]
            A = np.c_[np.ones_like(tt), tt]
            sol = np.linalg.lstsq(A, P - 0.5 * e2.G * tt[:, None] ** 2, rcond=None)[0]
            theta0 = np.r_[sol[0], sol[1]]
    has = np.isfinite(sizes)

    def res(theta):
        P = e2.simulate(theta, ts, kd)[0]
        r1 = ((cam.project(P) - uv) / sig_px).ravel()
        dp = cam.f * D_BALL / np.maximum(cam_depth(cam, P), 0.3)
        r2 = ((dp / sizes - 1.0) / sig_d)[has]  # size noise is relative (sig_d = relative MAD)
        return np.r_[r1, r2]

    sol = least_squares(res, theta0, loss="soft_l1", f_scale=2.0, max_nfev=200, x_scale="jac")
    r = sol.fun; npx = 2 * len(frames)
    rms_px = float(np.sqrt(np.mean((r[:npx] * sig_px) ** 2)))
    s2 = max(float(np.mean(r * r)), 1.0)
    cov = np.linalg.pinv(sol.jac.T @ sol.jac) * s2
    return sol.x, cov, rms_px


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stems", nargs="+", default=["Khe4P8QcJkg_5_4k", "j0gRhgFCgIs_4_4k", "j3BO9GgUFBI_3_4k"])
    ap.add_argument("--diameter-dir", type=Path, required=True)
    ap.add_argument("--camera-dir", type=Path, default=ROOT / "results/ball_depth_e0_20261211_v1")
    ap.add_argument("--analyses-dir", type=Path, default=ROOT / "results/gold_ball_size_capture_20261109_v1")
    ap.add_argument("--gold-dir", type=Path, default=ROOT / "data/full_video_gold")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--min-snr", type=float, default=4.0)
    ap.add_argument("--max-size-sigma", type=float, default=1.5)
    ap.add_argument("--allow-pose-overlap", action="store_true")
    ap.add_argument("--window", type=int, default=8, help="size-only: frames each side of a contact")
    a = ap.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("centres", "joint", "joint_short", "box_joint", "box_joint_short", "sizeonly_fit", "sizeonly_box"):
        if (a.output_dir / f"e1_{name}.json").exists():
            sys.exit(f"refusing to overwrite e1_{name}.json")

    data = {}
    for stem in a.stems:
        cj = json.loads((a.camera_dir / f"{stem}_camera.json").read_text())["variants"]["main"]
        cam = e2.Camera(cj, 3840, 2160)
        ann = next((a.analyses_dir / stem).glob("*_annotations.json"))
        fps = json.loads(ann.read_text())["fps"]
        obs = e2.observed_ball(ann)
        rallies = e2.contacts(a.gold_dir / stem / "derived_7d09206_v2" / "events_enriched.json")
        dj = json.loads((a.diameter_dir / f"{stem}_diameter.json").read_text())
        rows = {r["f"]: r for r in dj["rows"]}
        for r in rows.values():
            r["_f"] = cam.f
        data[stem] = dict(cam=cam, fps=fps, obs=obs, rallies=rallies, rows=rows)

    # ---- 1. flights on centres only, per-frame predicted size
    pairs = []  # stem, frame, d_pred, d_fit, d_box, speed
    flights = {}
    for stem, d in data.items():
        cam, obs, fps = d["cam"], d["obs"], d["fps"]; fl = []
        for rid, evs in d["rallies"].items():
            bounds = [(evs[i], evs[i + 1]["frame"]) for i in range(len(evs) - 1)] + [(evs[-1], evs[-1]["frame"] + e2.TAIL_FRAMES)]
            for e0, f_end in bounds:
                fr = np.array([f for f in range(e0["frame"] + e2.MARGIN, f_end - e2.MARGIN + 1) if f in obs])
                rec = {"rally": rid, "from_frame": e0["frame"], "to_frame": f_end, "frames": fr}
                fl.append(rec)
                if len(fr) < e2.MIN_POINTS:
                    continue
                uv = np.array([obs[f] for f in fr])
                try:
                    theta, cov, rms = e2.fit_flight(cam, fr.astype(float), uv, fps)
                except Exception:  # noqa: BLE001
                    continue
                rec.update(theta=theta, cov=cov, rms=rms)
                if rms > e2.MAX_RMS_PX or len(fr) < 15:
                    continue
                P = e2.simulate(theta, (fr - fr[0]) / fps)[0]
                dp = cam.f * D_BALL / cam_depth(cam, P)
                for f, x in zip(fr, dp):
                    r = d["rows"].get(int(f))
                    if r is None:
                        continue
                    pairs.append((stem, int(f), float(x), r.get("d_eq_px") if good_fit(r, a) else None, box_size(r),
                                  r["speed_px"]))
        flights[stem] = fl
        print(stem, "flights", len(fl), "fitted", sum("theta" in f for f in fl), flush=True)

    report = {"schema": "ball_diameter_e1_eval_v1", "label_source": "derived", "verified": False,
              "filters": {"min_snr": a.min_snr, "max_size_sigma": a.max_size_sigma, "allow_pose_overlap": a.allow_pose_overlap},
              "calibration": {}}
    calib = {}
    for src, col in (("fit", 3), ("box", 4)):
        for held in a.stems:
            tr = np.array([(p[2], p[col]) for p in pairs if p[0] != held and p[col] is not None])
            te = np.array([(p[2], p[col]) for p in pairs if p[0] == held and p[col] is not None])
            ab = np.polyfit(tr[:, 0], tr[:, 1], 1)
            for _ in range(5):  # robust refit
                rr = tr[:, 1] - np.polyval(ab, tr[:, 0]); s = 1.4826 * np.median(np.abs(rr))
                k = np.abs(rr) < 3 * s; ab = np.polyfit(tr[k, 0], tr[k, 1], 1)
            rt = (te[:, 1] - ab[1]) / ab[0] - te[:, 0]  # corrected minus predicted, px
            rel = rt / te[:, 0]
            calib[(src, held)] = ab
            report["calibration"][f"{src}:{held}"] = {
                "a": round(float(ab[0]), 4), "b": round(float(ab[1]), 3), "n_test": int(len(te)),
                "resid_mad_px": round(float(1.4826 * np.median(np.abs(rt - np.median(rt)))), 3),
                "resid_median_px": round(float(np.median(rt)), 3),
                "rel_mad": round(float(1.4826 * np.median(np.abs(rel - np.median(rel)))), 4)}
        # residual vs predicted size bins (all videos, LOVO-corrected)
        bins = {}
        for lo, hi in ((0, 25), (25, 30), (30, 35), (35, 45), (45, 200)):
            rr = [((p[col] - calib[(src, p[0])][1]) / calib[(src, p[0])][0] - p[2]) for p in pairs
                  if p[col] is not None and lo <= p[2] < hi]
            if rr:
                rr = np.array(rr)
                bins[f"{lo}-{hi}"] = {"n": len(rr), "median": round(float(np.median(rr)), 3),
                                      "mad": round(float(1.4826 * np.median(np.abs(rr - np.median(rr)))), 3)}
        report["calibration"][f"{src}:by_predicted_size"] = bins
        cov = sum(p[col] is not None for p in pairs)
        report["calibration"][f"{src}:coverage"] = f"{cov}/{len(pairs)}"
    print(json.dumps(report["calibration"], indent=1), flush=True)

    sig_d = {}
    for src in ("fit", "box"):
        mads = [report["calibration"][f"{src}:{s}"]["rel_mad"] for s in a.stems]
        sig_d[src] = float(np.median(mads))

    def sizes_for(stem, fr, src):
        d = data[stem]; ab = calib[(src, stem)]; out = np.full(len(fr), np.nan)
        for i, f in enumerate(fr):
            r = d["rows"].get(int(f))
            if r is None:
                continue
            v = (r.get("d_eq_px") if good_fit(r, a) else None) if src == "fit" else box_size(r)
            if v is not None:
                out[i] = (v - ab[1]) / ab[0]
        return out

    def run_variant(name, src, min_points):
        out = {"schema": "ball_diameter_e1_flights_v1", "variant": name, "size_source": src, "videos": {}}
        for stem, d in data.items():
            cam, obs, fps = d["cam"], d["obs"], d["fps"]; recs = []
            for fl in flights[stem]:
                fr = fl["frames"]; rec = {"rally": fl["rally"], "from_frame": fl["from_frame"], "to_frame": fl["to_frame"], "n": int(len(fr))}
                recs.append(rec)
                if len(fr) < min_points:
                    rec["status"] = "too_few_points"; continue
                uv = np.array([obs[f] for f in fr])
                if src is None:
                    if "theta" not in fl:
                        rec["status"] = "no_fit"; continue
                    theta, cov, rms = fl["theta"], fl["cov"], fl["rms"]
                else:
                    sz = sizes_for(stem, fr, src)
                    if len(fr) < e2.MIN_POINTS and np.isfinite(sz).sum() < 3:
                        rec["status"] = "too_few_sizes"; continue
                    try:
                        theta, cov, rms = fit_joint(cam, fr.astype(float), uv, sz, fps, 1.5, sig_d[src],
                                                    fl.get("theta") if len(fr) >= e2.MIN_POINTS else None)
                    except Exception as exc:  # noqa: BLE001
                        rec["status"] = f"fit_failed: {exc}"; continue
                    rec["n_sizes"] = int(np.isfinite(sz).sum())
                rec["status"] = "ok" if rms <= e2.MAX_RMS_PX else "high_rms"; rec["rms_px"] = round(rms, 2)
                for key, fb in (("at_from", fl["from_frame"]), ("at_to", fl["to_frame"])):
                    p, c = e2.position_at(theta, cov, (fb - fr[0]) / fps)
                    rec[key] = {"xyz": np.round(p, 3).tolist(), "sigma": np.round(np.sqrt(np.abs(np.diag(c))), 3).tolist()}
            by_from = {(f["rally"], f["from_frame"]): f for f in recs}
            by_to = {(f["rally"], f["to_frame"]): f for f in recs}
            rows = []
            for rid, evs in d["rallies"].items():
                for e in evs:
                    est = []
                    for s, f in (("incoming", by_to.get((rid, e["frame"]))), ("outgoing", by_from.get((rid, e["frame"])))):
                        if f and f.get("status") == "ok":
                            side = f["at_to"] if s == "incoming" else f["at_from"]
                            est.append((s, side["xyz"][1], max(side["sigma"][1], 0.05), side["xyz"][2]))
                    row = {"frame": e["frame"], "type": e["event_type"],
                           "estimates": [{"source": s, "y": round(y, 3), "sigma_y": round(sg, 3), "z": round(z, 3)} for s, y, sg, z in est]}
                    if est:
                        w = np.array([1 / s ** 2 for _, _, s, _ in est]); ys = np.array([y for _, y, _, _ in est])
                        row["y"] = round(float((w * ys).sum() / w.sum()), 3); row["sigma_y"] = round(float(1 / np.sqrt(w.sum())), 3)
                        row["side"] = "team_b" if row["y"] > 0 else "team_a"
                    rows.append(row)
            out["videos"][stem] = {"flights": recs, "contacts": rows}
        (a.output_dir / f"e1_{name}.json").write_text(json.dumps(out, indent=0))
        print("wrote", name, flush=True)

    run_variant("centres", None, e2.MIN_POINTS)
    run_variant("joint", "fit", e2.MIN_POINTS)
    run_variant("joint_short", "fit", 4)
    run_variant("box_joint", "box", e2.MIN_POINTS)
    run_variant("box_joint_short", "box", 4)

    # ---- 3. size only, no flight model
    for src in ("fit", "box"):
        out = {"schema": "ball_diameter_e1_sizeonly_v1", "size_source": src, "videos": {}}
        for stem, d in data.items():
            cam, obs = d["cam"], d["obs"]; rows = []
            for rid, evs in d["rallies"].items():
                for e in evs:
                    est = []
                    for s, rng in (("incoming", range(e["frame"] - e2.MARGIN - a.window, e["frame"] - e2.MARGIN)),
                                   ("outgoing", range(e["frame"] + e2.MARGIN + 1, e["frame"] + e2.MARGIN + 1 + a.window))):
                        fr = [f for f in rng if f in obs]
                        sz = sizes_for(stem, fr, src)
                        k = np.isfinite(sz)
                        if k.sum() < 2:
                            continue
                        ys = [ray_point(cam, obs[f], cam.f * D_BALL / v)[1] for f, v in zip(np.array(fr)[k], sz[k])]
                        # nearest frames dominate: take the 3 closest to the contact
                        order = np.argsort(np.abs(np.array(fr)[k] - e["frame"]))[:3]
                        yv = np.array(ys)[order]
                        est.append((s, float(np.median(yv)), float(max(np.std(yv), 0.3))))
                    row = {"frame": e["frame"], "type": e["event_type"],
                           "estimates": [{"source": s, "y": round(y, 3), "sigma_y": round(sg, 3)} for s, y, sg in est]}
                    if est:
                        w = np.array([1 / s ** 2 for *_, s in est]); ys = np.array([y for _, y, _ in est])
                        row["y"] = round(float((w * ys).sum() / w.sum()), 3); row["sigma_y"] = round(float(1 / np.sqrt(w.sum())), 3)
                        row["side"] = "team_b" if row["y"] > 0 else "team_a"
                    rows.append(row)
            out["videos"][stem] = {"contacts": rows}
        (a.output_dir / f"e1_sizeonly_{src}.json").write_text(json.dumps(out, indent=0))
        print("wrote sizeonly", src, flush=True)
    (a.output_dir / "e1_calibration.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
