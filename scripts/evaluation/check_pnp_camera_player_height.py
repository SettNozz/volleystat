"""Check a fitted setup_1 camera with standing players (E0 validation).

With the right focal length a player's eye height above their feet must not
depend on depth. Refits the camera with the focal length fixed at -10..+10%
and prints the eye height by court depth for each.

    python scripts/evaluation/check_pnp_camera_player_height.py Khe4P8QcJkg_5_4k

Reads results/ball_depth_e0_20261211_v1/<stem>_background.png (written by
fit_pnp_camera_setup1.py) and the saved poses of
results/gold_ball_size_capture_20261109_v1/<stem>.
"""
import sys, json
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fit_pnp_camera_setup1 as m
R = str(Path(__file__).resolve().parents[2]) + "/"
stem = sys.argv[1]
bg = cv2.imread(R + f"results/ball_depth_e0_20261211_v1/{stem}_background.png"); g = bg.astype(np.float32).mean(axis=2)
ref = cv2.imread(R + "results/ball_depth_e0_20261211_v1/Khe4P8QcJkg_5_4k_background.png").astype(np.float32).mean(axis=2)
shift = np.array(cv2.phaseCorrelate(ref, g)[0])
nb = m.trace(g, np.array([420, 1586]) + shift, np.array([3780, 1580]) + shift, half=10); nb = nb[m.robust_line(nb)][::3]
ls = m.trace(g, np.array([345, 1583]) + shift, np.array([715, 1408]) + shift, half=12); ls = ls[m.robust_line(ls)][::2]
orl = m.orange_line(bg); orl = orl[m.robust_line(orl)][::3]
manual = {k: (np.array(v) + shift, s) for k, (v, s) in {**m.MANUAL, **m.SETUP_FAR}.items()}
cam = m.Camera(1920.0, 1080.0); names = [n for n in m.MANUAL if n != "antTopL"]

def fit_fixed(fval):
    orig = m.least_squares
    def ls_fixed(fun, x0, bounds, **kw):
        lo, hi = np.array(bounds[0], float), np.array(bounds[1], float)
        if fval: lo[0], hi[0] = fval - 0.01, fval + 0.01; x0 = x0.copy(); x0[0] = fval
        return orig(fun, x0, bounds=(lo, hi), **kw)
    m.least_squares = ls_fixed
    try: sol, _ = m.fit(cam, (nb, ls, orl, None), manual, names)
    finally: m.least_squares = orig
    return sol

ann = json.load(open(R + f"results/gold_ball_size_capture_20261109_v1/{stem}/{stem}_annotations.json"))["frames"]
obs = []
for fr in ann[::10]:
    for p in fr.get("poses") or []:
        kp = np.array(p["kp"])
        if kp.shape[0] < 17: continue
        if min(kp[15, 2], kp[16, 2], kp[1, 2], kp[2, 2], kp[11, 2], kp[12, 2]) < 0.8: continue
        if abs(kp[15, 1] - kp[16, 1]) > 15: continue  # both feet on the floor at one depth
        if kp[15, 1] > 2140 or kp[16, 1] > 2140: continue
        foot = kp[15:17, :2].mean(0); eye = kp[1:3, :2].mean(0)
        obs.append((foot, eye))
obs = np.array(obs); print(stem, "standing poses", len(obs))

def heights(p):
    # foot ray -> floor point; then eye height above that floor point
    q = cam.undistort(obs[:, 0], p); Rm, _ = cv2.Rodrigues(p[3:6]); t = p[6:9]
    C = -Rm.T @ t; dirs = np.c_[q, np.ones(len(q))] @ Rm  # world dirs (mirrored frame)
    s = -C[2] / dirs[:, 2]; Fw = C + s[:, None] * dirs   # mirrored world, z=0
    qe = cam.undistort(obs[:, 1], p)
    # eye point = Fw + z*e_z; projection row equals eye row (solve for z in normalised coords, use y)
    Pc0 = Fw @ Rm.T + t; ez = Rm[:, 2]
    # y/z coordinate: (Pc0_y + z*ez_y)/(Pc0_z + z*ez_z) = qe_y
    z = (qe[:, 1] * Pc0[:, 2] - Pc0[:, 1]) / (ez[1] - qe[:, 1] * ez[2])
    return Fw[:, 1], z

main = fit_fixed(None)
def refit(fval):
    lo = np.r_[fval - 0.01, -1, -1, [-np.inf] * 6, 1.5, 4.5, 4.5, 9.5]; hi = np.r_[fval + 0.01, 1, 1, [np.inf] * 6, 3.2, 7.5, 7.5, 16]
    x0 = main.x.copy(); x0[0] = fval
    # scale camera distance roughly with f so the start is near the new optimum
    orig = m.least_squares
    def ls_start(fun, _x0, bounds, **kw):
        return orig(fun, x0, bounds=(lo, hi), **kw)
    m.least_squares = ls_start
    try: sol, _ = m.fit(cam, (nb, ls, orl, None), manual, names)
    finally: m.least_squares = orig
    return sol
for fval in (None, 1975 * 0.95, 1975 * 1.05, 1975 * 0.9, 1975 * 1.1):
    sol = main if fval is None else refit(fval); p = sol.x; y, z = heights(p)
    if len(sys.argv) > 2:  # save the (re)fitted camera for fit_ball_flights_e2.py --focal-override
        out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
        cam_json = {"focal_px": float(p[0]), "k1": float(p[1]), "k2": float(p[2]), "rvec": p[3:6].tolist(),
               "tvec": p[6:9].tolist(), "principal_point": [1920.0, 1080.0], "net_height_m": float(p[9]),
               "fit_cost": float(sol.cost), "fixed_focal": fval is not None,
               "label_source": "derived", "verified": False}
        tag = "main" if fval is None else f"{fval / 1975 - 1:+.2f}".replace("+", "p").replace("-", "m").replace(".", "")
        (out / f"{stem}_camera_f{tag}.json").write_text(json.dumps(cam_json, indent=1))
    ok = (z > 1.2) & (z < 2.2) & (np.abs(y) < 11)
    bins = [(-11, -6), (-6, -3), (-3, 0), (0, 3), (3, 6), (6, 11)]
    med = [np.median(z[ok & (y >= a) & (y < b)]) if (ok & (y >= a) & (y < b)).sum() > 30 else np.nan for a, b in bins]
    cnt = [int((ok & (y >= a) & (y < b)).sum()) for a, b in bins]
    A = np.c_[y[ok], np.ones(ok.sum())]; slope = np.linalg.lstsq(A, z[ok], rcond=None)[0][0]
    print(f"f {p[0]:.0f} (cost {sol.cost:.0f}, cam {(-cv2.Rodrigues(p[3:6])[0].T @ p[6:9])[1]:.2f} m): eye height median by y bin {np.round(med, 3).tolist()} n {cnt}; slope {slope*100:+.2f} cm/m")
