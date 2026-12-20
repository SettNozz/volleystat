"""Research simulation, not part of the pipeline: linearised (Cramer-Rao) depth uncertainty of a volleyball seen by an end-on camera.

Camera approximates configs/court_setups.json:setup_1 scaled to 4K:
far/near baseline pixel widths 921/3834 -> camera ~5.7 m behind the near baseline,
1.2 m high, f ~2250 px (tape estimate 2070, court-width estimate 2430).
World: x across, y along court (near baseline -9, net 0, far baseline +9), z up.
"""
import numpy as np
from scipy.optimize import least_squares

F = 2250.0; CX, CY = 1920.0, 1080.0
C = np.array([0.0, -14.7, 1.2])
PITCH = np.deg2rad(1.75)  # looking slightly down
D_BALL = 0.21; G = np.array([0, 0, -9.81]); KD = 0.035  # drag 1/m (Volley3D)
FPS = 30000 / 1001

def to_cam(P):
    d = P - C
    # camera axes: x right, y down, z forward (rotated by pitch about x)
    cp, sp = np.cos(PITCH), np.sin(PITCH)
    xc = d[..., 0]
    zc = d[..., 1] * cp - d[..., 2] * sp
    yc = -(d[..., 1] * sp + d[..., 2] * cp)
    return xc, yc, zc

def observe(P):
    xc, yc, zc = to_cam(P)
    u = CX + F * xc / zc; v = CY + F * yc / zc
    rng = np.sqrt(xc**2 + yc**2 + zc**2)
    dpx = F * D_BALL / rng
    return u, v, dpx

def flight(theta, n, drag=True):
    p = np.array(theta[:3], float); vel = np.array(theta[3:], float)
    dt = 1 / FPS; sub = 20; h = dt / sub; out = [p.copy()]
    for _ in range(n - 1):
        for _ in range(sub):
            a = G - (KD * np.linalg.norm(vel) * vel if drag else 0)
            vel = vel + a * h; p = p + vel * h
        out.append(p.copy())
    return np.array(out)

def residual_vec(theta, n, sc, sd, use_c, use_d, drag=True):
    P = flight(theta, n, drag); u, v, d = observe(P)
    parts = []
    if use_c: parts += [u / sc, v / sc]
    if use_d: parts += [d / sd]
    return np.concatenate(parts)

def crlb(theta, n, sc, sd, use_c, use_d):
    eps = 1e-5; r0 = residual_vec(theta, n, sc, sd, use_c, use_d)
    J = np.zeros((r0.size, 6))
    for i in range(6):
        t = np.array(theta, float); t[i] += eps
        J[:, i] = (residual_vec(t, n, sc, sd, use_c, use_d) - r0) / eps
    cov_theta = np.linalg.pinv(J.T @ J)
    # propagate to start and end positions
    out = {}
    for k, idx in (("start", 0), ("end", n - 1)):
        Jp = np.zeros((3, 6))
        P0 = flight(theta, n)[idx]
        for i in range(6):
            t = np.array(theta, float); t[i] += eps
            Jp[:, i] = (flight(t, n)[idx] - P0) / eps
        cp = Jp @ cov_theta @ Jp.T
        out[k] = np.sqrt(np.diag(cp))
    return out

def make(p0, p1, T):
    """Find initial velocity (with drag) that goes from p0 to p1 in T seconds."""
    n = int(round(T * FPS)) + 1
    def f(v): return flight(np.r_[p0, v], n)[-1] - p1
    v0 = (np.array(p1) - np.array(p0)) / T - 0.5 * G * T
    v = least_squares(f, v0).x
    return np.r_[p0, v], n

SCEN = {
    # name: (start, end, duration s)
    "near reception -> setter (1.2 s)": ([1.0, -6.5, 0.9], [0.5, -1.0, 2.6], 1.2),
    "near set -> near attack at net (1.0 s)": ([0.5, -1.0, 2.6], [3.5, -0.6, 3.1], 1.0),
    "far reception -> far setter (1.2 s)": ([-1.0, 6.5, 0.9], [-0.5, 1.0, 2.6], 1.2),
    "far set -> far attack at net (1.0 s)": ([-0.5, 1.0, 2.6], [-3.5, 0.6, 3.1], 1.0),
    "near attack -> far dig (0.35 s)": ([3.5, -0.6, 3.1], [2.0, 6.0, 0.8], 0.35),
    "far attack -> near dig (0.35 s)": ([-3.5, 0.6, 3.1], [-2.0, -6.0, 0.8], 0.35),
    "near serve float -> far reception (1.1 s)": ([2.0, -10.0, 2.8], [1.0, 6.5, 0.9], 1.1),
}

def fit_with(th, n, u, v, d, use_d, f=None, cz=None, kd=None):
    global F, C, KD
    of, oc, ok = F, C.copy(), KD
    if f: F = f
    if cz is not None: C = np.array([0, -14.7, cz])
    if kd is not None: KD = kd
    def r(t):
        uu, vv, dd = observe(flight(t, n))
        parts = [uu - u, vv - v]
        if use_d: parts.append((dd - d) * 3.0)  # sd 0.5 vs sc 1.5
        return np.concatenate(parts)
    x = least_squares(r, th).x
    P = flight(x, n)
    F, C, KD = of, oc, ok
    return P

if __name__ == "__main__":
    for name, (a, b, T) in SCEN.items():
        th, n = make(np.array(a), np.array(b), T)
        P = flight(th, n); _, _, d = observe(P)
        print(f"\n== {name}: {n} frames, ball {d[0]:.0f}->{d[-1]:.0f} px, end y={b[1]:+.1f} m")
        for lbl, sc, sd, uc, ud in [
            ("ballistic centre only   sc=1.5px", 1.5, 1.5, True, False),
            ("centre+diameter (box)  1.5/1.5", 1.5, 1.5, True, True),
            ("centre+diameter (subpx) 1.0/0.5", 1.0, 0.5, True, True),
        ]:
            r = crlb(th, n, sc, sd, uc, ud)
            print(f"  {lbl:38s} sigma_y start {r['start'][1]:5.2f} m  end {r['end'][1]:5.2f} m   (sigma_z end {r['end'][2]:.2f})")
        # single-frame diameter at end, sd=1.5 and 0.5
        rng_end = F * D_BALL / d[-1]
        for sd in (1.5, 0.5):
            print(f"  single frame diameter sd={sd}: sigma_range {rng_end * sd / d[-1]:.2f} m")
    # model-mismatch bias: fit no-drag parabola to drag data, centre only
    print("\n== bias of ignoring drag (centre-only fit, noise-free)")
    for name, (a, b, T) in SCEN.items():
        th, n = make(np.array(a), np.array(b), T)
        P = flight(th, n); u, v, _ = observe(P)
        fit = least_squares(lambda t: np.r_[observe(flight(t, n, False))[0] - u, observe(flight(t, n, False))[1] - v], th)
        Pf = flight(fit.x, n, False)
        print(f"  {name:45s} end y error {Pf[-1,1]-P[-1,1]:+.2f} m, start y error {Pf[0,1]-P[0,1]:+.2f} m, rms px {np.sqrt(np.mean(fit.fun**2)):.2f}")
    print()
    print("end-y error (m) when the fit uses a wrong camera model; truth f=2250, cam z=1.2, drag 0.035")
    print(f"{'scenario':45s} {'f+10% c':>9s} {'f+10% c+d':>10s} {'camz+0.3 c':>10s} {'drag x0.5 c':>11s}")
    for name, (a, b, T) in SCEN.items():
        th, n = make(np.array(a), np.array(b), T)
        P = flight(th, n); u, v, d = observe(P)
        e = []
        e.append(fit_with(th, n, u, v, d, False, f=F * 1.1)[-1, 1] - P[-1, 1])
        e.append(fit_with(th, n, u, v, d, True, f=F * 1.1)[-1, 1] - P[-1, 1])
        e.append(fit_with(th, n, u, v, d, False, cz=1.5)[-1, 1] - P[-1, 1])
        e.append(fit_with(th, n, u, v, d, False, kd=0.0175)[-1, 1] - P[-1, 1])
        print(f"{name:45s} " + " ".join(f"{x:+9.2f} " for x in e))
