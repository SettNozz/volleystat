"""Contact side from a rally chain with physical net-crossing tests (E3).

Research tool for docs/ball_depth_pnp_research.md. Read-only on inputs; writes
JSON reports in the E2 format, so ``summary_e2_by_label.py`` scores them on
the human side labels. Runs no model.

For every flight between two consecutive human contacts of a rally (and the
short flight after the last contact) the drag-ballistic model of E2 is fitted
under four hypotheses about the sides at its two ends:

* ``bb`` / ``aa`` - the ball stays on one side: y keeps its sign over the whole
  flight (near side ``b``: y > 0);
* ``ba`` / ``ab`` - the ball crosses y = 0 once, with its centre above the net
  tape (fitted E0 height) and between the antennas (|x| <= 4.5 m).

Constraints are hinge penalties (2 cm scale) on top of the robust pixel
residuals. The cost difference of the hypotheses becomes one pairwise factor
over (side_i, side_i+1); flights are the only evidence, so nothing is counted
twice. A flight that cannot be fitted contributes a uniform factor.

The chain is solved per rally by forward-backward. Variants:

* ``A`` - physics only, no contact types;
* ``B`` - A + order rules that need no types: the first contact of a rally (the
  serve) is followed by a crossing, and at most four touches in a row on one
  side (three plus a possible block);
* ``C`` - B + the human contact types (upper bound, not deployable as is: the
  production taxonomy folds ``block`` into ``attack``).

Only ``frame``, ``rally_id`` and ``event_type`` of ``events_enriched.json`` are
read. ``team_side``, ``touch_index``, ``possession_id``, ``stable_team_id`` and
similar fields encode the side and are never touched. All constants are fixed
a priori, not tuned on labels.

    python scripts/evaluation/contact_side_chain_e3.py --help
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fit_ball_flights_e2 as e2  # noqa: E402

HALF_WIDTH = 4.5        # antennas above the sidelines, m
HINGE = 0.02            # m, scale of constraint penalties
SIG_PX = 1.5            # px, centre noise for normalising residuals
FLOOR = 0.02            # a hypothesis is never less likely than 2 % of the best
MAX_SIDE_TOUCHES = 4    # three touches plus a possible untyped block
HYP = ("bb", "aa", "ba", "ab")
# type-grammar upper bound (variant C): P(next contact is across the net)
P_CROSS_BY_TYPE = {"serve": 0.97, "attack": 0.9, "free_ball": 0.7, "block": 0.5, "other": 0.5}
P_CROSS_DEFAULT = 0.15  # reception / set / dig keep the ball on the side


def read_contacts(path: Path):
    ev = json.loads(path.read_text(encoding="utf-8"))["events"]
    by = defaultdict(list)
    for e in ev:
        if e.get("rally_id"):
            by[e["rally_id"]].append({"frame": int(e["frame"]), "type": e["event_type"]})  # nothing else is read
    # Two human events can share a frame (block + attack at the net). There is
    # one side label per frame, so they become one chain contact; for the type
    # grammar it keeps the type more likely to send the ball across.
    for rid, r in by.items():
        merged = {}
        for c in r:
            old = merged.get(c["frame"])
            if old is None or P_CROSS_BY_TYPE.get(c["type"], P_CROSS_DEFAULT) > P_CROSS_BY_TYPE.get(old["type"], P_CROSS_DEFAULT):
                merged[c["frame"]] = c
        by[rid] = sorted(merged.values(), key=lambda c: c["frame"])
    return by


def flight_costs(cam, obs, fps, f_from, f_to, net_h, tail):
    """Robust cost of each side hypothesis for the flight between two contact frames."""
    fr = np.array([f for f in range(f_from + e2.MARGIN, f_to - e2.MARGIN + 1) if f in obs])
    if len(fr) < e2.MIN_POINTS:
        return None
    uv = np.array([obs[f] for f in fr])
    grid = np.arange(f_from, f_to + 1)                 # contact to contact, every frame
    ts = (grid - f_from) / fps
    idx = fr - f_from
    try:
        theta0 = e2.linear_init(cam, (fr - f_from) / fps, uv)
    except Exception:  # noqa: BLE001
        return None

    def residuals(B, hyp):
        P = e2.simulate(B, ts)                             # (n, T, 3)
        out = []
        for k in range(B.shape[0]):
            p = P[k]; r = [((cam.project(p[idx]) - uv) / SIG_PX).ravel()]
            if hyp is not None:
                s0 = 1.0 if hyp[0] == "b" else -1.0; s1 = 1.0 if hyp[1] == "b" else -1.0
                y = p[:, 1]
                pen = [max(0.0, -s0 * y[0]) / HINGE]
                if not tail:
                    pen.append(max(0.0, -s1 * y[-1]) / HINGE)
                if hyp[0] == hyp[1]:
                    pen.append(np.sqrt(np.sum(np.maximum(0.0, -s0 * y) ** 2)) / HINGE)
                else:
                    # fixed length: [no crossing, below tape, outside antennas, crosses back]
                    ch = np.where(np.sign(y[:-1]) != np.sign(y[1:]))[0]
                    if len(ch) == 0:
                        pen += [min(abs(y[0]), abs(y[-1])) / HINGE + 10.0, 0.0, 0.0, 0.0]
                    else:
                        i = ch[0]; w = y[i] / (y[i] - y[i + 1] + 1e-12)
                        z = p[i, 2] + w * (p[i + 1, 2] - p[i, 2]); x = p[i, 0] + w * (p[i + 1, 0] - p[i, 0])
                        back = np.sqrt(np.sum(np.maximum(0.0, -s1 * y[ch[1] + 1:]) ** 2)) / HINGE if len(ch) > 1 else 0.0
                        pen += [0.0, max(0.0, net_h - z) / HINGE, max(0.0, abs(x) - HALF_WIDTH) / HINGE, back]
                r.append(np.array(pen))
            out.append(np.concatenate(r))
        return np.array(out)

    def solve(hyp, start):
        eps = np.array([1e-4] * 3 + [1e-3] * 3)
        fun = lambda th: residuals(th[None], hyp)[0]                     # noqa: E731
        jac = lambda th: ((residuals(np.vstack([th + np.eye(6)[i] * eps[i] for i in range(6)]), hyp)  # noqa: E731
                           - fun(th)) / eps[:, None]).T
        s = least_squares(fun, start, jac=jac, loss="soft_l1", f_scale=2.0, max_nfev=80)
        return s.cost, s.x

    c_free, th_free = solve(None, theta0)
    rms = float(np.sqrt(np.mean((residuals(th_free[None], None)[0] * SIG_PX) ** 2)))
    if rms > e2.MAX_RMS_PX:
        return {"status": "high_rms", "rms_px": round(rms, 2)}
    costs = {}
    for h in HYP:
        best = None
        for start in (th_free, theta0):
            try:
                c, _ = solve(h, start)
            except Exception:  # noqa: BLE001
                continue
            best = c if best is None else min(best, c)
        costs[h] = best
    if any(v is None for v in costs.values()):
        return {"status": "fit_failed"}
    return {"status": "ok", "rms_px": round(rms, 2), "n": int(len(fr)), "free_cost": round(c_free, 2),
            "costs": {h: round(c, 2) for h, c in costs.items()}}


def factors(costs, rms, temperature=1.0):
    """Relative likelihood of each hypothesis; cost differences tempered by the fit's own rms."""
    infl = max(1.0, (rms / SIG_PX) ** 2) * temperature
    m = min(costs.values())
    return {h: round(max(float(np.exp(-(costs[h] - m) / infl)), FLOOR), 4) for h in HYP}


def chain_posterior(contacts, flights, variant):
    """Forward-backward over states (side, touches on that side)."""
    n = len(contacts)
    sides = ("b", "a"); C = MAX_SIDE_TOUCHES
    states = [(s, c) for s in sides for c in range(1, C + 1)] if variant in ("B", "C") else [(s, 1) for s in sides]
    S = len(states)

    def pair(k, s, s2):
        f = flights.get(k)
        return f["factor"][s + s2] if f and f.get("status") == "ok" else 1.0

    def trans(k):
        T = np.zeros((S, S))
        t = contacts[k]["type"]; t2 = contacts[k + 1]["type"]
        for i, (s, c) in enumerate(states):
            for j, (s2, c2) in enumerate(states):
                cross = s2 != s
                if variant == "A":
                    pr = 1.0
                else:
                    if cross:
                        ok = c2 == 1
                    else:
                        # C: a block does not count as one of the three touches
                        add = 0 if (variant == "C" and "block" in (t, t2)) else 1
                        ok = c2 == c + add and c2 <= C
                    if not ok:
                        continue
                    if variant == "B":
                        pr = 1.0
                        if k == 0:
                            pr = 0.97 if cross else 0.03           # serve crosses
                    else:
                        p = P_CROSS_BY_TYPE.get(t, P_CROSS_DEFAULT)
                        if c >= 3 and t != "block":
                            p = 0.97
                        pr = p if cross else 1 - p
                T[i, j] = pr * pair(k, s, s2)
        return T

    unary = np.ones((n, S))
    tail = flights.get(n - 1)
    if tail and tail.get("status") == "ok":
        for i, (s, _) in enumerate(states):
            unary[n - 1, i] = max(tail["factor"][s + "b"], tail["factor"][s + "a"])
    init = np.array([1.0 if (variant == "A" or c == 1) else 0.0 for (s, c) in states])
    alpha = np.zeros((n, S)); beta = np.ones((n, S))
    alpha[0] = init * unary[0]; alpha[0] /= alpha[0].sum()
    Ts = [trans(k) for k in range(n - 1)]
    for k in range(1, n):
        alpha[k] = (alpha[k - 1] @ Ts[k - 1]) * unary[k]
        z = alpha[k].sum()
        alpha[k] = alpha[k] / z if z > 0 else np.ones(S) / S
    for k in range(n - 2, -1, -1):
        beta[k] = Ts[k] @ (beta[k + 1] * unary[k + 1])
        z = beta[k].sum()
        beta[k] = beta[k] / z if z > 0 else np.ones(S) / S
    post = alpha * beta
    pb = []
    for k in range(n):
        p = post[k] / max(post[k].sum(), 1e-300)
        pb.append(float(sum(p[i] for i, (s, _) in enumerate(states) if s == "b")))
    return pb


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stems", nargs="+", default=["Khe4P8QcJkg_5_4k", "j0gRhgFCgIs_4_4k", "j3BO9GgUFBI_3_4k"])
    ap.add_argument("--camera-dir", type=Path, default=ROOT / "results/ball_depth_e0_20261211_v1")
    ap.add_argument("--analyses-dir", type=Path, default=ROOT / "results/gold_ball_size_capture_20261109_v1")
    ap.add_argument("--gold-dir", type=Path, default=ROOT / "data/full_video_gold")
    ap.add_argument("--e2-report", type=Path, default=ROOT / "results/ball_depth_e2_20261216_v1/e2_fmain.json",
                    help="per-contact estimates copied into the output (for the scorer's subsets)")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--reuse-flights", type=Path, default=None,
                    help="e3_flights.json of an earlier run: skip the fits, only rebuild factors and chains")
    ap.add_argument("--temperature", type=float, default=1.0,
                    help="extra divisor of cost differences (sensitivity check; 1 = a priori setting)")
    a = ap.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    for v in ("A", "B", "C"):
        if (a.output_dir / f"e3_{v}.json").exists():
            sys.exit(f"refusing to overwrite e3_{v}.json")
    e2r = json.loads(a.e2_report.read_text())
    outs = {v: {"schema": "contact_side_chain_e3_v1", "variant": v, "label_source": "derived", "verified": False,
                "videos": {}} for v in ("A", "B", "C")}
    flights_out = {}
    for stem in a.stems:
        cj = json.loads((a.camera_dir / f"{stem}_camera.json").read_text())["variants"]["main"]
        cam = e2.Camera(cj, 3840, 2160); net_h = float(cj["net_height_m"])
        ann = next((a.analyses_dir / stem).glob("*_annotations.json"))
        fps = json.loads(ann.read_text())["fps"]; obs = e2.observed_ball(ann)
        rallies = read_contacts(a.gold_dir / stem / "derived_7d09206_v2" / "events_enriched.json")
        e2c = {c["frame"]: c for c in e2r["videos"][stem]["contacts"]}
        rows = {v: [] for v in outs}; fl_all = []
        saved = {}
        if a.reuse_flights:
            for f in json.loads(a.reuse_flights.read_text())[stem]:
                saved[(f["rally"], f["from_frame"], f["to_frame"])] = f
        for rid, cs in rallies.items():
            flights = {}
            for k, c in enumerate(cs):
                last = k == len(cs) - 1
                f_to = c["frame"] + e2.TAIL_FRAMES if last else cs[k + 1]["frame"]
                if a.reuse_flights:
                    res = saved.get((rid, c["frame"], f_to))
                    res = {kk: vv for kk, vv in res.items() if kk not in ("rally", "from_frame", "to_frame", "tail")} if res else None
                else:
                    res = flight_costs(cam, obs, fps, c["frame"], f_to, net_h, tail=last)
                if res and res.get("status") == "ok":
                    res["factor"] = factors(res["costs"], res["rms_px"], a.temperature)
                if res:
                    flights[k] = res
                    fl_all.append({"rally": rid, "from_frame": c["frame"], "to_frame": f_to, "tail": last, **res})
            for v in outs:
                pb = chain_posterior(cs, flights, v)
                for c, p in zip(cs, pb):
                    row = {"frame": c["frame"], "type": c["type"], "p_near": round(p, 4),
                           "estimates": e2c.get(c["frame"], {}).get("estimates", [])}
                    if abs(p - 0.5) > 1e-6:
                        p = min(max(p, 1e-6), 1 - 1e-6)
                        row["y"] = round(float(np.log(p / (1 - p))), 3); row["sigma_y"] = None
                        row["side"] = "team_b" if p > 0.5 else "team_a"
                    rows[v].append(row)
        for v in outs:
            outs[v]["videos"][stem] = {"contacts": rows[v]}
        flights_out[stem] = fl_all
        ok = sum(f.get("status") == "ok" for f in fl_all)
        print(f"{stem}: flights with costs {ok}/{len(fl_all)}", flush=True)
    for v, o in outs.items():
        (a.output_dir / f"e3_{v}.json").write_text(json.dumps(o, indent=0))
    (a.output_dir / "e3_flights.json").write_text(json.dumps(flights_out, indent=0))


if __name__ == "__main__":
    main()
