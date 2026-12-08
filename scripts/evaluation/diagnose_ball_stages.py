"""Attribute ball misses on human-reviewed frames: detector vs selection.

Read-only: human ball reviews, a saved analysis (annotations + stats) and the
raw ``ball_primary`` outputs in that analysis's model cache. No inference.

For every verified frame it records the best raw candidate near the human box
(centre distance <= max(12 px, one box diameter)) and what the final
trajectory selected there. Output: one JSON per source under ``--output``.
"""

import argparse
import collections
import hashlib
import json
import sqlite3
import zlib
from pathlib import Path

import numpy as np

CONF_BINS = (0.05, 0.15, 0.25, 0.5)


def load(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def raw_candidates(cache_dir, frames, weights_sha256, imgsz):
    """Raw outputs of the ball_primary stage with these weights and input size."""
    db = sqlite3.connect(f"file:{Path(cache_dir) / 'outputs.sqlite3'}?mode=ro", uri=True)
    stages = []
    for item, body in db.execute("SELECT item, body FROM outputs WHERE stage='stage_manifests'"):
        spec = json.loads(zlib.decompress(body))["spec"]
        # Stats store a 12-character sha prefix.
        if (item.startswith("ball_primary:")
                and str(spec.get("weights_sha256", "")).startswith(weights_sha256)
                and int(spec.get("settings", {}).get("imgsz", -1)) == int(imgsz)):
            stages.append(item)
    if len(stages) != 1:
        raise SystemExit(f"expected one ball_primary stage for {weights_sha256[:12]}, found {len(stages)}")
    out = {}
    for f in frames:
        row = db.execute("SELECT body FROM outputs WHERE stage=? AND item=?",
                         (stages[0], str(f))).fetchone()
        out[f] = json.loads(zlib.decompress(row[0])) if row else None
    return out, stages[0]


def centre(box):
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])


def conf_bin(conf):
    if conf is None:
        return "none"
    for edge in reversed(CONF_BINS):
        if conf >= edge:
            return f">={edge}"
    return f"<{CONF_BINS[0]}"


def run(src, out_dir):
    reviews = load(src["ball_reviews"])["frames"]
    reviews = {int(k): v for k, v in reviews.items() if v.get("verified") and v.get("status") in ("visible", "absent")}
    ann = load(src["analysis_annotations"])
    stats = load(src["analysis_stats"])
    by_frame = {f["f"]: f for f in ann["frames"] if f["f"] in reviews}
    net_y = ann.get("net_tape_top") or ann.get("net_y")
    del ann
    ball_model = stats["models"]["ball_detector"]
    # Explicit --ball-model overrides record a path but no sha256.
    weights_sha = ball_model.get("sha256") or file_sha256(ball_model["path"])
    raw, stage = raw_candidates(stats["model_cache"]["directory"], sorted(reviews),
                                weights_sha, ball_model["imgsz"])
    rows = []
    for f, rev in sorted(reviews.items()):
        frame = by_frame.get(f, {})
        cands = raw.get(f) or []
        sel = frame.get("ball")
        sel_observed = frame.get("ball_size") is not None
        row = {"frame": f, "status": rev["status"], "n_raw": len(cands),
               "raw_max_conf": max((c[4] for c in cands), default=None),
               "selected": sel is not None, "selected_observed": sel_observed}
        if rev["status"] == "visible":
            # Several boxes: score against the best-explained one.
            best = None
            for box in rev["boxes"]:
                c = centre(box)
                diam = max(box[2] - box[0], box[3] - box[1])
                radius = max(12.0, diam)
                near = [cd for cd in cands if np.linalg.norm(centre(cd) - c) <= radius]
                conf = max((cd[4] for cd in near), default=None)
                sel_ok = bool(sel is not None and np.linalg.norm(np.array(sel[:2]) - c) <= radius)
                cand = {"box": box, "diam": round(float(diam), 1), "far": bool(net_y and c[1] < net_y + 150),
                        "raw_conf": conf, "selected_here": sel_ok,
                        "n_other_raw": len(cands) - len(near)}
                if best is None or (cand["selected_here"], cand["raw_conf"] or 0) > (best["selected_here"], best["raw_conf"] or 0):
                    best = cand
            row.update(best)
            row["n_human_boxes"] = len(rev["boxes"])
            if best["selected_here"]:
                row["outcome"] = "selected_observed" if sel_observed else "selected_interpolated"
            elif sel is not None:
                row["outcome"] = "selected_other_object"
            else:
                row["outcome"] = "nothing_selected"
            row["detector"] = conf_bin(best["raw_conf"])
        else:
            row["outcome"] = ("false_selection" if sel_observed else
                              "interpolated_into_empty" if sel is not None else "correct_empty")
        rows.append(row)
    vis = [r for r in rows if r["status"] == "visible"]
    emp = [r for r in rows if r["status"] == "absent"]
    cross = collections.Counter((r["detector"], r["outcome"]) for r in vis)
    summary = {
        "name": src["name"], "ball_stage": stage, "visible": len(vis), "absent": len(emp),
        "visible_outcomes": dict(collections.Counter(r["outcome"] for r in vis)),
        "visible_detector_conf": dict(collections.Counter(r["detector"] for r in vis)),
        "detector_x_outcome": {f"{a} | {b}": n for (a, b), n in sorted(cross.items())},
        "absent_outcomes": dict(collections.Counter(r["outcome"] for r in emp)),
        "absent_raw_max_conf": dict(collections.Counter(conf_bin(r["raw_max_conf"]) for r in emp)),
        "visible_by_side": {side: dict(collections.Counter(r["outcome"] for r in vis if r["far"] == (side == "far")))
                            for side in ("far", "near")},
        "missed_diam_median": float(np.median([r["diam"] for r in vis if r["outcome"] != "selected_observed"] or [np.nan])),
        "hit_diam_median": float(np.median([r["diam"] for r in vis if r["outcome"] == "selected_observed"] or [np.nan])),
        "multi_ball_frames": sum(1 for r in vis if r["n_human_boxes"] > 1),
        "note": "Review queues oversample hard frames; rates are not uniform-frame recall.",
    }
    (out_dir / f"{src['name']}_frames.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True,
                        help='JSON {"sources":[{"name","ball_reviews","analysis_annotations","analysis_stats"}]}')
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    out = Path(args.output)
    if out.exists():
        raise SystemExit(f"{out} exists; choose a new versioned directory")
    config = load(args.config)
    pending = out.with_name(out.name + ".partial")
    pending.mkdir(parents=True, exist_ok=False)
    summaries = [run(src, pending) for src in config["sources"]]
    pending.rename(out)
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(json.dumps(summaries, indent=1))


if __name__ == "__main__":
    main()
