"""Stage-wise error attribution on human-labelled new-hall segments.

Reads only saved analyses, saved spotter predictions and human annotation
projects; runs no model inference and writes only into ``--output``.

Config (JSON)::

    {"sources": [{
        "name": "bavua",
        "annotations_project": ".../full_video_annotations.json",
        "video_id": "bavua_saturday_GX010428",
        "analysis_annotations": ".../GX010428_..._annotations.json",
        "analysis_stats": ".../GX010428_..._stats.json",
        "review_end_seconds": 534.5,
        "ball_seen_in_training": false,
        "spotters": [{"label": "v2", "seen": false, "predictions": ".../x.json"},
                     {"label": "base", "seen": false, "from_stats": true}]
    }]}

Human frames are mapped through ``time_seconds`` into the analysis timebase.
``team_b`` is the near side, ``team_a`` the far side (annotator convention).
"""

import argparse
import bisect
import collections
import json
from pathlib import Path

import numpy as np

TOL = 6            # contact match tolerance, analysis frames (~0.2 s at 30 fps)
BALL_TOL = 3       # observed ball within +/- frames of a human contact
RALLY_PRE = 15     # frames before the serve contact included in the rally window
RALLY_POST = 45    # frames after the last contact when no between-rally range follows
SIDE = {"team_a": "far", "team_b": "near"}


def load(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def human_labels(project, video_id, fps):
    data = load(project)
    contacts = []
    for ann in data["annotations"]:
        if ann.get("video_id") != video_id or ann.get("label_source", "human") != "human":
            continue
        contacts.append({
            "frame": int(round(float(ann["time_seconds"]) * fps)),
            "type": ann.get("event_type"),
            "side": SIDE.get(ann.get("team_side")),
        })
    contacts.sort(key=lambda c: c["frame"])
    between = sorted(
        (int(round(s["start_seconds"] * fps)), int(round(s["end_seconds"] * fps)))
        for s in data.get("segments", [])
        if s.get("video_id") == video_id and s.get("match_phase") == "between_rallies"
    )
    return contacts, between


def rally_windows(contacts, between):
    """Serve-anchored rally windows bounded by the next between-rally range."""
    serves = [c["frame"] for c in contacts if c["type"] == "serve"]
    starts = [b[0] for b in between]
    windows = []
    for i, serve in enumerate(serves):
        nxt_serve = serves[i + 1] if i + 1 < len(serves) else None
        j = bisect.bisect_right(starts, serve)
        end = starts[j] if j < len(starts) else None
        if end is None or (nxt_serve is not None and end > nxt_serve):
            inside = [c["frame"] for c in contacts
                      if serve <= c["frame"] < (nxt_serve if nxt_serve is not None else 10 ** 9)]
            end = max(inside) + RALLY_POST
        windows.append((max(0, serve - RALLY_PRE), end))
    return windows


def frame_tables(annotations):
    frames = annotations["frames"]
    n = max(f["f"] for f in frames) + 1
    observed = np.zeros(n, bool)
    selected = np.zeros(n, bool)
    size = np.full(n, np.nan)
    ball_xy = np.full((n, 2), np.nan)
    players = {"a": np.zeros(n, np.int16), "b": np.zeros(n, np.int16)}
    pose_boxes = [None] * n
    for f in frames:
        i = f["f"]
        if f.get("ball") is not None:
            selected[i] = True
            ball_xy[i] = f["ball"][:2]
        if f.get("ball_size") is not None:
            observed[i] = True
            size[i] = f["ball_size"]
        boxes = []
        for p in f.get("poses") or []:
            team = p.get("team")
            if team in players:
                players[team][i] += 1
            if p.get("bb"):
                boxes.append(p["bb"])
        pose_boxes[i] = boxes
    return {"n": n, "observed": observed, "selected": selected, "size": size,
            "ball_xy": ball_xy, "players": players, "boxes": pose_boxes}


def near_any(mask, frame, tol):
    lo, hi = max(0, frame - tol), min(len(mask), frame + tol + 1)
    return bool(mask[lo:hi].any()) if lo < hi else False


def ball_player_distance(tables, frame):
    """Ball-to-nearest-box distance in units of that box height (0 = inside)."""
    best = None
    for k in range(-BALL_TOL, BALL_TOL + 1):
        i = frame + k
        if not (0 <= i < tables["n"]) or not tables["observed"][i]:
            continue
        x, y = tables["ball_xy"][i]
        for x1, y1, x2, y2 in tables["boxes"][i] or []:
            h = max(1.0, y2 - y1)
            dx = max(x1 - x, 0, x - x2)
            dy = max(y1 - y, 0, y - y2)
            d = float(np.hypot(dx, dy)) / h
            best = d if best is None else min(best, d)
    return best


def ratio(a, b):
    return None if not b else round(a / b, 3)


def ball_stage(contacts, windows, tables):
    in_rally = np.zeros(tables["n"], bool)
    for s, e in windows:
        in_rally[s:min(e, tables["n"])] = True
    rally_frames = int(in_rally.sum())
    per = collections.defaultdict(lambda: [0, 0])
    sizes = collections.defaultdict(list)
    dists = []
    for c in contacts:
        hit = near_any(tables["observed"], c["frame"], BALL_TOL)
        for key in ("all", f"type:{c['type']}", f"side:{c['side']}"):
            per[key][0] += hit
            per[key][1] += 1
        c["ball_observed"] = hit
        lo, hi = max(0, c["frame"] - BALL_TOL), c["frame"] + BALL_TOL + 1
        vals = tables["size"][lo:hi]
        vals = vals[~np.isnan(vals)]
        if vals.size:
            sizes[c["side"]].append(float(np.median(vals)))
        d = ball_player_distance(tables, c["frame"])
        c["ball_player_distance"] = d
        if d is not None:
            dists.append(d)
    return {
        "rally_frames": rally_frames,
        "rally_observed_ball": ratio(int((tables["observed"] & in_rally).sum()), rally_frames),
        "rally_selected_ball_incl_interpolated": ratio(int((tables["selected"] & in_rally).sum()), rally_frames),
        "contact_observed_ball_pm3": {k: {"rate": ratio(v[0], v[1]), "n": v[1]} for k, v in sorted(per.items())},
        "contact_ball_px_median": {k: round(float(np.median(v)), 1) for k, v in sizes.items() if v},
        "ball_to_nearest_player_box_heights": {
            "n": len(dists),
            "inside_box": ratio(sum(d == 0 for d in dists), len(dists)),
            "within_0.5": ratio(sum(d <= 0.5 for d in dists), len(dists)),
            "median": round(float(np.median(dists)), 3) if dists else None,
        },
    }


def pose_stage(contacts, windows, tables):
    counts = {"a": [], "b": []}
    for s, e in windows:
        for side in counts:
            counts[side].extend(tables["players"][side][s:min(e, tables["n"])].tolist())
    out = {}
    for side, label in (("a", "far"), ("b", "near")):
        arr = np.asarray(counts[side])
        if arr.size:
            out[label] = {"median_players": float(np.median(arr)),
                          "frames_ge5": ratio(int((arr >= 5).sum()), arr.size),
                          "frames_gt6": ratio(int((arr > 6).sum()), arr.size),
                          "frames_le3": ratio(int((arr <= 3).sum()), arr.size)}
    return out


def match(contacts, preds, tol=TOL):
    """Greedy one-to-one, highest confidence first."""
    order = sorted(range(len(preds)), key=lambda i: -float(preds[i].get("confidence") or 0))
    frames = [c["frame"] for c in contacts]
    taken = [None] * len(contacts)
    pred_match = [None] * len(preds)
    for pi in order:
        f = preds[pi]["frame"]
        lo = bisect.bisect_left(frames, f - tol)
        hi = bisect.bisect_right(frames, f + tol)
        best = None
        for ci in range(lo, hi):
            if taken[ci] is None and (best is None or abs(frames[ci] - f) < abs(frames[best] - f)):
                best = ci
        if best is not None:
            taken[best] = pi
            pred_match[pi] = best
    return taken, pred_match


def spotter_stage(contacts, between, preds, span_end, windows):
    preds = [p for p in preds if 0 <= p["frame"] <= span_end]
    taken, pred_match = match(contacts, preds)
    tp = sum(t is not None for t in taken)
    fp_idx = [i for i, m in enumerate(pred_match) if m is None]
    fn = len(contacts) - tp

    def in_ranges(f, ranges):
        return any(s <= f < e for s, e in ranges)

    fp_where = collections.Counter(
        "between_rallies" if in_ranges(preds[i]["frame"], between)
        else ("inside_rally" if in_ranges(preds[i]["frame"], windows) else "unlabelled_gap")
        for i in fp_idx)
    fp_dup = sum(1 for i in fp_idx if any(
        abs(preds[i]["frame"] - c["frame"]) <= 3 * TOL for c in contacts))
    recall = collections.defaultdict(lambda: [0, 0])
    confusion = collections.Counter()
    type_ok = collections.Counter()
    for ci, c in enumerate(contacts):
        hit = taken[ci] is not None
        keys = ["all", f"type:{c['type']}", f"side:{c['side']}",
                "ball_observed" if c.get("ball_observed") else "ball_missing"]
        for key in keys:
            recall[key][0] += hit
            recall[key][1] += 1
        if hit:
            pt = preds[taken[ci]].get("type")
            confusion[(c["type"], pt)] += 1
            type_ok["ok" if pt == c["type"] else "wrong"] += 1
    precision = ratio(tp, tp + len(fp_idx))
    rec = ratio(tp, len(contacts))
    f1 = None if not precision or not rec else round(2 * precision * rec / (precision + rec), 3)
    return {
        "tp": tp, "fp": len(fp_idx), "fn": fn,
        "precision_reviewed_span": precision, "recall": rec, "f1": f1,
        "typed_f1": _typed_f1(tp, type_ok["ok"], len(fp_idx), len(contacts)),
        "type_accuracy_on_matches": ratio(type_ok["ok"], tp),
        "recall_by": {k: {"rate": ratio(v[0], v[1]), "n": v[1]} for k, v in sorted(recall.items())},
        "fp_location": dict(fp_where),
        "fp_within_18_frames_of_a_human_contact": fp_dup,
        "confusion_human_to_pred": {f"{a}->{b}": n for (a, b), n in sorted(confusion.items())},
    }


def _typed_f1(tp, ok, fp, n):
    wrong = tp - ok
    p = ratio(ok, ok + wrong + fp)
    r = ratio(ok, n)
    return None if not p or not r else round(2 * p * r / (p + r), 3)


def side_stage(contacts, stats, span_end):
    """What side output the saved pipeline produced for matched contacts."""
    out = {"contact_side_status": (stats.get("contact_side") or {}).get("status")}
    pcs = (stats.get("player_contacts") or {}).get("contacts") or []
    preds = [{"frame": int(c["frame"]), "confidence": c.get("event_confidence") or 0,
              "near": c.get("near_side_score")} for c in pcs
             if c.get("near_side_score") is not None and c["frame"] <= span_end]
    if not preds:
        out["author_side"] = "no saved author side scores"
        return out
    taken, _ = match(contacts, preds)
    ok = n = 0
    by = collections.defaultdict(lambda: [0, 0])
    for ci, c in enumerate(contacts):
        if taken[ci] is None or c["side"] is None:
            continue
        pred = "near" if preds[taken[ci]]["near"] >= 0.5 else "far"
        n += 1
        ok += pred == c["side"]
        by[f"type:{c['type']}"][0] += pred == c["side"]
        by[f"type:{c['type']}"][1] += 1
    out["author_side_accuracy_on_matches"] = {"rate": ratio(ok, n), "n": n,
        "by": {k: {"rate": ratio(v[0], v[1]), "n": v[1]} for k, v in sorted(by.items())}}
    return out


def rally_stage(contacts, stats, span_end, windows):
    serves = [c["frame"] for c in contacts if c["type"] == "serve"]
    pred_rallies = [r for r in stats.get("rallies") or [] if r.get("start_frame", 0) <= span_end]
    return {"human_serves": len(serves), "human_rally_windows": len(windows),
            "predicted_rallies_in_span": len(pred_rallies)}


def stats_events(stats):
    return [{"frame": int(e["frame"]), "type": e.get("type"),
             "confidence": e.get("confidence") or 0} for e in stats.get("all_events") or []]


def run_source(src):
    stats = load(src["analysis_stats"])
    fps = float(stats["fps"])
    contacts, between = human_labels(src["annotations_project"], src["video_id"], fps)
    span_end = int(round(src["review_end_seconds"] * fps))
    contacts = [c for c in contacts if c["frame"] <= span_end]
    windows = rally_windows(contacts, between)
    print(f"[{src['name']}] fps={fps:.3f} contacts={len(contacts)} rallies={len(windows)} "
          f"between={len(between)} span_end={span_end}", flush=True)
    annotations = load(src["analysis_annotations"])
    tables = frame_tables(annotations)
    del annotations
    result = {
        "name": src["name"],
        "fps": fps,
        "human_contacts": len(contacts),
        "human_types": dict(collections.Counter(c["type"] for c in contacts)),
        "human_sides": dict(collections.Counter(c["side"] for c in contacts)),
        "ball_detector": (stats.get("models") or {}).get("ball_detector"),
        "ball_seen_in_training": src.get("ball_seen_in_training"),
        "ball": ball_stage(contacts, windows, tables),
        "pose": pose_stage(contacts, windows, tables),
        "rallies": rally_stage(contacts, stats, span_end, windows),
        "side": side_stage(contacts, stats, span_end),
        "spotters": {},
    }
    for spot in src.get("spotters", []):
        preds = stats_events(stats) if spot.get("from_stats") else [
            {"frame": int(p["frame"]), "type": p.get("type"), "confidence": p.get("confidence") or 0}
            for p in load(spot["predictions"])]
        result["spotters"][spot["label"]] = {"seen_in_training": spot.get("seen"),
            **spotter_stage(contacts, between, preds, span_end, windows)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True, help="new directory for summary.json")
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    config = load(args.config)
    results = [run_source(src) for src in config["sources"]]
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(
        {"tolerance_frames": TOL, "ball_tolerance_frames": BALL_TOL,
         "label_source": "human contacts; predictions are model output",
         "sources": results}, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=1)[:200000])


if __name__ == "__main__":
    main()
