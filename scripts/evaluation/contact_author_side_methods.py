"""Side decision for contact authors: alternatives to ``near posterior < 0.5 -> other team``.

Experiment only. It uses the 15 author-labelled sources: the ten development
feature pickles plus the blind held-out halls. Shipped models score every
source they never saw: the LOVO fold for development, the final fit for
held-out.

Per contact the script collects:
- the team HMM posterior and its raw per-contact emission;
- the ranker scores: the best near person and the other-team option;
- the nearest near-side candidate in body heights;
- the ball-size side cue (``src.tracking.contact_side``): the log ratio of the
  ball box to the expected net-plane box, per contact and summed per possession.

Side methods are compared leave one source out. Any parameter is chosen on the
other 14 sources only. When a method says near, the person is always the
ranker's argmax.
"""
from __future__ import annotations

import argparse
from collections import Counter
import importlib.util
import json
import math
import pickle
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np

HELD_PATHS = {
    "en9RD3w5Kw8_set_1": "D:/videos_for_analysis_TM/author_holdout_20261208_v1/en9_set1/identity/"
                          "en9RD3w5Kw8_set_1_review_30fps_annotations.json",
    "bavua_saturday_GX010428": "D:/videos_for_analysis_TM/author_holdout_20261208_v1/bavua_GX010428/identity/"
                               "GX010428_superview_linear_2997fps_annotations.json",
}
TYPES = ("serve", "reception", "set", "attack", "dig", "block", "free_ball", "pass")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def logit(p):
    p = min(max(float(p), 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def build_table(root, experiment, heldout_pkls):
    compare = load_module("compare_methods", root / "scripts/evaluation/compare_contact_author_identity_methods.py")
    side = load_module("contact_side_mod", root / "src/tracking/contact_side.py")
    finals, lovo = compare.load_models(SimpleNamespace(root=root, experiment=experiment))
    sources = []
    for path in sorted((root / "results/contact_author_methods_20261114_v1/features").glob("*.pkl")):
        with path.open("rb") as stream:
            item = pickle.load(stream)
        vid = item["video_id"]
        sources.append((vid, "dev", item,
                        root / f"results/contact_system_benchmark_20261114_v1/pipeline/{vid}/{vid}_annotations.json"))
    for path in heldout_pkls:
        with path.open("rb") as stream:
            for vid, item in pickle.load(stream).items():
                item["video_id"] = vid
                sources.append((vid, "heldout", item, Path(item.get("annotations_path") or HELD_PATHS[vid])))
    rows, reports = [], {}
    for vid, split, item, ann_path in sources:
        annotations = json.loads(Path(ann_path).read_bytes())
        bundle = lovo[vid] if split == "dev" else finals["final"]
        features = item["variants"]["auto_gallery"]["features"]; options = features["options"]
        posterior, scores = compare.model_scores(bundle, features, item["contacts"], vid)
        emission = np.mean([m.predict_proba(features["global_features"])[:, 1] for m in bundle["team_models"]], axis=0)
        events = [{"frame": c["frame"], "type": c["type"].split(" / ")[0], "index": i}
                  for i, c in enumerate(item["truth"])]
        calibration = SimpleNamespace(**{k: annotations.get(k) for k in (
            "net_floor_left", "net_floor_right", "net_tape_top", "net_tape_endpoint_y", "net_height_m", "net_y")},
            homography=None)
        report = side.assign_contact_sides(events, annotations["frames"], annotations["fps"], calibration)
        net_px = (report.get("geometry") or {}).get("ball_px")
        sizes = {int(a["f"]): float(a["ball_size"]) for a in annotations["frames"] if a.get("ball_size") and a.get("ball")}
        radius = max(1, int(round(side.WINDOW_SECONDS * float(annotations["fps"]))))
        reports[vid] = {k: report.get(k) for k in ("status", "net_ball_px", "median_contact_ball_px", "assigned")}
        inverse = {h: a for a, h in item["mapping"].items()}
        for i, c in enumerate(item["truth"]):
            s = np.asarray(scores[i], float); person = int(np.argmax(s[:-1]))
            evidence = features["evidence"][i]
            dists = [(evidence.get(p) or {}).get("distance_body_heights") for p in options[:-1]]
            dists = [d for d in dists if d is not None and np.isfinite(d)]
            size, _ = side.contact_ball_size(sizes, c["frame"], radius)
            near = c["author"]["decision"] == "player"
            target = inverse.get(c["author"]["player_id"]) if near else None
            ev = events[i]
            approach, depart = size_motion(sizes, c["frame"])
            rows.append({
                "video_id": vid, "split": split, "frame": c["frame"], "type": ev["type"], "near": int(near),
                "person_ok": int(near and options[person] == target),
                "post": float(posterior[i]), "emission": float(emission[i]),
                "s_max": float(s[:-1].max()), "s_other": float(s[-1]),
                "d_min": float(min(dists)) if dists else 9.0,
                "size_log": math.log(size / net_px) if size and net_px and report.get("status") == "completed" else 0.0,
                "size_ok": int(bool(size and net_px and report.get("status") == "completed")),
                "possession": float(ev.get("side_score") or 0.0) if report.get("status") == "completed" else 0.0,
                "approach": approach, "depart": depart,
            })
    return rows, reports


def size_motion(sizes, frame, near=(1, 4), far=(5, 14)):
    """Log growth of the ball box toward the contact and away after it.

    Positive ``approach``: the box grew in the frames before the contact (ball
    coming toward the camera). Positive ``depart``: the box shrank after it
    (ball leaving the camera). Relative sizes only, so no net calibration is
    needed. None when either window has no observed box.
    """
    def med(lo, hi):
        found = [sizes[f] for f in range(frame + lo, frame + hi + 1) if f in sizes]
        return float(np.median(found)) if found else None
    in_far, in_near = med(-far[1], -far[0]), med(-near[1], -near[0])
    out_near, out_far = med(near[0], near[1]), med(far[0], far[1])
    approach = math.log(in_near / in_far) if in_far and in_near else None
    depart = math.log(out_near / out_far) if out_far and out_near else None
    return approach, depart


def design(rows, columns):
    x = []
    for r in rows:
        v = {"lp": logit(r["post"]), "le": logit(r["emission"]), "s_max": r["s_max"], "s_other": r["s_other"],
             "d_min": min(r["d_min"], 3.0), "size": r["size_log"], "size_ok": r["size_ok"],
             "possession": max(min(r["possession"], 3.0), -3.0),
             "approach": max(min(r["approach"] or 0.0, 1.0), -1.0), "approach_ok": int(r["approach"] is not None),
             "depart": max(min(r["depart"] or 0.0, 1.0), -1.0), "depart_ok": int(r["depart"] is not None)}
        x.append([v[c] for c in columns] + [int(r["type"] == t) for t in TYPES])
    return np.asarray(x, float)


def evaluate(rows, near_pred):
    out = Counter()
    for r, p in zip(rows, near_pred):
        if r["near"]:
            out["named"] += 1; out["named_ok"] += int(p and r["person_ok"]); out["near_to_other"] += int(not p)
        else:
            out["far"] += 1; out["far_ok"] += int(not p); out["far_to_near"] += int(p)
    out["all_ok"] = out["named_ok"] + out["far_ok"]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--experiment", type=Path, required=True)
    p.add_argument("--heldout", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise SystemExit("Choose a fresh output directory")
    rows, reports = build_table(args.root, args.experiment, args.heldout)
    args.output.mkdir(parents=True)
    (args.output / "table.json").write_text(json.dumps({"rows": rows, "ball_size_reports": reports}, indent=1))
    for vid, r in reports.items():
        print(f"{vid[:24]:24} size cue {r['status']} net {r['net_ball_px']} median {r['median_contact_ball_px']}")

    from sklearn.linear_model import LogisticRegression
    vids = sorted({r["video_id"] for r in rows})
    methods = {}
    methods["baseline_0.5"] = [r["post"] >= .5 for r in rows]

    def loso(fit_predict):
        pred = [None] * len(rows)
        for vid in vids:
            train = [r for r in rows if r["video_id"] != vid]
            test = [i for i, r in enumerate(rows) if r["video_id"] == vid]
            for i, value in zip(test, fit_predict(train, [rows[i] for i in test])):
                pred[i] = value
        return pred

    def threshold(train, test):
        grid = np.linspace(.2, .6, 41)
        best = max(grid, key=lambda t: evaluate(train, [r["post"] >= t for r in train])["all_ok"])
        return [r["post"] >= best for r in test]
    methods["threshold_loso"] = loso(threshold)

    def stack(columns, C=1.):
        def fit(train, test):
            model = LogisticRegression(C=C, max_iter=2000).fit(design(train, columns), [r["near"] for r in train])
            return list(model.predict_proba(design(test, columns))[:, 1] >= .5)
        return fit
    feature_sets = {
        "stack_post": ["lp"],
        "stack_post_ranker": ["lp", "le", "s_max", "s_other", "d_min"],
        "stack_post_size": ["lp", "size", "size_ok", "possession"],
        "stack_all": ["lp", "le", "s_max", "s_other", "d_min", "size", "size_ok", "possession"],
        "stack_post_motion": ["lp", "approach", "approach_ok", "depart", "depart_ok"],
        "stack_all_motion": ["lp", "le", "s_max", "s_other", "d_min", "size", "size_ok", "possession",
                             "approach", "approach_ok", "depart", "depart_ok"],
    }
    for name, columns in feature_sets.items():
        methods[name] = loso(stack(columns))

    def hgb(train, test):
        from sklearn.ensemble import HistGradientBoostingClassifier
        cols = feature_sets["stack_all_motion"]
        model = HistGradientBoostingClassifier(max_iter=200, learning_rate=.05, max_leaf_nodes=8, min_samples_leaf=20,
                                               random_state=42).fit(design(train, cols), [r["near"] for r in train])
        return list(model.predict_proba(design(test, cols))[:, 1] >= .5)
    methods["hgb_all"] = loso(hgb)

    def override(train, test):
        # Keep the posterior, but call a far decision near when a near pose touches
        # the ball and the ranker is confident; (d, s) chosen on training sources.
        grid = [(d, s) for d in (.15, .2, .25, .3, .4) for s in (.3, .4, .5, .6, .7, .8)]
        rule = lambda r, d, s: r["post"] >= .5 or (r["d_min"] <= d and r["s_max"] >= s)  # noqa: E731
        d, s = max(grid, key=lambda g: evaluate(train, [rule(r, *g) for r in train])["all_ok"])
        return [rule(r, d, s) for r in test]
    methods["override_loso"] = loso(override)

    summary = {}
    print(f"{'method':20} {'split':8} {'named ok':>9} {'near->other':>11} {'far ok':>8} {'far->near':>9} {'all ok':>8}")
    for name, pred in methods.items():
        for split in ("dev", "heldout", "all"):
            idx = [i for i, r in enumerate(rows) if split == "all" or r["split"] == split]
            e = evaluate([rows[i] for i in idx], [bool(pred[i]) for i in idx])
            summary[f"{name}/{split}"] = dict(e)
            print(f"{name:20} {split:8} {e['named_ok']:4d}/{e['named']:<4d} {e['near_to_other']:11d} "
                  f"{e['far_ok']:4d}/{e['far']:<3d} {e['far_to_near']:9d} {e['all_ok']:4d}/{e['named'] + e['far']}")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
