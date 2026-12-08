"""Check the off-frame server rule through the production runtime path.

Runs ``ContactAuthorModel.predict_features`` (promoted final fit; default ranked
mode and opt-in hard guards) on frozen feature pickles with and without ``serve_visibility`` and
scores named near-side authors. Held-out: en9 set 1 + BavUA (never seen by the
model). Development sources were in the final fit, so their numbers are
in-sample and only show what the rule changes. Automatic IDs are named with
the stored target-independent naming (held-out) or the consistent one-to-one
naming of the 2026-11-14 LOVO rows (development).
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import pickle
from pathlib import Path
import sys

import numpy as np

WORKTREE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKTREE))

from src.tracking import contact_author_runtime as runtime  # noqa: E402


def consistent_naming(rows):
    from scipy.optimize import linear_sum_assignment
    named = [r for r in rows if r["truth"] != "other_team"]
    preds = sorted({r["raw"] for r in named if r["raw"] not in {"other_team", "unresolved"}})
    truths = sorted({r["truth"] for r in named})
    m = np.zeros((len(preds), len(truths)))
    for r in named:
        if r["raw"] in preds:
            m[preds.index(r["raw"]), truths.index(r["truth"])] += 1
    a, b = linear_sum_assignment(-m)
    return {preds[i]: truths[j] for i, j in zip(a, b)}


def evaluate(model, item, annotations, naming, guards):
    features = item["variants"]["auto_gallery"]["features"]
    on_court = ((annotations.get("player_identity") or {}).get("substitutions") or {}).get("on_court")
    visibility = runtime.serve_visibility(annotations, item["contacts"], features["options"][:-1])
    base = model.predict_features(features, item["contacts"], on_court, guards=guards)
    rule = model.predict_features(features, item["contacts"], on_court, guards=guards, serve_visibility=visibility)
    out = Counter(); changes = []
    for c, truth, b, r in zip(item["contacts"], item["truth"], base, rule):
        if truth["author"]["decision"] != "player":
            out["far"] += 1; out["far_to_near"] += r["label"] not in {"other_team", None}
            continue
        out["near_to_other"] += r["label"] == "other_team"
        target = truth["author"]["player_id"]
        ok_b = naming.get(b["label"]) == target; ok_r = naming.get(r["label"]) == target
        out["named"] += 1; out["base"] += ok_b; out["rule"] += ok_r
        if c["type"] == "serve":
            out["serves"] += 1; out["serve_base"] += ok_b; out["serve_rule"] += ok_r
        if "serve_rule" in r:
            out["fired"] += 1; out["fired_ok"] += ok_r
            changes.append({"frame": c["frame"], "truth": target, "before": naming.get(b["label"], b["label"]),
                            "after": naming.get(r["label"]), "nearest": r["serve_rule"]["nearest_pose_body_heights"]})
    return out, changes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True, help="Main checkout (models/, results/)")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--heldout", type=Path, action="append", default=[],
                   help="Extra held-out features.pkl whose items record annotations_path (repeatable)")
    p.add_argument("--no-dev", action="store_true", help="Skip the in-sample development sources")
    p.add_argument("--no-default-heldout", action="store_true", help="Skip en9 set 1 + BavUA")
    p.add_argument("--near-threshold", type=float, default=runtime.NEAR_SIDE_THRESHOLD,
                   help="Experiment: team-HMM near posterior threshold (runtime default 0.5)")
    args = p.parse_args()
    runtime.NEAR_SIDE_THRESHOLD = args.near_threshold
    if args.output.exists():
        raise SystemExit("Choose a fresh output directory")
    model = runtime.ContactAuthorModel(args.root / "models/contact_author/expanded_20261106_v1/model.joblib")
    held = args.root / "results/contact_author_rule_decoding_20261208_v1/holdout/features.pkl"
    out_dir = Path("D:/videos_for_analysis_TM/author_holdout_20261208_v1")
    held_paths = {"en9RD3w5Kw8_set_1": out_dir / "en9_set1/identity/en9RD3w5Kw8_set_1_review_30fps_annotations.json",
                  "bavua_saturday_GX010428": out_dir / "bavua_GX010428/identity/GX010428_superview_linear_2997fps_annotations.json"}
    sources = []
    for path in ([] if args.no_default_heldout else [held]) + args.heldout:
        with path.open("rb") as stream:
            for vid, item in pickle.load(stream).items():
                annotations = item.get("annotations_path") or held_paths[vid]
                sources.append(("heldout", vid, item, annotations,
                                {**{k: k for k in item["mapping"]}, **item["mapping"]}))
    methods = args.root / "results/contact_author_methods_20261114_v1"
    rows = json.loads((methods / "rows/auto_gallery__lovo__raw_hgb.json").read_bytes())
    for path in ([] if args.no_dev else sorted((methods / "features").glob("*.pkl"))):
        with path.open("rb") as stream:
            item = pickle.load(stream)
        vid = item["video_id"]
        sources.append(("dev_in_sample", vid, item,
                        args.root / f"results/contact_system_benchmark_20261114_v1/pipeline/{vid}/{vid}_annotations.json",
                        consistent_naming([r for r in rows if r["video_id"] == vid])))
    args.output.mkdir(parents=True)
    report = {"rule": runtime.OFFFRAME_SERVE_METHOD, "sources": {}, "totals": {}}
    for split, vid, item, path, naming in sources:
        annotations = json.loads(Path(path).read_bytes())
        for mode, guards in (("ranked", False), ("guards", True)):
            counts, changes = evaluate(model, item, annotations, naming, guards)
            report["sources"][f"{mode}/{vid}"] = {"split": split, **counts, "changes": changes}
            report["totals"].setdefault(f"{mode}/{split}", Counter()).update(counts)
            print(f"{mode:6} {split:13} {vid[:12]:12} named {counts['named']:3d} base {counts['base']:3d} "
                  f"rule {counts['rule']:3d} serves {counts['serve_base']}->{counts['serve_rule']}/{counts['serves']} "
                  f"fired {counts['fired']} ok {counts['fired_ok']}", flush=True)
            for change in changes:
                print("    ", change, flush=True)
    for split, counts in report["totals"].items():
        print(f"TOTAL {split}: {dict(counts)}")
    (args.output / "report.json").write_text(json.dumps(report, indent=2, default=dict))


if __name__ == "__main__":
    main()
