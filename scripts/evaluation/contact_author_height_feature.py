"""Does metric player height help the contact-author ranker? (LOVO, cache-only)

Inputs: the frozen 2026-11-14 comparison feature pickles (same 1,137 human
contacts, 585 named near-side authors, known-contact control) and the saved
benchmark analyses. Height comes from ``player_height_separability.py``: a
pinhole camera fitted to the court homography and the net tape, shoulder
height of standing poses only, converted to stature.

For every contact and roster option the candidate actor pose (the evidence the
runtime already selected) gives a raw track; its standing height within +/-15 s
is compared with the option person's whole-video height from the automatic
roster (human roster names go through the target-independent naming). Three
columns are appended: |track - person| (9 when unmeasured), signed difference
(0 when unmeasured) and the number of standing frames behind the track height.

Both arms are refit with the identical leave-one-video-out recipe of the
comparison (``fit_rankers``, training rosters human + auto + auto+gallery) and
decoded with plain argmax (``raw_hgb``); only the three columns differ.
Writes a fresh output directory; nothing else changes.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import importlib.util
import json
import pickle
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
TRAIN_VARIANTS = ("human_photos", "auto", "auto_gallery")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def height_table(path, heights):
    """Standing statures by raw track and by automatic roster ID."""
    a = json.loads(Path(path).read_bytes())
    cam = heights.fit_camera(a)
    w, h = a["frame_width"], a["frame_height"]
    by_track = defaultdict(list); by_person = defaultdict(list)
    for fr in a["frames"]:
        for pose in fr.get("poses") or []:
            est = heights.standing_height(pose, cam, w, h)
            if not est or not 1.0 < est["stature_m"] < 2.4:
                continue
            if pose.get("id") is not None:
                by_track[pose["id"]].append((fr["f"], est["stature_m"]))
            if pose.get("player_id") and pose.get("team_id") == "observed_team":
                by_person[pose["player_id"]].append(est["stature_m"])
    return {"fps": float(a["fps"]),
            "camera": {k: float(v) for k, v in cam.items() if k in {"focal", "tape_err_px", "ortho", "net_px"}},
            "tracks": {k: np.array(v) for k, v in by_track.items()},
            "persons": {k: float(np.median(v)) for k, v in by_person.items() if len(v) >= 30},
            "person_frames": {k: len(v) for k, v in by_person.items()}}


def track_height(table, raw, frame, window_s=15.0):
    rows = table["tracks"].get(raw)
    if rows is None:
        return None, 0
    near = rows[np.abs(rows[:, 0] - frame) <= window_s * table["fps"]]
    if len(near) < 3:
        return None, len(near)
    return float(np.median(near[:, 1])), len(near)


def height_columns(item, variant, table):
    features = item["variants"][variant]["features"]
    inverse = {hname: auto for auto, hname in item["mapping"].items()}
    out = []
    for i, contact in enumerate(item["contacts"]):
        evidence = features["evidence"][i]; rows = []
        for pid in features["options"]:
            actor = evidence.get(pid) if pid != "other_team" else None
            auto = inverse.get(pid) if variant == "human_photos" else pid
            person = table["persons"].get(auto)
            th, n = track_height(table, actor.get("raw_track_id"), contact["frame"]) if actor else (None, 0)
            if th is None or person is None:
                rows.append([9.0, 0.0, float(n)])
            else:
                rows.append([abs(th - person), th - person, float(n)])
        out.append(np.array(rows, np.float32))
    return out


def augmented(items, tables):
    result = {}
    for vid, item in items.items():
        new = copy.copy(item); new["variants"] = {}
        for variant, payload in item["variants"].items():
            extra = height_columns(item, variant, tables[vid])
            features = dict(payload["features"])
            features["candidate_features"] = [np.concatenate([x, e], axis=1)
                                              for x, e in zip(features["candidate_features"], extra)]
            new["variants"][variant] = {**payload, "features": features}
        result[vid] = new
    return result


def diagnose(items, tables):
    """Is the true author's height difference smaller than the others'? (no fitting)"""
    stats = defaultdict(list)
    for vid, item in items.items():
        extra = height_columns(item, "auto_gallery", tables[vid])
        options = item["variants"]["auto_gallery"]["features"]["options"]
        inverse = {hname: auto for auto, hname in item["mapping"].items()}
        for c, e in zip(item["truth"], extra):
            if c["author"]["decision"] != "player":
                continue
            target = inverse.get(c["author"]["player_id"])
            if target not in options:
                continue
            k = options.index(target)
            if e[k, 0] >= 9:
                stats["truth_unmeasured"].append(1); continue
            stats["truth_diff"].append(float(e[k, 0]))
            others = [float(e[j, 0]) for j in range(len(options) - 1) if j != k and e[j, 0] < 9]
            stats["other_diff"] += others
            if others:
                stats["truth_smallest"].append(float(e[k, 0]) <= min(others))
    return {"truth_measured": len(stats["truth_diff"]), "truth_unmeasured": len(stats["truth_unmeasured"]),
            "truth_median_diff_m": float(np.median(stats["truth_diff"])) if stats["truth_diff"] else None,
            "other_median_diff_m": float(np.median(stats["other_diff"])) if stats["other_diff"] else None,
            "truth_smallest_share": float(np.mean(stats["truth_smallest"])) if stats["truth_smallest"] else None}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True, help="Main checkout holding results/")
    p.add_argument("--compare", type=Path, required=True, help="compare_contact_author_identity_methods.py")
    p.add_argument("--benchmark", type=Path, required=True, help="contact_system_benchmark_20261114_v1")
    p.add_argument("--features", type=Path, required=True, help="contact_author_methods_20261114_v1/features")
    p.add_argument("--folds", type=Path, required=True, help="authors_all_sides/fold_models.joblib (team models)")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--heights", type=Path, default=None, help="Reuse a heights.pkl from an earlier run")
    args = p.parse_args()
    if args.output.exists():
        raise SystemExit("Choose a fresh output directory")
    compare = load_module("compare_methods", args.compare)
    heights = load_module("player_height", HERE / "player_height_separability.py")
    decoder = load_module("rule_decoding", HERE / "contact_author_rule_decoding.py")
    scorer = compare.load_scorer(args.benchmark)
    items = {path.stem: decoder.load_item(path) for path in sorted(args.features.glob("*.pkl"))}
    lovo = decoder.load_models(args.folds, list(items))
    args.output.mkdir(parents=True)
    if args.heights:
        with args.heights.open("rb") as stream:
            tables = pickle.load(stream)
    else:
        tables = {}
        for vid in items:
            tables[vid] = height_table(args.benchmark / "pipeline" / vid / f"{vid}_annotations.json", heights)
            t = tables[vid]
            print(f"{vid}: focal {t['camera']['focal']:.0f} net {t['camera']['net_px']:.0f}px "
                  f"ortho {t['camera']['ortho']:.3f} persons " +
                  " ".join(f"{k}:{v:.2f}" for k, v in sorted(t["persons"].items())), flush=True)
    with (args.output / "heights.pkl").open("wb") as stream:
        pickle.dump(tables, stream)
    diag = diagnose(items, tables)
    print("diagnostic:", diag, flush=True)
    arms = {"baseline": items, "height": augmented(items, tables)}
    rows = defaultdict(list)
    for vid in items:
        for arm, data in arms.items():
            bundle = {**lovo[vid], "heads": compare.fit_rankers(data, vid, TRAIN_VARIANTS)}
            item = data[vid]
            for variant in ("auto_gallery", "auto", "human_photos"):
                features = item["variants"][variant]["features"]; human = variant == "human_photos"
                posterior, scores = compare.model_scores(bundle, features, item["contacts"], vid)
                preds = compare.decide("raw_hgb", features, posterior, scores, item["contacts"], item["identity"],
                                       item["on_court"], human)
                for c, pred in zip(item["truth"], preds):
                    truth = c["author"]["player_id"] if c["author"]["decision"] == "player" else "other_team"
                    rows[(variant, arm)].append({"video_id": vid, "id": c["id"], "frame": c["frame"], "type": c["type"],
                                                 "truth": truth, "predicted": compare.label_for(pred, item["mapping"], human)})
        print(f"refit {vid}", flush=True)
    summary = {"diagnostic": diag, "cameras": {v: t["camera"] for v, t in tables.items()},
               "person_heights": {v: t["persons"] for v, t in tables.items()}, "results": {}}
    (args.output / "rows").mkdir()
    for variant in ("auto_gallery", "auto", "human_photos"):
        base = rows[(variant, "baseline")]; new = rows[(variant, "height")]
        win = sum(b["predicted"] != b["truth"] and n["predicted"] == n["truth"] for b, n in zip(base, new) if b["truth"] != "other_team")
        lose = sum(b["predicted"] == b["truth"] and n["predicted"] != n["truth"] for b, n in zip(base, new) if b["truth"] != "other_team")
        from scipy.stats import binomtest
        pv = binomtest(win, win + lose).pvalue if win + lose else 1.0
        for arm, method_rows in (("baseline", base), ("height", new)):
            s = scorer.author_scores(method_rows)
            per = {vid: scorer.author_scores([r for r in method_rows if r["video_id"] == vid])["correct_named"]
                   for vid in items}
            summary["results"][f"{variant}/{arm}"] = {"correct": s["correct_named"], "named": s["named_targets"],
                                                      "recall": s["exact_person_recall"],
                                                      "precision": s["exact_person_precision"], "per_video": per}
            (args.output / "rows" / f"{variant}__{arm}.json").write_text(json.dumps(method_rows, indent=1))
        summary["results"][f"{variant}/paired"] = {"win": win, "lose": lose, "p": pv}
        b = summary["results"][f"{variant}/baseline"]; n = summary["results"][f"{variant}/height"]
        print(f"{variant:13} baseline {b['correct']}/{b['named']}  height {n['correct']}/{n['named']}  "
              f"+{win}/-{lose} p={pv:.3f}  per video " +
              " ".join(f"{v[:5]}:{b['per_video'][v]}->{n['per_video'][v]}" for v in items), flush=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
