"""Leave-one-source-out contact-author retraining on pooled development + held-out labels.

Sources: the ten 2026-11-14 development feature pickles plus the blind held-out
projects (en9 set 1, BavUA GX010428, yQ, Friday, Hall B set 1). Every source is
scored by models that never saw it:

- ``orig``: the shipped models (development: the 9-source LOVO fold; held-out:
  the all-ten final fit, which never saw them).
- ``dev_retrain``: rankers refitted here on development sources only (same code
  as the pooled fit; control for the refit itself).
- ``pooled_heads``: rankers refitted on all other 14 sources; team model unchanged.
- ``pooled_all``: rankers, team ExtraTrees and rally transitions refitted on all
  other 14 sources.

Decoding is the production default (ranked argmax; other team below 0.5 near
posterior). Named authors are scored with each source's target-independent
photo naming and with the one-to-one best naming. Experiment only: nothing is
promoted or written outside ``--output``.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import importlib.util
import json
import pickle
from pathlib import Path
import sys

import numpy as np

SEEDS = (42, 43, 44)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def near_targets(item):
    return np.array([int(c["author"]["decision"] == "player") for c in item["truth"]])


def fit_team(items, train, ranker):
    from sklearn.ensemble import ExtraTreesClassifier
    gx, y, contacts = [], [], []
    for vid in train:
        item = items[vid]
        keep = [all(abs(c["frame"] - f) > 60 for f in item["photo_frames"]) for c in item["truth"]]
        gx.append(np.asarray(item["variants"]["auto_gallery"]["features"]["global_features"])[keep])
        y.append(near_targets(item)[keep])
        contacts.extend(c for c, k in zip(item["contacts"], keep) if k)
    gx, y = np.concatenate(gx), np.concatenate(y)
    teams = [ExtraTreesClassifier(400, min_samples_leaf=2, max_features=.3, random_state=s, n_jobs=4).fit(gx, y)
             for s in SEEDS]
    return teams, ranker.count_transitions(contacts, y, set(train))


def decode(bundle, item, variant, compare):
    features = item["variants"][variant]["features"]
    posterior, scores = compare.model_scores(bundle, features, item["contacts"], item["video_id"])
    options = features["options"]; out = []
    for p, s in zip(posterior, scores):
        person = int(np.argmax(np.asarray(s[:-1], float)))
        out.append("other_team" if p < .5 else options[person])
    return out


def rows_for(item, preds, variant):
    human = variant == "human_photos"; rows = []
    for c, p in zip(item["truth"], preds):
        truth = c["author"]["player_id"] if c["author"]["decision"] == "player" else "other_team"
        named = p if human or p == "other_team" else item["mapping"].get(p, "unmapped:" + p)
        rows.append({"video_id": item["video_id"], "frame": c["frame"], "type": c["type"], "truth": truth,
                     "predicted": named, "raw": p})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True, help="Main checkout")
    p.add_argument("--heldout", type=Path, nargs="+", required=True, help="Held-out features.pkl files")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--experiment", type=Path, required=True, help="contact_expanded_training_20261106_v1 directory")
    p.add_argument("--train-variants", nargs="+", default=["human_photos", "auto", "auto_gallery"])
    args = p.parse_args()
    if args.output.exists():
        raise SystemExit("Choose a fresh output directory")
    compare = load_module("compare_methods", args.root / "scripts/evaluation/compare_contact_author_identity_methods.py")
    ranker = load_module("person_ranker", args.root / "src/tracking/contact_author_person_ranker.py")
    methods = args.root / "results/contact_author_methods_20261114_v1"
    items, split = {}, {}
    for path in sorted((methods / "features").glob("*.pkl")):
        with path.open("rb") as stream:
            item = pickle.load(stream)
        items[item["video_id"]] = item; split[item["video_id"]] = "dev"
    for path in args.heldout:
        with path.open("rb") as stream:
            for vid, item in pickle.load(stream).items():
                item.setdefault("photo_frames", []); item["video_id"] = vid
                items[vid] = item; split[vid] = "heldout"
    finals, lovo = compare.load_models(argparse.Namespace(
        root=args.root, experiment=args.experiment))
    dev = sorted(v for v in items if split[v] == "dev")
    args.output.mkdir(parents=True)
    rows = defaultdict(list); audit = []
    for vid in sorted(items):
        others = sorted(v for v in items if v != vid)
        base = lovo[vid] if split[vid] == "dev" else finals["final"]
        dev_heads = compare.fit_rankers({v: items[v] for v in dev}, vid, tuple(args.train_variants))
        pooled_heads = compare.fit_rankers(items, vid, tuple(args.train_variants))
        teams, transitions = fit_team(items, others, ranker)
        bundles = {"orig": base, "dev_retrain": {**base, "heads": dev_heads},
                   "pooled_heads": {**base, "heads": pooled_heads},
                   "pooled_all": {"heads": pooled_heads, "team_models": teams, "transitions": transitions}}
        audit.append({"heldout": vid, "pooled_training_sources": others,
                      "dev_training_sources": [v for v in dev if v != vid], "test_labels_used": False})
        for name, bundle in bundles.items():
            for variant in ("auto_gallery", "human_photos"):
                rows[(name, variant)].extend(rows_for(items[vid], decode(bundle, items[vid], variant, compare), variant))
        print(f"fold {vid} done", flush=True)
    summary = {"sources": split, "audit": audit, "results": {}}
    (args.output / "rows").mkdir()
    for (name, variant), method_rows in rows.items():
        per = {}
        for vid in sorted(items):
            r = [x for x in method_rows if x["video_id"] == vid]
            named = [x for x in r if x["truth"] != "other_team"]
            per[vid] = {"named": len(named), "correct": sum(x["truth"] == x["predicted"] for x in named),
                        "best": compare.best_naming(r),
                        "side_ok": sum((x["truth"] == "other_team") == (x["raw"] == "other_team") for x in r),
                        "contacts": len(r)}
        totals = {}
        for group in ("dev", "heldout"):
            agg = Counter()
            for vid, v in per.items():
                if split[vid] == group:
                    agg.update(v)
            totals[group] = dict(agg)
        summary["results"][f"{name}/{variant}"] = {"per_video": per, "totals": totals}
        (args.output / "rows" / f"{name}__{variant}.json").write_text(json.dumps(method_rows, indent=1))
        t = totals
        print(f"{name:13} {variant:13} dev {t['dev']['correct']}/{t['dev']['named']} best {t['dev']['best']} "
              f"side {t['dev']['side_ok']}/{t['dev']['contacts']} | heldout {t['heldout']['correct']}/"
              f"{t['heldout']['named']} best {t['heldout']['best']} side {t['heldout']['side_ok']}/"
              f"{t['heldout']['contacts']}  " +
              " ".join(f"{v[:6]}:{per[v]['correct']}/{per[v]['named']}" for v in sorted(per) if split[v] == "heldout"),
              flush=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, default=int))


if __name__ == "__main__":
    main()
