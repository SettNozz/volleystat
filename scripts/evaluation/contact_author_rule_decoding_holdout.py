"""Held-out check of the frozen contact-author rule decoding.

Sources: blind human author projects made by ``prepare_contact_author_holdout.py``
(human contact time/type/side; near-side authors from the annotator; far-side
contacts are other-team from the human event labels). The promoted final-fit
contact-author model never saw these sources, nor did method selection.

Features are built with the 2026-11-14 comparison code (``--compare``, run from
the main checkout so ``src`` matches it): automatic roster, automatic + gallery
roster, and the human-confirmed photo roster. Missing OSNet crops are captured
into the source's model cache (new source, missing stage only). Scores
``argmax`` against the frozen config in ``frozen_config.json``; the other rule
variants are reported for information only.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pickle
from pathlib import Path
import sys


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def embed_any(compare, annotations, contacts, roster, cache, assets, video):
    """compare.embed, but missing crops of this new source are captured."""
    _, requests, _ = compare.crop_requests(annotations, contacts, roster)
    store = compare.NewlineCompatibleFeatures(compare.osnet_feature_store(
        cache, assets, assets / "osnet_msmt17.pth", annotations["frame_width"], annotations["frame_height"]))
    missing = sum(store.get(f, p["bb"]) is None for f, players in requests.items() for p in players)
    encoder = compare.FrozenOSNet(assets)
    vectors = compare.collect_embeddings([{"f": f, "players": p} for f, p in sorted(requests.items())],
                                         lambda wanted: compare.video_frames(video, wanted), encoder, store,
                                         batch_size=128)
    return vectors, missing


def source_items(project_dir, compare, scorer, root):
    from action_recognition.annotator.contact_author_dataset import AnnotationStore
    from src.models.inference_cache import ModelOutputCache
    project_dir = Path(project_dir)
    store = AnnotationStore(project_dir); state = store.load(); project = store.project
    other = json.loads((project_dir / "other_team_contacts.json").read_bytes())
    # Optional: frames after a set change (teams swap sides) are out of scope; the
    # near roster and the other_team truth no longer hold there.
    scope_path = project_dir / "evaluation_scope.json"
    scope = json.loads(scope_path.read_bytes())["videos"] if scope_path.exists() else {}
    assets = root / "models/player_reid/osnet_msmt17_v1"
    items = {}
    for vid, meta in project["videos"].items():
        labels = state["labels"]
        end = scope.get(vid, {}).get("end_frame_exclusive", float("inf"))
        other = [c for c in other if c["video_id"] != vid or c["frame"] < end]
        near = []
        for c in project["contacts"]:
            if c["video_id"] != vid or c["frame"] >= end:
                continue
            label = labels.get(c["id"])
            if not label or label["decision"] not in {"player", "other_team"}:
                continue  # unsure / not a contact: no author target
            author = {"decision": label["decision"], "player_id": label.get("player_id")}
            near.append({**c, "author": author})
        truth = sorted(near + [c for c in other if c["video_id"] == vid], key=lambda c: c["frame"])
        contacts = [{"frame": int(c["frame"]), "type": c["type"], "video_id": vid, "event_index": i}
                    for i, c in enumerate(truth)]
        annotations = json.loads(Path(meta["annotations_source"]["path"]).read_bytes())
        video = Path(meta["video_source"]["path"]); sha = meta["video_source"]["sha256"]
        cache_dir = Path(annotations["model_cache"]["directory"]).parent
        # require=False: this new source may lack human-drawn reference crops (captured once).
        cache = ModelOutputCache(video, cache_dir, False, source_identity={"kind": "video", "sha256": sha})
        human = {"players": [{"player_id": p["player_id"],
                              "references": [{"frame": r["frame"], "bbox": r["bbox"]} for r in p["references"]]}
                             for p in state["rosters"][vid]["players"]]}
        base = compare.photo_roster(annotations, source_sha256=sha)
        rosters = {"auto": base, "auto_gallery": compare.gallery_roster(annotations, base),
                   "human_photos": {"schema": "contact_author_photo_roster_v1", "side": "b", "video_sha256": sha,
                                    **human, "label_source": "human", "verified": True}}
        item = {"video_id": vid, "contacts": contacts, "truth": truth, "variants": {}, "fps": annotations["fps"],
                "annotations_path": meta["annotations_source"]["path"]}
        for name, roster in rosters.items():
            vectors, captured = embed_any(compare, annotations, contacts, roster, cache, assets, video)
            features = compare.build_features(annotations, contacts, roster, vectors, context_events=contacts)
            item["variants"][name] = {"features": features, "roster": roster, "captured_crops": captured}
            print(f"{vid} {name}: {len(contacts)} contacts, {len(roster['players'])} people, "
                  f"{captured} crops captured", flush=True)
        item["mapping"], item["naming"] = scorer.map_ids(annotations, human, cache)
        print(f"{vid} naming auto->human: {item['mapping']}", flush=True)
        cache.db.close()
        items[vid] = item
    return items


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True, help="Main checkout (data/, models/, results/)")
    p.add_argument("--compare", type=Path, required=True, help="compare_contact_author_identity_methods.py")
    p.add_argument("--benchmark", type=Path, required=True, help="contact_system_benchmark_20261114_v1 (score.py)")
    p.add_argument("--projects", type=Path, nargs="+", required=True)
    p.add_argument("--frozen", type=Path, required=True, help="frozen_config.json")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise SystemExit("Choose a fresh output directory")
    compare = load_module("compare_methods", args.compare)  # puts the main checkout first on sys.path
    scorer = compare.load_scorer(args.benchmark)
    decoder = load_module("rule_decoding", Path(__file__).with_name("contact_author_rule_decoding.py"))
    frozen = json.loads(args.frozen.read_bytes())
    import joblib
    final = joblib.load(args.root / "models/contact_author/expanded_20261106_v1/model.joblib")
    seen = set(final["manifest"]["source_videos"])
    bundle = {"heads": final["heads"]["all_sides/hgb_soft"], "team_models": final["team_models"],
              "transitions": final["transitions"]}
    args.output.mkdir(parents=True)
    items = {}
    for project in args.projects:
        items.update(source_items(project, compare, scorer, args.root))
    if seen & set(items):
        raise SystemExit(f"Final-fit model saw these sources: {seen & set(items)}")
    with (args.output / "features.pkl").open("wb") as stream:
        pickle.dump(items, stream)
    configs = {"argmax": {}, "frozen": frozen["config"], **{k: v for k, v in decoder.CONFIGS.items() if k != "argmax"}}
    summary = {"frozen_config": frozen, "model": "expanded_20261106_v1 final fit (never saw these sources)",
               "sources": {vid: {"contacts": len(it["truth"]),
                                 "named": sum(c["author"]["decision"] == "player" for c in it["truth"]),
                                 "naming": it["mapping"]} for vid, it in items.items()},
               "results": {}}
    for variant in ("auto", "auto_gallery", "human_photos"):
        data = {}
        for vid, it in items.items():
            features = it["variants"][variant]["features"]
            posterior, scores = compare.model_scores(bundle, features, it["contacts"], vid)
            import numpy as np
            probs = np.array([np.clip(np.asarray(s[:-1], float), decoder.EPS, None) for s in scores])
            probs = probs / probs.sum(axis=1, keepdims=True)
            data[vid] = {"contacts": it["contacts"], "truth": it["truth"], "posterior": np.asarray(posterior),
                         "people": list(features["options"][:-1]), "probs": probs, "mapping": it["mapping"],
                         "human": variant == "human_photos", "fps": it["fps"]}
        rows = {name: [r for vid, d in data.items() for r in decoder.rows_for(decoder.decode(d, cfg), d, vid)]
                for name, cfg in configs.items()}
        (args.output / "rows").mkdir(exist_ok=True)
        for name, method_rows in rows.items():
            s = decoder.score(method_rows); w, l, pv = decoder.paired(rows["argmax"], method_rows)
            s.update({"vs_argmax": {"win": w, "lose": l, "p": pv}, "by_type": decoder.by_type(method_rows),
                      "per_video": {vid: decoder.score([r for r in method_rows if r["video_id"] == vid])
                                    for vid in data}})
            summary["results"][f"{variant}/{name}"] = s
            (args.output / "rows" / f"{variant}__{name}.json").write_text(json.dumps(method_rows, indent=1))
            per = " ".join(f"{vid[:8]}:{v['correct']}/{v['named']}" for vid, v in s["per_video"].items())
            print(f"{variant:13} {name:14} {s['correct']:3d}/{s['named']} {s['recall']:.3f} prec {s['precision']:.3f} "
                  f"+{w}/-{l} p={pv:.3f}  {per}", flush=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
