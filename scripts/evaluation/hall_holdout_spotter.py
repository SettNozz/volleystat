"""Leave-one-hall-out contact-spotter experiment: feature schema and augmentation.

Each fold holds one new hall out completely, trains from scratch on the three
gold videos plus the other new halls (partial human labels), and scores the
held-out hall against its human contacts. Variants differ only in inputs:

* ``v2``      resolution_normalized_v2 channels (production today)
* ``v2_aug``  v2 channels from randomly re-projected camera views
* ``v3``      court_relative_v3 channels (action_recognition/rally_spotting/court_features.py)
* ``v3_aug``  v3 channels from randomly re-projected camera views

Same recipe as scripts/models/train_contact_spotter.py (fixed epochs, seed
ensemble, decode constraints counted from the gold phase tracks). Augmented
views reuse the original human targets; every epoch draws one view per source,
so all variants take the same number of steps. Nothing here touches production
models, source annotations or datasets; outputs go to ``--output`` only.

    python scripts/evaluation/hall_holdout_spotter.py features --output DIR
    python scripts/evaluation/hall_holdout_spotter.py train --output DIR
    python scripts/evaluation/hall_holdout_spotter.py final --output DIR --variant v3_aug
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GOLD = ("Khe4P8QcJkg_5_4k", "j0gRhgFCgIs_4_4k", "j3BO9GgUFBI_3_4k")
D = Path("D:/videos_for_analysis_TM")
NEW_HALLS = {
    "friday": {
        "annotations": D / "ball_imgsz3840_e2e_20261130_v1/friday/27_11_26_TM_friday_training_00-02-25_to_00-19-45_annotations.json",
        "project": D / "review_friday_training_20261128_v1/full_video_annotations.json",
        "video_id": "friday_training_20261127_first10m", "stride": 1, "review_end_seconds": 600.0,
        "group": "27_11_26_TM_friday_training"},
    "bavua": {
        "annotations": D / "ball_imgsz3840_e2e_20261130_v1/bavua/GX010428_superview_linear_2997fps_annotations.json",
        "project": D / "review_bavua_saturday_20261129_v1/full_video_annotations.json",
        "video_id": "bavua_saturday_GX010428", "stride": 1, "review_end_seconds": 534.6,
        "group": "gopro_recording_0428"},
    "en9": {
        "annotations": D / "adaptation_20261128_v1/analysis/en9RD3w5Kw8_set_1_review_30fps_annotations.json",
        "project": D / "review_20261127_v1/prepared/full_video_annotations.json",
        "video_id": "en9RD3w5Kw8_set_1", "stride": 2, "review_end_seconds": 607.2,
        "group": "en9RD3w5Kw8"},
}
# Independent test halls: scored as a held-out fold, never in any training set.
TEST_HALLS = {
    "hallB": {
        "annotations": Path("C:/Users/illya/Documents/volleyball_analitics/volleystat/results/viewer/"
                            "job_1796061533890634800/ots3jpQUUAc_0900_1500_annotations.json"),
        "project": D / "holdout_hallB_ots3_20261130_v1/review/full_video_annotations.json",
        "video_id": "hallB_ots3_0900_1500", "stride": 1, "review_end_seconds": 600.0,
        "group": "ots3jpQUUAc"},
}
VARIANTS = ("v2", "v2_aug", "v3", "v3_aug")
AUG_COPIES = 4


def log(message) -> None:
    print(f"[hall-holdout {time.strftime('%H:%M:%S')}] {message}", flush=True)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


# ------------------------------------------------------------------ features

def build_views(annotations, copies, seed):
    from action_recognition.rally_spotting import court_features as cf
    from action_recognition.rally_spotting.prepare import build_continuous_features
    views = {}
    numbers, v2 = build_continuous_features(annotations)
    _, v3 = cf.build_court_features(annotations)
    views["v2_0"], views["v3_0"] = v2, v3
    rng = np.random.default_rng(seed)
    for copy in range(1, copies + 1):
        warped = cf.augment_annotations(annotations, rng)
        _, views[f"v2_{copy}"] = build_continuous_features(warped)
        _, views[f"v3_{copy}"] = cf.build_court_features(warped)
        del warped
    return numbers, views


def features(args):
    from action_recognition.rally_spotting import court_features as cf
    from action_recognition.rally_spotting import dense_contacts as dc
    from scripts.evaluation.adapt_new_hall_events import partial_labels
    from scripts.models.train_contact_spotter import build_parser, load_sources

    out = args.output / "features"
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"created_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "aug_copies": AUG_COPIES,
                "feature_names_v3": list(cf.FEATURE_NAMES), "sources": {}}
    defaults = build_parser().parse_args([])
    gold, _, _ = load_sources(defaults, GOLD)
    for seed, source in enumerate(gold):
        path = Path(source["annotation_path"])
        target = out / f"{source['stem']}.npz"
        if not target.exists():
            annotations = cf.slim_annotations(load_json(path))
            numbers, views = build_views(annotations, AUG_COPIES, 1000 + seed)
            length = source["frames"]
            if not np.allclose(views["v2_0"][:length], source["features"]):
                raise ValueError(f"{source['stem']}: rebuilt v2 features differ from load_source")
            np.savez_compressed(target, targets=source["targets"], structure=source["structure"],
                                **{k: v[:length] for k, v in views.items()})
            log(f"{source['stem']}: {length} frames, geometry {cf.geometry_check(cf.court_geometry(annotations))}")
        manifest["sources"][source["stem"]] = {"kind": "gold", "annotations": str(path), "annotation_sha256": sha(path),
                                               "frames": int(source["frames"]), "verified_contacts": int(source["verified_contacts"]),
                                               "label_source": "human full-video gold"}
    for seed, (name, spec) in enumerate({**NEW_HALLS, **TEST_HALLS}.items()):
        target = out / f"{name}.npz"
        project = load_json(spec["project"])
        if not target.exists():
            annotations = cf.slim_annotations(load_json(spec["annotations"]))
            numbers, views = build_views(annotations, AUG_COPIES, 2000 + seed)
            if int(numbers[0]) != 0:
                raise ValueError(f"{name}: analysis does not start at frame 0")
            targets, contacts, audit = partial_labels(project, spec["video_id"], len(numbers), stride=spec["stride"])
            np.savez_compressed(target, targets=targets, **views)
            (out / f"{name}_target_audit.json").write_text(json.dumps(audit, indent=1, default=str))
            log(f"{name}: {len(numbers)} frames, {len(contacts)} human contacts, "
                f"geometry {cf.geometry_check(cf.court_geometry(annotations))}")
        manifest["sources"][name] = {"kind": "new_hall_partial", "annotations": str(spec["annotations"]),
                                     "annotation_sha256": sha(spec["annotations"]), "project": str(spec["project"]),
                                     "project_sha256": sha(spec["project"]), "video_id": spec["video_id"],
                                     "source_video_group": spec["group"],
                                     "label_source": "human contacts + explicit between-rally ranges; rest ignored"}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    log("features done")


# ------------------------------------------------------------------ training

def features_dir(args):
    return args.features_dir or (args.output / "features")


def load_feature_sources(args, names, schema):
    sources = []
    for name in names:
        arrays = np.load(features_dir(args) / f"{name}.npz", allow_pickle=True)
        views = [arrays[f"{schema}_{copy}"] for copy in range(AUG_COPIES + 1)]
        structure = arrays["structure"] if "structure" in arrays.files and arrays["structure"].shape != () else None
        sources.append({"stem": name, "views": views, "features": views[0], "targets": arrays["targets"],
                        "frames": int(arrays["targets"].shape[0]), "structure": structure})
    return sources


def train_variant(args, train_names, variant, device, *, seeds=None, epochs=None, lr=1e-3,
                  init=None, mean_std=None, clip=None, stride=None):
    """From scratch by default; ``init`` (one state per seed) + ``mean_std`` fine-tune with frozen normalisation."""
    import torch
    from torch import nn
    from action_recognition.rally_spotting import dense_contacts as dc, spotter_dataset as sd
    from action_recognition.rally_spotting.model import RallySpottingTCN
    from scripts.evaluation.adapt_new_hall_events import supervised_windows

    schema = variant.split("_")[0]
    augmented = variant.endswith("_aug")
    sources = load_feature_sources(args, train_names, schema)
    stacked = [view for s in sources for view in (s["views"] if augmented else s["views"][:1])]
    if mean_std is not None:
        mean, deviation = mean_std
    else:
        mean = np.concatenate(stacked).mean(axis=0)
        deviation = np.concatenate(stacked).std(axis=0)
        deviation[deviation < 1e-6] = 1.0
    seeds = list(seeds if seeds is not None else args.seeds)
    epochs = int(epochs if epochs is not None else args.epochs)
    weights = sd.class_weights([s["targets"] for s in sources], 25.0, "max")
    criterion = nn.CrossEntropyLoss(weight=torch.from_numpy(weights).to(device), ignore_index=dc.IGNORE_INDEX)
    items = supervised_windows(sources, args.window, stride or args.stride, args.contact_repeat)
    normalised = [[((v - mean) / deviation).astype(np.float32) for v in s["views"]] for s in sources]
    log(f"  {variant}: {len(sources)} sources, {len(items)} windows/epoch, input {stacked[0].shape[1]} channels")
    members, histories = [], []
    for member_index, seed in enumerate(seeds):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = RallySpottingTCN(input_dim=stacked[0].shape[1], num_classes=dc.NUM_LABELS,
                                 hidden_dim=64, dilations=(1, 2, 4, 8, 16, 32, 64)).to(device)
        if init is not None:
            model.load_state_dict(init[member_index])
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        history = []
        for epoch in range(epochs):
            epoch_started = time.time()
            model.train()
            view_of = [int(rng.integers(0, AUG_COPIES + 1)) if augmented else 0 for _ in sources]
            order = rng.permutation(len(items))
            losses = []
            for position in range(0, len(order), 16):
                batch = [items[i] for i in order[position:position + 16]]
                x = np.zeros((len(batch), args.window, stacked[0].shape[1]), np.float32)
                y = np.full((len(batch), args.window), dc.IGNORE_INDEX, np.int64)
                for row, (index, start) in enumerate(batch):
                    end = min(start + args.window, sources[index]["frames"])
                    x[row, :end - start] = normalised[index][view_of[index]][start:end]
                    y[row, :end - start] = sources[index]["targets"][start:end]
                logits = model(torch.from_numpy(x).to(device))
                loss = criterion(logits.reshape(-1, dc.NUM_LABELS), torch.from_numpy(y).to(device).reshape(-1))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                optimizer.step()
                losses.append(float(loss.detach()))
            history.append(float(np.mean(losses)))
            log(f"    seed {seed} epoch {epoch + 1}: loss {history[-1]:.4f} ({time.time() - epoch_started:.0f}s)")
        members.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        histories.append({"seed": seed, "loss": history})
        config = model.config()
        del model, optimizer
    constraints = _constraints(sources)
    return {"members": members, "config": config, "mean": mean, "std": deviation,
            "constraints": constraints, "history": histories, "windows": len(items)}


def _constraints(sources):
    from action_recognition.rally_spotting import constrained_decode as cd
    from action_recognition.rally_spotting.contact_spotter import UNBOUNDED
    structures = [s["structure"] for s in sources if s["structure"] is not None]
    return cd.estimate_constraints(structures, duration_quantile=0.0, duration_slack=1.5,
                                   self_loop_labels=UNBOUNDED)


def predict_events(trained, features, device):
    import torch
    from action_recognition.rally_spotting import constrained_decode as cd
    from action_recognition.rally_spotting import dense_contacts as dc
    from action_recognition.rally_spotting.contact_spotter import ContactSpotter, predict_dense
    from action_recognition.rally_spotting.model import RallySpottingTCN
    normalised = ((features - trained["mean"]) / trained["std"]).astype(np.float32)
    probabilities = []
    for state in trained["members"]:
        model = RallySpottingTCN(**trained["config"]).to(device)
        model.load_state_dict(state)
        probabilities.append(predict_dense(model, normalised, 240, 120, device))
    probabilities = np.mean(probabilities, axis=0)
    labels = cd.constrained_viterbi(np.log(np.clip(probabilities, 1e-12, None)), trained["constraints"],
                                    transition_weight=1.0)
    events = []
    for event in cd.events_from_labels(labels, probabilities):
        if ContactSpotter._surrounding_phases(labels, int(event["frame"])) == ("between", "between"):
            continue
        events.append({"frame": int(event["frame"]), "type": event["type"],
                       "confidence": float(event["confidence"])})
    return events


def score_hall(name, events):
    from scripts.evaluation.diagnose_new_hall_stages import human_labels, rally_windows, spotter_stage
    spec = {**NEW_HALLS, **TEST_HALLS}[name]
    fps = 30000 / 1001
    contacts, between = human_labels(spec["project"], spec["video_id"], fps)
    span_end = int(round(spec["review_end_seconds"] * fps))
    contacts = [c for c in contacts if c["frame"] <= span_end]
    windows = rally_windows(contacts, between)
    for c in contacts:
        c["ball_observed"] = True  # recall split by ball is not part of this experiment
    result = spotter_stage(contacts, between, events, span_end, windows)
    serves = [e for e in events if e["type"] == "serve" and e["frame"] <= span_end]
    result["predicted_serves"] = len(serves)
    return {k: result[k] for k in ("tp", "fp", "fn", "precision_reviewed_span", "recall", "f1",
                                   "typed_f1", "type_accuracy_on_matches", "recall_by",
                                   "fp_within_18_frames_of_a_human_contact", "predicted_serves")}


def score_gold(stem, events):
    """A held-out gold video against its complete human contacts (+/-6 frames)."""
    from action_recognition.rally_spotting import dense_contacts as dc
    from action_recognition.rally_spotting.metrics import _prf, match_events
    from scripts.evaluation.adapt_new_hall_events import event_scores
    from scripts.models.train_contact_spotter import build_parser, load_sources
    source = load_sources(build_parser().parse_args([]), [stem])[0][0]
    truth = source["truth"]
    any_type = _prf(*match_events([e["frame"] for e in events], [t["frame"] for t in truth], 6))
    typed = event_scores(events, [t for t in truth if t["type"] is not None], dc.CONTACT_TYPES, 6)
    return {"tp": any_type["tp"], "fp": any_type["fp"], "fn": any_type["fn"],
            "precision_reviewed_span": round(any_type["precision"], 3), "recall": round(any_type["recall"], 3),
            "f1": round(any_type["f1"], 3), "typed_f1": round(typed["micro"]["f1"], 3),
            "typed_macro_f1": round(typed["macro_f1"], 3), "type_accuracy_on_matches": None,
            "recall_by": {}, "fp_within_18_frames_of_a_human_contact": None,
            "predicted_serves": sum(e["type"] == "serve" for e in events)}


def train(args):
    import torch
    from scripts.models.train_contact_spotter import enforce_determinism
    determinism = enforce_determinism() if args.deterministic else {"requested": False}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results_path = args.output / "fold_results.json"
    results = load_json(results_path) if results_path.exists() else {}
    for held in args.folds:
        # Test halls never train; a training hall held out leaves the other halls in.
        train_names = [n for n in list(GOLD) + list(NEW_HALLS) if n != held]
        for variant in args.variants:
            key = f"{held}/{variant}"
            if key in results:
                log(f"skip {key} (done)")
                continue
            started = time.time()
            trained = train_variant(args, train_names, variant, device)
            schema = variant.split("_")[0]
            held_features = np.load(features_dir(args) / f"{held}.npz")[f"{schema}_0"]
            events = predict_events(trained, held_features, device)
            score = score_gold(held, events) if held in GOLD else score_hall(held, events)
            results[key] = {"held_out": held, "variant": variant, "train_sources": train_names,
                            "windows": trained["windows"], "loss_history": trained["history"],
                            "minutes": round((time.time() - started) / 60, 1), **score}
            (args.output / "predictions").mkdir(exist_ok=True)
            (args.output / "predictions" / f"{held}_{variant}.json").write_text(json.dumps(events))
            results_path.write_text(json.dumps(results, indent=1))
            log(f"{key}: P {score['precision_reviewed_span']} R {score['recall']} F1 {score['f1']} "
                f"typed {score['typed_f1']} ({results[key]['minutes']} min)")
    (args.output / "determinism.json").write_text(json.dumps(determinism, indent=1))


def twostage(args):
    """Production-style recipe per held-out hall: gold pretrain, then fine-tune.

    Stage 1: gold only, from scratch, 8 epochs, lr 1e-3 (train_contact_spotter).
    Stage 2: gold + the training halls, 4 epochs, lr 1e-4, gradient clip 1,
    window stride 60, normalisation frozen from stage 1 (adaptation round 3).
    ``--recipe scratch`` instead trains once from scratch on gold + training
    halls together (8 epochs, lr 1e-3, stride 30), with no intermediate
    checkpoint. Each run is an independent 3-member ensemble; scores are raw and
    with the production 0.2 s near-duplicate merge. A held-out gold video is also
    left out of the stage-1 pretrain.
    """
    import torch
    from action_recognition.rally_spotting.contact_spotter import merge_near_duplicates
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Parallel workers: one --run-index/--variants slice each, own results file.
    prefix = "twostage" if args.recipe == "twostage" else "scratch"
    path = args.output / f"{prefix}_results{args.results_tag}.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    (args.output / f"predictions_{prefix}").mkdir(exist_ok=True)
    runs = [args.run_index] if args.run_index is not None else range(args.runs)
    for run in runs:
        seeds = [1000 * (run + 1) + offset for offset in (42, 43, 44)]
        for variant in args.variants:
            pretrained = {}
            for held in args.folds:
                key = f"{held}/{variant}/run{run}"
                if key in results:
                    log(f"skip {key}")
                    continue
                started = time.time()
                train_names = [n for n in list(GOLD) + list(NEW_HALLS) if n != held]
                if args.recipe == "scratch":
                    tuned = train_variant(args, train_names, variant, device, seeds=seeds, epochs=8, lr=1e-3)
                else:
                    gold = tuple(g for g in GOLD if g != held)
                    if gold not in pretrained:
                        pretrained[gold] = train_variant(args, list(gold), variant, device, seeds=seeds,
                                                         epochs=8, lr=1e-3)
                    base = pretrained[gold]
                    tuned = train_variant(args, train_names, variant, device, seeds=seeds, epochs=4, lr=1e-4,
                                          init=base["members"], mean_std=(base["mean"], base["std"]),
                                          clip=1.0, stride=60)
                schema = variant.split("_")[0]
                features = np.load(features_dir(args) / f"{held}.npz")[f"{schema}_0"]
                events = predict_events(tuned, features, device)
                merged, _ = merge_near_duplicates(events, 6)
                raw_score = score_gold(held, events) if held in GOLD else score_hall(held, events)
                merged_score = score_gold(held, merged) if held in GOLD else score_hall(held, merged)
                keep = ("tp", "fp", "fn", "precision_reviewed_span", "recall", "f1", "typed_f1", "typed_macro_f1")
                results[key] = {"held_out": held, "variant": variant, "run": run, "seeds": seeds, "recipe": args.recipe,
                                "train_sources": train_names, "minutes": round((time.time() - started) / 60, 1),
                                "raw": {k: raw_score[k] for k in keep if k in raw_score},
                                "merge6": {k: merged_score[k] for k in keep if k in merged_score}}
                (args.output / f"predictions_{prefix}" / f"{held}_{variant}_run{run}.json").write_text(json.dumps(events))
                path.write_text(json.dumps(results, indent=1))
                log(f"{key}: raw F1 {raw_score['f1']} typed {raw_score['typed_f1']} | merge6 F1 {merged_score['f1']} "
                    f"typed {merged_score['typed_f1']} ({results[key]['minutes']} min)")


def final(args):
    """All gold + all new halls; a production-format candidate (never promoted here)."""
    import torch
    from action_recognition.rally_spotting.contact_spotter import save_checkpoint
    from action_recognition.rally_spotting import court_features as cf
    from scripts.models.train_contact_spotter import enforce_determinism
    if args.deterministic:
        enforce_determinism()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    names = list(GOLD) + list(NEW_HALLS)
    trained = train_variant(args, names, args.variant, device)
    schema = args.variant.split("_")[0]
    output = args.output / (args.final_name or f"contact_spotter_{args.variant}_all_halls.pt")
    if output.exists():
        raise FileExistsError(output)
    provenance = {"experiment": str(args.output), "variant": args.variant, "trained_on": names,
                  "feature_manifest_sha256": sha(args.output / "features/manifest.json"),
                  "epochs": args.epochs, "seeds": list(args.seeds), "aug_copies": AUG_COPIES,
                  "selection": "fixed recipe; leave-one-hall-out results in fold_results.json",
                  "label_source": "human", "production_registry_changed": False}
    feature_names = cf.FEATURE_NAMES if schema == "v3" else None
    save_checkpoint(output, trained["members"], trained["config"], trained["mean"], trained["std"],
                    trained["constraints"], provenance, feature_names=feature_names,
                    feature_schema=cf.SCHEMA if schema == "v3" else None)
    (output.with_suffix(".pt.json")).write_text(json.dumps({"provenance": provenance,
                                                            "history": trained["history"]}, indent=1))
    log(f"wrote {output} sha256 {sha(output)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=("features", "train", "twostage", "final"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", nargs="+", default=list(NEW_HALLS))
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS))
    parser.add_argument("--variant", default="v3_aug")
    parser.add_argument("--runs", type=int, default=3, help="twostage: independent ensembles per cell")
    parser.add_argument("--run-index", type=int, default=None, help="twostage: only this run (parallel workers)")
    parser.add_argument("--final-name", default=None, help="final: checkpoint file name")
    parser.add_argument("--recipe", choices=("twostage", "scratch"), default="twostage",
                        help="twostage: gold pretrain + fine-tune; scratch: one stage on everything")
    parser.add_argument("--results-tag", default="", help="twostage: suffix of the results file")
    parser.add_argument("--features-dir", type=Path, default=None)
    parser.add_argument("--no-deterministic", dest="deterministic", action="store_false",
                        help="allow cuDNN autotuning (much faster; reruns differ slightly)")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--window", type=int, default=240)
    parser.add_argument("--stride", type=int, default=30)
    parser.add_argument("--contact-repeat", type=int, default=3)
    args = parser.parse_args()
    {"features": features, "train": train, "twostage": twostage, "final": final}[args.command](args)


if __name__ == "__main__":
    main()
