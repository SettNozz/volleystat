"""Warm-start event candidates from a partial, explicitly human-labeled video.

Unknown time stays masked. Only human phase ranges supply new phase targets.
Normalization and decoder grammar stay with the starting checkpoint. Old gold
sources provide replay and regression checks, not an untouched final test.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluation.adapt_new_hall import log, read, sha, write

NEW_STEM = "en9RD3w5Kw8"
GOLD_STEMS = ("Khe4P8QcJkg_5_4k", "j0gRhgFCgIs_4_4k", "j3BO9GgUFBI_3_4k")


def partial_labels(project, video_id, length, stride=2):
    """Merge timestamp duplicates without choosing between conflicting types."""
    from action_recognition.rally_spotting import dense_contacts as dc

    rows = defaultdict(list)
    for event in project["annotations"]:
        if event["video_id"] == video_id and event.get("label_source") == "human":
            frame = int(round(event["frame"] / stride))
            if not 0 <= frame < length:
                raise ValueError("Human contact outside captured prefix")
            rows[frame].append(event)
    contacts, conflicts = [], []
    for frame, events in sorted(rows.items()):
        types = {event["event_type"] for event in events}
        cores = {dc.to_core(t) for t in types}
        teams = {event.get("team_side") for event in events}
        contact_type = next(iter(types)) if len(types) == 1 else None
        core_type = next(iter(cores)) if len(cores) == 1 else None
        if contact_type not in dc.CONTACT_TYPES:
            contact_type = None
        contacts.append({"frame":frame,"contact_type":contact_type,"core_type":core_type,
                         "team":next(iter(teams)) if len(teams) == 1 else None,
                         "annotation_ids":[e["annotation_id"] for e in events],
                         "native_frames":[e["frame"] for e in events]})
        if len(types) > 1 or len(teams) > 1:
            conflicts.append({"frame":frame,"native_frames":[e["frame"] for e in events],
                              "raw_types":sorted(types),"sides":sorted(teams),
                              "action":"Keep agreed dimensions; mask conflicting dimensions; preserve source"})
    phases = np.zeros(length,dtype=np.int64)
    vocabulary = {name:i for i,name in enumerate(dc.EXPORTED_PHASES)}
    for segment in project["segments"]:
        if segment["video_id"] != video_id or segment.get("label_source") != "human":
            continue
        phase = vocabulary.get(segment.get("match_phase"))
        if phase is None:
            continue
        left = max(0,int(np.ceil(segment["start_frame"] / stride)))
        right = min(length,int(np.floor(segment["end_frame"] / stride))+1)
        phases[left:right] = phase
    targets,audit = dc.build_targets(length,phases,contacts,contact_radius=2,guard=3)
    # Two different contacts whose widened targets overlap are not resolved by
    # list order. Mask only the conflicting overlap.
    owners = defaultdict(set)
    for contact in contacts:
        if contact["contact_type"] is not None:
            for frame in range(max(0,contact["frame"]-2),min(length,contact["frame"]+3)):
                owners[frame].add(contact["contact_type"])
    overlap = [frame for frame,types in owners.items() if len(types)>1]
    targets[overlap] = dc.IGNORE_INDEX
    audit["masked_frames"] = int((targets == dc.IGNORE_INDEX).sum())
    for index,name in enumerate(dc.LABEL_TYPES):
        audit["label_"+name] = int((targets == index).sum())
    audit.update({"raw_human_contacts":sum(map(len,rows.values())),"unique_contacts":len(contacts),
                  "conflicts":conflicts,"conflicting_overlap_frames":overlap,
                  "unknown_time_policy":"IGNORE_INDEX; never unobserved background",
                  "new_phase_labels":"explicit human segments only"})
    return targets,contacts,audit


def prepare(args):
    from action_recognition.rally_spotting.prepare import build_continuous_features, FEATURE_NAMES
    from action_recognition.rally_spotting import dense_contacts as dc
    from action_recognition.event_clips.config import ALL_FEATURE_NAMES

    provenance = read(args.output / "feature_video/provenance.json")
    project_path = args.output / "snapshots/full_video_annotations.json"
    project = read(project_path)
    human_videos = {e["video_id"] for e in project["annotations"] if e.get("label_source") == "human"}
    if human_videos != {"en9RD3w5Kw8_set_1"}:
        raise ValueError("Round 1 expects first-set contacts only; define an explicit scope for additional sources")
    annotation_path = args.output / "analysis/en9RD3w5Kw8_set_1_review_30fps_annotations.json"
    old = ROOT / "data/event_clips_three_full_gold_causal_120f_v1"
    original = read(old / "manifest.json")
    old_schema = read(old / "features/feature_schema.json")
    actual_groups = {c["source_stem"] for c in original["clips"]}
    if (original["feature_schema"] != "resolution_normalized_v2"
            or old_schema["feature_schema"] != "resolution_normalized_v2"
            or len(original["clips"]) != 414 or actual_groups != set(GOLD_STEMS)
            or any(c.get("label_source") != "human" for c in original["clips"])):
        raise ValueError("Active checkpoint dataset changed; inspect before training")
    log({"preflight_manifest":str(args.output/"event_dataset/manifest.json"),
         "features_path":str(args.output/"event_dataset/features"),
         "source_groups":list(GOLD_STEMS)+[NEW_STEM],"reserved_validation":["zQwKVRi92yk"],
         "label_provenance":"immutable human snapshot + existing completed full gold",
         "feature_schema":"resolution_normalized_v2: 10 trajectory + 8 pose",
         "split_policy":"all cuts of en9RD3w5Kw8 in train; no source shared with reserved validation",
         "old_manifest_clips":414,"new_human_contact_annotations":len(project["annotations"]),
         "feature_input":str(annotation_path),"human_snapshot_sha256":sha(project_path)})
    annotations = read(annotation_path)
    numbers,features = build_continuous_features(annotations)
    if len(features) != provenance["frames"] or int(numbers[0]) != 0:
        raise ValueError("Capture and feature timeline disagree")
    if not np.isfinite(features).all():
        raise ValueError("Non-finite event feature input")
    targets,contacts,audit = partial_labels(project,"en9RD3w5Kw8_set_1",len(features),provenance["frame_stride"])
    destination = args.output / "event_dataset"
    destination.mkdir(exist_ok=False)
    np.savez_compressed(destination / "new_source.npz",features=features,targets=targets,frame_numbers=numbers)
    write(destination / "contacts.json",contacts)
    write(destination / "target_audit.json",audit)
    features_dir = destination / "features"
    features_dir.mkdir()
    clips = []
    for clip in original["clips"]:
        identity = clip["clip_id"]
        matches = [old / "features" / (identity+suffix) for suffix in (".npz",".parquet")]
        source = next((p for p in matches if p.exists()),None)
        if source is None:
            raise ValueError(f"Missing authoritative replay features: {identity}")
        import shutil
        shutil.copy2(source,features_dir/source.name)
        clips.append({**clip,"source_video_group":clip["source_stem"],"split":"train_replay"})
    sequence_features = np.concatenate((features[:,:10],features[:,12:20]),axis=1)
    new_clips = []
    for contact in contacts:
        if contact["core_type"] is None:
            continue
        frame = contact["frame"]
        if frame < 4:
            continue
        identity = f"{NEW_STEM}_set1_human_f{frame:07d}"
        start = max(0,frame-119)
        values = sequence_features[start:frame+1].copy()
        # Match compute_clip_features: a causal clip has no velocity anchor
        # outside its first row, even when the continuous source does.
        values[0,[2,3,8]] = 0
        np.savez_compressed(features_dir/(identity+".npz"),features=values)
        clip = {"clip_id":identity,"source_video":provenance["video"],"source_stem":NEW_STEM,
                "source_video_group":NEW_STEM,"start_frame":start,"end_frame":frame,"contact_frame":frame,
                "num_frames":frame-start+1,"event_types":[contact["core_type"]],
                "full_event_types":[contact["contact_type"]] if contact["contact_type"] else [],
                "annotation_ids":contact["annotation_ids"],"label_source":"human",
                "feature_schema":"resolution_normalized_v2","window_policy":"causal_past_only",
                "fps":float(annotations["fps"]),"split":"train_adaptation"}
        clips.append(clip)
        new_clips.append(clip)
    split = {"unit":"complete_original_source_video","train_groups":list(GOLD_STEMS)+[NEW_STEM],
             "reserved_validation_groups":["zQwKVRi92yk"],"held_out_labeled_sources":[],
             "regression_caveat":"Old gold sources were seen by the base; new prefix is training fit"}
    manifest = {"schema_version":3,"feature_schema":"resolution_normalized_v2","label_source":"human",
                "clips":clips,"source_project":str(project_path),"source_project_sha256":sha(project_path),
                "source_replay_manifest":str(old/"manifest.json"),"source_replay_manifest_sha256":sha(old/"manifest.json"),
                "source_replay_schema_sha256":sha(old/"features/feature_schema.json"),
                "source_analysis":str(annotation_path),"source_analysis_sha256":sha(annotation_path),
                "raw_model_input":"Ball/pose outputs are features, never target labels",
                "split_policy":split,"feature_names":ALL_FEATURE_NAMES,
                "fps_policy":"Native 59.94 fps sampled at even frames to 29.97 fps; human coordinates divided by two",
                "counts":{"old_manifest_clips":len(original["clips"]),"new_core_clips":len(new_clips),
                          "new_raw_human_contacts":audit["raw_human_contacts"],"new_unique_contacts":len(contacts)},
                "complete_source":False,"metric_reviewed_prefix_seconds":600,
                "partial_labels":"Only contacts and explicit human phase ranges; all other targets masked"}
    write(destination / "manifest.json",manifest)
    write(features_dir / "feature_schema.json",{"feature_schema":"resolution_normalized_v2","num_features":18,
                                               "layout":"10 trajectory + 8 pose","feature_names":ALL_FEATURE_NAMES})
    write(destination / "continuous_schema.json",{"feature_schema":"resolution_normalized_v2","feature_names":FEATURE_NAMES})
    log({"manifest":str(destination/"manifest.json"),"features_path":str(features_dir),
         "label_provenance":"human snapshot; no model/FSM labels","schema":manifest["feature_schema"],
         "counts":manifest["counts"],"split_policy":split,"partial_target_audit":audit})


def sources(args):
    from action_recognition.rally_spotting import dense_contacts as dc
    from action_recognition.rally_spotting import spotter_dataset as sd
    from scripts.models.train_contact_spotter import build_parser, load_sources

    default_args = build_parser().parse_args([])
    old,_,_ = load_sources(default_args,GOLD_STEMS)
    arrays = np.load(args.output / "event_dataset/new_source.npz",allow_pickle=False)
    contacts = read(args.output / "event_dataset/contacts.json")
    new = {"stem":NEW_STEM,"frames":len(arrays["features"]),"features":arrays["features"],
           "targets":arrays["targets"],"structure":None,"sparse":False,
           "verified_contacts":len(contacts),"truth":dc.truth_events(contacts,raw_only=False)}
    return old,new


def train_spotter(args):
    import torch
    from torch import nn
    from action_recognition.rally_spotting import dense_contacts as dc, spotter_dataset as sd
    from action_recognition.rally_spotting.contact_spotter import save_checkpoint
    from action_recognition.rally_spotting.model import RallySpottingTCN
    from scripts.models.train_contact_spotter import enforce_determinism

    out = args.output / "contact_spotter_candidate.pt"
    if out.exists():
        raise FileExistsError(out)
    enforce_determinism()
    registry = read(ROOT / "configs/model_registry.json")["models"]["contact_spotter"]
    base = ROOT / registry["fallback"]
    if sha(base) != registry["sha256"]:
        raise ValueError("Contact spotter pin mismatch")
    payload = torch.load(base,map_location="cpu",weights_only=False)
    old,new = sources(args)
    training = old+[new]
    mean,std = payload["mean"],payload["std"]
    values = [((source["features"]-mean)/std).astype(np.float32) for source in training]
    items = supervised_windows(training,payload["window"],60,3)
    if not items:
        raise ValueError("No supervised event training windows")
    weights = sd.class_weights([s["targets"] for s in training],25.,"max")
    device = torch.device("cuda")
    criterion = nn.CrossEntropyLoss(weight=torch.from_numpy(weights).to(device),ignore_index=dc.IGNORE_INDEX)
    manifest = read(args.output / "event_dataset/manifest.json")
    log({"manifest":str(args.output / "event_dataset/manifest.json"),"features":str(args.output/"event_dataset/new_source.npz"),
         "schema":manifest["feature_schema"],"label_provenance":"human full gold + partial new human project",
         "split_policy":manifest["split_policy"],"counts":manifest["counts"],"window_count":len(items),
         "normalization":"frozen base","decoder_constraints":"frozen base","epochs":args.epochs,"lr":.0001})
    members,history = [],[]
    for member_index,state in enumerate(payload["members"]):
        seed = 42+member_index
        torch.manual_seed(seed)
        model = RallySpottingTCN(**payload["config"]).to(device)
        model.load_state_dict(state)
        optimizer = torch.optim.AdamW(model.parameters(),lr=.0001,weight_decay=.0001)
        rng = np.random.default_rng(seed)
        for epoch in range(args.epochs):
            model.train()
            order = rng.permutation(len(items))
            losses = []
            for position in range(0,len(order),16):
                batch = [items[i] for i in order[position:position+16]]
                x = np.zeros((len(batch),payload["window"],values[0].shape[1]),np.float32)
                y = np.full((len(batch),payload["window"]),dc.IGNORE_INDEX,np.int64)
                for row,(index,start) in enumerate(batch):
                    end = min(start+payload["window"],training[index]["frames"])
                    x[row,:end-start] = values[index][start:end]
                    y[row,:end-start] = training[index]["targets"][start:end]
                logits = model(torch.from_numpy(x).to(device))
                loss = criterion(logits.reshape(-1,dc.NUM_LABELS),torch.from_numpy(y).to(device).reshape(-1))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                optimizer.step()
                losses.append(float(loss.detach()))
            row = {"member":member_index,"epoch":epoch+1,"loss":float(np.mean(losses))}
            history.append(row)
            log(row)
        members.append({k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
        del model,optimizer
    provenance = {"base":str(base),"base_sha256":sha(base),"manifest":str(args.output/"event_dataset/manifest.json"),
                  "manifest_sha256":sha(args.output/"event_dataset/manifest.json"),"split_policy":manifest["split_policy"],
                  "counts":manifest["counts"],"epoch_budget":args.epochs,"selection":"fixed budget; no held-out selection",
                  "training_settings":{"lr":.0001,"weight_decay":.0001,"batch_size":16,"window_stride":60,
                                       "contact_repeat":3,"class_weight_cap":25.,"member_seeds":[42+i for i in range(len(members))]},
                  "normalization":"frozen base","constraints":"frozen base","training_history":history,
                  "production_registry_changed":False,"label_source":"human"}
    save_checkpoint(out,members,payload["config"],mean,std,payload["constraints"],provenance,
                    window=payload["window"],stride=payload["stride"],transition_weight=payload["transition_weight"])
    write(args.output/"contact_spotter_candidate.pt.json",provenance)
    log({"checkpoint":str(out),"sha256":sha(out)})


def supervised_windows(sources,window,stride,contact_repeat):
    """Keep explicit phase negatives; omit windows whose every target is masked."""
    from action_recognition.rally_spotting import dense_contacts as dc, spotter_dataset as sd
    return [(index,start) for index,start in sd.training_windows(sources,window,stride,contact_repeat)
            if np.any(sources[index]["targets"][start:start+window] != dc.IGNORE_INDEX)]


def train_sequence(args):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
    from action_recognition.models.sequence_event_model import load_checkpoint, save_checkpoint
    from action_recognition.training.train_event_sequence import run_epoch
    from scripts.models.train_contact_spotter import enforce_determinism

    out = args.output / "event_sequence_candidate.pt"
    if out.exists():
        raise FileExistsError(out)
    enforce_determinism()
    registry = read(ROOT / "configs/model_registry.json")["models"]["event_sequence"]
    base = ROOT / registry["fallback"]
    if sha(base) != registry["sha256"]:
        raise ValueError("Event sequence pin mismatch")
    model,payload = load_checkpoint(base,"cpu")
    manifest_path = args.output / "event_dataset/manifest.json"
    manifest = read(manifest_path)
    features = args.output / "event_dataset/features"
    dataset = sequence_dataset(manifest["clips"],features,payload)
    loader = DataLoader(dataset,batch_size=32,shuffle=True,generator=torch.Generator().manual_seed(42))
    model = model.to("cuda")
    torch.manual_seed(42)
    counts = np.bincount(dataset.class_indices(),minlength=4)
    weights = torch.tensor(len(dataset)/np.maximum(4*counts,1),dtype=torch.float32,device="cuda")
    criterion = nn.CrossEntropyLoss(weight=weights,label_smoothing=.05)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.00005,weight_decay=.0001)
    log({"manifest":str(manifest_path),"features_path":str(features),"label_source":"human",
         "schema":manifest["feature_schema"],"split_policy":manifest["split_policy"],
         "counts":manifest["counts"],"core_training_examples":len(dataset),"class_counts":counts.tolist(),
         "normalization":"frozen base","active_mask":"frozen base; applied after normalization",
         "epochs":args.epochs,"lr":.00005})
    history = []
    for epoch in range(args.epochs):
        loss,_,_ = run_epoch(model,loader,criterion,"cuda",optimizer)
        row = {"epoch":epoch+1,"loss":loss}
        history.append(row)
        log(row)
    extra = {k:v for k,v in payload.items() if k not in {"state_dict","model_type","input_dim","event_types"}}
    extra.update({"adaptation":True,"base_checkpoint":str(base),"base_sha256":sha(base),
                  "manifest":str(manifest_path),"manifest_sha256":sha(manifest_path),
                  "training_examples":len(dataset),"training_history":history,
                  "adaptation_epochs":args.epochs,"excluded_non_core":dataset.excluded_non_core,
                  "training_settings":{"lr":.00005,"batch_size":32,"weight_decay":.0001,"label_smoothing":.05,"seed":42},
                  "split_policy":manifest["split_policy"],"final_fit":False,
                  "active_mask_policy":"frozen base; identical inactive-channel masking in train, evaluation and streaming",
                  "selection":"fixed epoch budget; no independent held-out score",
                  "production_registry_changed":False})
    # Starting validation metrics describe the old model, never this candidate.
    for key in list(extra):
        if key.startswith("val_") or key in {"per_class_f1","epoch"}:
            extra.pop(key)
    save_checkpoint(out,model,payload["model_type"],payload["input_dim"],extra=extra)
    del model,optimizer
    torch.cuda.empty_cache()
    score_sequence(args)


def score_sequence(args):
    manifest_path = args.output / "event_dataset/manifest.json"
    features = args.output / "event_dataset/features"
    registry = read(ROOT / "configs/model_registry.json")["models"]["event_sequence"]
    base = ROOT / registry["fallback"]
    out = args.output / "event_sequence_candidate.pt"
    scores = {}
    for name,path in (("before",base),("after",out)):
        scores[name] = {}
        for group,stems in (("new_hall_training_fit",{NEW_STEM}),("old_gold_regression",set(GOLD_STEMS))):
            scores[name][group] = evaluate_sequence(manifest_path,features,path,stems)
    scores["limitations"] = ["Training-fit and old-source regression only; no unseen-source accuracy estimate."]
    write(args.output/"event_sequence_comparison.json",scores)
    log(scores)


def sequence_dataset(clips,features,payload):
    """Use the exact inactive-channel contract of the streaming checkpoint."""
    from action_recognition.data.event_clip_dataset import EventClipDataset

    class MaskedDataset(EventClipDataset):
        def __getitem__(self,index):
            values,label = super().__getitem__(index)
            if payload.get("feature_active_mask") is not None:
                values[:,~np.asarray(payload["feature_active_mask"],dtype=bool)] = 0
            return values,label

    dataset = MaskedDataset(clips,features,sequence_len=payload["sequence_len"])
    dataset.set_normalization(payload["feature_mean"],payload["feature_std"])
    return dataset


def evaluate_sequence(manifest_path,features,path,stems):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
    from action_recognition.models.sequence_event_model import load_checkpoint
    from action_recognition.training.train_event_sequence import run_epoch,per_class_f1

    model,payload = load_checkpoint(path,"cuda")
    model = model.to("cuda")
    clips = [c for c in read(manifest_path)["clips"] if c["source_stem"] in stems]
    dataset = sequence_dataset(clips,features,payload)
    loss,predicted,truth = run_epoch(model,DataLoader(dataset,batch_size=32),nn.CrossEntropyLoss(),"cuda")
    per_class,macro = per_class_f1(truth,predicted)
    confusion = np.zeros((4,4),dtype=np.int64)
    for actual,guess in zip(truth,predicted):
        confusion[int(actual),int(guess)] += 1
    return {"checkpoint":str(path),"source_groups":sorted(stems),"examples":len(dataset),
            "accuracy":float((predicted==truth).mean()),"macro_f1":macro,"per_class_f1":per_class,
            "loss":loss,"confusion_matrix":confusion.tolist(),"event_types":payload["event_types"],
            "active_mask_applied":True,"scope":"training fit / base-seen regression; not held-out"}


def event_scores(predicted, truth, types, tolerance, project=False):
    from action_recognition.rally_spotting import dense_contacts as dc
    from action_recognition.rally_spotting.metrics import match_events, _prf
    per_class = {}
    total = np.zeros(3,dtype=np.int64)
    for name in types:
        p = [int(e["frame"]) for e in predicted if (dc.to_core(e["type"]) if project else e["type"]) == name]
        t = [int(e["frame"]) for e in truth if (e.get("core_type") if project else e["type"]) == name]
        counts = match_events(p,t,tolerance)
        total += counts
        per_class[name] = _prf(*counts)
    present = [r["f1"] for r in per_class.values() if r["tp"]+r["fn"]]
    return {"micro":_prf(*(int(v) for v in total)),"macro_f1":float(np.mean(present)) if present else 0.,"per_class":per_class}


def score_spotter(args):
    import torch
    from action_recognition.rally_spotting import dense_contacts as dc
    from action_recognition.rally_spotting.contact_spotter import ContactSpotter

    old,new = sources(args)
    registry = read(ROOT/"configs/model_registry.json")["models"]["contact_spotter"]
    scores = {}
    for name,path in (("before",ROOT/registry["fallback"]),("after",args.output/"contact_spotter_candidate.pt")):
        spotter = ContactSpotter.load(path,torch.device("cuda"))
        scores[name] = {"checkpoint":str(path),"sha256":sha(path),"sources":{}}
        for source in old+[new]:
            from action_recognition.rally_spotting import constrained_decode as cd
            probabilities = spotter.probabilities(source["features"])
            labels = cd.constrained_viterbi(np.log(np.maximum(probabilities,1e-12)),spotter.constraints,
                                           transition_weight=spotter.transition_weight)
            predicted = [event for event in cd.events_from_labels(labels,probabilities)
                         if spotter._surrounding_phases(labels,event["frame"]) != ("between","between")]
            truth = source["truth"]
            end = source["frames"]
            if source["stem"] == NEW_STEM:
                end = int(600*30000/1001)
            predicted = [e for e in predicted if e["frame"] < end]
            truth = [e for e in truth if e["frame"] < end]
            ambiguous = [e["frame"] for e in truth if e["type"] is None]
            typed_predictions = [e for e in predicted if all(abs(e["frame"]-f)>6 for f in ambiguous)]
            typed_truth = [e for e in truth if e["type"] is not None]
            scores[name]["sources"][source["stem"]] = {
                "scope":"first 600 seconds training fit" if source["stem"] == NEW_STEM else "old-source regression",
                "raw_6class":{str(t):event_scores(typed_predictions,typed_truth,dc.CONTACT_TYPES,t) for t in (3,6,10)},
                "core_4class":{str(t):event_scores(predicted,truth,dc.CORE_TYPES,t,True) for t in (3,6,10)},
                "predictions":len(predicted),"human_contacts":len(truth)}
            write(args.output/f"spotter_{name}_{source['stem']}_predictions.json",predicted)
            log({"model":name,"source":source["stem"],"core_f1_at6":scores[name]["sources"][source["stem"]]["core_4class"]["6"]["micro"]["f1"]})
        del spotter
    scores["limitations"] = ["All labeled sources were used in training or base pretraining.",
                              "New prefix uses user-reported first ten minutes; remaining video is unscored.",
                              "Both event models receive the same new detector/pose features.",
                              "No independent new-hall validation labels exist yet."]
    write(args.output/"contact_spotter_comparison.json",scores)


def apply_sequence(args):
    """Replay only the new temporal model on immutable saved observations."""
    from types import SimpleNamespace
    from src.pipeline.game_analyzer import GameAnalyzer
    from src.models.inference_cache import ModelOutputCache,CachedForward,model_spec,file_digest
    from action_recognition.inference.streaming_event_predictor import StreamingEventPredictor

    stem = "en9RD3w5Kw8_set_1_review_30fps"
    source = args.output / "analysis" / (stem+"_annotations.json")
    annotations = read(source)
    stats = read(source.with_name(stem+"_stats.json"))
    destination = args.output / "sequence_result"
    if destination.exists():
        raise FileExistsError(destination)
    checkpoint = args.output / "event_sequence_candidate.pt"
    log({"operation":"capture new event_sequence logits only from saved ball/poses",
         "source":str(source),"checkpoint":str(checkpoint),
         "missing_stage":"neural_logits for the new checkpoint; raw detection pass already complete"})
    cache = ModelOutputCache(annotations["original_video_path"],args.output/"inference_cache",require=False)
    if cache.source != stats["model_cache"]["source"]:
        cache.db.close()
        raise ValueError("Saved analysis video fingerprint changed")
    try:
        analyzer = GameAnalyzer.__new__(GameAnalyzer)
        analyzer.calibration = SimpleNamespace(**{key:annotations[key] for key in
                    ("net_y","net_tape_top","frame_width","frame_height")})
        analyzer._event_predictor = StreamingEventPredictor(checkpoint)
        analyzer._event_predictor.model = CachedForward(analyzer._event_predictor.model,cache,
            model_spec(checkpoint,backend=file_digest(ROOT/"action_recognition/models/sequence_event_model.py")))
        old_pose_features = [tuple(frame.get("pose_f") or ()) for frame in annotations["frames"]]
        analyzer._recompute_features_and_predictions(annotations["frames"],annotations["fps"])
        difference = max((max((abs(a-b) for a,b in zip(old,frame.get("pose_f") or ())),default=0.)
                          for old,frame in zip(old_pose_features,annotations["frames"])),default=0.)
        if difference > 1e-6:
            raise ValueError(f"Saved pose features changed during temporal replay: {difference}")
        cache_summary = cache.summary()
        if set(cache_summary["computed_outputs_by_stage"]) - {"neural_logits"}:
            raise ValueError("Temporal replay unexpectedly ran a raw model stage")
    finally:
        cache.db.close()
    report = {"checkpoint":str(checkpoint),"checkpoint_sha256":sha(checkpoint),
              "source_annotations":str(source),"source_annotations_sha256":sha(source),
              "cache":cache_summary,"max_pose_feature_difference":difference,
              "scope":"only temporal predictions; ball, poses, geometry and FSM unchanged"}
    annotations["event_sequence_replay"] = stats["event_sequence_replay"] = report
    stats["models"]["event_sequence"] = {"name":"event_sequence","source":"explicit_candidate_override",
                                         "path":str(checkpoint),"sha256":sha(checkpoint)}
    destination.mkdir()
    for suffix,payload in (("_annotations.json",annotations),("_stats.json",stats)):
        with (destination/(stem+suffix)).open("x",encoding="utf-8") as output:
            json.dump(payload,output,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    log({"output":str(destination),"replay":report})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("prepare","train-spotter","train-sequence","score-spotter","score-sequence","apply-sequence"))
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--epochs",type=int,default=4)
    args = parser.parse_args()
    {"prepare":prepare,"train-spotter":train_spotter,"train-sequence":train_sequence,
     "score-spotter":score_spotter,"score-sequence":score_sequence,"apply-sequence":apply_sequence}[args.command](args)


if __name__ == "__main__":
    main()
