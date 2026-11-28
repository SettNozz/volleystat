"""Versioned new-hall adaptation from human reviews; production stays pinned.

Every command writes under an explicitly supplied experiment directory. New
sets stay in one source group. Regression sets seen by the starting checkpoint
are never described as independent validation.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, default=str)


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def log(data):
    print(json.dumps(data, ensure_ascii=False, default=str), flush=True)


def legacy_group(name):
    match = re.search(r"GX\d{2}(\d{4})", name)
    return "gopro_recording_" + match[1] if match else name.split("_frame")[0]


def verified_ball_records(manifest_path, reviews_path):
    """Reject changed pixels, unverified rows and guessed/derived labels."""
    from action_recognition.annotator.ball_frame_annotator import validate_review

    manifest_path, reviews_path = Path(manifest_path), Path(reviews_path)
    manifest, reviews = read(manifest_path), read(reviews_path)
    if reviews.get("manifest_sha256") != sha(manifest_path):
        raise ValueError(f"Changed manifest: {manifest_path}")
    for key in ("source_video_group", "video_sha256"):
        if reviews.get(key) != manifest.get(key):
            raise ValueError(f"Review provenance mismatch: {key}")
    by_id = {str(frame["id"]): frame for frame in manifest["frames"]}
    records = []
    for identity, review in reviews.get("frames", {}).items():
        if not review.get("verified") or review.get("label_source") != "human":
            continue
        frame = by_id[identity]
        validated = validate_review(review, frame)
        if validated["status"] not in {"visible", "absent"}:
            continue
        image = (manifest_path.parent / frame["image"]).resolve()
        if not image.is_relative_to(manifest_path.parent.resolve()):
            raise ValueError("Image path leaves review package")
        if sha(image) != frame["image_sha256"] or review.get("image_sha256") != frame["image_sha256"]:
            raise ValueError(f"Changed image: {image}")
        records.append({**frame, **validated, "source_image": str(image),
                        "source_video_group": manifest["source_video_group"]})
    return manifest, records


def prepare_ball(args):
    collection = read(args.collection)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    snapshot = out / "snapshots"
    write(snapshot / "collection.json", collection)
    events_bytes = Path(collection["event_output"]).read_bytes()
    (snapshot / "full_video_annotations.json").write_bytes(events_bytes)
    new_rows, packages = [], []
    for package in collection["ball_packages"]:
        if not Path(package["output"]).exists():
            continue
        manifest, records = verified_ball_records(package["manifest"], package["output"])
        if not records:
            continue
        if package["source_video_group"] != "en9RD3w5Kw8":
            raise ValueError("This adaptation accepts only the requested first match")
        write(snapshot / (package["id"] + "_manifest.json"), manifest)
        reviews_bytes = Path(package["output"]).read_bytes()
        (snapshot / (package["id"] + "_reviews.json")).write_bytes(reviews_bytes)
        packages.append({"id": package["id"], "manifest": package["manifest"],
                         "manifest_sha256": sha(package["manifest"]),
                         "reviews": package["output"],
                         "reviews_sha256": hashlib.sha256(reviews_bytes).hexdigest(),
                         "frames": len(records),
                         "statuses": dict(Counter(r["status"] for r in records)),
                         "boxes": sum(len(r["boxes"]) for r in records),
                         "coordinate_space": manifest.get("coordinate_space", "rectified_image_pixels"),
                         "image_transform": manifest.get("image_transform", "source corrected-video provenance")})
        new_rows.extend({**r, "package": package["id"]} for r in records)
    if not new_rows:
        raise ValueError("No verified human ball frames")

    legacy = ROOT / "data/yolo_fullframe_merged"
    candidates = []
    for old_split in ("train", "val"):
        for image in sorted((legacy / old_split / "images").glob("*.jpg")):
            candidates.append((image, legacy / old_split / "labels" / (image.stem + ".txt"), legacy_group(image.stem)))
    # Hold out the entire legacy video001 group from this adaptation's loss.
    # It was seen by the original model: a regression check, not an unseen test.
    regression = [r for r in candidates if r[2] == "video001" and r[0].parent.parent.name == "val"]
    replay_pool = [r for r in candidates if r[2] != "video001"]
    rng = random.Random(args.seed)
    rng.shuffle(replay_pool)
    replay = sorted(replay_pool[:args.replay_frames], key=lambda r: str(r[0]))
    records = []
    for split, rows in (("train", new_rows),):
        for row in rows:
            name = row["package"] + "_frame_" + str(row["frame"])
            destination = out / "ball_dataset" / split / "images" / (name + ".jpg")
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(row["source_image"], destination)
            label = destination.parent.parent / "labels" / (name + ".txt")
            label.parent.mkdir(parents=True, exist_ok=True)
            w, h = row["width"], row["height"]
            lines = [f"0 {(x1+x2)/2/w:.9f} {(y1+y2)/2/h:.9f} {(x2-x1)/w:.9f} {(y2-y1)/h:.9f}"
                     for x1, y1, x2, y2 in row["boxes"]]
            label.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="ascii")
            records.append({"image": str(destination), "label": str(label), "split": split,
                            "source_video_group": row["source_video_group"], "new_hall": True,
                            "human_frame": row["frame"], "package": row["package"],
                            "image_sha256": row["image_sha256"], "boxes": len(lines),
                            "label_source": "human", "verified": True})
    for split, rows in (("train", replay), ("val", regression)):
        for image, label, group in rows:
            destination = out / "ball_dataset" / split / "images" / image.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image, destination)
            target_label = destination.parent.parent / "labels" / label.name
            target_label.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(label, target_label)
            records.append({"image": str(destination), "label": str(target_label), "split": split,
                            "source_video_group": group, "new_hall": False,
                            "image_sha256": sha(image), "label_sha256": sha(label),
                            "label_source": "legacy_human_yolo_dataset"})
    train_groups = {r["source_video_group"] for r in records if r["split"] == "train"}
    val_groups = {r["source_video_group"] for r in records if r["split"] == "val"}
    if train_groups & val_groups:
        raise ValueError("Whole-source split violation")
    dataset = out / "ball_dataset"
    (dataset / "data.yaml").write_text(
        f"path: {dataset.as_posix()}\ntrain: train/images\nval: val/images\nnc: 1\nnames: [volleyball_ball]\n", encoding="utf-8")
    manifest = {"schema": "human_ball_adaptation_v1", "label_source": "human",
                "source_collection": str(args.collection), "packages": packages, "records": records,
                "counts": {"new_hall_frames": len(new_rows), "new_hall_boxes": sum(len(r["boxes"]) for r in new_rows),
                           "replay_frames": len(replay), "regression_frames": len(regression)},
                "split_policy": {"unit": "complete_original_source_video", "train_groups": sorted(train_groups),
                                 "regression_groups": sorted(val_groups), "reserved": ["zQwKVRi92yk"],
                                 "independent_new_hall_validation": "pending human labels",
                                 "legacy_regression_caveat": "video001 was seen by the starting checkpoint; not an unseen test"},
                "features": "not applicable: native JPEG pixels and human YOLO boxes",
                "events_snapshot_sha256": hashlib.sha256(events_bytes).hexdigest()}
    write(dataset / "manifest.json", manifest)
    audit = {k:v for k,v in manifest.items() if k != "records"}
    log({"verified_manifest": str(dataset / "manifest.json"), "features_path": str(dataset), **audit})


def train_ball(args):
    from ultralytics import YOLO
    manifest = read(args.output / "ball_dataset/manifest.json")
    registry = read(ROOT / "configs/model_registry.json")["models"]["ball_detector"]
    base = ROOT / registry["fallback"]
    if sha(base) != registry["sha256"]:
        raise ValueError("Production base does not match its registry pin")
    settings = dict(data=str((args.output / "ball_dataset/data.yaml").resolve()),
                    project=str(args.output.resolve()), name="ball_candidate", exist_ok=False,
                    imgsz=1920, epochs=args.epochs, batch=args.batch, workers=4,
                    device=0, optimizer="AdamW", lr0=0.0001, lrf=0.1,
                    weight_decay=0.0005, warmup_epochs=1.0, patience=0,
                    seed=args.seed, deterministic=True, amp=True, cache=False,
                    mosaic=0.2, close_mosaic=3, scale=0.25, mixup=0.0,
                    plots=False, save=True, save_period=-1, val=False)
    write(args.output / "ball_training_provenance.json", {
        "base": str(base), "base_sha256": sha(base), "manifest_sha256": sha(args.output / "ball_dataset/manifest.json"),
        "settings": settings, "counts": manifest["counts"], "split_policy": manifest["split_policy"],
        "selection": "fixed epoch budget; use last.pt; regression metrics do not select weights",
        "production_registry_changed": False})
    log({"manifest": str(args.output / "ball_dataset/manifest.json"), "features": "native JPEG pixels",
         "label_provenance": "human", "schema": manifest["schema"], "counts": manifest["counts"],
         "split_policy": manifest["split_policy"], "training": settings})
    YOLO(str(base)).train(**settings)


def box_metrics(predictions, truths, confidence):
    import numpy as np
    tp = fp = fn = 0
    matched_ious = []
    for predictions_for_image, boxes in zip(predictions, truths):
        remaining = set(range(len(boxes)))
        for pred in sorted(predictions_for_image, key=lambda p: -p[4]):
            if pred[4] < confidence:
                continue
            best, best_iou = None, 0.0
            for index in remaining:
                box = boxes[index]
                area = max(0, min(pred[2], box[2]) - max(pred[0], box[0])) * max(0, min(pred[3], box[3]) - max(pred[1], box[1]))
                union = (pred[2]-pred[0])*(pred[3]-pred[1]) + (box[2]-box[0])*(box[3]-box[1]) - area
                iou = area / union if union else 0.0
                if iou > best_iou:
                    best, best_iou = index, iou
            if best is not None and best_iou >= .5:
                remaining.remove(best)
                tp += 1
                matched_ious.append(best_iou)
            else:
                fp += 1
        fn += len(remaining)
    return {"confidence": confidence, "iou_threshold": .5, "tp": tp, "fp": fp, "fn": fn,
            "precision": tp/max(1,tp+fp), "recall": tp/max(1,tp+fn),
            "f1": 2*tp/max(1,2*tp+fp+fn), "matched_mean_iou": float(np.mean(matched_ious)) if matched_ious else None}


def score_ball(args):
    import cv2
    from ultralytics import YOLO
    manifest = read(args.output / "ball_dataset/manifest.json")
    registry = read(ROOT / "configs/model_registry.json")["models"]["ball_detector"]
    all_rows = manifest["records"]
    scores = {}
    for model_name, weights in (("before", ROOT / registry["fallback"]),
                                ("after", args.output / "ball_candidate/weights/last.pt")):
        predictions, truths = [], []
        model = YOLO(str(weights))
        for start in range(0,len(all_rows),8):
            rows = all_rows[start:start+8]
            results = model.predict([r["image"] for r in rows], imgsz=1920, conf=.05, iou=.7,
                                    device=0, batch=8, verbose=False)
            for row, result in zip(rows, results):
                predictions.append(result.boxes.data.cpu().numpy().tolist())
                h,w = cv2.imread(row["image"]).shape[:2]
                boxes = []
                for line in dict.fromkeys(Path(row["label"]).read_text().splitlines()):
                    _,x,y,bw,bh=map(float,line.split())
                    boxes.append([(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h])
                truths.append(boxes)
            if start % 128 == 0:
                log({"model":model_name,"scored_frames": min(start+8,len(all_rows)),"total":len(all_rows)})
        scores[model_name] = {"weights":str(weights),"sha256":sha(weights)}
        for key, selected in (("new_hall_training_fit", [i for i,r in enumerate(all_rows) if r["new_hall"]]),
                              ("old_source_regression", [i for i,r in enumerate(all_rows) if r["split"] == "val"])):
            scores[model_name][key] = [box_metrics([predictions[i] for i in selected], [truths[i] for i in selected], conf)
                                       for conf in (.15,.25)]
        write(args.output / f"ball_predictions_{model_name}.json", {"records":all_rows,"predictions":predictions})
    scores["limitations"] = ["New-hall frames were used in fine-tuning; these scores measure fit, not generalization.",
                              "Legacy regression source was seen by the starting checkpoint.",
                              "Independent new-hall validation awaits labels from zQwKVRi92yk."]
    write(args.output / "ball_comparison.json", scores)
    log(scores)


def prepare_video(args):
    """Decode only the reviewed prefix; rectify on CUDA and sample 30 fps."""
    import torch
    import PyNvVideoCodec as nvc
    from src.video.lens_correction import LensCorrection, correction_maps, _probe
    from src.video.lens_cuda_kernel import CudaRemap
    from src.video.lens_gpu import _device_frames

    project = read(args.output / "snapshots/full_video_annotations.json")
    video = next(v for v in project["videos"] if v["video_id"] == "en9RD3w5Kw8_set_1")
    source = Path(video["path"])
    destination = args.output / "feature_video"
    destination.mkdir(exist_ok=False)
    profile = LensCorrection.from_dict({"enabled":True,"horizontal_fov_deg":112.5,"balance":.5})
    info = _probe(source)
    stream_info = next(v for v in info["streams"] if v["codec_type"] == "video")
    native_fps = Fraction(stream_info["avg_frame_rate"])
    last_contact = max(e["frame"] for e in project["annotations"] if e["video_id"] == video["video_id"])
    native_limit = 2 * ((last_contact + int(5 * float(native_fps)) + 2) // 2)
    fps = native_fps / 2
    w,h = video["width"],video["height"]
    maps = correction_maps(w,h,profile)
    remap = CudaRemap(maps,w,h,0 if stream_info.get("color_range") == "pc" else 16)
    stream = torch.cuda.current_stream()
    encoder = nvc.CreateEncoder(w,h,"NV12",False,codec="h264",preset="P4",rc="vbr",cq=18,bitrate=0,
                               fps=str(fps),bf=0,cudastream=stream.cuda_stream)
    elementary = destination / "review.h264"
    count = 0
    started = time.monotonic()
    with elementary.open("xb") as output, closing(_device_frames(source,stream_info,native_fps,stream)) as frames:
        for index, raw in enumerate(frames):
            if index >= native_limit:
                break
            if index % 2:
                continue
            corrected = remap(raw,stream)
            stream.synchronize()
            for packet in encoder.Encode(corrected):
                output.write(packet["data"])
            count += 1
            if count % 600 == 0:
                log({"rectified_30fps_frames":count,"total":native_limit//2,"processing_fps":round(count/(time.monotonic()-started),2)})
        for packet in encoder.EndEncode():
            output.write(packet["data"])
    if count != native_limit // 2:
        raise ValueError("Reviewed prefix decode was truncated")
    result = destination / "en9RD3w5Kw8_set_1_review_30fps.mp4"
    subprocess.run(["ffmpeg","-hide_banner","-nostdin","-v","error","-n","-fflags","+genpts","-r",str(fps),
                    "-i",str(elementary),"-c:v","copy","-an",str(result)],check=True)
    output_info = _probe(result)
    output_stream = next(v for v in output_info["streams"] if v["codec_type"] == "video")
    if int(output_stream["nb_frames"]) != count or Fraction(output_stream["avg_frame_rate"]) != fps:
        raise ValueError("Feature video lost frame alignment during muxing")
    write(destination / "provenance.json", {"source":str(source),"declared_source_sha256":video["sha256"],
          "source_video_group":"en9RD3w5Kw8","native_fps":str(native_fps),"fps":str(fps),"frame_stride":2,
          "native_frame_limit_exclusive":native_limit,"frames":count,"video":str(result),"sha256":sha(result),
          "profile":profile.to_dict(),"backend":"CUDA NV12 remap + NVDEC + NVENC",
          "reason":"Match the 29.97 fps temporal sampling used by the starting event models; no human source rewrite"})
    calibration = read(ROOT / "results/viewer/job_1795774017048865700/court_calibration.json")
    write(destination / "court_calibration.json", calibration)
    log({"feature_video":str(result),"frames":count,"fps":str(fps)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("prepare-ball","train-ball","score-ball","prepare-video"))
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--collection",type=Path)
    parser.add_argument("--replay-frames",type=int,default=384)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--epochs",type=int,default=12)
    parser.add_argument("--batch",type=int,default=4)
    args = parser.parse_args()
    if args.command == "prepare-ball" and not args.collection:
        parser.error("prepare-ball requires --collection")
    {"prepare-ball":prepare_ball,"train-ball":train_ball,"score-ball":score_ball,"prepare-video":prepare_video}[args.command](args)


if __name__ == "__main__":
    main()
