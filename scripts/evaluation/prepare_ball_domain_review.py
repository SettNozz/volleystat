"""Prepare human review from saved detections, probabilities and video pixels.

No neural inference, training, source-label mutation or inferred detector boxes.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import zlib

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.tracking.ball_flight_reconstructor import fill_supported_flights
from scripts.evaluation.spotter_candidates import build_candidates


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            value.update(block)
    return value.hexdigest()


def write_new(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)


def read_source(path):
    try:
        import ijson
    except ImportError:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload, payload["frames"]
    header = {}
    with path.open("rb") as stream:
        for prefix, event, value in ijson.parse(stream, use_float=True):
            if prefix == "" and event == "map_key" and value == "frames":
                break
            if "." not in prefix and event in {"string", "number", "boolean", "null"}:
                header[prefix] = value
    fields = ("f", "ball", "ball_raw", "ball_confidence", "ball_size", "ball_interp",
              "ball_new", "ball_out_of_frame", "state", "match_phase")
    frames = []
    with path.open("rb") as stream:
        for ann in ijson.items(stream, "frames.item", use_float=True):
            frames.append({key: ann[key] for key in fields if key in ann})
    return header, frames


def cache_stage(db, name, weights_prefix):
    matches = []
    for key, body, checksum in db.execute("SELECT item,body,sha FROM outputs WHERE stage='stage_manifests'"):
        raw = zlib.decompress(body)
        if hashlib.sha256(raw).hexdigest() != checksum:
            raise ValueError("Corrupt cache manifest")
        manifest = json.loads(raw)
        if manifest["name"] == name and manifest["spec"]["weights_sha256"].startswith(weights_prefix):
            matches.append(key)
    if len(matches) != 1:
        raise ValueError(f"Expected one matching {name} stage, found {len(matches)}")
    return matches[0]


def cache_value(db, stage, item):
    row = db.execute("SELECT body,sha FROM outputs WHERE stage=? AND item=?", (stage, str(item))).fetchone()
    if row is None:
        raise ValueError(f"Missing saved model output {stage}/{item}")
    raw = zlib.decompress(row[0])
    if hashlib.sha256(raw).hexdigest() != row[1]:
        raise ValueError("Corrupt saved model output")
    return json.loads(raw)


def sample_spread(values, count):
    if not values or count <= 0:
        return []
    return [values[index] for index in np.linspace(0, len(values) - 1, min(count, len(values))).round().astype(int)]


def select_frames(frames, flight, events, count, net_top):
    selected = {}

    def add(frame, reason):
        if 0 <= frame < len(frames):
            selected.setdefault(frame, []).append(reason)

    long_fits = [fit for fit in flight["fits"] if fit["filled"] >= 5]
    for fit in sample_spread(long_fits, count // 3):
        add((fit["start_frame"] + fit["end_frame"]) // 2, "supported_airborne_gap")
    # Include all set-to-attack gaps prominently, rather than only a uniform sample.
    for left, right in zip(events, events[1:]):
        if left["type"] not in {"set", "pass", "setting_pass"} or right["type"] != "attack":
            continue
        for fit in long_fits:
            if left["frame"] <= fit["start_frame"] and fit["end_frame"] <= right["frame"]:
                add((fit["start_frame"] + fit["end_frame"]) // 2, "setter_analysis_gap")
    hard = [ann["f"] for ann in frames if ann.get("ball") and not ann.get("ball_interp")
            and ann.get("ball_confidence", 1) < .35 and ann["ball"][1] < net_top]
    for frame in sample_spread(hard, count // 4):
        add(frame, "low_confidence_airborne_observation")
    for kind in ("serve", "reception", "set", "attack", "dig", "block"):
        for event in sample_spread([event for event in events if event["type"] == kind], 2):
            add(event["frame"], "predicted_contact_" + kind)
    background = [ann["f"] for ann in frames if ann.get("ball") and ann["ball"][1] > net_top + 300]
    for frame in sample_spread(background, count // 8):
        add(frame, "background_or_spare_ball_review")
    for frame in sample_spread(list(range(len(frames))), count):
        if len(selected) >= count:
            break
        add(frame, "uniform_coverage")
    return dict(sorted(selected.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ball-frames", type=int, default=64)
    parser.add_argument("--contact-threshold", type=float, default=.2)
    parser.add_argument("--source-group", help="Original full-video identity shared by every cut/transform")
    args = parser.parse_args()
    directory, output = args.analysis_dir.resolve(), args.output_dir.resolve()
    if output.exists():
        parser.error("Use a fresh output directory; existing review data is never replaced")
    sources = list(directory.glob("*_annotations.json"))
    if len(sources) != 1:
        parser.error("Choose one source analysis directory")
    if args.ball_frames < 8 or args.ball_frames > 500:
        parser.error("--ball-frames must be between 8 and 500")
    annotations = sources[0]
    stem = annotations.name.removesuffix("_annotations.json")
    stats_path = annotations.with_name(stem + "_stats.json")
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    header, frames = read_source(annotations)
    before = [dict(ann) for ann in frames]
    if [ann["f"] for ann in frames] != list(range(len(frames))):
        raise ValueError("Use a complete, zero-based source timeline")
    width, height, fps = int(header["frame_width"]), int(header["frame_height"]), float(header["fps"])
    video = Path(header["original_video_path"]).resolve()
    print("Checking source hashes and saved model stages...", flush=True)
    video_sha = sha(video)
    if video_sha != stats["model_cache"]["source"]["sha256"]:
        raise ValueError("Video no longer matches the analysis cache")
    annotations_sha = sha(annotations)
    cache = Path(stats["model_cache"]["directory"]) / "outputs.sqlite3"
    db = sqlite3.connect(cache.resolve().as_uri() + "?mode=ro", uri=True)
    ball_stage = cache_stage(db, "ball_primary", stats["models"]["ball_detector"]["sha256"])
    checkpoint_sha = sha(stats["contact_spotter"]["checkpoint"])
    contact_stage = cache_stage(db, "contact_probabilities", checkpoint_sha)
    items = [row[0] for row in db.execute("SELECT item FROM outputs WHERE stage=?", (contact_stage,))]
    if len(items) != 1:
        raise ValueError("Several probability inputs exist; choose the exact original cache item explicitly")
    payload = cache_value(db, contact_stage, items[0])
    probabilities = np.array(payload["values"], dtype=np.dtype(payload["dtype"]))
    if probabilities.shape[0] != len(frames):
        raise ValueError("Cached probability timeline differs from the saved annotations")
    events = sorted(stats["all_events"], key=lambda event: event["frame"])
    frozen = [event for event in events if event.get("source") == "dense_contact_spotter"]
    candidates, candidate_stats = build_candidates(
        probabilities, np.array([ann["f"] for ann in frames]), args.contact_threshold,
        max(1, round(fps / 6)), {}, 0, frozen_events=frozen)
    flight = fill_supported_flights(frames, width, height, fps, net_top=header.get("net_tape_top"))
    selected = select_frames(before, flight, events, args.ball_frames, header.get("net_tape_top", height / 2))
    # Select hard observations from the unmodified per-frame confidence/size data.
    if len(selected) > args.ball_frames:
        prioritized = sorted(selected, key=lambda frame: ("setter_analysis_gap" not in selected[frame], frame))
        selected = {frame: selected[frame] for frame in sorted(prioritized[:args.ball_frames])}
    output.mkdir(parents=True)
    (output / "images").mkdir()
    records = []
    cap = cv2.VideoCapture(str(video))
    previous = -10000
    try:
        for index, (frame, reasons) in enumerate(selected.items(), 1):
            if frame - previous > 24:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
                current = frame
            else:
                current = previous + 1
            while current <= frame:
                ok, image = cap.read()
                if not ok:
                    raise ValueError(f"Cannot decode source frame {current}")
                current += 1
            previous = frame
            if image.shape[:2] != (height, width):
                raise ValueError("Decoded frame size differs from the saved coordinate system")
            name = f"images/frame_{frame:06d}.jpg"
            ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not ok:
                raise ValueError("Image encoding failed")
            with (output / name).open("xb") as stream:
                stream.write(encoded.tobytes())
            boxes = cache_value(db, ball_stage, frame)
            records.append({"id": str(frame), "frame": frame, "image": name,
                            "image_sha256": hashlib.sha256(encoded).hexdigest(), "width": width, "height": height,
                            "reasons": reasons, "raw_model_proposals": boxes,
                            "review_hint": {"xy": frames[frame].get("ball"), "source": frames[frame].get("ball_source") or
                                            ("interpolated_short" if frames[frame].get("ball_interp") else
                                             "detector_backed" if frames[frame].get("ball") else "missing")},
                            "label_source": "unreviewed", "verified": False})
            if index % 8 == 0:
                print(f"Prepared {index}/{len(selected)} native frames", flush=True)
    finally:
        cap.release()
        db.close()
    manifest = {"schema": "ball_frame_review_v1", "source_video_group": args.source_group or stem,
                "video_path": str(video), "video_sha256": video_sha,
                "annotations_path": str(annotations), "annotations_sha256": annotations_sha,
                "stats_sha256": sha(stats_path), "fps": fps, "split": "unassigned",
                "note": "Draw all visible volleyball boxes. Review hints and proposals are not detector labels.",
                "frames": records}
    write_new(output / "manifest.json", manifest)
    write_new(output / f"{stem}_candidates.json", {
        "schema": "spotter_candidates_v1", "stem": stem, "annotations": str(annotations),
        "annotations_sha256": annotations_sha, "checkpoint_sha256": checkpoint_sha,
        "cache_stage": contact_stage, "cache_item": items[0], "threshold": args.contact_threshold,
        "stats": candidate_stats, "candidates": candidates,
        "label_source": "model", "verified": False, "inference_run": False})
    pairs = []
    for left, right in zip(events, events[1:]):
        if left["type"] in {"set", "pass", "setting_pass"} and right["type"] == "attack":
            start, end = left["frame"], right["frame"]
            pairs.append({"start": start, "end": end, "before": before[start:end + 1],
                          "after": [{key: ann.get(key) for key in ("f", "ball", "ball_new", "ball_interp", "ball_source")}
                                    for ann in frames[start:end + 1]]})
    write_new(output / "trajectory_review.json", {"schema": "ball_flight_review_v1", "review_only": True,
              "events_recomputed": False, "video_path": str(video), "fps": fps,
              "frame_width": width, "frame_height": height, "pairs": pairs, "report": flight})
    write_new(output / "audit.json", {"source_video_group": args.source_group or stem, "annotations_sha256": annotations_sha,
              "source_detection_rate": stats["ball_detection_rate"], "decoded_contact_count": len(frozen),
              "contact_candidates": len(candidates), "candidate_types": dict(Counter(c["type"] for c in candidates)),
              "ball_review_frames": len(records), "flight": flight,
              "source_changes": False, "neural_inference_run": False, "training_run": False,
              "split_policy": "Whole source video only; never split adjacent frames between train and validation."})
    print(json.dumps({"output": str(output), "ball_frames": len(records),
                      "contact_candidates": len(candidates), "filled_flight_frames": flight["filled_frames"]}), flush=True)


if __name__ == "__main__":
    main()
