"""Prepare separate set videos and human review frames without model inference.

All outputs belong to a fresh collection directory. Original videos, analyses,
human labels and active training datasets remain untouched. Every cut retains
its complete original source group; no train/validation split is assigned here.
"""

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.video.lens_correction import LensCorrection, rectify_frame


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            result.update(block)
    return result.hexdigest()


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)


def probe(path):
    result = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format",
                             "-of", "json", str(path)], capture_output=True, check=True)
    payload = json.loads(result.stdout)
    video = next(stream for stream in payload["streams"] if stream["codec_type"] == "video")
    fps = Fraction(video["r_frame_rate"])
    return {"fps": float(fps), "rate": str(fps), "width": video["width"], "height": video["height"],
            "duration": float(video.get("duration") or payload["format"]["duration"]),
            "frames": int(video["nb_frames"]) if video.get("nb_frames", "N/A") != "N/A" else None,
            "codec": video["codec_name"]}


def cut_frames(source, target, first, last, rate):
    """Encode a CFR cut with NVDEC/NVENC, preserving nominal source timing."""
    if target.exists():
        info = probe(target)
        if info["frames"] != last - first:
            sidecar = target.with_suffix(".source_alignment.json")
            checked = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else {}
            if (checked.get("status") != "verified" or checked.get("source") != str(source.resolve())
                    or checked.get("first_frame") != first or checked.get("last_frame") != last
                    or abs(info["duration"] * info["fps"] - (last - first)) > 2):
                raise ValueError(f"Existing cut has an unexpected frame count: {target}")
        return info
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".cut_", dir=target.parent))
    partial = staging / target.name
    errors = staging / "ffmpeg.log"
    command = ["ffmpeg", "-hide_banner", "-nostdin", "-n", "-v", "error",
               "-hwaccel", "cuda", "-hwaccel_output_format", "cuda",
               "-ss", f"{first / float(Fraction(rate)):.9f}", "-i", str(source),
               "-map", "0:v:0", "-map", "0:a:0?", "-frames:v", str(last - first),
               "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "18", "-b:v", "0",
               "-r", rate, "-fps_mode", "cfr", "-c:a", "aac", "-b:a", "192k",
               "-t", f"{(last - first) / float(Fraction(rate)):.9f}",
               "-progress", "pipe:1", str(partial)]
    print(f"Encoding {target.name}: {last - first} frames with NVDEC/NVENC", flush=True)
    started = time.monotonic()
    announced = -1
    with errors.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log, text=True)
        for line in process.stdout:
            if line.startswith("frame="):
                progress = min(100, int(line.split("=", 1)[1]) * 100 // (last - first))
                if progress // 10 > announced:
                    announced = progress // 10
                    print(f"  {target.name}: {progress}% ({time.monotonic() - started:.0f}s)", flush=True)
        if process.wait():
            raise RuntimeError(errors.read_text(encoding="utf-8")[-3000:])
    info = probe(partial)
    if info["frames"] != last - first:
        raise ValueError(f"Cut frame count mismatch; staging preserved: {partial}")
    partial.rename(target)
    return info


def review_frames(video, output, source, info, count, source_offset, profile):
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["video_sha256"] != video["sha256"]:
            raise ValueError(f"Review source changed: {manifest_path}")
        return manifest_path
    output.mkdir(parents=True, exist_ok=True)
    (output / "images").mkdir(exist_ok=True)
    # Initial coverage spans the whole unit, including difficult and empty frames.
    last = max(0, round(info["duration"] * info["fps"]) - 2)
    margin = min(round(5 * info["fps"]), last // 4)
    selected = sorted(set(np.linspace(margin, max(margin, last - margin), count).round().astype(int).tolist()))
    cap = cv2.VideoCapture(str(source))
    records = []
    try:
        for index, frame in enumerate(selected):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, image = cap.read()
            if not ok or image.shape[:2] != (info["height"], info["width"]):
                raise ValueError(f"Cannot read native frame {frame}: {source}")
            image = rectify_frame(image, profile)
            ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not ok:
                raise ValueError("Frame encoding failed")
            name = f"images/frame_{frame:07d}.jpg"
            image_path = output / name
            checksum = hashlib.sha256(encoded).hexdigest()
            if image_path.exists():
                if digest(image_path) != checksum:
                    raise ValueError(f"Partial package frame changed: {image_path}")
            else:
                with image_path.open("xb") as stream:
                    stream.write(encoded.tobytes())
            records.append({"id": str(frame), "frame": frame, "source_frame_nominal": frame + source_offset,
                            "image": name, "image_sha256": checksum, "width": info["width"], "height": info["height"],
                            "reasons": ["whole_unit_temporal_coverage"], "raw_model_proposals": [],
                            "review_hint": {"xy": None, "source": "not_inferred"},
                            "label_source": "unreviewed", "verified": False})
            if (index + 1) % 8 == 0:
                print(f"  {video['video_id']}: {index + 1}/{len(selected)} native review frames", flush=True)
    finally:
        cap.release()
    write_new(manifest_path, {"schema": "ball_frame_review_v1", "source_video_group": video["source_video_group"],
              "video_path": str(source), "video_sha256": video["sha256"], "fps": info["fps"], "split": "unassigned",
              "source_time_offset_seconds": source_offset / info["fps"],
              "coordinate_space": "rectified_image_pixels" if profile.enabled else "original_image_pixels",
              "image_transform": {"lens_correction": profile.to_dict(), "opencv": cv2.__version__,
                                  "profile_status": "inherited_manual_starting_profile_not_factory_calibration"},
              "neural_inference_run": False, "frames": records})
    return manifest_path


def prepare(plan, output, count=64, wait_for_sources=False):
    output = Path(output).resolve()
    if (output / "collection.json").exists():
        raise ValueError("Collection is already published; keep existing review files intact")
    output.mkdir(parents=True, exist_ok=True)
    videos, packages, sources = [], [], []
    profile = LensCorrection.from_dict(plan.get("lens_correction"))
    for source in plan["sources"]:
        path = Path(source["path"]).resolve()
        while wait_for_sources and not path.is_file():
            print(f"Waiting for complete download: {path.name}", flush=True)
            time.sleep(20)
        if not path.is_file():
            raise FileNotFoundError(f"Wait for the complete source download: {path}")
        info = probe(path)
        print(f"Checking source {source['id']} ({path.stat().st_size / 2**30:.2f} GiB)", flush=True)
        source_sha = digest(path)
        source_info = {**source, **info, "path": str(path), "sha256": source_sha}
        sources.append(source_info)
        boundaries = source.get("boundaries_seconds")
        units = list(zip(boundaries, boundaries[1:] + [info["duration"]])) if boundaries else [(0, info["duration"])]
        for index, (start, end) in enumerate(units, 1):
            first, last = round(start * info["fps"]), round(end * info["fps"])
            ident = f"{source['id']}_set_{index}" if boundaries else source["id"]
            unit_path = output / "sets" / f"{ident}.mp4" if boundaries else path
            if ident in plan.get("external_cuts", []):
                while not unit_path.is_file():
                    if not wait_for_sources:
                        raise FileNotFoundError(f"Wait for the externally prepared cut: {unit_path}")
                    print(f"Waiting for verified set copy: {unit_path.name}", flush=True)
                    time.sleep(20)
            unit_info = cut_frames(path, unit_path, first, last, info["rate"]) if boundaries else info
            unit = {"video_id": ident, "name": source["name"] + (f" — Set {index}" if boundaries else " — Full match"),
                    "path": str(unit_path), "fps": unit_info["fps"], "duration": unit_info["duration"],
                    "width": unit_info["width"], "height": unit_info["height"],
                    "sha256": digest(unit_path) if boundaries else source_sha,
                    "source_video_group": source["id"], "original_source_path": str(path),
                    "original_source_sha256": source_sha, "source_start_frame_nominal": first,
                    "source_start_seconds": first / info["fps"], "hall_group": source["hall_group"],
                    "set_index": index if boundaries else None, "split": "unassigned",
                    "candidate_role": source.get("candidate_role", "unassigned"),
                    "review_status": "unreviewed", "team_side_policy": "Near/far per contact; teams switch sides between sets."}
            videos.append(unit)
            alignment_path = unit_path.with_suffix(".source_alignment.json")
            if alignment_path.exists():
                checked = json.loads(alignment_path.read_text(encoding="utf-8"))
                unit["source_alignment"] = checked
                first = checked["source_frame_offset"]
            external = source.get("reuse_ball_reviews", {}).get(str(index)) if boundaries else None
            if external:
                packages.append({"id": ident, "name": unit["name"], "source_video_group": source["id"], **external})
            else:
                manifest = review_frames(unit, output / "ball" / ident, unit_path, unit_info, count, first, profile)
                packages.append({"id": ident, "name": unit["name"], "source_video_group": source["id"],
                                 "manifest": str(manifest), "output": str(manifest.with_name("ball_reviews.json"))})
    manifest = {"schema": "human_video_review_collection_v1", "videos": videos,
                "source_group_policy": "All cuts/transforms of one original recording stay in one split.",
                "split": "unassigned", "training_run": False}
    write_new(output / "event_manifest.json", manifest)
    collection = {"schema": "annotation_collection_v1", "sources": sources, "ball_packages": packages,
                  "event_manifest": str(output / "event_manifest.json"),
                  "event_output": str(output / "full_video_annotations.json"),
                  "events_url": "http://localhost:5065/", "cached_contacts_url": "http://localhost:5063/",
                  "neural_inference_run": False, "training_run": False, "split": "unassigned"}
    write_new(output / "collection.json", collection)
    print(f"Published {len(videos)} video units and {len(packages)} ball review packages: {output}", flush=True)
    return collection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frames-per-video", type=int, default=64)
    parser.add_argument("--wait-for-sources", action="store_true", help="Wait for active downloads to publish their complete source files")
    args = parser.parse_args()
    if not 8 <= args.frames_per_video <= 500:
        parser.error("--frames-per-video must be between 8 and 500")
    prepare(json.loads(args.plan.read_text(encoding="utf-8")), args.output_dir, args.frames_per_video, args.wait_for_sources)


if __name__ == "__main__":
    main()
