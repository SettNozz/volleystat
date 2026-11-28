"""Copy a source interval without recompression and verify its decoded frame alignment."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.evaluation.prepare_annotation_collection import probe, write_new


def alignment(source, clip, first, count):
    """Require one constant source-frame offset at four decoded sample positions."""
    original = cv2.VideoCapture(str(source))
    derived = cv2.VideoCapture(str(clip))

    def read(cap, frame):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = cap.read()
        if not ok:
            raise ValueError(f"Cannot decode alignment frame {frame}")
        return image

    try:
        start = read(derived, 0)
        offsets = [offset for offset in range(-3, 4) if first + offset >= 0
                   and np.array_equal(start, read(original, first + offset))]
        if len(offsets) != 1:
            raise ValueError(f"Copied start has ambiguous or missing source alignment: {offsets}")
        actual = first + offsets[0]
        samples = sorted(set([0, min(count - 1, 60), count // 2, count - 2]))
        for frame in samples:
            if not np.array_equal(read(derived, frame), read(original, actual + frame)):
                raise ValueError(f"Copy changes source alignment at local frame {frame}")
        return {"status": "verified", "source_frame_offset": actual, "sample_frames": samples,
                "comparison": "exact_decoded_BGR_pixel_equality", "opencv": cv2.__version__}
    finally:
        original.release()
        derived.release()


def copy_interval(source, target, first, last):
    source, target = Path(source).resolve(), Path(target).resolve()
    if target.exists() or target.with_suffix(".source_alignment.json").exists():
        raise FileExistsError("Use a fresh copy output; existing artifacts are never replaced")
    info = probe(source)
    fps = info["fps"]
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".copy_", dir=target.parent))
    partial = staging / target.name
    subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", "-n", "-v", "error", "-ss", f"{first / fps:.9f}",
                    "-i", str(source), "-t", f"{(last - first) / fps:.9f}",
                    "-map", "0:v:0", "-map", "0:a:0?", "-c", "copy", str(partial)], check=True)
    result = alignment(source, partial, first, last - first)
    copied = probe(partial)
    if abs(copied["duration"] * copied["fps"] - (last - first)) > 2:
        raise ValueError("Copied presentation duration differs from the requested interval")
    result.update(schema="annotation_source_alignment_v1", source=str(source), first_frame=first,
                  last_frame=last, method="lossless_stream_copy_with_MP4_edit_list", clip_info=copied)
    write_new(target.with_suffix(".source_alignment.json"), result)
    partial.rename(target)
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first-frame", type=int, required=True)
    parser.add_argument("--last-frame", type=int, required=True)
    args = parser.parse_args()
    if args.first_frame < 0 or args.last_frame <= args.first_frame:
        parser.error("Choose a positive, ordered frame interval")
    copy_interval(args.source, args.output, args.first_frame, args.last_frame)


if __name__ == "__main__":
    main()
