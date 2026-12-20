"""Export a 1080x1920 ball-following clip for Reels, Shorts or TikTok.

Reads saved annotations and the original video; no model inference runs.
"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.video.vertical_export import (  # noqa: E402
    DEFAULT_SMOOTH_SECONDS, DEFAULT_ZOOM, export_vertical,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("annotations", type=Path, help="<stem>_annotations.json of a finished analysis")
    parser.add_argument("--output", type=Path, help="default: <stem>_vertical.mp4 next to the annotations")
    parser.add_argument("--video", type=Path, help="override the video path saved in the annotations")
    parser.add_argument("--start", type=float, help="clip start, seconds")
    parser.add_argument("--end", type=float, help="clip end, seconds")
    parser.add_argument("--zoom", type=float, default=DEFAULT_ZOOM,
                        help="share of the source height kept; smaller is closer (default: %(default).2f)")
    parser.add_argument("--smooth", type=float, default=DEFAULT_SMOOTH_SECONDS,
                        help="camera smoothing, seconds; smaller follows the ball tighter (default: %(default)s)")
    parser.add_argument("--crf", type=int, default=17, help="x264 quality, lower is better (default: %(default)s)")
    args = parser.parse_args()

    stem = args.annotations.name.removesuffix("_annotations.json")
    output = args.output or args.annotations.with_name(f"{stem}_vertical.mp4")
    report = export_vertical(
        args.annotations, output, video_path=args.video, start=args.start, end=args.end,
        zoom=args.zoom, smooth_seconds=args.smooth, crf=args.crf,
        progress=lambda done, total: print(f"\r{done}/{total} frames", end="", flush=True))
    print(f"\n{output}")
    for key, value in report["framing"].items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
