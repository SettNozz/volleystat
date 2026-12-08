"""Render a small, labelled before/after image from saved reconstruction review."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def dashed(image, start, end, color, width=5):
    a, b = np.array(start), np.array(end)
    distance = float(np.linalg.norm(b - a))
    for offset in np.arange(0, distance, 18):
        left = a + (b - a) * offset / max(distance, 1)
        right = a + (b - a) * min(distance, offset + 10) / max(distance, 1)
        cv2.line(image, tuple(np.round(left).astype(int)), tuple(np.round(right).astype(int)), color, width, cv2.LINE_AA)


def draw_path(image, frames):
    previous = None
    for ann in frames:
        point = ann.get("ball")
        if point is None:
            previous = None
            continue
        if previous is not None and not ann.get("ball_new"):
            old = previous["ball"]
            if ann.get("ball_source") == "reconstructed_flight" or previous.get("ball_source") == "reconstructed_flight":
                dashed(image, old, point, (0, 200, 255))
            elif ann.get("ball_interp") or previous.get("ball_interp"):
                dashed(image, old, point, (255, 210, 60), 4)
            else:
                cv2.line(image, tuple(np.round(old).astype(int)), tuple(np.round(point).astype(int)), (255, 210, 60), 5, cv2.LINE_AA)
        previous = ann


def panel(image, bounds, title, subtitle):
    x1, y1, x2, y2 = bounds
    crop = image[y1:y2, x1:x2]
    scale = min(600 / crop.shape[1], 360 / crop.shape[0])
    size = (max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale)))
    canvas = np.full((425, 600, 3), 18, np.uint8)
    resized = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
    x, y = (600 - size[0]) // 2, 60 + (360 - size[1]) // 2
    canvas[y:y + size[1], x:x + size[0]] = resized
    cv2.putText(canvas, title, (15, 24), cv2.FONT_HERSHEY_SIMPLEX, .65, (245, 245, 245), 1, cv2.LINE_AA)
    cv2.putText(canvas, subtitle, (15, 47), cv2.FONT_HERSHEY_SIMPLEX, .47, (195, 195, 195), 1, cv2.LINE_AA)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pairs", type=int, nargs="+", default=[0, 1])
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output path")
    review = json.loads(args.review.read_text(encoding="utf-8"))
    cap = cv2.VideoCapture(review["video_path"])
    rows = []
    try:
        for index in args.pairs:
            pair = review["pairs"][index]
            cap.set(cv2.CAP_PROP_POS_FRAMES, (pair["start"] + pair["end"]) // 2)
            ok, image = cap.read()
            if not ok:
                raise ValueError("Cannot read comparison source frame")
            points = np.array([ann["ball"] for ann in pair["after"] if ann.get("ball")])
            bounds = [max(0, int(points[:, 0].min()) - 120), max(0, int(points[:, 1].min()) - 100),
                      min(image.shape[1], int(points[:, 0].max()) + 120), min(image.shape[0], int(points[:, 1].max()) + 100)]
            views = []
            for key, label in (("before", "Saved trajectory"), ("after", "Supported flight reconstruction")):
                painted = image.copy()
                draw_path(painted, pair[key])
                count = sum(ann.get("ball") is not None for ann in pair[key])
                views.append(panel(painted, bounds, label,
                                   f"{pair['start'] / review['fps']:.2f}s: {count}/{pair['end'] - pair['start'] + 1} coordinates; gold dashes = derived"))
            rows.append(np.concatenate(views, axis=1))
    finally:
        cap.release()
    result = np.concatenate(rows, axis=0)
    ok, data = cv2.imencode(args.output.suffix, result)
    if not ok:
        raise ValueError("Comparison image encoding failed")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        stream.write(data.tobytes())
    print(args.output.resolve())


if __name__ == "__main__":
    main()
