"""Review native video frames with human ball boxes, separate from predictions."""

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import tempfile
import threading

from flask import Flask, jsonify, render_template, request, send_file


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_review(payload, frame):
    status = payload.get("status")
    if status not in {"visible", "absent", "unsure"}:
        raise ValueError("Draw visible balls, choose No visible ball, or mark Unsure")
    boxes = payload.get("boxes", [])
    if not isinstance(boxes, list) or len(boxes) > 64:
        raise ValueError("Invalid ball box list")
    checked = []
    for box in boxes:
        if not isinstance(box, list) or len(box) != 4:
            raise ValueError("A box needs x1, y1, x2, y2")
        values = [float(value) for value in box]
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Box coordinates must be finite")
        x1, y1, x2, y2 = values
        if not (0 <= x1 < x2 <= frame["width"] and 0 <= y1 < y2 <= frame["height"]):
            raise ValueError("Box must have positive size inside the native image")
        checked.append([round(value, 2) for value in values])
    if status == "visible" and not checked:
        raise ValueError("Draw at least one ball box before saving Visible")
    if status != "visible" and checked:
        raise ValueError("Clear boxes before marking this frame absent or unsure")
    active = payload.get("active_box_index")
    if active is not None and (type(active) is not int or not 0 <= active < len(checked)):
        raise ValueError("Choose a valid active match-ball box, or leave it unknown")
    absence_reason = payload.get("absence_reason", "unknown") if status == "absent" else None
    if absence_reason is not None and absence_reason not in {"unknown", "off_camera", "occluded", "out_of_play"}:
        raise ValueError("Choose a known absence reason, or leave it unknown")
    return {"frame": frame["frame"], "image_sha256": frame["image_sha256"],
            "status": status, "boxes": checked, "active_box_index": active,
            "absence_reason": absence_reason,
            "ball_out_of_frame": True if absence_reason == "off_camera" else None,
            "label_source": "human" if status != "unsure" else "human_review",
            "verified": status != "unsure", "updated_at": datetime.now(timezone.utc).isoformat()}


def create_app(manifest_path, output=None, contacts_url=None, *, context_video_id=None):
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "ball_frame_review_v1" or not manifest.get("frames"):
        raise ValueError("Expected a nonempty ball_frame_review_v1 manifest")
    fingerprint = digest(manifest_path)
    records = {str(frame["id"]): frame for frame in manifest["frames"]}
    if len(records) != len(manifest["frames"]):
        raise ValueError("Duplicate review frame IDs")
    output = Path(output or manifest_path.with_name("ball_reviews.json")).resolve()
    if output == manifest_path:
        raise ValueError("Review output must not overwrite the source manifest")
    if output.exists():
        reviews = json.loads(output.read_text(encoding="utf-8"))
        if reviews.get("manifest_sha256") != fingerprint:
            raise ValueError("Manifest changed; use a fresh review output")
    else:
        reviews = {"schema": "human_ball_frame_reviews_v1", "manifest_sha256": fingerprint,
                   "source_video_group": manifest["source_video_group"],
                   "video_sha256": manifest["video_sha256"], "split": "unassigned", "frames": {}}
    lock = threading.RLock()
    app = Flask(__name__, template_folder=str(Path(__file__).parent))

    def image_bytes(frame):
        path = (manifest_path.parent / frame["image"]).resolve()
        if not path.is_relative_to(manifest_path.parent):
            raise ValueError("Frame path leaves the review package")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != frame["image_sha256"]:
            raise ValueError("Frame pixels changed since the package was prepared")
        return data

    @app.get("/")
    def index():
        return render_template("ball_frame_review.html", contacts_url=contacts_url, context_video_id=context_video_id)

    @app.get("/api/queue")
    def queue():
        with lock:
            return jsonify(source=manifest["source_video_group"], fps=manifest["fps"], context_video_id=context_video_id,
                           frames=manifest["frames"], reviews=reviews["frames"],
                           output=str(output))

    @app.get("/image/<frame_id>")
    def image(frame_id):
        if frame_id not in records:
            return jsonify(error="Unknown frame"), 404
        try:
            return send_file(io.BytesIO(image_bytes(records[frame_id])), mimetype="image/jpeg", max_age=0)
        except (OSError, ValueError) as error:
            return jsonify(error=str(error)), 409

    @app.post("/api/review/<frame_id>")
    def save(frame_id):
        nonlocal reviews
        if frame_id not in records:
            return jsonify(error="Unknown frame"), 404
        try:
            payload = request.get_json(silent=True) or {}
            if not isinstance(payload, dict):
                raise ValueError("Review must be an object")
            image_bytes(records[frame_id])
            record = validate_review(payload, records[frame_id])
            with lock:
                updated = {**reviews, "frames": {**reviews["frames"], frame_id: record}}
                output.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent,
                                                 prefix=".ball_review_", suffix=".json", delete=False) as stream:
                    json.dump(updated, stream, indent=2)
                    temporary = stream.name
                os.replace(temporary, output)
                reviews = updated
            return jsonify(record)
        except (OSError, TypeError, ValueError) as error:
            return jsonify(error=str(error)), 400

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--contacts-url", help="Optional link to the matching contact review app")
    parser.add_argument("--port", type=int, default=5062)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    app = create_app(args.manifest, args.output, args.contacts_url)
    print(f"Ball frame review: http://{args.host}:{args.port}", flush=True)
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
