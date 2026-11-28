"""Collection routing and preparation keep human labels and source groups separate."""

import hashlib
import json

import cv2
import numpy as np
import pytest

from action_recognition.annotator.annotation_collection import create_app
from scripts.evaluation.prepare_annotation_collection import prepare
from scripts.evaluation.copy_annotation_set import alignment


@pytest.fixture
def collection(tmp_path):
    ok, pixels = cv2.imencode(".jpg", np.zeros((60, 80, 3), dtype=np.uint8))
    assert ok
    image = tmp_path / "frame.jpg"
    image.write_bytes(pixels.tobytes())
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "schema": "ball_frame_review_v1", "source_video_group": "original_match", "video_sha256": "a" * 64,
        "fps": 60, "frames": [{"id": "25", "frame": 25, "image": image.name,
        "image_sha256": hashlib.sha256(pixels).hexdigest(), "width": 80, "height": 60,
        "reasons": ["uniform_coverage"], "raw_model_proposals": [], "verified": False}]}))
    output = tmp_path / "human.json"
    path = tmp_path / "collection.json"
    path.write_text(json.dumps({"schema": "annotation_collection_v1", "sources": [{"id": "original_match"}],
        "events_url": "http://localhost:5065/", "cached_contacts_url": "http://localhost:5063/",
        "ball_packages": [{"id": "match_set_1", "name": "Set 1", "source_video_group": "original_match",
                           "manifest": str(manifest), "output": str(output)}]}))
    return path, manifest, output


def test_mounted_ball_review_binds_requests_to_the_selected_package(collection):
    path, manifest, output = collection
    original = manifest.read_bytes()
    client = create_app(path).test_client()
    assert client.get("/").status_code == 200
    page = client.get("/ball/match_set_1/").get_data(as_text=True)
    assert 'const apiBase="/ball/match_set_1"' in page
    assert client.get("/ball/match_set_1/api/queue").json["source"] == "original_match"
    assert client.get("/ball/match_set_1/api/queue").json["context_video_id"] == "match_set_1"
    assert "Open this frame in video" in page
    assert client.get("/ball/match_set_1/image/25").status_code == 200
    assert not output.exists()
    response = client.post("/ball/match_set_1/api/review/25", json={"status": "absent", "boxes": []})
    assert response.status_code == 200
    assert json.loads(output.read_text())["source_video_group"] == "original_match"
    assert manifest.read_bytes() == original
    assert client.get("/api/status").json["packages"][0]["verified"] == 1


def test_full_source_preparation_creates_only_unreviewed_native_images(tmp_path):
    source = tmp_path / "source.avi"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 30, (80, 60))
    if not writer.isOpened():
        pytest.skip("MJPG fixture writer unavailable")
    for frame in range(60):
        writer.write(np.full((60, 80, 3), frame * 3, dtype=np.uint8))
    writer.release()
    original = hashlib.sha256(source.read_bytes()).hexdigest()
    output = tmp_path / "prepared"
    result = prepare({"sources": [{"id": "youtube_original", "name": "Hall B", "hall_group": "b",
                                  "path": str(source)}]}, output, count=8)
    manifest = json.loads((output / "event_manifest.json").read_text())
    assert manifest["videos"][0]["source_video_group"] == "youtube_original"
    assert manifest["videos"][0]["split"] == "unassigned"
    ball = json.loads((output / "ball/youtube_original/manifest.json").read_text())
    assert len(ball["frames"]) == 8 and not ball["neural_inference_run"]
    assert all(not frame["verified"] and frame["raw_model_proposals"] == [] for frame in ball["frames"])
    assert all(frame["width"] == 80 and frame["height"] == 60 for frame in ball["frames"])
    assert not (output / "full_video_annotations.json").exists()
    assert hashlib.sha256(source.read_bytes()).hexdigest() == original
    assert result["training_run"] is False
    with pytest.raises(ValueError, match="already published"):
        prepare({"sources": []}, output)


def test_stream_copy_alignment_requires_one_offset_across_the_whole_clip(tmp_path):
    def write_video(path, frames):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (80, 60))
        if not writer.isOpened():
            pytest.skip("MJPG fixture writer unavailable")
        for frame in frames:
            writer.write(np.full((60, 80, 3), frame * 3, dtype=np.uint8))
        writer.release()

    source, good, bad = [tmp_path / name for name in ("source.avi", "good.avi", "bad.avi")]
    write_video(source, range(80))
    write_video(good, range(20, 60))
    report = alignment(source, good, 20, 40)
    assert report["status"] == "verified" and report["source_frame_offset"] == 20
    shifted = list(range(20, 60))
    shifted[20] = 79
    write_video(bad, shifted)
    with pytest.raises(ValueError, match="changes source alignment"):
        alignment(source, bad, 20, 40)
