"""Human boxes must never be manufactured from model or reconstruction hints."""

import hashlib
import json

import cv2
import numpy as np
import pytest

from action_recognition.annotator.ball_frame_annotator import create_app


@pytest.fixture
def package(tmp_path):
    ok, image = cv2.imencode(".jpg", np.zeros((60, 80, 3), np.uint8))
    assert ok
    path = tmp_path / "frame.jpg"
    path.write_bytes(image.tobytes())
    manifest = {"schema": "ball_frame_review_v1", "source_video_group": "independent_match",
                "video_sha256": "a" * 64, "fps": 60, "frames": [
                    {"id": "24", "frame": 24, "image": "frame.jpg", "width": 80, "height": 60,
                     "image_sha256": hashlib.sha256(image).hexdigest(), "reasons": ["missing_ball"],
                     "raw_model_proposals": [[4, 5, 12, 14, .8]],
                     "review_hint": {"xy": [20, 30], "source": "reconstructed_flight"},
                     "label_source": "unreviewed", "verified": False}]}
    source = tmp_path / "manifest.json"
    source.write_text(json.dumps(manifest))
    return source, tmp_path / "reviews.json", path


def test_suggestions_do_not_create_human_labels_or_boxes(package):
    source, output, _ = package
    original = source.read_bytes()
    client = create_app(source, output).test_client()
    response = client.get("/api/queue")
    assert response.json["reviews"] == {}
    assert response.json["frames"][0]["verified"] is False
    assert not output.exists() and source.read_bytes() == original


def test_human_box_save_preserves_source_and_requires_explicit_active_choice(package):
    source, output, _ = package
    original = source.read_bytes()
    client = create_app(source, output).test_client()
    response = client.post("/api/review/24", json={"status": "visible", "boxes": [[10, 20, 20, 30]]})
    assert response.status_code == 200
    assert response.json["verified"] is True and response.json["label_source"] == "human"
    assert response.json["active_box_index"] is None
    saved = json.loads(output.read_text())
    assert saved["split"] == "unassigned" and saved["source_video_group"] == "independent_match"
    assert source.read_bytes() == original
    assert create_app(source, output).test_client().get("/api/queue").json["reviews"]["24"]["boxes"] == [[10, 20, 20, 30]]


@pytest.mark.parametrize("payload", [{"status": "visible", "boxes": []},
                                     {"status": "absent", "boxes": [[1, 2, 5, 6]]},
                                     {"status": "visible", "boxes": [[-1, 2, 5, 6]]},
                                     {"status": "visible", "boxes": [[1, 2, 5, 6]], "active_box_index": True}])
def test_ambiguous_or_invalid_reviews_are_not_saved(package, payload):
    source, output, _ = package
    client = create_app(source, output).test_client()
    assert client.post("/api/review/24", json=payload).status_code == 400
    assert not output.exists()


def test_unsure_is_not_verified_and_empty_needs_a_human_decision(package):
    source, output, _ = package
    client = create_app(source, output).test_client()
    response = client.post("/api/review/24", json={"status": "unsure", "boxes": []})
    assert response.status_code == 200 and not response.json["verified"]
    response = client.post("/api/review/24", json={"status": "absent", "boxes": []})
    assert response.status_code == 200 and response.json["verified"]


def test_changed_images_and_manifest_are_refused(package):
    source, output, image = package
    client = create_app(source, output).test_client()
    client.post("/api/review/24", json={"status": "absent", "boxes": []})
    image.write_bytes(b"changed")
    assert client.get("/image/24").status_code == 409
    assert client.post("/api/review/24", json={"status": "absent", "boxes": []}).status_code == 400
    source.write_text(source.read_text() + "\n")
    with pytest.raises(ValueError, match="Manifest changed"):
        create_app(source, output)


def test_absence_does_not_imply_off_camera_without_explicit_human_reason(package):
    source, output, _ = package
    client = create_app(source, output).test_client()
    unknown = client.post("/api/review/24", json={"status": "absent", "boxes": []}).json
    assert unknown["absence_reason"] == "unknown" and unknown["ball_out_of_frame"] is None
    occluded = client.post("/api/review/24", json={"status": "absent", "boxes": [], "absence_reason": "occluded"}).json
    assert occluded["ball_out_of_frame"] is None
    outside = client.post("/api/review/24", json={"status": "absent", "boxes": [], "absence_reason": "off_camera"}).json
    assert outside["ball_out_of_frame"] is True and outside["boxes"] == []
