"""Human-label and split guards for versioned new-hall experiments."""

import json

import pytest

from scripts.evaluation.adapt_new_hall import (
    box_metrics, legacy_group, sha, verified_ball_records,
)


def test_verified_export_keeps_empty_frames_and_rejects_changed_pixels(tmp_path):
    image = tmp_path / "frame.jpg"
    image.write_bytes(b"frozen native pixels")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "schema": "ball_frame_review_v1", "source_video_group": "original_match",
        "video_sha256": "video", "frames": [
            {"id": "12", "frame": 12, "image": image.name, "image_sha256": sha(image),
             "width": 100, "height": 80},
            {"id": "14", "frame": 14, "image": image.name, "image_sha256": sha(image),
             "width": 100, "height": 80},
        ]}), encoding="utf-8")
    review = tmp_path / "reviews.json"
    review.write_text(json.dumps({
        "manifest_sha256": sha(manifest), "source_video_group": "original_match",
        "video_sha256": "video", "frames": {
            "12": {"status": "absent", "boxes": [], "image_sha256": sha(image),
                   "verified": True, "label_source": "human"},
            "14": {"status": "visible", "boxes": [[1, 2, 4, 6]],
                   "image_sha256": sha(image), "verified": False, "label_source": "model"},
        }}), encoding="utf-8")
    _, records = verified_ball_records(manifest, review)
    assert len(records) == 1 and records[0]["boxes"] == []
    assert records[0]["ball_out_of_frame"] is None
    image.write_bytes(b"different pixels")
    with pytest.raises(ValueError, match="Changed image"):
        verified_ball_records(manifest, review)


def test_gopro_chapters_and_parts_cannot_create_independent_splits():
    first = legacy_group("cleaned_GX010375_splits_GX010375_part1_frame_000100")
    chapter = legacy_group("cleaned_GX020375_splits_GX020375_part2_frame_000200")
    assert first == chapter == "gopro_recording_0375"
    assert legacy_group("video001_frame_000100") == "video001"


def test_ball_score_counts_spare_false_positives_and_empty_frame_errors():
    score = box_metrics([[[0, 0, 10, 10, .9], [20, 20, 30, 30, .8]],
                         [[0, 0, 10, 10, .7]]], [[[0, 0, 10, 10]], []], .25)
    assert (score["tp"], score["fp"], score["fn"]) == (1, 2, 0)
    assert score["recall"] == 1 and score["precision"] == pytest.approx(1/3)


def test_partial_event_targets_do_not_create_background_or_choose_conflicts():
    from scripts.evaluation.adapt_new_hall_events import partial_labels
    from action_recognition.rally_spotting import dense_contacts as dc
    project = {"annotations": [
        {"video_id": "set1", "frame": 40, "event_type": "dig", "team_side": "team_b",
         "annotation_id": "first", "label_source": "human"},
        {"video_id": "set1", "frame": 40, "event_type": "set", "team_side": "team_b",
         "annotation_id": "second", "label_source": "human"},
        {"video_id": "set1", "frame": 80, "event_type": "serve", "team_side": "team_b",
         "annotation_id": "third", "label_source": "human"},
        {"video_id": "set1", "frame": 100, "event_type": "attack", "team_side": "team_a",
         "annotation_id": "weak", "label_source": "model"},
    ], "segments": [{"video_id": "set1", "start_frame": 2, "end_frame": 10,
                     "match_phase": "between_rallies", "label_source": "human"}]}
    targets, contacts, audit = partial_labels(project, "set1", 80)
    assert (targets[1:6] == 0).all()
    assert targets[0] == targets[20] == targets[50] == targets[79] == dc.IGNORE_INDEX
    assert targets[40] == dc.contact_index("serve")
    assert contacts[0]["contact_type"] is None and contacts[0]["core_type"] == "pass"
    assert len(contacts) == 2 and audit["raw_human_contacts"] == 3


def test_sequence_training_keeps_checkpoint_inactive_features_masked(tmp_path):
    import numpy as np
    from scripts.evaluation.adapt_new_hall_events import sequence_dataset
    np.savez_compressed(tmp_path/"touch.npz",features=np.full((120,18),99,dtype=np.float32))
    mask = [True]*10+[False]*8
    payload = {"sequence_len":120,"feature_mean":[1.]*18,"feature_std":[2.]*18,
               "feature_active_mask":mask}
    dataset = sequence_dataset([{"clip_id":"touch","event_types":["serve"]}],tmp_path,payload)
    values,label = dataset[0]
    assert (values[:,10:] == 0).all()
    assert (values[:,0] == 49).all() and int(label) == 0


def test_partial_training_retains_phase_negatives_and_skips_unknown_windows():
    import numpy as np
    from scripts.evaluation.adapt_new_hall_events import supervised_windows
    targets = np.full(800,-100,dtype=np.int64)
    targets[100] = 0
    assert supervised_windows([{"frames":800,"targets":targets}],240,120,3) == [(0,0)]


def test_overlapping_contact_targets_are_masked_and_audit_totals_stay_exact():
    from scripts.evaluation.adapt_new_hall_events import partial_labels
    project = {"annotations":[
        {"video_id":"set1","frame":40,"event_type":"serve","team_side":"team_a",
         "annotation_id":"serve","label_source":"human"},
        {"video_id":"set1","frame":44,"event_type":"attack","team_side":"team_b",
         "annotation_id":"attack","label_source":"human"}],"segments":[]}
    targets,_,audit = partial_labels(project,"set1",80)
    assert (targets[20:23] == -100).all()
    assert audit["masked_frames"] + sum(v for k,v in audit.items() if k.startswith("label_")) == 80
