"""Review proposals reuse saved probabilities without rerunning a decoder/model."""

import hashlib
import json

import numpy as np
import pytest

from action_recognition.annotator.contact_review_annotator import build_queue
from action_recognition.rally_spotting import dense_contacts as dc
from scripts.evaluation.spotter_candidates import build_candidates


def test_frozen_contact_events_do_not_run_viterbi(monkeypatch):
    from scripts.evaluation import spotter_candidates

    def unexpected_model_work(*args, **kwargs):
        raise AssertionError("Frozen source review must not decode or infer again")

    monkeypatch.setattr(spotter_candidates.cd, "constrained_viterbi", unexpected_model_work)
    probabilities = np.zeros((80, len(dc.LABEL_TYPES)))
    probabilities[:, 0] = 1
    probabilities[20, 0] = .1
    probabilities[20, dc.LABEL_TYPES.index("set")] = .9
    candidates, report = build_candidates(probabilities, np.arange(1000, 1080), .2, 5, {}, 0,
                                           frozen_events=[{"frame": 1040, "type": "attack", "confidence": .7}])
    assert report["decode_status"] == "frozen_source_result"
    assert {(row["frame"], row["type"]) for row in candidates} == {(1020, "set"), (1040, "attack")}
    assert next(row for row in candidates if row["frame"] == 1040)["decoded"]


def test_external_candidates_are_bound_to_untouched_source_annotations(tmp_path):
    analyses, candidates = tmp_path / "analyses", tmp_path / "candidates"
    analyses.mkdir(); candidates.mkdir()
    source = analyses / "match_annotations.json"
    source.write_text(json.dumps({"fps": 60, "frame_width": 1280, "frame_height": 720,
                                  "original_video_path": "match.mp4", "net_y": 400,
                                  "contact_spotter": {"enabled": True},
                                  "frames": [{"f": 0, "ball": None}, {"f": 1, "ball": [500, 300]}]}))
    (analyses / "match_stats.json").write_text(json.dumps({"all_events": []}))
    original = source.read_bytes()
    record = {"annotations_sha256": hashlib.sha256(original).hexdigest(),
              "candidates": [{"frame": 1, "type": "set", "confidence": .2, "decoded": False}]}
    path = candidates / "match_candidates.json"
    path.write_text(json.dumps(record))
    queue = build_queue(analyses, candidates)
    assert len(queue["contacts"]) == 1
    assert queue["contacts"][0]["label_source"] == "model" and not queue["contacts"][0]["verified"]
    assert source.read_bytes() == original
    record["annotations_sha256"] = "wrong-source"
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="different annotations"):
        build_queue(analyses, candidates)
