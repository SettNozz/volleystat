"""Standalone flight review keeps source events and analysis bytes intact."""

import json

from scripts.reconstruct_ball_gaps import _review_segments, main


def test_flight_review_round_trip_is_explicitly_geometry_only(tmp_path):
    frames = []
    for frame in range(90):
        time = frame / 60
        point = [400 + 240 * time + 15 * time ** 2, 260 - 200 * time + 220 * time ** 2]
        missing = 24 <= frame <= 51
        frames.append({"f": frame, "ball": None if missing else point,
                       "ball_confidence": .8, "ball_size": None if missing else 12,
                       "ball_new": frame == 52})
    payload = {"fps": 60, "frame_width": 1280, "frame_height": 720,
               "net_tape_top": 500, "frames": frames,
               "all_events": [{"frame": 12, "type": "set", "source": "frozen_model"}]}
    source = tmp_path / "source_annotations.json"
    source.write_text(json.dumps(payload), encoding="utf-8")
    original = source.read_bytes()
    output = tmp_path / "review_annotations.json"

    assert main(["--annotations", str(source), "--output", str(output),
                 "--mode", "flight-aware"]) == 0

    review = json.loads(output.read_text(encoding="utf-8"))
    assert source.read_bytes() == original
    assert review["all_events"] == payload["all_events"]
    assert review["ball_reconstruction"]["review_only"] is True
    assert review["ball_reconstruction"]["affects_fsm"] is False
    assert review["ball_reconstruction"]["flight_aware"]["filled_frames"] == 28
    assert all(review["frames"][index]["ball_size"] is None for index in range(24, 52))
    assert _review_segments(review["frames"], 0, selection="flight", max_segments=0) == [(24, 51)]
    assert _review_segments(review["frames"], 0, selection="differences", max_segments=0) == [(24, 51)]
