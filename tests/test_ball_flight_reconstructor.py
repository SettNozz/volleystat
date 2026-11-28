"""Flight reconstruction against known trajectories, contacts and camera exits."""

from copy import deepcopy

import numpy as np
import pytest

from src.tracking.ball_flight_reconstructor import fill_supported_flights


def scene(fps=60, function=None, start=.4, end=.85):
    function = function or (lambda t: [400 + 240 * t + 15 * t * t, 260 - 200 * t + 220 * t * t])
    first, last = round(start * fps), round(end * fps)
    frames = []
    truth = {}
    for frame in range(round(1.5 * fps)):
        point = function(frame / fps)
        truth[frame] = point
        frames.append({"f": frame, "ball": None if first <= frame <= last else point,
                       "ball_confidence": .8, "ball_size": 12 if not first <= frame <= last else None,
                       "ball_new": frame == last + 1})
    return frames, truth, first, last


@pytest.mark.parametrize("fps", [30, 59.94, 60])
def test_bounded_flight_matches_known_motion_at_different_frame_rates(fps):
    frames, truth, first, last = scene(fps)
    before = deepcopy(frames)
    report = fill_supported_flights(frames, 1280, 720, fps, net_top=500)
    assert report["filled_frames"] == last - first + 1
    assert report["accepted_gaps"] == 1
    for index in range(first, last + 1):
        np.testing.assert_allclose(frames[index]["ball"], truth[index], atol=.06)
        assert frames[index]["ball_source"] == "reconstructed_flight"
        assert frames[index]["ball_size"] is None and frames[index]["ball_raw"] is None
        assert frames[index]["ball_interp"] is True and frames[index]["ball_confidence"] < .8
    assert frames[last + 1]["ball_new"] is None
    assert frames[last + 1]["ball_raw_new"] is True
    assert frames[first - 1] == before[first - 1]
    assert frames[last + 1]["ball"] == before[last + 1]["ball"]


def test_explicit_out_of_frame_and_contacts_are_never_filled():
    for barrier in ("outside", "contact"):
        frames, _, first, last = scene()
        midpoint = (first + last) // 2
        if barrier == "outside":
            frames[midpoint]["ball_out_of_frame"] = True
        report = fill_supported_flights(frames, 1280, 720, 60, net_top=500,
                                        contact_frames=[midpoint] if barrier == "contact" else [])
        assert report["filled_frames"] == 0
        assert all(frame["ball"] is None for frame in frames[first:last + 1])


def test_leading_trailing_and_long_gaps_stay_missing():
    frames, _, first, last = scene(start=.25, end=1.0)
    frames[0]["ball"] = frames[-1]["ball"] = None
    report = fill_supported_flights(frames, 1280, 720, 60, net_top=500)
    assert report["filled_frames"] == 0 and report["rejected"]["too_long"] == 1
    assert frames[0]["ball"] is None and frames[-1]["ball"] is None


@pytest.mark.parametrize("function", [lambda t: [500, 250],
                                     lambda t: [400 + 150 * t, 250],
                                     lambda t: [400 + 150 * t, 250 + 200 * t - 100 * t * t]])
def test_static_rolling_and_non_ballistic_turns_are_rejected(function):
    frames, _, _, _ = scene(function=function)
    report = fill_supported_flights(frames, 1280, 720, 60, net_top=500)
    assert report["filled_frames"] == 0 and report["rejected"]["non_flight_acceleration"] == 1


def test_apex_outside_camera_is_not_interpolated():
    frames, _, first, last = scene(function=lambda t: [450 + 30 * t, -20 + 300 * (t - .7) ** 2],
                                   start=.45, end=.95)
    report = fill_supported_flights(frames, 1280, 720, 60, net_top=500)
    assert report["filled_frames"] == 0 and report["rejected"]["leaves_frame"] == 1
    assert all(frame["ball"] is None for frame in frames[first:last + 1])


def test_context_outlier_and_player_height_flights_are_rejected():
    frames, _, first, _ = scene()
    frames[first - 3]["ball"] = [1000, 100]
    report = fill_supported_flights(frames, 1280, 720, 60, net_top=500)
    assert report["filled_frames"] == 0 and report["rejected"]["poor_fit"] == 1
    frames, _, _, _ = scene()
    report = fill_supported_flights(frames, 1280, 720, 60, net_top=200)
    assert report["filled_frames"] == 0 and report["rejected"]["not_clear_airborne_flight"] == 1


def test_interpolated_points_are_not_used_as_observed_support():
    frames, _, _, _ = scene()
    for frame in frames:
        if frame.get("ball"):
            frame["ball_interp"] = True
    assert fill_supported_flights(frames, 1280, 720, 60)["filled_frames"] == 0
