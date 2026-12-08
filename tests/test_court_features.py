"""court_relative_v3 channels: geometry, camera invariance, augmentation, loading."""

import numpy as np
import pytest

from action_recognition.rally_spotting import court_features as cf


def _scene(width=3840, height=2160):
    """Synthetic analysis: a court, a net, two players and a ball arc."""
    frames = []
    for f in range(40):
        ball = [1900.0 + 10 * f, 900.0 + (f - 20) ** 2] if f != 25 else None
        frames.append({
            "f": f, "ball": ball, "ball_new": f == 0, "ball_size": 30.0 if ball else None,
            "poses": [
                {"id": 1, "team": "b", "bb": [1800.0, 1300.0, 1900.0, 1650.0],
                 "kp": [[1850.0, 1310.0, 0.9]] + [[1850.0, 1400.0, 0.9]] * 8
                       + [[1830.0, 1280.0 - f, 0.9], [1870.0, 1290.0, 0.9]] + [[1850.0, 1500.0, 0.9]] * 6},
                {"id": 2, "team": "a", "bb": [2000.0, 1050.0, 2060.0, 1180.0]},
            ],
        })
    return {
        "fps": 30000 / 1001, "frame_width": width, "frame_height": height,
        "court_corners": [[1500, 1100], [2400, 1100], [3900, 2000], [0, 2000]],
        "net_x_left": 1400.0, "net_x_right": 2500.0, "net_tape_endpoint_y": [900.0, 900.0],
        "net_tape_top": 900.0, "net_y": 900.0,
        "net_floor_left": [1400.0, 1300.0], "net_floor_right": [2500.0, 1300.0],
        "frames": frames,
    }


def test_court_corners_map_to_court_metres_in_any_order():
    scene = _scene()
    expected = cf.court_geometry(scene)["to_court"]
    scene["court_corners"] = scene["court_corners"][::-1]
    shuffled = cf.court_geometry(scene)["to_court"]
    corners = np.array([[1500, 1100], [2400, 1100], [3900, 2000], [0, 2000]], float)
    assert np.allclose(cf.apply_h(expected, corners), cf.apply_h(shuffled, corners))
    assert np.allclose(cf.apply_h(expected, corners),
                       [[-4.5, -9], [4.5, -9], [4.5, 9], [-4.5, 9]], atol=1e-6)


def test_feature_shape_names_and_missing_ball():
    numbers, features = cf.build_court_features(_scene())
    assert features.shape == (40, len(cf.FEATURE_NAMES))
    assert np.isfinite(features).all()
    assert features[25, 0] == 0  # no ball: ball channels stay zero
    assert features[26, 4] == 0  # velocity resets after the gap
    assert features[10, 0] == 1


def test_court_channels_survive_a_pure_zoom():
    """Uniform zoom about the image centre changes pixels, not the court reading."""
    scene = _scene()
    _, base = cf.build_court_features(scene)
    rng = np.random.default_rng(0)
    zoomed = cf.augment_annotations(scene, rng, calibration_jitter_px=0.0,
                                    corner_shift=0.0, scale_range=(1.2, 1.2))
    _, moved = cf.build_court_features(zoomed)
    for name in ("ball_lateral", "ball_height_nets", "ball_vx", "ball_vy", "np_court_x",
                 "np_court_y", "np_box_distance", "near_players", "far_players"):
        index = cf.FEATURE_NAMES.index(name)
        assert np.allclose(base[:, index], moved[:, index], atol=1e-3), name


def test_augmentation_keeps_frames_and_detections():
    scene = _scene()
    warped = cf.augment_annotations(scene, np.random.default_rng(3))
    assert len(warped["frames"]) == len(scene["frames"])
    for before, after in zip(scene["frames"], warped["frames"]):
        assert (before["ball"] is None) == (after["ball"] is None)
        assert len(before["poses"]) == len(after["poses"])
    assert scene["frames"][5]["ball"] == [1950.0, 1125.0]  # source untouched


def test_v3_checkpoint_loads_and_runs(tmp_path):
    torch = pytest.importorskip("torch")
    from action_recognition.rally_spotting import dense_contacts as dc
    from action_recognition.rally_spotting.contact_spotter import ContactSpotter, save_checkpoint
    from action_recognition.rally_spotting.model import RallySpottingTCN

    model = RallySpottingTCN(input_dim=len(cf.FEATURE_NAMES), num_classes=dc.NUM_LABELS,
                             hidden_dim=8, dilations=(1, 2))
    n = len(dc.LABEL_TYPES)
    constraints = {"log_transition": np.zeros((n, n)), "min_duration": [1] * n,
                   "max_duration": [10 ** 6] * n, "log_initial": np.zeros(n)}
    path = tmp_path / "v3.pt"
    save_checkpoint(path, [model.state_dict()], model.config(), np.zeros(len(cf.FEATURE_NAMES)),
                    np.ones(len(cf.FEATURE_NAMES)), constraints, {"test": True},
                    feature_names=cf.FEATURE_NAMES, feature_schema=cf.SCHEMA)
    spotter = ContactSpotter.load(path, torch.device("cpu"))
    assert spotter.feature_schema == cf.SCHEMA
    probabilities = spotter.probabilities(cf.build_court_features(_scene())[1])
    assert probabilities.shape == (40, dc.NUM_LABELS)
