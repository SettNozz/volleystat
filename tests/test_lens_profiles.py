"""Published camera models, profile binding and projection invariants."""

import io

import cv2
import numpy as np
import pytest

from src.video.lens_correction import LensCorrection, correction_maps, rectify_frame
from src.video.lens_gpu import _read_frame
from src.video.lens_profiles import calibration_data, superview_coordinates


@pytest.mark.parametrize("preset", ["gopro_hero10_wide", "gopro_hero10_superview"])
@pytest.mark.parametrize("hypersmooth", ["unknown", "off", "on", "boost"])
def test_camera_profile_round_trip_and_native_map(preset, hypersmooth):
    settings = {"enabled": True, "preset": preset, "hypersmooth": hypersmooth, "balance": .5}
    profile = LensCorrection.from_dict(settings)
    assert profile.to_dict() == settings
    maps = correction_maps(640, 360, profile)
    assert all(array.shape == (360, 640) and np.isfinite(array).all() for array in maps)
    assert profile.preset == preset


def test_manual_profile_keeps_legacy_serialization():
    original = {"enabled": True, "horizontal_fov_deg": 112.6, "balance": .5}
    assert LensCorrection.from_dict(original).to_dict() == original


@pytest.mark.parametrize("settings", [{"preset": "hero42"}, {"preset": []}, {"hypersmooth": "auto"}])
def test_unknown_camera_settings_are_rejected(settings):
    with pytest.raises(ValueError):
        LensCorrection.from_dict(settings)


def test_wide_calibration_straightens_an_independently_projected_line():
    data, checksum = calibration_data()
    assert data["license"] == "CC0-1.0" and len(checksum) == 64
    base = data["wide_16_9"]
    camera = np.array([[base["focal"][0] / 6, 0, 320],
                       [0, base["focal"][1] / 6, 180], [0, 0, 1]])
    points = np.array([[x, .35, 1] for x in np.linspace(-1.3, 1.3, 300)])
    projected, _ = cv2.fisheye.projectPoints(points[None], np.zeros(3), np.zeros(3),
                                            camera, np.array(base["distortion"]))
    image = np.zeros((360, 640, 3), np.uint8)
    cv2.polylines(image, [projected.reshape(-1, 2).round().astype(np.int32)], False, (255, 255, 255), 1)
    corrected = rectify_frame(image, LensCorrection(True, preset="gopro_hero10_wide", hypersmooth="off"))
    before, _ = np.where(image[:, :, 0] > 128)
    after, _ = np.where(corrected[:, :, 0] > 128)
    assert before.std() > 4 and len(after) > 100 and after.std() < 1.2


def test_superview_inverse_is_monotonic_and_matches_published_forward_equations():
    targets = np.linspace(-.7, .7, 2001, dtype=np.float32)
    x, y = superview_coordinates(targets, targets * .6)
    assert np.all(np.diff(x) > 0) and np.all(np.diff(y) > 0)
    cx, cy = np.clip(x, -.5, .5), np.clip(y, -.5, .5)
    forward_x = 1.2100393 * cx - 1.2758402 * cx ** 3 + 1.7751845 * cx ** 5 + x - cx
    forward_y = cy * (.9364505 + .4465308 * cy ** 2 - .7683315 * cy ** 4
                      - .3574087 * cx ** 2 + 1.1584653 * cx ** 2 * cy ** 2 + .3529348 * cx ** 4) + y - cy
    np.testing.assert_allclose(forward_x, targets, atol=3e-6)
    np.testing.assert_allclose(forward_y, targets * .6, atol=3e-6)


def test_camera_presets_reject_unknown_export_crops():
    with pytest.raises(ValueError, match="16:9 or 4:3"):
        correction_maps(640, 400, LensCorrection(True, preset="gopro_hero10_wide"))
    with pytest.raises(ValueError, match="16:9 recording"):
        correction_maps(640, 480, LensCorrection(True, preset="gopro_hero10_superview"))


def test_nv12_pipe_rejects_a_partial_frame():
    target = memoryview(bytearray(12))
    assert _read_frame(io.BytesIO(b"a" * 12), target)
    assert not _read_frame(io.BytesIO(), target)
    with pytest.raises(ValueError, match="truncated"):
        _read_frame(io.BytesIO(b"a" * 11), target)
