"""HERO10 calibration data and a rectilinear map for Wide and SuperView.

Calibration numbers: gyroflow/lens_profiles, CC0-1.0. SuperView polynomial
coefficients are published in gyroflow/gyroflow issue 43 and its distortion
model. The vectorized Newton inversion here operates on those mathematical
coefficients; no stabilization or motion estimation is performed.
"""

from functools import lru_cache
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

DATA_PATH = Path(__file__).resolve().parents[2] / "configs" / "lens_profiles" / "gopro_hero10.json"
PRESETS = {"manual", "gopro_hero10_wide", "gopro_hero10_superview"}
HYPERSMOOTH = {"unknown", "off", "on", "boost"}


@lru_cache(maxsize=1)
def calibration_data():
    raw = DATA_PATH.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def superview_coordinates(x, y):
    """Map normalized 4:3 Wide coordinates to the recorded SuperView image.

    The horizontal quintic is independent of y. Solve it first, then solve
    the vertical quintic. Linear continuation keeps off-frame rays outside.
    """
    px = np.clip(x / 1.2100393, -.5, .5)
    for _ in range(10):
        clipped = np.clip(px, -.5, .5)
        square = clipped * clipped
        value = clipped * (1.2100393 - 1.2758402 * square + 1.7751845 * square * square) + px - clipped
        slope = np.where(np.abs(px) > .5, 1, 1.2100393 - 3 * 1.2758402 * square + 5 * 1.7751845 * square * square)
        px = px - (value - x) / slope
    square_x = np.clip(px, -.5, .5) ** 2
    linear = .9364505 - .3574087 * square_x + .3529348 * square_x ** 2
    cubic = .4465308 + 1.1584653 * square_x
    py = np.clip(y / linear, -.5, .5)
    for _ in range(10):
        clipped = np.clip(py, -.5, .5)
        square = clipped * clipped
        value = clipped * (linear + cubic * square - .7683315 * square * square) + py - clipped
        slope = np.where(np.abs(py) > .5, 1, linear + 3 * cubic * square - 5 * .7683315 * square * square)
        py = py - (value - y) / slope
    return px, py


def _preset_projection(width, height, profile):
    data, _ = calibration_data()
    superview = profile.preset == "gopro_hero10_superview"
    aspect = width / height
    if superview and abs(aspect - 16 / 9) > .015:
        raise ValueError("HERO10 SuperView requires a 16:9 recording")
    if not superview and min(abs(aspect - 16 / 9), abs(aspect - 4 / 3)) > .015:
        raise ValueError("HERO10 Wide preset requires a 16:9 or 4:3 recording; use Manual fit for a crop")
    four_three = superview or abs(aspect - 4 / 3) < .015
    base = data["wide_4_3" if four_three else "wide_16_9"]
    virtual_width = height * 4 / 3 if superview else width
    crop = data["hypersmooth_crop"][profile.hypersmooth]
    camera = np.array([[base["focal"][0] * virtual_width / base["dimension"][0] / crop, 0, virtual_width / 2],
                       [0, base["focal"][1] * height / base["dimension"][1] / crop, height / 2],
                       [0, 0, 1]], dtype=np.float64)
    distortion = np.array(base["distortion"], dtype=np.float64)
    size = (round(virtual_width), height)
    projection = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
        camera, distortion, size, np.eye(3), balance=profile.balance)
    if superview:
        # Preserve square output pixels while framing a 4:3 sensor in 16:9.
        scale = (width / virtual_width) * (1 - profile.balance) + profile.balance
        focal = (projection[0, 0] + projection[1, 1]) * .5 * scale
        projection = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]])
    return camera, distortion, projection, virtual_width


def preset_focal(width, height, profile):
    """Focal length in pixels of the image that ``preset_maps`` produces."""
    projection = _preset_projection(width, height, profile)[2]
    return float(projection[0, 0] + projection[1, 1]) / 2


def preset_maps(width, height, profile):
    camera, distortion, projection, virtual_width = _preset_projection(width, height, profile)
    superview = profile.preset == "gopro_hero10_superview"
    maps = cv2.fisheye.initUndistortRectifyMap(camera, distortion, np.eye(3), projection,
                                            (width, height), cv2.CV_32FC1)
    if not superview:
        return maps
    px, py = superview_coordinates(maps[0] / virtual_width - .5, maps[1] / height - .5)
    return ((px + .5) * width).astype(np.float32), ((py + .5) * height).astype(np.float32)
