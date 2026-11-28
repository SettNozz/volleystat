"""Recover bounded airborne gaps from independently supported quadratic flights.

This is derived geometry, never a detector observation or a training label.
The fit uses observed/DP-backed anchors on both sides, with limits expressed
in seconds and resolution-scaled pixels. No leading/trailing extrapolation.
"""

from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class FlightReconstructionConfig:
    max_gap_seconds: float = .6
    support_seconds: float = .3
    support_points_per_side: int = 8
    min_points_per_side: int = 3
    min_support_span_seconds: float = .05
    max_rms_px_at_1280: float = 1.5
    max_residual_px_at_1280: float = 3.0
    min_vertical_accel_at_1280: float = 40.0
    max_vertical_accel_at_1280: float = 2000.0
    max_speed_at_1280: float = 2700.0
    max_uncertainty_px_at_1280: float = 3.0


def fill_supported_flights(annotations, width, height, fps, *, net_top=None,
                           contact_frames=(), config=None):
    """Fill only missing coordinates; preserve every existing observed point."""
    if not math.isfinite(fps) or fps <= 0 or width <= 0 or height <= 0:
        raise ValueError("Flight reconstruction requires positive dimensions and fps")
    config = config or FlightReconstructionConfig()
    scale = width / 1280
    by_frame = {int(ann["f"]): ann for ann in annotations}
    frames = sorted(by_frame)
    contacts = sorted(set(int(frame) for frame in contact_frames))
    observed = {}
    for frame in frames:
        ann = by_frame[frame]
        if ann.get("ball_out_of_frame"):
            continue
        point = ann.get("ball_raw") if "ball_raw" in ann else (
            ann.get("ball") if not ann.get("ball_interp") else None)
        if isinstance(point, (list, tuple)) and len(point) >= 2 and np.isfinite(point[:2]).all():
            observed[frame] = np.asarray(point[:2], dtype=float)
    anchors = sorted(observed)
    rejected = Counter()
    accepted = []
    filled = 0
    window = max(1, round(config.support_seconds * fps))

    for index, (left, right) in enumerate(zip(anchors, anchors[1:])):
        gap = list(range(left + 1, right))
        if not gap or all(by_frame.get(frame, {}).get("ball") is not None for frame in gap):
            continue
        if right - left - 1 > config.max_gap_seconds * fps:
            rejected["too_long"] += 1
            continue
        if any(frame not in by_frame or by_frame[frame].get("ball_out_of_frame") for frame in gap):
            rejected["outside_or_unrecorded"] += 1
            continue
        contact_index = bisect_right(contacts, left)
        if contact_index < len(contacts) and contacts[contact_index] < right:
            rejected["contact_inside_gap"] += 1
            continue
        first = max(left - window, contacts[contact_index - 1] if contact_index else left - window)
        last = min(right + window, contacts[contact_index] if contact_index < len(contacts) else right + window)
        before = anchors[bisect_left(anchors, first):index + 1][-config.support_points_per_side:]
        after = anchors[index + 1:bisect_right(anchors, last)][:config.support_points_per_side]
        if min(len(before), len(after)) < config.min_points_per_side or min(
                (before[-1] - before[0]) / fps, (after[-1] - after[0]) / fps) < config.min_support_span_seconds:
            rejected["insufficient_observed_support"] += 1
            continue
        support = before + after
        time = np.array([(frame - left) / fps for frame in support])
        design = np.column_stack((np.ones(len(time)), time, time ** 2))
        values = np.array([observed[frame] for frame in support])
        coefficients, _, rank, _ = np.linalg.lstsq(design, values, rcond=None)
        if rank < 3:
            rejected["underdetermined"] += 1
            continue
        residual = np.linalg.norm(design @ coefficients - values, axis=1)
        rms = float(np.sqrt(np.mean(residual ** 2)))
        if rms > config.max_rms_px_at_1280 * scale or residual.max() > config.max_residual_px_at_1280 * scale:
            rejected["poor_fit"] += 1
            continue
        acceleration = coefficients[2] * 2
        if not (config.min_vertical_accel_at_1280 * scale <= acceleration[1] <=
                config.max_vertical_accel_at_1280 * scale) or abs(acceleration[0]) > .6 * acceleration[1] + 10 * scale:
            rejected["non_flight_acceleration"] += 1
            continue
        times = np.array([(frame - left) / fps for frame in gap])
        missing_design = np.column_stack((np.ones(len(times)), times, times ** 2))
        curve = missing_design @ coefficients
        # Force endpoint agreement without changing the fitted acceleration.
        end_time = (right - left) / fps
        endpoint_design = np.array([[1, 0, 0], [1, end_time, end_time ** 2]])
        offsets = np.array([observed[left], observed[right]]) - endpoint_design @ coefficients
        ratio = (times / end_time)[:, None]
        curve += offsets[0] * (1 - ratio) + offsets[1] * ratio
        if (curve[:, 0].min() < 0 or curve[:, 0].max() >= width or
                curve[:, 1].min() < 0 or curve[:, 1].max() >= height):
            rejected["leaves_frame"] += 1
            continue
        if net_top is not None and curve[:, 1].max() > net_top - .02 * height:
            rejected["not_clear_airborne_flight"] += 1
            continue
        velocity = coefficients[1] + 2 * times[:, None] * coefficients[2]
        if np.linalg.norm(velocity, axis=1).max() > config.max_speed_at_1280 * scale:
            rejected["impossible_speed"] += 1
            continue
        covariance = np.linalg.pinv(design.T @ design)
        uncertainty = np.sqrt(np.maximum(0, np.einsum("ij,jk,ik->i", missing_design, covariance, missing_design))) * max(rms, .25 * scale)
        if uncertainty.max() > config.max_uncertainty_px_at_1280 * scale:
            rejected["unsupported_gap_shape"] += 1
            continue
        quality = round(max(.5, .72 - .15 * rms / (config.max_rms_px_at_1280 * scale)), 3)
        count = 0
        for frame, point in zip(gap, curve):
            ann = by_frame[frame]
            if ann.get("ball") is not None:
                continue
            ann.setdefault("ball_raw", None)
            ann["ball"] = np.round(point, 1).tolist()
            ann["ball_source"] = "reconstructed_flight"
            ann["ball_confidence"] = quality
            ann["ball_interp"] = True
            ann["ball_size"] = None
            ann["ball_flight_fit"] = {"left": left, "right": right, "rms_px": round(rms, 3)}
            count += 1
        if by_frame[right].get("ball_new"):
            by_frame[right].setdefault("ball_raw_new", True)
            by_frame[right]["ball_new"] = None
            by_frame[right]["ball_flight_joined_restart"] = True
        filled += count
        accepted.append({"start_frame": left + 1, "end_frame": right - 1,
                         "filled": count, "rms_px": round(rms, 3),
                         "max_residual_px": round(float(residual.max()), 3),
                         "support_frames": support, "confidence": quality})
    return {"schema": "ball_flight_reconstruction_v1", "fps": fps,
            "max_gap_seconds": config.max_gap_seconds, "filled_frames": filled,
            "accepted_gaps": len(accepted), "rejected": dict(rejected), "fits": accepted,
            "label_source": "derived_geometry_not_ground_truth"}
