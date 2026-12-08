"""Camera-relative contact-spotter channels (schema ``court_relative_v3``).

``resolution_normalized_v2`` describes the ball and players as fractions of the
image. A different camera height or position moves the net, rescales the ball
arc and shifts every absolute coordinate, so a model trained on one placement
reads another placement as a different game.

These channels measure the same things against the calibrated court and net
in the same frame instead:

* players: feet through the court homography, in metres (independent of the
  camera wherever the floor is visible);
* ball in the air: no homography applies, so it is described locally --
  lateral position on the net line in metres, height in net heights above
  the tape at its image column, and velocity in net heights per second
  (detector box size is left out: the gold analyses predate ``ball_size``);
* change of direction and of speed, which a contact causes in any view;
* body-relative pose cues of the player nearest to the ball, each divided by
  that player's box height.

``augment_annotations`` re-projects a whole analysis through a random
perspective warp (a simulated camera move) and jitters the calibration, so a
model can be trained on many placements from the same human labels.
Derived observations stay derived: the warp never creates detections.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Mapping, Sequence

import numpy as np

SCHEMA = "court_relative_v3"
DEFAULT_NET_HEIGHT_M = 2.34
COURT_HALF_WIDTH_M = 4.5
COURT_HALF_LENGTH_M = 9.0
JUMP_HISTORY = 45

FEATURE_NAMES = (
    "ball_visible",
    "ball_track_start",
    "ball_lateral",          # metres along the net line / 4.5, through the floor point below
    "ball_height_nets",      # (tape_y - ball_y) / net height in px at the ball column
    "ball_vx",               # net heights per second
    "ball_vy",               # net heights per second, up is positive
    "ball_speed",
    "ball_turn",             # angle between successive velocities / pi
    "ball_speed_change",     # log speed ratio between successive steps
    "np_box_distance",       # ball to nearest player box / that box height
    "np_court_x",            # nearest player feet, metres / 4.5
    "np_court_y",            # nearest player feet, metres from the net / 9 (+ near)
    "np_wrist_ball",         # nearest wrist to ball / box height
    "np_wrist_over_head",    # (head - highest wrist) / box height
    "np_ball_over_head",     # (head - ball) / box height
    "np_jump",               # rise of box bottom over its recent median / box height
    "near_players",          # on-court players with feet in the near half / 6
    "far_players",           # same for the far half / 6
    "team_b_back_prior_fraction",
    "serve_back_prior_present",
)

_NOSE, _L_SHOULDER, _R_SHOULDER, _L_WRIST, _R_WRIST = 0, 5, 6, 9, 10


# --------------------------------------------------------------------- geometry

def _homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Direct linear transform for four or more point pairs."""
    rows = []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, vt = np.linalg.svd(np.asarray(rows, dtype=np.float64))
    matrix = vt[-1].reshape(3, 3)
    return matrix / matrix[2, 2]


def apply_h(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    flat = points.reshape(-1, 2)
    ones = np.ones((flat.shape[0], 1))
    mapped = np.hstack([flat, ones]) @ matrix.T
    mapped = mapped[:, :2] / mapped[:, 2:3]
    return mapped.reshape(points.shape)


def court_geometry(annotations: Mapping[str, Any]) -> dict[str, Any]:
    """Image-to-court homography and the net lines from one analysis."""
    corners = np.asarray(annotations.get("court_corners") or [], dtype=np.float64).reshape(-1, 2)
    if corners.shape != (4, 2):
        raise ValueError("court_relative_v3 needs four calibrated court_corners")
    by_row = corners[np.argsort(corners[:, 1])]
    far = by_row[:2][np.argsort(by_row[:2, 0])]
    near = by_row[2:][np.argsort(by_row[2:, 0])]
    image = np.array([far[0], far[1], near[1], near[0]])
    world = np.array([[-COURT_HALF_WIDTH_M, -COURT_HALF_LENGTH_M],
                      [COURT_HALF_WIDTH_M, -COURT_HALF_LENGTH_M],
                      [COURT_HALF_WIDTH_M, COURT_HALF_LENGTH_M],
                      [-COURT_HALF_WIDTH_M, COURT_HALF_LENGTH_M]])
    to_court = _homography(image, world)

    height = float(annotations["frame_height"])
    x_left = float(annotations.get("net_x_left") or 0.0)
    x_right = float(annotations.get("net_x_right") or float(annotations["frame_width"]))
    tape_top = float(annotations.get("net_tape_top") or annotations.get("net_y") or height / 2)
    tape_y = annotations.get("net_tape_endpoint_y") or [tape_top, tape_top]
    floor_left = annotations.get("net_floor_left")
    floor_right = annotations.get("net_floor_right")
    if not floor_left or not floor_right:
        # Floor line under the net: the court's world y = 0 line.
        inverse = np.linalg.inv(to_court)
        ends = apply_h(inverse, np.array([[-COURT_HALF_WIDTH_M, 0.0], [COURT_HALF_WIDTH_M, 0.0]]))
        floor_left, floor_right = ends[0].tolist(), ends[1].tolist()
    return {
        "to_court": to_court,
        "tape": (np.array([x_left, float(tape_y[0])]), np.array([x_right, float(tape_y[1])])),
        "floor": (np.asarray(floor_left[:2], dtype=np.float64), np.asarray(floor_right[:2], dtype=np.float64)),
        "net_height_m": float(annotations.get("net_height_m") or DEFAULT_NET_HEIGHT_M),
    }


def _line_y(line: tuple[np.ndarray, np.ndarray], x: float) -> float:
    (x0, y0), (x1, y1) = line
    if abs(x1 - x0) < 1e-6:
        return float((y0 + y1) / 2)
    return float(y0 + (y1 - y0) * (x - x0) / (x1 - x0))


def geometry_check(geometry: Mapping[str, Any]) -> dict[str, float]:
    """Court y of the floor line under the net; near 0 for a consistent calibration."""
    ends = apply_h(geometry["to_court"], np.vstack(geometry["floor"]))
    return {"floor_line_court_y_m": [round(float(v), 2) for v in ends[:, 1]]}


# ------------------------------------------------------------------- features

def _clip(value: float, low: float, high: float) -> float:
    return float(min(high, max(low, value)))


def _pose_parts(pose: Mapping[str, Any]):
    box = pose.get("bb")
    if not (isinstance(box, (list, tuple)) and len(box) >= 4):
        return None
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    keypoints = pose.get("kp")
    kp = np.asarray(keypoints, dtype=np.float64) if isinstance(keypoints, list) and len(keypoints) == 17 else None
    return x1, y1, x2, y2, max(1.0, y2 - y1), kp


def _visible(kp, index, threshold=0.3):
    return kp is not None and kp.shape[1] >= 3 and kp[index, 2] >= threshold


def build_court_features(annotations: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """``(frame_numbers, features)`` in ``FEATURE_NAMES`` order for one analysis."""
    fps = float(annotations.get("fps") or 0)
    if fps <= 0:
        raise ValueError("annotations require a positive fps")
    geometry = court_geometry(annotations)
    to_court = geometry["to_court"]
    frames = annotations["frames"]
    by_number = {int(frame.get("f", index)): frame for index, frame in enumerate(frames)}
    first, last = min(by_number), max(by_number)
    numbers = np.arange(first, last + 1, dtype=np.int64)
    out = np.zeros((len(numbers), len(FEATURE_NAMES)), dtype=np.float32)

    previous_ball = None
    previous_velocity = None
    bottoms: dict[Any, deque] = {}
    for row, number in enumerate(numbers):
        frame = by_number.get(int(number), {})
        ball = None if frame.get("ball_out_of_frame") else frame.get("ball")
        if not (isinstance(ball, (list, tuple)) and len(ball) >= 2 and np.isfinite(ball[0]) and np.isfinite(ball[1])):
            ball = None
        if frame.get("ball_new"):
            previous_ball, previous_velocity = None, None

        poses = []
        for pose in frame.get("poses") or []:
            if not isinstance(pose, Mapping):
                continue
            parts = _pose_parts(pose)
            if parts is None:
                continue
            x1, y1, x2, y2, box_h, kp = parts
            feet = apply_h(to_court, np.array([(x1 + x2) / 2, y2]))
            track = pose.get("id")
            jump = 0.0
            if track is not None:
                history = bottoms.setdefault(track, deque(maxlen=JUMP_HISTORY))
                if len(history) >= 5:
                    jump = _clip((float(np.median(history)) - y2) / box_h, 0.0, 1.5)
                history.append(y2)
            poses.append((x1, y1, x2, y2, box_h, kp, feet, jump))

        on_court = [p for p in poses if abs(p[6][0]) < COURT_HALF_WIDTH_M + 1.5
                    and abs(p[6][1]) < COURT_HALF_LENGTH_M + 2.0]
        out[row, 16] = sum(p[6][1] > 0 for p in on_court) / 6.0
        out[row, 17] = sum(p[6][1] <= 0 for p in on_court) / 6.0

        team_b = [pose for pose in (frame.get("poses") or []) if isinstance(pose, Mapping)
                  and pose.get("team") in ("b", "team_b")]
        if team_b:
            backs = [p for p in team_b if str(p.get("team_prior") or "").startswith(("back_facing_", "serve_back_facing_"))]
            out[row, 18] = len(backs) / len(team_b)
            out[row, 19] = 1.0 if any(p.get("team_prior") == "serve_back_facing_net_override" for p in team_b) else 0.0

        if ball is None:
            previous_ball, previous_velocity = None, None
            continue
        bx, by = float(ball[0]), float(ball[1])
        tape_y = _line_y(geometry["tape"], bx)
        floor_y = _line_y(geometry["floor"], bx)
        net_px = max(10.0, floor_y - tape_y)
        out[row, 0] = 1.0
        out[row, 1] = 1.0 if frame.get("ball_new") else 0.0
        lateral = apply_h(to_court, np.array([bx, floor_y]))[0]
        out[row, 2] = _clip(lateral / COURT_HALF_WIDTH_M, -3, 3)
        out[row, 3] = _clip((tape_y - by) / net_px, -6, 10)

        velocity = None
        if previous_ball is not None:
            velocity = np.array([(bx - previous_ball[0]) * fps / net_px,
                                 -(by - previous_ball[1]) * fps / net_px])
            velocity = np.clip(velocity, -40, 40)
            out[row, 4], out[row, 5] = velocity
            speed = float(np.hypot(*velocity))
            out[row, 6] = speed
            if previous_velocity is not None:
                last_speed = float(np.hypot(*previous_velocity))
                if speed > 0.05 and last_speed > 0.05:
                    cosine = float(np.dot(velocity, previous_velocity) / (speed * last_speed))
                    out[row, 7] = float(np.arccos(np.clip(cosine, -1, 1)) / np.pi)
                out[row, 8] = _clip(np.log((speed + 0.05) / (last_speed + 0.05)), -3, 3)
        previous_ball = (bx, by)
        previous_velocity = velocity

        if poses:
            def box_distance(p):
                x1, y1, x2, y2, box_h = p[:5]
                return float(np.hypot(max(x1 - bx, 0, bx - x2), max(y1 - by, 0, by - y2))) / box_h
            nearest = min(poses, key=box_distance)
            x1, y1, x2, y2, box_h, kp, feet, jump = nearest
            out[row, 9] = _clip(box_distance(nearest), 0, 5)
            out[row, 10] = _clip(feet[0] / COURT_HALF_WIDTH_M, -3, 3)
            out[row, 11] = _clip(feet[1] / COURT_HALF_LENGTH_M, -3, 3)
            head = kp[_NOSE, 1] if _visible(kp, _NOSE) else y1
            wrists = [kp[i] for i in (_L_WRIST, _R_WRIST) if _visible(kp, i)]
            if wrists:
                out[row, 12] = _clip(min(np.hypot(w[0] - bx, w[1] - by) for w in wrists) / box_h, 0, 5)
                out[row, 13] = _clip((head - min(w[1] for w in wrists)) / box_h, -1, 1)
            out[row, 14] = _clip((head - by) / box_h, -3, 3)
            out[row, 15] = jump
    return numbers, out


# --------------------------------------------------------------- augmentation

def random_camera_warp(width: float, height: float, rng: np.random.Generator,
                       corner_shift: float = 0.08, scale_range=(0.85, 1.15)) -> np.ndarray:
    """A random perspective: every frame corner moves independently, plus zoom."""
    src = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float64)
    shift = rng.uniform(-corner_shift, corner_shift, size=(4, 2)) * np.array([width, height])
    scale = rng.uniform(*scale_range)
    centre = np.array([width / 2, height / 2])
    dst = centre + (src + shift - centre) * scale
    return _homography(src, dst)


def _local_scale(matrix: np.ndarray, point: Sequence[float]) -> float:
    """sqrt(|det J|) of the homography at ``point``: how much a small blob grows."""
    x, y = float(point[0]), float(point[1])
    step = 2.0
    base = apply_h(matrix, np.array([x, y]))
    dx = apply_h(matrix, np.array([x + step, y])) - base
    dy = apply_h(matrix, np.array([x, y + step])) - base
    return float(np.sqrt(abs(dx[0] * dy[1] - dx[1] * dy[0])) / step)


def augment_annotations(annotations: Mapping[str, Any], rng: np.random.Generator,
                        calibration_jitter_px: float = 8.0, **warp: Any) -> dict[str, Any]:
    """The same analysis seen from a randomly moved camera, calibration jittered.

    Every image coordinate (ball, boxes, keypoints, foot points, net and court
    geometry) goes through one homography; detector box sizes scale with the
    local area change. Calibration points get independent noise afterwards,
    standing in for an imperfect manual calibration. ``pose_f`` (precomputed
    v2 channels) cannot be re-derived and is carried over unchanged.
    """
    width = float(annotations["frame_width"])
    height = float(annotations["frame_height"])
    matrix = random_camera_warp(width, height, rng, **warp)

    def point(value):
        return apply_h(matrix, np.asarray(value[:2], dtype=np.float64)).tolist()

    def jitter(value):
        return (np.asarray(value, dtype=np.float64) + rng.normal(0, calibration_jitter_px, size=2)).tolist()

    result = {key: annotations[key] for key in ("fps", "frame_width", "frame_height", "net_height_m")
              if key in annotations}
    corners = np.asarray(annotations["court_corners"], dtype=np.float64).reshape(-1, 2)
    result["court_corners"] = [jitter(apply_h(matrix, c)) for c in corners]
    tape_top = float(annotations.get("net_tape_top") or annotations.get("net_y") or height / 2)
    tape_y = annotations.get("net_tape_endpoint_y") or [tape_top, tape_top]
    left = jitter(point([float(annotations.get("net_x_left") or 0.0), float(tape_y[0])]))
    right = jitter(point([float(annotations.get("net_x_right") or width), float(tape_y[1])]))
    result.update(net_x_left=left[0], net_x_right=right[0], net_tape_endpoint_y=[left[1], right[1]],
                  net_tape_top=(left[1] + right[1]) / 2, net_y=(left[1] + right[1]) / 2)
    if annotations.get("net_floor_left") and annotations.get("net_floor_right"):
        result["net_floor_left"] = jitter(point(annotations["net_floor_left"]))
        result["net_floor_right"] = jitter(point(annotations["net_floor_right"]))

    frames = []
    for frame in annotations["frames"]:
        new = {key: frame[key] for key in ("f", "ball_new", "ball_out_of_frame", "pose_f") if key in frame}
        ball = frame.get("ball")
        if isinstance(ball, (list, tuple)) and len(ball) >= 2:
            new["ball"] = point(ball)
            if frame.get("ball_size"):
                new["ball_size"] = float(frame["ball_size"]) * _local_scale(matrix, ball)
        else:
            new["ball"] = None
        if isinstance(frame.get("p"), list):
            new["p"] = [point(p) for p in frame["p"] if isinstance(p, (list, tuple)) and len(p) >= 2]
        poses = []
        for pose in frame.get("poses") or []:
            if not isinstance(pose, Mapping) or not pose.get("bb"):
                continue
            x1, y1, x2, y2 = (float(v) for v in pose["bb"][:4])
            box = apply_h(matrix, np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]))
            warped = {key: pose[key] for key in ("id", "team", "team_prior") if key in pose}
            warped["bb"] = [box[:, 0].min(), box[:, 1].min(), box[:, 0].max(), box[:, 1].max()]
            if isinstance(pose.get("kp"), list) and len(pose["kp"]) == 17:
                kp = np.asarray(pose["kp"], dtype=np.float64)
                kp[:, :2] = apply_h(matrix, kp[:, :2])
                warped["kp"] = kp.tolist()
            poses.append(warped)
        new["poses"] = poses
        frames.append(new)
    result["frames"] = frames
    return result


def slim_annotations(annotations: Mapping[str, Any]) -> dict[str, Any]:
    """Only what the v2/v3 feature builders read; keeps augmentation copies small."""
    keep = ("fps", "frame_width", "frame_height", "net_y", "net_x_left", "net_x_right", "net_tape_top",
            "net_tape_endpoint_y", "net_floor_left", "net_floor_right", "court_corners", "net_height_m")
    result = {key: annotations[key] for key in keep if key in annotations}
    frames = []
    for frame in annotations["frames"]:
        new = {key: frame[key] for key in ("f", "ball", "ball_new", "ball_size", "ball_out_of_frame", "p", "pose_f")
               if key in frame}
        new["poses"] = [
            {key: pose[key] for key in ("id", "team", "team_prior", "bb", "kp") if key in pose}
            for pose in frame.get("poses") or [] if isinstance(pose, Mapping)
        ]
        frames.append(new)
    result["frames"] = frames
    return result
