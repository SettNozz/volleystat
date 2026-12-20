import json
import shutil
import subprocess

import numpy as np
import pytest

from src.video.vertical_export import (
    MAX_OFFSET, black_borders, export_vertical, framing_report, plan_camera, smooth_axis,
)

FPS = 30000 / 1001
needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is required")


def test_smoothing_reduces_jerk_and_keeps_fast_ball_near_centre():
    # Slow flight, then an attack that crosses most of the frame in 0.3 s.
    x = np.concatenate([np.linspace(1000, 1200, 60), np.linspace(1200, 2600, 10), np.full(60, 2600.0)])
    path = smooth_axis(x, FPS, 0.35, 240)
    assert np.abs(path - x).max() <= 240
    assert np.abs(np.diff(path, 2)).max() < np.abs(np.diff(x, 2)).max() / 3


def test_gap_is_bridged_and_ends_hold_position():
    balls = [None] * 20 + [[1000, 1000]] * 20 + [None] * 20 + [[1600, 1000]] * 20 + [None] * 20
    left, _, crop_width, _ = plan_camera(balls, FPS, 3840, 2160)
    centre = left + crop_width / 2
    assert np.isfinite(centre).all()
    assert abs(centre[0] - 1000) < 60 and abs(centre[-1] - 1600) < 60
    assert 1000 < centre[50] < 1600


def test_crop_stays_inside_frame_for_balls_in_every_corner():
    balls = [[x, y] for x, y in ((5, 5), (3835, 5), (3835, 2155), (5, 2155)) for _ in range(40)]
    left, upper, crop_width, crop_height = plan_camera(balls, FPS, 3840, 2160)
    assert crop_width / crop_height == pytest.approx(9 / 16)
    assert left.min() >= 0 and (left + crop_width).max() <= 3840 + 1e-6
    assert upper.min() >= 0 and (upper + crop_height).max() <= 2160 + 1e-6


def test_crop_avoids_black_lens_arcs_even_at_full_zoom():
    columns = np.linspace(-1, 1, 3840)
    top = np.maximum(0, 110 * (1 - 4 * columns ** 2))
    bottom = 2160 - top
    balls = [[float(x), 300] for x in np.linspace(200, 3600, 200)]
    for zoom in (2 / 3, 1.0):
        left, upper, width, height = plan_camera(balls, FPS, 3840, 2160, top=top, bottom=bottom, zoom=zoom)
        for x, y in zip(left, upper):
            visited = slice(int(x), int(np.ceil(x + width)))
            assert y >= top[visited].max() - 1e-6
            assert y + height <= bottom[visited].min() + 1e-6


def test_range_without_ball_is_rejected():
    with pytest.raises(ValueError, match="No ball positions"):
        plan_camera([None] * 10, FPS, 3840, 2160)


def test_framing_report_counts_only_frames_with_a_ball():
    balls = [[500, 500], None, [5000, 500]]
    report = framing_report(balls, np.zeros(3), np.zeros(3), 1000, 1000, FPS)
    assert (report["frames"], report["ball_frames"], report["ball_inside"]) == (3, 2, 1)


@pytest.fixture
def analysis(tmp_path):
    """A small clip whose frame n shows a white ball at a known position."""
    cv2 = pytest.importorskip("cv2")
    width, height, count = 640, 360, 45
    video = tmp_path / "game.mp4"
    process = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
         "-r", "30000/1001", "-i", "-", "-f", "lavfi", "-i", "sine=duration=1.5", "-c:v", "libx264",
         "-crf", "10", "-pix_fmt", "yuv420p", "-shortest", str(video)], stdin=subprocess.PIPE)
    frames = []
    for n in range(count):
        image = np.full((height, width, 3), 90, np.uint8)
        image[:20] = 0
        ball = [150 + 8 * n, 180]
        cv2.circle(image, ball, 6, (255, 255, 255), -1)
        process.stdin.write(image.tobytes())
        frames.append({"f": n, "ball": ball})
    process.stdin.close()
    assert process.wait() == 0
    path = tmp_path / "game_annotations.json"
    path.write_text(json.dumps({"fps": FPS, "original_video_path": str(video), "frame_width": width,
                                "frame_height": height, "frames": frames}))
    return path, video


@needs_ffmpeg
def test_export_is_frame_exact_and_never_overwrites(analysis, tmp_path):
    cv2 = pytest.importorskip("cv2")
    path, video = analysis
    top, _ = black_borders(video, 640, 360, duration=1.5)
    assert 20 <= top.min() and top.max() <= 32
    output = tmp_path / "clip.mp4"
    report = export_vertical(path, output, start=0.5, end=1.0)
    assert (report["first_frame"], report["end_frame"]) == (15, 30)

    capture = cv2.VideoCapture(str(output))
    scale = 1080 / report["crop_size"][0]
    for n in range(15):
        ok, image = capture.read()
        assert ok and image.shape == (1920, 1080, 3)
        _, xs = np.nonzero(image[:, :, 1] > 200)
        x = (150 + 8 * (15 + n) - report["crop_top_left"][n][0]) * scale
        # One source frame moves the ball 8 px, so a shifted clip would fail.
        assert abs(xs.mean() - x) < 4 * scale
    assert not capture.read()[0]
    capture.release()
    streams = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name",
                              "-of", "csv=p=0", str(output)], capture_output=True, text=True).stdout.split()
    assert streams == ["h264", "aac"]
    assert report["framing"]["offset_x_max"] <= MAX_OFFSET
    with pytest.raises(FileExistsError):
        export_vertical(path, output)


@needs_ffmpeg
def test_mismatched_video_is_rejected(analysis, tmp_path):
    path, _ = analysis
    data = json.loads(path.read_text())
    for change in ({"fps": 59.94}, {"frame_width": 1280}):
        path.write_text(json.dumps({**data, **change}))
        with pytest.raises(ValueError):
            export_vertical(path, tmp_path / "bad.mp4")
