"""Native GPU frame order, audio, color planes and reusable output integration."""

from fractions import Fraction
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np
import pytest

from src.video import lens_gpu
from src.video.lens_correction import LensCorrection, prepare_video, rectify_frame


@pytest.fixture
def gpu_source(tmp_path):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe") or not lens_gpu.available():
        pytest.skip("CUDA video preparation dependencies are not installed")
    source = tmp_path / "native.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-n", "-f", "lavfi", "-i",
                    "testsrc2=size=384x216:rate=12", "-f", "lavfi", "-i",
                    "sine=frequency=880:sample_rate=48000", "-t", "1", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", str(source)], check=True, capture_output=True)
    return source


@pytest.fixture
def full_range_source(tmp_path):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe") or not lens_gpu.available():
        pytest.skip("CUDA video preparation dependencies are not installed")
    source = tmp_path / "full_range_hevc.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-n", "-f", "lavfi", "-i",
                    "testsrc2=size=384x216:rate=12", "-f", "lavfi", "-i",
                    "sine=frequency=880:sample_rate=48000", "-t", "1", "-vf",
                    "scale=in_range=tv:out_range=pc", "-c:v", "libx265", "-preset", "ultrafast",
                    "-pix_fmt", "yuvj420p", "-color_range", "pc", "-x265-params",
                    "log-level=error:pools=2:frame-threads=1", "-c:a", "aac", str(source)],
                   check=True, capture_output=True)
    return source


@pytest.mark.parametrize("preset", ["gopro_hero10_wide", "gopro_hero10_superview"])
@pytest.mark.parametrize("hypersmooth", ["unknown", "off", "on", "boost"])
def test_full_range_presets_automatically_use_gpu(full_range_source, tmp_path, preset, hypersmooth):
    original = hashlib.sha256(full_range_source.read_bytes()).hexdigest()
    profile = LensCorrection(True, preset=preset, hypersmooth=hypersmooth)
    output, record = prepare_video(full_range_source, profile, directory=tmp_path / "prepared")
    assert record["backend"] == lens_gpu.BACKEND_VERSION
    assert record["decoder"] == "nvdec_device" and record["encoder"] == "h264_nvenc"
    assert record["frames"] == 12 and record["fps"] == "12"
    assert record["identity"]["color_metadata"] == "h264_full_range_v1"
    assert hashlib.sha256(full_range_source.read_bytes()).hexdigest() == original
    info = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(output)]))
    assert {stream["codec_type"] for stream in info["streams"]} == {"video", "audio"}
    assert next(s for s in info["streams"] if s["codec_type"] == "video")["color_range"] == "pc"
    for index in (0, 5, 11):
        decoded = []
        for video in (full_range_source, output):
            cap = cv2.VideoCapture(str(video))
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            cap.release()
            assert ok
            decoded.append(frame)
        expected = rectify_frame(decoded[0], profile)
        assert np.abs(expected.astype(np.int16) - decoded[1]).mean() < 6


@pytest.mark.parametrize("info,expected", [
    ({"pix_fmt": "yuvj420p"}, True),
    ({"pix_fmt": "yuv420p", "color_range": "pc"}, True),
    ({"pix_fmt": "nv12", "color_range": "tv"}, False),
    ({"pix_fmt": "yuv420p"}, False),
])
def test_input_range_matches_decoder_planes(info, expected):
    assert lens_gpu.is_full_range(info) is expected


def test_device_pipeline_preserves_frames_audio_and_preview(gpu_source, tmp_path, monkeypatch):
    import torch

    original = hashlib.sha256(gpu_source.read_bytes()).hexdigest()
    profile = LensCorrection(True, 112.6, .5)
    output, record = prepare_video(gpu_source, profile, directory=tmp_path / "prepared", backend="cuda")
    assert record["decoder"] == "nvdec_device" and record["backend"] == lens_gpu.BACKEND_VERSION
    assert record["frames"] == 12 and record["fps"] == "12"
    assert hashlib.sha256(gpu_source.read_bytes()).hexdigest() == original
    info = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(output)]))
    assert {stream["codec_type"] for stream in info["streams"]} == {"video", "audio"}
    for index in (0, 5, 11):
        decoded = []
        for video in (gpu_source, output):
            cap = cv2.VideoCapture(str(video))
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            cap.release()
            assert ok
            decoded.append(frame)
        expected = rectify_frame(decoded[0], profile)
        assert np.abs(expected.astype(np.int16) - decoded[1]).mean() < 6

    def unexpected_encode(*args, **kwargs):
        raise AssertionError("A verified repeat must not re-encode")

    monkeypatch.setattr(lens_gpu, "encode", unexpected_encode)
    same, reused = prepare_video(gpu_source, profile, directory=tmp_path / "prepared", backend="cuda")
    assert same == output and reused["reused"]
    torch.cuda.synchronize()


@pytest.mark.parametrize("black", [0, 16])
def test_cuda_kernel_matches_independent_nv12_plane_sampling(black):
    if not lens_gpu.available():
        pytest.skip("CUDA video preparation dependencies are not installed")
    import torch
    import torch.nn.functional as functional
    from src.video.lens_cuda_kernel import CudaRemap

    width, height = 96, 64
    rng = np.random.default_rng(13)
    raw = torch.from_numpy(rng.integers(0, 256, (height * 3 // 2, width), dtype=np.uint8)).cuda()
    yy, xx = np.mgrid[:height, :width].astype(np.float32)
    mx, my = xx * 1.08 - 4.3, yy * .93 + 1.7
    kernel = CudaRemap((mx, my), width, height, black)
    stream = torch.cuda.current_stream()
    actual = kernel(raw, stream).clone()
    y_grid = torch.from_numpy(np.stack((2 * mx / (width - 1) - 1, 2 * my / (height - 1) - 1), -1)).cuda()[None]
    cx = (mx[::2, ::2] + mx[1::2, ::2]) * .25
    cy = (my[::2, ::2] + my[1::2, ::2] - 1) * .25
    uv_grid = torch.from_numpy(np.stack((2 * cx / (width // 2 - 1) - 1, 2 * cy / (height // 2 - 1) - 1), -1)).cuda()[None]
    y = functional.grid_sample(raw[:height].float()[None, None] - black, y_grid, align_corners=True) + black
    uv = raw[height:].reshape(height // 2, width // 2, 2).permute(2, 0, 1).float()[None]
    uv = functional.grid_sample(uv - 128, uv_grid, align_corners=True) + 128
    expected = torch.cat((y[0, 0], uv[0].permute(1, 2, 0).reshape(height // 2, width))).round().clamp(0, 255).to(torch.uint8)
    stream.synchronize()
    assert (actual.to(torch.int16) - expected).abs().max().item() <= 1


def _timeline(pts):
    timeline = lens_gpu._FrameTimeline(Fraction(1, 60000), Fraction(0), Fraction(60000, 1001))
    for value in pts:
        timeline.demuxed(value)
    return timeline


def test_timeline_accepts_joined_chapters_and_decode_order():
    # The second chapter starts 920 ticks (15 ms) late, as in a joined GoPro set.
    shown = [0, 1001, 2002, 3923, 4924, 5925]
    timeline = _timeline([-1001, 0, 2002, 1001, 3923, 5925, 4924])
    assert not timeline.decoded(-1001)
    assert all(timeline.decoded(value) for value in shown)
    assert timeline.count == len(shown)


@pytest.mark.parametrize("decoded", [[0, 2002], [0, 1001, 1001], [0, 1002], [1001, 0]])
def test_timeline_rejects_lost_repeated_changed_or_reordered_frames(decoded):
    timeline = _timeline([0, 1001, 2002])
    with pytest.raises(ValueError, match="NVDEC timestamps changed"):
        for value in decoded:
            timeline.decoded(value)


def test_timeline_rejects_a_real_gap():
    timeline = _timeline([0, 1001, 60000])
    assert timeline.decoded(0) and timeline.decoded(1001)
    with pytest.raises(ValueError, match="drift"):
        timeline.decoded(60000)


def test_device_pipeline_accepts_a_joined_chapter_step(gpu_source, tmp_path):
    joined = tmp_path / "joined.mp4"
    # Repeat the clip to 20 s, then delay the second half by 15 ms. The packets
    # are copied; a shorter clip would fail the separate average-rate check.
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-n", "-stream_loop", "19", "-i", str(gpu_source),
                    "-map", "0:v:0", "-c", "copy",
                    "-bsf:v", "setts=pts=PTS+gte(PTS*TB\\,10)*0.015/TB:dts=DTS",
                    "-video_track_timescale", "60000", str(joined)], check=True, capture_output=True)
    packets = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts",
         "-of", "json", str(joined)]))["packets"]
    pts = sorted(packet["pts"] for packet in packets)
    steps = sorted(after - before for before, after in zip(pts, pts[1:]))
    assert max(steps[:-1]) <= 5010 and 5800 < steps[-1] < 6000
    _, record = prepare_video(joined, LensCorrection(True, 112.6, .5),
                              directory=tmp_path / "prepared", backend="cuda")
    assert record["decoder"] == "nvdec_device" and record["frames"] == len(pts)
