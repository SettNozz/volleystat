"""Render a ball-following 9:16 phone video from a saved analysis.

The camera path is derived only from the saved ball trajectory, so no model
runs here. Camera positions inside ball gaps are framing, never ball data.
"""

from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

from src.video.frame_rate import probe_video

VERSION = "vertical_ball_follow_v1"
OUTPUT_SIZE = (1080, 1920)
# Share of the source height kept in the crop. Two thirds of a 4K frame leaves
# room to follow the ball vertically and needs only a 1.33x upscale.
DEFAULT_ZOOM = 2 / 3
DEFAULT_SMOOTH_SECONDS = 0.35
# The ball may drift this far from the crop centre, as a share of crop size.
MAX_OFFSET = 0.3
BLACK_LEVEL = 12
# Without accurate rounding swscale darkens every frame by about two levels.
SWS_FLAGS = "bicubic+accurate_rnd+full_chroma_int+full_chroma_inp"


def _fill_gaps(values):
    """Interpolate missing samples and hold the first/last known position."""
    known = np.flatnonzero(np.isfinite(values))
    if not len(known):
        raise ValueError("No ball positions in the selected range")
    return np.interp(np.arange(len(values)), known, values[known]), np.isfinite(values)


def smooth_axis(values, fps, seconds, max_offset):
    """Smooth one axis with full lookahead, staying near the observed ball.

    Penalised least squares on camera acceleration. Frames where the ball would
    drift past ``max_offset`` get a larger weight until the path reaches them,
    so fast attacks bend the path gradually instead of clamping it abruptly.
    """
    target, observed = _fill_gaps(np.asarray(values, dtype=float))
    n = len(target)
    if n < 3 or seconds <= 0:
        return target
    second = diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n))
    penalty = (seconds * fps) ** 4 * (second.T @ second)
    # Gap frames weigh the same, so the camera holds still before the first ball
    # and after the last one instead of extrapolating its motion.
    weights = np.ones(n)
    for _ in range(60):
        path = spsolve((penalty + diags(weights)).tocsc(), weights * target)
        outside = observed & (np.abs(path - target) > max_offset)
        if not outside.any():
            break
        weights[outside] *= 1.5
    return path


def black_borders(video_path, width, height, *, duration, samples=3):
    """Per-column valid rows, excluding the black arcs of lens correction."""
    def decode(index):
        command = [_tool("ffmpeg"), "-v", "error", "-noaccurate_seek",
                   "-ss", f"{duration * (index + 0.5) / samples:.3f}", "-i", str(video_path),
                   "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
        return subprocess.run(command, capture_output=True, check=True).stdout

    brightest = np.zeros((height, width), np.uint8)
    with ThreadPoolExecutor(max_workers=samples) as pool:
        for raw in pool.map(decode, range(samples)):
            if len(raw) == width * height:
                np.maximum(brightest, np.frombuffer(raw, np.uint8).reshape(height, width), out=brightest)
    lit = brightest > BLACK_LEVEL
    top = np.where(lit.any(0), lit.argmax(0), 0)
    bottom = np.where(lit.any(0), height - lit[::-1].argmax(0), height)
    # Keep clear of the dim, antialiased edge of the arc.
    return np.where(top > 0, top + 8, 0), np.where(bottom < height, bottom - 8, height)


def plan_camera(balls, fps, width, height, *, top=None, bottom=None,
                zoom=DEFAULT_ZOOM, smooth_seconds=DEFAULT_SMOOTH_SECONDS):
    """Return ``(left, upper, crop_width, crop_height)`` for every ball sample.

    ``balls`` holds ``[x, y]`` or ``None`` per frame in source pixels.
    """
    if not 0 < zoom <= 1:
        raise ValueError("zoom must be in (0, 1]")
    top = np.zeros(width) if top is None else np.asarray(top)
    bottom = np.full(width, height) if bottom is None else np.asarray(bottom)
    aspect = OUTPUT_SIZE[0] / OUTPUT_SIZE[1]
    points = np.array([ball[:2] if ball else (np.nan, np.nan) for ball in balls], dtype=float)

    usable = float(bottom.min() - top.max())
    crop_height = min(zoom * height, width / aspect)
    if 0 < usable < crop_height:
        crop_height = usable
    crop_width = crop_height * aspect

    centre_x = smooth_axis(points[:, 0], fps, smooth_seconds, MAX_OFFSET * crop_width)
    centre_y = smooth_axis(points[:, 1], fps, smooth_seconds, MAX_OFFSET * crop_height)
    left = np.clip(centre_x - crop_width / 2, 0, width - crop_width)
    upper = centre_y - crop_height / 2
    for i, start in enumerate(left):
        columns = slice(int(start), min(width, int(np.ceil(start + crop_width))))
        low, high = top[columns].max(), bottom[columns].min() - crop_height
        upper[i] = np.clip(upper[i], low, max(low, high))
    return left, upper, crop_width, crop_height


def framing_report(balls, left, upper, crop_width, crop_height, fps):
    """Measure how well the planned crop keeps the saved ball in view."""
    known = np.array([ball is not None for ball in balls])
    points = np.array([ball[:2] for ball in balls if ball], dtype=float)
    u = (points[:, 0] - left[known]) / crop_width
    v = (points[:, 1] - upper[known]) / crop_height
    inside = (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
    offset_x, offset_y = np.abs(u - 0.5), np.abs(v - 0.5)
    step = np.hypot(np.diff(left), np.diff(upper)) if len(left) > 1 else np.zeros(1)
    return {
        "frames": len(balls), "ball_frames": int(known.sum()), "ball_inside": int(inside.sum()),
        "offset_x_median": round(float(np.median(offset_x)), 3),
        "offset_x_max": round(float(offset_x.max()), 3),
        "offset_y_median": round(float(np.median(offset_y)), 3),
        "offset_y_max": round(float(offset_y.max()), 3),
        "max_pan_crop_widths_per_second": round(float(step.max()) * fps / crop_width, 2),
    }


def _tool(name):
    return shutil.which(name) or name


def _read_exactly(stream, size):
    data = bytearray()
    while len(data) < size:
        chunk = stream.read(size - len(data))
        if not chunk:
            break
        data += chunk
    return data


def _render(decode, encode, region, left, upper, scale, rows_out, progress):
    """Pipe decoded regions through a subpixel crop into the encoder."""
    import cv2

    x0, y0, region_w, region_h = region
    out_w, out_h = OUTPUT_SIZE
    frame_bytes = region_w * region_h * 3
    written = 0
    with tempfile.TemporaryFile() as decode_log, tempfile.TemporaryFile() as encode_log:
        reader = subprocess.Popen(decode, stdout=subprocess.PIPE, stderr=decode_log)
        writer = subprocess.Popen(encode, stdin=subprocess.PIPE, stderr=encode_log)
        try:
            for crop_x, crop_y in zip(left, upper):
                raw = _read_exactly(reader.stdout, frame_bytes)
                if len(raw) < frame_bytes:
                    break
                image = np.frombuffer(raw, np.uint8).reshape(region_h, region_w, 3)
                # Subpixel crop: whole-pixel steps are visible in slow pans.
                centre = (scale - 1) / 2
                warp = np.array([[scale, 0, centre - (crop_x - x0) * scale],
                                 [0, scale, centre - (crop_y - y0) * scale]])
                writer.stdin.write(cv2.warpAffine(
                    image, warp, (out_w, out_h), flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REPLICATE).tobytes())
                written += 1
                if progress and (written % 30 == 0 or written == rows_out):
                    progress(written, rows_out)
        except OSError:
            pass  # The encoder exited early; its log is reported below.
        finally:
            try:
                writer.stdin.close()
            except OSError:
                pass
            reader.stdout.close()
            reader.wait()
            code = writer.wait()
        if code or written != rows_out:
            logs = []
            for log in (decode_log, encode_log):
                log.seek(0)
                logs.append(log.read().decode("utf-8", "replace")[-1500:].strip())
            raise RuntimeError(f"Rendered {written} of {rows_out} frames. {' '.join(logs)}")


def export_vertical(annotations_path, output_path, *, video_path=None, start=None, end=None,
                    zoom=DEFAULT_ZOOM, smooth_seconds=DEFAULT_SMOOTH_SECONDS, crf=17, progress=None):
    """Render one clip and write ``<output>.json`` with its provenance."""
    annotations_path, output_path = Path(annotations_path), Path(output_path)
    sidecar = output_path.with_suffix(".json")
    for path in (output_path, sidecar):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")
    data = json.loads(annotations_path.read_text(encoding="utf-8"))
    video = Path(video_path or data["original_video_path"])
    info = probe_video(video)
    width, height = info["width"], info["height"]
    if (width, height) != (data["frame_width"], data["frame_height"]):
        raise ValueError("Video size differs from the analysed frame size")
    rate = Fraction(info["r_frame_rate"])
    fps = float(rate)
    if abs(fps - float(data["fps"])) > 0.01:
        raise ValueError(f"Video is {fps:.3f} fps but the analysis is {data['fps']:.3f} fps")

    by_frame = {frame["f"]: frame for frame in data["frames"]}
    total = max(by_frame) + 1
    first = max(0, round((start or 0) * fps))
    last = total if end is None else min(total, round(end * fps))
    if first >= last:
        raise ValueError("The selected range is empty")
    balls = []
    for index in range(first, last):
        frame = by_frame.get(index, {})
        balls.append(None if frame.get("ball_out_of_frame") else frame.get("ball"))

    top, bottom = black_borders(video, width, height, duration=info["duration"])
    left, upper, crop_width, crop_height = plan_camera(
        balls, fps, width, height, top=top, bottom=bottom, zoom=zoom, smooth_seconds=smooth_seconds)

    # Decode only the region the camera visits. Even offsets keep chroma aligned.
    x0, y0 = int(left.min()) // 2 * 2, int(upper.min()) // 2 * 2
    x1 = min(width, int(np.ceil(left.max() + crop_width)) + 2)
    y1 = min(height, int(np.ceil(upper.max() + crop_height)) + 2)
    region = (x0, y0, (x1 - x0) // 2 * 2, (y1 - y0) // 2 * 2)
    out_w, out_h = OUTPUT_SIZE
    frames = last - first
    # Half a frame early, so rounding cannot skip the first requested frame.
    seek_video = ["-ss", f"{(first - 0.5) / fps:.6f}"] if first else []
    seek_audio = ["-ss", f"{first / fps:.6f}"] if first else []

    # Explicit matrix and range: full-range 4K sources shift colour otherwise.
    matrix = info.get("color_space")
    matrix = matrix if matrix in {"bt709", "smpte170m", "bt470bg"} else "bt709"
    decode = [_tool("ffmpeg"), "-v", "error", *seek_video, "-i", str(video), "-map", "0:v:0",
              "-frames:v", str(frames), "-fps_mode", "passthrough", "-vf",
              f"crop={region[2]}:{region[3]}:{x0}:{y0},"
              f"scale=in_color_matrix={matrix}:out_range=pc:flags={SWS_FLAGS},format=bgr24",
              "-f", "rawvideo", "-"]
    encode = [_tool("ffmpeg"), "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "bgr24",
              "-s", f"{out_w}x{out_h}", "-r", str(rate), "-i", "-", *seek_audio, "-i", str(video),
              "-map", "0:v:0", "-map", "1:a:0?", "-t", f"{frames / fps:.6f}",
              "-vf", f"scale=out_color_matrix=bt709:out_range=tv:flags={SWS_FLAGS},format=yuv420p",
              "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-profile:v", "high",
              "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709",
              "-color_trc", "bt709", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart"]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".vertical-", dir=output_path.parent) as temporary:
        staging = Path(temporary) / "video.mp4"
        _render(decode, [*encode, str(staging)], region, left, upper, out_w / crop_width, frames, progress)
        staging.rename(output_path)

    report = {
        "version": VERSION, "annotations_path": str(annotations_path), "video_path": str(video),
        "first_frame": first, "end_frame": last, "fps": str(rate),
        "crop_size": [round(crop_width, 2), round(crop_height, 2)], "output_size": list(OUTPUT_SIZE),
        "zoom": zoom, "smooth_seconds": smooth_seconds, "crf": crf,
        "framing": framing_report(balls, left, upper, crop_width, crop_height, fps),
        "crop_top_left": [[round(float(x), 2), round(float(y), 2)] for x, y in zip(left, upper)],
    }
    sidecar.write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report
