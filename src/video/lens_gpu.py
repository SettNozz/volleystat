"""CUDA NV12 correction with NVDEC and NVENC; no model inference."""

from contextlib import closing
from fractions import Fraction
import heapq
import subprocess
import time

BACKEND_VERSION = "cuda_nv12_v2"


def is_full_range(info):
    """Recognize FFmpeg's full-range flag and its legacy planar pixel format."""
    return info.get("color_range") == "pc" or info.get("pix_fmt") == "yuvj420p"


def available():
    """Keep the optional GPU video dependencies out of CPU-only workflows."""
    try:
        import torch
        import PyNvVideoCodec as nvc
        from src.video.lens_cuda_kernel import nvrtc_path
        if torch.cuda.is_available() and nvrtc_path():
            return {"torch": torch.__version__, "pynvvideocodec": nvc.__version__}
    except (ImportError, OSError, RuntimeError):
        pass
    return None


def _read_frame(stream, view):
    offset = 0
    while offset < len(view):
        amount = stream.readinto(view[offset:])
        if not amount:
            if offset:
                raise ValueError("GPU decoder returned a truncated NV12 frame")
            return False
        offset += amount
    return True


def _pipe_frames(source, width, height, stream, run_options, errors):
    """FFmpeg handles VP9 show-existing frames and container edit lists correctly.

    Frames cross host memory once on this compatibility path. CUDA remapping and
    NVENC still avoid the old CPU RGB conversion and raw encoder input pipe.
    """
    import torch

    command = ["ffmpeg", "-hide_banner", "-nostdin", "-v", "error",
               "-hwaccel", "cuda", "-hwaccel_output_format", "cuda", "-i", str(source),
               "-map", "0:v:0", "-vf", "hwdownload,format=nv12", "-an", "-sn", "-dn",
               "-fps_mode", "passthrough", "-pix_fmt", "nv12", "-f", "rawvideo", "pipe:1"]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors, **run_options)
    buffer = torch.empty((height * 3 // 2, width), dtype=torch.uint8, pin_memory=True)
    view = memoryview(buffer.numpy()).cast("B")
    try:
        while _read_frame(process.stdout, view):
            frame = buffer.to("cuda", non_blocking=True)
            yield frame
            # The pinned buffer may only be filled again after its upload completes.
            stream.synchronize()
        if process.wait() != 0:
            errors.seek(0)
            raise ValueError("NVDEC failed: " + errors.read().decode(errors="replace")[-2000:])
    finally:
        process.stdout.close()
        if process.poll() is None:
            process.kill()
            process.wait()


class _FrameTimeline:
    """Check decoded frames against the container's own timestamps.

    Joined camera chapters can leave a sub-frame step in an otherwise constant
    timeline. That is a property of the file, not a decoder fault, so ordering
    is checked against the demuxed packets. Drift from the constant-rate output
    is bounded separately, by the limit used for the final duration check.
    """

    def __init__(self, timebase, start, fps):
        self.timebase, self.start, self.fps = timebase, start, fps
        self.limit = max(.1, 2 / float(fps))
        self.pending = []
        self.count = 0

    def _seconds(self, pts):
        return pts * self.timebase - self.start

    def demuxed(self, pts):
        if self._seconds(pts) >= 0:
            heapq.heappush(self.pending, pts)

    def decoded(self, pts):
        """Return whether a frame is visible; reject lost or reordered frames."""
        seconds = self._seconds(pts)
        if seconds < 0:
            return False
        if not self.pending or heapq.heappop(self.pending) != pts:
            raise ValueError("NVDEC timestamps changed; use --backend cpu for this source")
        if abs(float(seconds - self.count / self.fps)) > self.limit:
            raise ValueError("Video timestamps drift from a constant frame rate; normalize timing first")
        self.count += 1
        return True


def _device_frames(source, info, fps, stream):
    """Keep native GoPro H.264/HEVC frames on the CUDA device throughout."""
    import torch
    import PyNvVideoCodec as nvc

    demuxer = nvc.CreateDemuxer(filename=str(source))
    decoder = nvc.CreateDecoder(gpuid=0, codec=demuxer.GetNvCodecId(),
                               cudastream=stream.cuda_stream, usedevicememory=True)
    timebase = Fraction(demuxer.GetTimebaseNum(), demuxer.GetTimebaseDen())
    start = Fraction(str(info.get("start_time", "0")))
    timeline = _FrameTimeline(timebase, start, fps)

    def visible(frames):
        for frame in frames:
            if timeline.decoded(frame.getPTS()):
                yield torch.from_dlpack(frame)

    try:
        for packet in demuxer:
            # An empty flush packet carries no frame.
            if packet.bsl:
                timeline.demuxed(packet.pts)
            yield from visible(decoder.Decode(packet))
        yield from visible(decoder.Decode(nvc.PacketData()))
    finally:
        stream.synchronize()


def encode(source, destination, info, fps, maps, *, total, progress, run_options, errors):
    """Write a CFR H.264 elementary stream and return actual decoded frame count."""
    import torch
    import PyNvVideoCodec as nvc
    from src.video.lens_cuda_kernel import CudaRemap

    width, height = info["width"], info["height"]
    stream = torch.cuda.current_stream()
    black = 0 if is_full_range(info) else 16
    remap = CudaRemap(maps, width, height, black)
    encoder = nvc.CreateEncoder(width, height, "NV12", False, codec="h264", preset="P6",
                               rc="vbr", cq=16, bitrate=0, fps=str(fps), bf=0,
                               cudastream=stream.cuda_stream)
    direct = info["codec_name"] in {"h264", "hevc"}
    decoder_name = "nvdec_device" if direct else "ffmpeg_nvdec_host_bridge"
    frames = (_device_frames(source, info, fps, stream) if direct else
              _pipe_frames(source, width, height, stream, run_options, errors))
    count = 0
    started = published = time.monotonic()
    try:
        with destination.open("xb") as encoded, closing(frames):
            for raw in frames:
                if raw.dtype != torch.uint8 or tuple(raw.shape) != (height * 3 // 2, width):
                    raise ValueError("GPU correction requires an 8-bit NV12 source")
                output = remap(raw, stream)
                stream.synchronize()
                for packet in encoder.Encode(output):
                    encoded.write(packet["data"])
                count += 1
                now = time.monotonic()
                if progress and now - published >= .5:
                    rate = count / max(now - started, .001)
                    percent = min(99, count * 100 / max(total, count))
                    progress({"stage": "lens_correction", "backend": BACKEND_VERSION,
                              "decoder": decoder_name, "progress": percent, "video_percent": percent,
                              "frame_current": count, "frame_total": total, "processing_fps": rate,
                              "eta_sec": max(0, total - count) / rate,
                              "message": "Straightening footage on GPU (CUDA + NVENC)..."})
                    published = now
            for packet in encoder.EndEncode():
                encoded.write(packet["data"])
    finally:
        stream.synchronize()
    return count, decoder_name
