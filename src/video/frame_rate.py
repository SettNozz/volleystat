"""Prepare a separate model-cadence video before native-frame analysis."""

from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

MODEL_FPS = Fraction(30000, 1001)
VERSION = "analysis_fps30_v1"
DEFAULT_DIRECTORY = Path(__file__).resolve().parents[2] / "data/fps30_videos"


def _sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def probe_video(path):
    result = subprocess.run([shutil.which("ffprobe") or "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,pix_fmt,width,height,r_frame_rate,avg_frame_rate,nb_frames,color_range,color_space,color_transfer,color_primaries:format=duration",
        "-of", "json", str(path)], capture_output=True, text=True, check=True)
    data = json.loads(result.stdout)
    stream = data["streams"][0]
    stream["duration"] = float(data.get("format", {}).get("duration") or 0)
    return stream


def needs_normalization(fps):
    return float(fps) > 30.01


def fps_filter(source_fps):
    """NTSC 60 -> NTSC 30 keeps exact even source frames and their elapsed time."""
    rate = Fraction(source_fps)
    if abs(float(rate / MODEL_FPS)-2) < 1e-4:
        return "select=not(mod(n\\,2)),setpts=N/(30000/1001*TB)", 2
    return "fps=30000/1001:round=near", None


def prepare_video_fps(source, *, directory=None, progress=None, encoder="auto"):
    """Cap high-rate input at model cadence, preserving spatial coordinates.

    The cached derivative has its own bytes and inference-cache identity.
    Existing native-video detections are never relabelled as its raw inference.
    """
    source = Path(source).resolve()
    info = probe_video(source)
    rate = Fraction(info["r_frame_rate"])
    if not needs_normalization(rate):
        return source, {}
    if progress:
        progress({"phase":"preparing_fps", "progress":0, "message":"Preparing 29.97 fps video..."})
    source_sha = _sha(source)
    video_filter, stride = fps_filter(rate)
    if encoder == "auto":
        encoders = subprocess.run([shutil.which("ffmpeg") or "ffmpeg", "-hide_banner", "-encoders"],
            capture_output=True, text=True, check=True).stdout
        try:
            import torch
            cuda = torch.cuda.is_available()
        except ImportError:
            cuda = False
        encoder = "h264_nvenc" if cuda and "h264_nvenc" in encoders else "libx264"
    identity = {"version":VERSION,"source_sha256":source_sha,"fps":"30000/1001", "encoder":encoder,
                "filter":video_filter,"cq":18}
    cache_root = Path(directory or os.environ.get("VOLLEYSTAT_FPS_CACHE_DIR") or DEFAULT_DIRECTORY).resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    target = cache_root / hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:20]

    def cached():
        metadata = target / "frame_rate_preprocessing.json"
        video = target / (source.stem + ".mp4")
        if not metadata.is_file() or not video.is_file():
            return None
        data = json.loads(metadata.read_text(encoding="utf-8"))
        if data.get("identity") != identity or video.stat().st_size != data.get("output_bytes"):
            raise ValueError("FPS preparation cache differs from its recorded identity")
        return video, {**data,"reused":True}

    hit = cached()
    if hit:
        return hit
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=".fps30-",dir=str(cache_root)) as temporary:
        staging = Path(temporary).resolve()
        assert staging.is_relative_to(cache_root)
        video = staging / (source.stem + ".mp4")
        gpu_decode = (encoder == "h264_nvenc" and info["codec_name"] in {"h264","hevc","vp9","av1"}
                      and info["pix_fmt"] in {"yuv420p","yuvj420p","nv12"})
        command = [shutil.which("ffmpeg") or "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostats", "-n"]
        if gpu_decode:
            command += ["-hwaccel","cuda","-hwaccel_output_format","cuda"]
        command += ["-i",str(source),"-map","0:v:0","-map","0:a?","-vf",video_filter,
                    "-fps_mode","cfr","-r","30000/1001","-c:v",encoder]
        if encoder == "h264_nvenc":
            command += ["-preset","p4","-rc","vbr","-cq","18","-b:v","0"]
        else:
            command += ["-preset","fast","-crf","18","-pix_fmt","yuv420p"]
        for key, flag in (("color_range","-color_range"),("color_space","-colorspace"),
                          ("color_transfer","-color_trc"),("color_primaries","-color_primaries")):
            if info.get(key) and info[key] != "unknown":
                command += [flag,info[key]]
        command += ["-c:a","copy","-movflags","+faststart","-progress","pipe:1",str(video)]
        error_path = staging / "ffmpeg_stderr.log"
        with error_path.open("w",encoding="utf-8") as errors:
            process = subprocess.Popen(command,stdout=subprocess.PIPE,stderr=errors,text=True)
            for line in process.stdout:
                if progress and line.startswith("out_time_us="):
                    value = line.strip().split("=",1)[1]
                    if value.isdigit():
                        fraction = min(1.,int(value)/1e6/max(info["duration"],.001))
                        progress({"phase":"preparing_fps","progress":round(fraction*3,2),
                            "video_percent":round(100*fraction,1),"message":f"Preparing 29.97 fps video ({100*fraction:.1f}%)..."})
            code = process.wait()
        if code:
            raise RuntimeError("FPS preparation failed: "+error_path.read_text(encoding="utf-8")[-2000:])
        output = probe_video(video)
        if abs(float(Fraction(output["r_frame_rate"]))-float(MODEL_FPS)) > .001:
            raise ValueError("Prepared video has the wrong frame rate")
        if (output["width"],output["height"]) != (info["width"],info["height"]):
            raise ValueError("FPS preparation changed video dimensions")
        metadata = {"identity":identity,"source_video_path":str(source),"source_sha256":source_sha,
            "source_fps":str(rate),"fps":"30000/1001","source_frame_stride":stride,
            "frames":int(output.get("nb_frames") or 0),"frame_width":output["width"],"frame_height":output["height"],
            "output_sha256":_sha(video),"output_bytes":video.stat().st_size,
            "output_video_path":str(target/video.name),"backend":"nvdec_nvenc" if gpu_decode else encoder,
            "spatial_coordinates_unchanged":True,"reused":False,"wall_seconds":round(time.monotonic()-started,2)}
        (staging/"frame_rate_preprocessing.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
        try:
            os.rename(staging,target)
        except OSError:
            hit = cached()
            if hit:
                return hit
            raise
    return target / (source.stem+".mp4"), metadata
