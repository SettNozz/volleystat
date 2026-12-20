# Wide and fisheye video correction

GoPro Wide recordings can curve court lines enough to invalidate a planar court
homography. Straighten the image before court calibration, player projection,
ball detection and identity inference. This is an opt-in source preparation step;
the ordinary uncorrected workflow stays unchanged.

## Viewer

1. Select the original recording on **New analysis** and enable **Straighten Wide / fisheye footage**.
2. Choose **GoPro HERO10 — Wide to Linear** or **GoPro HERO10 — SuperView to Linear**.
   These use bundled camera calibration, with separate reversal of SuperView's
   nonlinear sensor stretch. Choose the recorded HyperSmooth mode: Off, On/High
   or Boost. Unknown starts with the uncropped profile; it cannot recover missing
   camera settings from a YouTube transcode. Match the mode on the preview.
   **Manual fit / other lens** retains the adjustable equidistant model. Its angle
   is a fitting parameter, not a measured factory lens FOV.
   Adjust **Framing**: lower values crop borders; higher values keep more of the source view.
   Higher framing can leave black borders. Court corners may remain outside the image;
   use the court-line handles when needed.
3. Check several preview times. Then align the court and net on the corrected image.
   Changing lens settings discards the old handles. A calibration from raw pixels
   cannot be submitted for the corrected projection.
4. Start **Analyze Video**. Preparation runs first and reports progress. The result
   uses the corrected recording, including player portraits and original-video
   playback with annotation overlays. No detectors run during lens previews or
   video preparation.

**Use automatic settings** turns correction off and closes the manual calibration.
The viewer refuses corrected analysis without a matching manual preview calibration.

The ready profiles use the official-marked HERO10 calibrations in the
[Gyroflow lens database](https://github.com/gyroflow/lens_profiles/tree/f93bef657d34fa5700a9fc68f5db00bbc370d0b2/GoPro),
released under CC0-1.0. `configs/lens_profiles/gopro_hero10.json` records the source
revision and calibrated focal lengths/distortion coefficients. Wide supports
16:9 and 4:3; SuperView supports 16:9 and uses the 4:3 sensor calibration plus
the published [SuperView polynomial](https://github.com/gyroflow/gyroflow/issues/43).
The vectorized inverse is solved independently with Newton iterations. Output
projection is rectilinear; framing can differ from GoPro's in-camera Linear crop.
Gyroflow documents HERO10 SuperView support as experimental, so this is not a
claim of an exact factory inverse for every recording. See its
[GoPro camera notes](https://docs.gyroflow.xyz/app/getting-started/supported-cameras/gopro).

HyperSmooth,
digital zoom and exported video crops can change the effective projection. A static
map cannot undo time-varying stabilization warps or camera motion. Recheck court
alignment across the recording when stabilization settings are unknown.

## GPU preparation

`auto` prefers CUDA correction and NVENC when the optional video package and CUDA
PyTorch are installed. The tested Windows workstation uses torch 2.7.1+cu128 and
PyNvVideoCodec 2.2.4 on an RTX 5070 Ti. Install into the same Python environment
that runs the viewer:

```powershell
python -m pip install -r requirements-lens-gpu.txt
```

The video path uses native NV12 planes and one CUDA bilinear remap kernel. H.264
and HEVC remain in device memory from NVDEC through correction to NVENC. VP9 and
AV1 use FFmpeg NVDEC to preserve container edit lists and show-existing-frame
semantics, with one host-memory bridge before CUDA correction. They still avoid
CPU RGB remapping, RGB conversion and the old raw encoder input pipe. The
compatibility bridge is explicit in provenance as `ffmpeg_nvdec_host_bridge`.

Joined camera chapters may contain a sub-frame timestamp step at the join. The
device path checks decoded frames against the demuxed packet timestamps, so a
lost or reordered frame still fails. Total drift from the constant output rate
may reach 0.1 s or two frames, the same limit as the final duration check.

Both HERO10 presets use this GPU path for every HyperSmooth selection. Supported
8-bit 4:2:0 formats include limited-range `yuv420p`, full-range `yuvj420p`, and
`nv12`. Full-range HEVC uploads therefore use NVDEC/CUDA/NVENC automatically.
Full-range output sets the H.264 VUI range flag through FFmpeg's
[`h264_metadata` filter](https://ffmpeg.org/ffmpeg-bitstream-filters.html#h264_005fmetadata),
preserving black levels and decoded contrast without another encode. Its cache
identity includes `color_metadata: h264_full_range_v1`; older artifacts remain
intact. Single-frame court previews still use the shared OpenCV projection.

GPU output uses H.264 P6/CQ16. Audio is copied or converted after encoding, with
frame count, duration and hashes verified before publishing the output. Jobs
show the backend and measured fps during correction. Unsupported inputs or a
missing optional GPU dependency use the existing CPU workflow in `auto` mode;
`--backend cuda` requires the GPU path, and `--backend cpu` selects OpenCV.
No detector, pose, re-identification or training stage runs during preparation.

The fixed transform requires no CUDA graph capture, model changes or reduced
video resolution. Pixel interpolation differs from the old RGB remap; backend
and runtime are versioned in the prepared-video key. Model caches therefore
continue to follow the actual bytes of the corrected recording.

## CLI preparation

FFmpeg and ffprobe must be on PATH. The project Python environment supplies OpenCV.
Use `configs/lens_correction_hero10_wide.example.json` or
`configs/lens_correction_hero10_superview.example.json` for a ready camera profile:

```json
{
  "enabled": true,
  "preset": "gopro_hero10_wide",
  "hypersmooth": "off",
  "balance": 0.5
}
```

For another camera or a cropped export, copy the manual
`configs/lens_correction_wide.example.json` and tune:

```json
{
  "enabled": true,
  "horizontal_fov_deg": 130.0,
  "balance": 0.5
}
```

Preview one frame without encoding the complete video:

```powershell
python scripts/rectify_video.py --help
python scripts/rectify_video.py --video "C:/path/gopro.mp4" `
  --profile configs/lens_correction_wide.example.json `
  --preview wide_preview_v1.png --seconds 10
```

Prepare the complete video after checking the preview:

```powershell
python scripts/rectify_video.py --video "C:/path/gopro.mp4" `
  --profile configs/lens_correction_hero10_wide.example.json --backend auto
```

The command prints the corrected video path and provenance. Calibrate **that file**
using the existing [CLI calibration workflow](usage.md#cli-calibration), then pass
it to `analyze_video.py --video`. Do not pass a calibration or identity seed drawn
on the distorted source. CLI preparation does not run analysis or rewrite labels.

## Files, timing and cache

Corrected recordings live in `data/rectified_videos/<key>/<source-stem>.mp4`.
The sibling `lens_correction.json` records the original path and SHA256, correction
parameters, OpenCV version, output SHA256, encoder, backend, decoder, frame count
and coordinate space. Camera presets also pin the calibration-data checksum.
Viewer jobs also save `video_preprocessing.json` beside their result JSON files.
Keep the corrected recording while results reference it: overlays are calibrated
to that file and will not align with playback of the distorted original.

The output retains native image dimensions and a constant frame rate. Preparation
checks decoded frame count and duration, and refuses disagreement in reported frame
rates or duration rather than silently accepting truncated decodes. Use CFR sources;
these checks do not prove that every source timestamp is evenly spaced. Audio is copied for compatible
MP4 codecs, otherwise encoded to AAC. Image correction requires resampling and a
new encode: H.264 NVENC at CQ 16 when available, otherwise libx264 at CRF 16.
`--encoder libx264` or `--encoder h264_nvenc` selects one explicitly.

Identical source bytes/settings reuse a verified corrected file. A changed profile
creates a separate artifact; a changed/incomplete existing output is refused.
Auto mode also reuses valid v1 manual preparations instead of encoding another
complete video after the GPU upgrade. Existing prepared recordings are not overwritten.
Model-output caching uses the bytes of the corrected video. Detections from the raw
video never become detections of rectified pixels. Changing this implementation's
pixel transform or encoder policy requires a new preparation version.

Measurements and validation details: [preparation performance](lens_preparation_performance.md).

## Local source check: en9RD3w5Kw8, 2026-11-27

The downloaded 25:00–48:00 excerpt was checked at clip times 10, 600 and 1200 s.
Fitting the known straight front orange baseline gave model angles 112.6264,
112.6260 and 112.6462 degrees. Trimmed line residual fell from 51.98–55.76 pixels
to 0.48–0.54 pixels in the fit projection. This checks that line's curvature;
it is not a full intrinsic calibration or an analytics accuracy measurement.

The source-specific manual profile uses `horizontal_fov_deg: 112.6`, `balance: 0.5`.
It does not replace the generic starting profile. Source video and human labels
remain unchanged; models have not been retrained or evaluated on corrected frames.
