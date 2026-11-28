# Lens preparation performance

Measured on 2026-11-27: Windows, RTX 5070 Ti 16 GB, driver 621.14,
torch 2.7.1+cu128, PyNvVideoCodec 2.2.4, OpenCV 4.11.0, FFmpeg 7.1.1.
Only video preparation ran; no detectors or other model inference were rerun.

## Controlled excerpt

A 10-second excerpt from `en9RD3w5Kw8` retained the VP9 packets, negative
keyframe preroll, 3840x2160 dimensions, 60000/1001 fps and audio. CPU and GPU
preparations ran sequentially on the same source and the same manual projection
(`horizontal_fov_deg: 112.6`, `balance: 0.5`). Both exported all 600 visible frames.

| Preparation | Full wall time | Last cumulative frame rate |
|---|---:|---:|
| OpenCV RGB remap + FFmpeg NVENC (previous path) | 41.52 s | 16.58 fps |
| NVDEC bridge + CUDA NV12 remap + NVENC | 18.81 s | 57.28 fps |

Wall time includes dependency initialization, hashing, decoder/encoder startup,
audio muxing and validation. The 10-second sample is 2.21x faster end to end;
its frame-processing phase reached 3.46x the old rate. These are preparation
measurements, not a prediction of full analytics runtime or a measured complete
23-minute GPU export.

A matching 10-second H.264 fixture tested the device-only path with the ready
HERO10 Wide/HyperSmooth On profile: 600 frames, 14.85 s total wall time,
80.43 fps at the last cumulative progress report. Its profile and input codec
differ from the VP9 control, so it is a capability check rather than another
CPU/GPU speed ratio.

## Why this path changed

The old path already used NVENC when available, but decoded and remapped RGB
through OpenCV, then sent approximately 25 MB of raw RGB per 4K frame into a
second process for conversion/encoding. Merely changing the encoder or using a
GPU tensor sampler retained much of that overhead.

The new path uses native NV12, a single CUDA remap kernel and direct device
input to NVENC. H.264/HEVC use PyNvVideoCodec NVDEC/DLPack and remain on the GPU.
The tested VP9 MP4 contains negative preroll and show-existing frames; its native
decoder timestamps did not reproduce the visible timeline. FFmpeg handles those
presentation semantics before a pinned host-memory bridge to the CUDA remap.
AV1 uses this conservative bridge as well. The bridge and backend are recorded
in provenance, rather than claiming a device-only path for every codec.

The NV12 kernel samples luma and chroma separately, accounts for row pitch,
and uses limited/full-range black. GPU interpolation changes pixels slightly
from the old OpenCV RGB map. Backend/runtime versions and the camera-calibration
checksum are therefore included in artifact identity. Existing model-output
caches remain bound to their actual corrected video bytes.

## Validation

- GPU tests compare the CUDA kernel with an independent tensor plane sampler,
  including border pixels and both black levels.
- A B-frame H.264 fixture verifies frame order, preview agreement, audio,
  source preservation and reuse without encoding.
- The real 4K VP9 and H.264 excerpts retain 600 visible frames and audio.
  Sequential first/middle/last comparisons check the prepared video against
  the exact CPU preview projection, including the original's preroll handling.
  Mean absolute RGB error was 0.46-0.67 on the 0-255 scale; 95% of channel
  differences were at most 2-3 levels in the sampled frames.
- Camera tests cover calibrated straight-line projection, all HyperSmooth
  variants, SuperView inversion/monotonicity, shape validation and profile binding.

Valid v1 manual preparations are reused by auto mode. No full local recording,
human annotation, dataset, checkpoint or existing prepared result was replaced.

## Full-range HERO10 preset regression (2026-11-28)

The uploaded `27_11_26_TM_friday_training_00-02-25_to_00-19-45.mp4` is
3840x2160 HEVC, 30000/1001 fps, 8-bit full-range `yuvj420p`. The old format
allowlist omitted `yuvj420p`, incorrectly selecting OpenCV despite working CUDA
dependencies. Both presets now accept this NV12-compatible input. Full-range
H.264 VUI signaling is explicit during the final stream-copy mux and is bound
to `color_metadata: h264_full_range_v1` in the prepared-video identity.

Sequential CPU/GPU comparisons used a five-second packet-copy excerpt, retaining
negative HEVC preroll and AAC audio. Each path exported all 150 visible frames
at 30000/1001 fps. Both profiles used HyperSmooth `unknown` and balance 0.5.

| Preset | CPU remap + NVENC wall time | Auto CUDA + NVENC wall time | Last GPU processing rate |
|---|---:|---:|---:|
| HERO10 Wide | 13.64 s | 8.41 s | 83.33 fps |
| HERO10 SuperView | 12.25 s | 6.22 s | 84.67 fps |

Measured end-to-end speedups are 1.62x and 1.97x on this short excerpt. Startup,
hashing, muxing and verification remain part of wall time; the Wide GPU run also
initializes CUDA before the subsequent SuperView run. These measurements do not
establish a speed ratio for a complete recording or the analytics pipeline.

First/middle/last GPU frames differ from the CPU preview projection by mean
0.64-1.10 BGR levels on the 0-255 scale; 95th-percentile errors are 2-4 levels.
Source hashes are unchanged. Native NVDEC, CUDA remapping and NVENC are recorded
for both automatic preparations. Integration tests additionally cover both
presets with all four HyperSmooth selections on full-range HEVC, checking frame
order/count, audio, range signaling, preview agreement and source preservation.

Reproduction script, prepared excerpts and the complete verification record:
`D:/videos_for_analysis_TM/lens_gpu_profiles_20261128_v1/`.
The original full recording and its existing CPU-prepared result were preserved.
