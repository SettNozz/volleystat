# Frame-rate preparation

The production sequence model and dense contact spotter use frame-based windows trained at approximately 30 fps. A 240-frame window spans 8.008 seconds at 29.97 fps but only 4.004 seconds at 59.94 fps. Preparing the cadence before inference restores the expected temporal scale without retraining or changing production weights.

`src/video/frame_rate.py` creates a separate H.264 derivative for inputs above 30 fps. NTSC 59.94 fps selects source frames 0, 2, 4, ... and preserves their timestamps at 30000/1001 fps. Other high rates use FFmpeg's timestamp-based fps filter. Native dimensions, audio and color metadata survive; no optical-flow frames are generated. NVDEC/NVENC handles compatible NVIDIA inputs; libx264 is the CPU path when NVENC is unavailable. Preparation errors are surfaced rather than silently analyzing at the wrong cadence.

`GameAnalyzer.process_video` uses the prepared path for detection, cache identity, rendering and exported viewer playback. The viewer uses that same path after processing. Existing results are not modified. `--native-fps` allows explicit native-rate comparisons. `--fps-cache-dir` or `VOLLEYSTAT_FPS_CACHE_DIR` chooses storage; the default is `data/fps30_videos`.

## Saved-observation replay

```powershell
python scripts/replay_video_fps.py --help
python scripts/replay_video_fps.py `
  --annotations results/viewer/job_1795979196735896800/GX020428_annotations.json `
  --output results/viewer/preloaded_GX020428_fps30_review_20261129_v1 `
  --fps-cache-dir D:/videos_for_analysis_TM/fps30_video_cache
```

This controlled replay samples accepted ball/pose observations, including their observed/reconstructed/off-camera provenance, without rerunning detection, trajectory selection, smoothing or identity inference. Gaps/restarts on dropped frames reset temporal history. Source frame numbers remain in `source_f`; the explicit mapping binds embedding keys to native source bytes. Fresh features, sequence predictions, FSM, spotter events/rallies, contact sides, authors and attack heatmap are computed on the new timeline. Existing roster/substitution decisions are retained and retimed; this is not a new identity/substitution experiment.

Contact-author OSNet crops must already exist; missing crops stop replay. Only temporal network inputs may require new forward passes. Output records source annotation/stat hashes, playback preparation, mapping, cache computations and reused/recomputed stages. Re-encoded pixels have their own SHA256 and are never represented as original raw detector output. Do not export reconstructed/interpolated ball points as detector ground truth.

There is no human event ground truth for GX020428. Changes in predicted event counts are diagnostic, not accuracy metrics. Visual review or independent human labels are required to judge event quality.
