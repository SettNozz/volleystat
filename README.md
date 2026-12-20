# Volleystat

**Offline volleyball analytics for fixed-camera video, with the CourtSense viewer.**

Volleystat turns match recordings into ball trajectories, tracked player poses, contact events, rallies and reviewable statistics. Its goal is to make games easier to explore: find a rally, follow a set into an attack, or inspect one player's contacts without scrubbing through an entire recording.

Analysis runs locally and prioritizes accuracy over real-time speed. The pipeline targets 4K footage from a stationary camera; CourtSense is its browser-based review interface.

![CourtSense viewer showing ball trajectory, player poses, court calibration and event filters](docs/images/courtsense-viewer.png)

*CourtSense during match review. Faces blurred for privacy.*

[Getting started](#getting-started) · [Components](#components) · [Documentation](#documentation)

## What you can do

- **Follow the ball.** Detect candidates, select the active match ball, remove static false positives and smooth its trajectory. Optional gap reconstruction preserves the distinction between observed and estimated positions.
- **Review players and contacts.** Track 17-keypoint poses and a stable team roster through jumps, brief occlusion and confirmed detector-ID handoffs. Three independent strong gallery/motion matches keep a confirmed handoff stable after its recent motion anchor expires. Off-camera players remain absent; visible counts can be below six. Weak net-side priors need corroborated identity evidence before they can claim an absent player's ID. Anatomically matching detector fragments become one player; large half-body observations can recover missing joints from a cached YOLO crop. A perspective-aware size check rejects tiny full-body floor hallucinations before court membership. Roster membership is resolved before player limits and final statistics; court sides can change between sets. Select a player to highlight their skeleton and seek to their contacts. See [team membership](docs/player_team_membership.md) and [pose filtering](docs/player_pose_filtering.md) for behavior and limits.
- **Navigate rallies.** Events start enabled in a compact card at the video's upper left, including saved player substitutions. Team lineup, Set analysis and Player highlights share one wide panel with separate buttons. Attack origins live in Visual Stats. The transparent video gear contains overlays, calibration and sync; other overlays start off.
- **Explore match statistics.** View serve, reception and attack maps, contact logs, team summaries and per-player attack/reception outcomes where evidence is available.
- **Inspect the evidence.** Open statistics evidence from the link below the player table to review counted contacts, matched rallies, source conflicts and point winners. Statistics show plain numeric values without an evidence-coverage column. Author confirmation and derived outcomes remain separate. Excel includes the same reviewed totals and evidence.
- **Calibrate and correct.** Preview a source frame, edit court and net geometry, and save contact-author corrections separately from model predictions.
- **Reuse analysis.** Open saved results from the library, replay processing from cached model outputs and export JSON or an annotated video.

## Components

| Component | Role |
|---|---|
| **Analysis pipeline** — `analyze_video.py`, `src/pipeline/` | Orchestrates detection, tracking, offline passes and result export. |
| **Ball and player vision** — `src/detection/`, `src/tracking/` | YOLO ball detection; YOLO11m-pose + ByteTrack; trajectory selection, smoothing and optional reconstruction. |
| **Court and net geometry** | Perspective calibration and net references for court filtering, side assignment and overlays; manual editing and automatic detection paths. |
| **Events and game logic** — `action_recognition/rally_spotting/`, `src/tracking/` | Rally/contact FSM, optional dense contact spotter, contact-side proposals and player-contact attribution. A separate sequence model supplies a four-class event overlay. |
| **Player identity** | Frozen OSNet appearance features find the six near-side players of every rally. Lineup differences between rallies give substitutions; when teams switch sides, the team nearer the camera gets new IDs. Ambiguous identities stay unknown. |
| **CourtSense viewer** — `viewer.py`, `viewer/`, `src/viewer_app/` | Local Flask app for uploads, calibration, video overlays, charts, match tables, player statistics and saved-result browsing. |
| **Annotation and research tools** — `action_recognition/annotator/`, `scripts/` | Human review, dataset export, model training and evaluation, kept separate from ordinary analysis. |
| **Cache and model registry** — `src/models/`, `configs/model_registry.json` | Reuse compatible inference outputs and record model versions/checksums in each result. |

```text
Video + court calibration
  → prepare high-frame-rate video at 29.97 fps
  → ball detection and player poses
  → court filtering, roster identity and stable team membership
  → player limits, trajectory cleanup and final game logic
  → events and contact attribution
  → JSON results → CourtSense viewer / optional video export
```

## Getting started

Video analysis now prepares inputs above 30 fps at 30000/1001 fps before detection and temporal processing. NTSC 59.94 fps keeps every second frame, retaining elapsed time, native dimensions and audio. Preparation uses NVDEC/NVENC on compatible NVIDIA inputs; CPU encoding is the fallback. Files already at 30 fps or below are unchanged. Prepared videos are cached separately; set `VOLLEYSTAT_FPS_CACHE_DIR` or `--fps-cache-dir` to choose another drive. `--native-fps` retains the original cadence for controlled comparisons.

For a previously analyzed 59.94 fps video, reuse final ball/pose observations with `python scripts/replay_video_fps.py --annotations <stem>_annotations.json --output <fresh-directory> --fps-cache-dir D:/videos_for_analysis_TM/fps30_video_cache`. This writes a separate 29.97 fps playback video and result, recomputes temporal features/FSM/events, and maps OSNet lookups back to original frame keys. It requires the original source, complete observations, court calibration, retained roster anchors and unchanged detector/sequence weights. Source labels/results stay untouched. Re-encoded playback bytes never receive fabricated raw detection-cache entries. See [frame-rate preparation](docs/frame_rate_preparation.md).

For Reels, Shorts or TikTok, choose a rally under the video in the viewer and click **Export 9:16**. The clip includes 2 s before the serve and 2 s after the end of the rally, and is kept in `vertical/` next to the analysis. For any other time range, run `python scripts/export_vertical_video.py <stem>_annotations.json [--start 3 --end 12]`. It renders a 1080x1920 clip whose crop follows the saved ball trajectory, without model inference. `--zoom` sets how much of the frame height is kept and `--smooth` how calmly the camera moves. The output is `<stem>_vertical.mp4` plus a JSON with the camera path; existing files are never overwritten.

### 1. Prepare the environment

Use Python 3.11. An NVIDIA GPU is recommended for 4K analysis; the reference workstation uses an RTX 5070 Ti 16 GB and 32 GB RAM. The commands below use PowerShell from the repository root and the tested PyTorch 2.7.1 / CUDA 12.8 build.

```powershell
py -3.11 -m venv volley_env_311
./volley_env_311/Scripts/Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install flask flask-cors pyarrow
```

**Model assets are separate from the source checkout.** Local weights, videos, caches and results are gitignored. Provision the weights listed in [the model configuration](configs/model_registry.json); a running local MLflow registry can supply registered models, otherwise configured local fallbacks are used. The pinned player-identity bundle has an installer:

```powershell
python scripts/models/install_player_reid.py
```

New uploads use the promoted new-hall round 1 ball detector, sequence classifier
and contact spotter through the `production` registry aliases. Persistent local
weights live in `models/new_hall_20261128_v1`; the temporary D: training workspace
is not required for inference. Offline cache selection respects the configured
weight pins, and each upload resolves the current contact spotter again.
Previous models remain available for rollback. See [deployment and measured
limits](docs/new_hall_adaptation_round1.md#production-promotion).

See [model setup](docs/usage.md#model-assets) for checks and optional stages. Once assets are installed, routine analysis runs locally without runtime model downloads.

### 2. Start CourtSense

```powershell
python viewer.py
```

On Windows, install the **CourtSense** desktop shortcut with
`powershell -NoProfile -ExecutionPolicy Bypass -File scripts/install_viewer_shortcut.ps1`.
Each click restarts this checkout's viewer on port 5050 with the current code,
then opens the library. Active analysis in that viewer is interrupted.
Other ports and unrelated applications are left running.
The launcher also works directly: `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/start_viewer.ps1`.

Open [localhost:5050](http://localhost:5050). Choose **Upload**, provide a local video path or drop a file. The court and net preview opens automatically after upload, reuse of an existing copy, or leaving the path field. Adjust geometry for the camera and start analysis. Dropped files are copied into local `data/uploads/`; **Preview and edit court & net** can reopen the preview.

For GoPro footage, enable **Straighten Wide / fisheye footage**, choose the ready **HERO10 Wide** or **SuperView** profile and match HyperSmooth before aligning the court. Other cameras retain **Manual fit**. Preparation automatically uses CUDA remapping and NVENC when the optional `requirements-lens-gpu.txt` dependency is installed with CUDA PyTorch, including full-range 8-bit HEVC (`yuvj420p`) for both presets and all HyperSmooth selections. The corrected video supplies calibration, detections and playback; originals remain intact. See [lens correction](docs/lens_correction.md) for settings, CLI preparation and stabilization limits.

Saved analyses appear in the [results library](http://localhost:5050/library). The shared top menu offers **Video Analysis**, **Visual Stats** and **Player statistics**. Beside the video, one wide panel switches between **Team lineup**, **Set analysis** and **Player highlights** using its own buttons; Team lineup opens by default. **Events** starts enabled on every page load and appears at half its former size in the video's upper-left corner. Saved substitutions appear there too, with incoming/outgoing players retained for four seconds after the recorded change window even when another contact appears. **Attack origins** is in Visual Stats. **Edit players** adds names, jersey numbers, positions and photo choices; these browser-local profiles carry into highlights and statistics. Photo controls appear only inside the editor. Highlights share the main video and overlays, with a selected-player portrait, player/type filters, adjustable contact windows and sequential playback. **Set analysis** fills the panel height. Press **Space** outside interactive controls and dialogs to play or pause.

Highlights and player statistics count repeated model proposals as one moment only when they share observed contact evidence; source events and human reviews remain intact. Contact authors use the automatic roster with identity-pass gallery views; former proximity/roster rules are review flags. Selecting a set focuses its saved setter. See [contact validation](docs/contact_moments_and_authors_20261113.md) and the [method comparison](docs/contact_author_method_comparison_20261114.md).

Rename either team directly on the scoreboard. The name updates filters, set paths, event cards, charts, player statistics and point-review labels immediately, and stays saved for that result in this browser. Shared select styling keeps the same keyboard controls and form values across the viewer, library, upload and review pages.

### 3. Or analyze from the CLI

Calibrate each fixed camera placement, then normalize the calibration into the pipeline's corner order:

```powershell
python scripts/interactive_court_calibration.py --input "C:/path/game.webm" --output court_calibration_raw.json
python scripts/normalize_calibration.py --input court_calibration_raw.json --output court_calibration_game.json

python analyze_video.py `
  --video "C:/path/game.webm" `
  --calibration court_calibration_game.json `
  --output results/game_v1
```

Use a fresh output directory for each run. Review court and net alignment before relying on derived statistics. The [usage guide](docs/usage.md) covers contact spotting, match configuration, cache-only replay and video export; `python analyze_video.py --help` lists supported options.

For missed ball detections during clear airborne motion, **Ball gap reconstruction → Supported flights** enables an optional quadratic fit across gaps up to 0.6 seconds. The CLI equivalent is `--ball-reconstruction flight-aware`. Reconstruction stays off by default; off-camera periods remain missing. See [new-hall review and adaptation](docs/new_hall_adaptation.md) for annotation tools, provenance and validation requirements.

Multi-recording human review uses `scripts/evaluation/prepare_annotation_collection.py` and `python -m action_recognition.annotator.annotation_collection --collection <collection.json>`. Set copies can use GPU encoding or a frame-verified stream copy. The full-video annotator also accepts a `videos` manifest, preserves original source groups across set cuts, remembers playback position and records explicit human review completion. See [collection preparation](docs/new_hall_adaptation.md#multi-recording-preparation).

## Results

For `game.webm` analyzed into `results/game_v1/`:

| File | Contents |
|---|---|
| `game_stats.json` | Rallies, events, aggregate analytics and model/cache provenance. |
| `game_annotations.json` | Frame-level ball positions, player poses, identities, geometry and event data for the viewer. |
| `game_analyzed.mp4` | Annotated video, produced only with `--render-video`. |

Default output is JSON plus interactive overlays on the original video. Keep the original recording accessible to the viewer.

## Current scope and limits

- **Camera setup matters.** Calibration is required per placement. Current geometry is 2D image/court geometry; displayed attack height is an approximation, not a measured 3D trajectory.
- **Predictions need review.** With automatic rosters, held-out contact-author exact-person recall is about 75% on ten development videos (36–92% per video); it is not an untouched test. Unknown players and unresolved outcomes remain explicit.
- **Event paths differ.** Viewer analyses enable the configured contact spotter when its checkpoint is available. CLI analyses enable it with `--contact-spotter`; otherwise contacts/rallies use the FSM. With spotting enabled, score and attack heatmap remain FSM-derived.
- **Match context needs input.** Configure warm-up/non-game intervals, set boundaries and team-side switches for the recording. The contact spotter does not distinguish warm-up from match play.
- **Estimates retain provenance.** Ball-gap reconstruction is off by default. Missing off-camera ball positions remain missing; reconstructed positions are derived data, never detector ground truth or human labels.

## Documentation

| Guide | Contents |
|---|---|
| [Usage and setup](docs/usage.md) | Model assets, viewer controls, CLI options, calibration and saved results. |
| [Cache and replay](docs/model_output_cache.md) | Repeat processing without compatible YOLO/OSNet inference. |
| [Player identity](docs/player_identity_workflow.md) | Rosters from rally lineups, substitutions (P7, P8, ...), side switches, confirmed substitutes and optional jersey numbers. |
| [Player contacts](docs/player_contacts.md) · [Contact-author model](docs/contact_author_production.md) | Attribution, corrections and deployment scope. |
| [Contact spotting](docs/production_contact_spotter.md) · [Contact review](docs/contact_review_workflow.md) | Typed contacts, rally segmentation and human verification. |
| [Match analytics](docs/match_analytics_v2.md) | Point confirmation, reception outcomes, sets and team mappings. |
| [Statistics evidence](docs/statistics_evidence.md) | Reconciled contacts/rallies/points, metric video evidence and source-bound point reviews. |
| [Human annotation](docs/contact_author_annotation.md) | Shared photo roster, author labels and movement review. |
| [New-hall adaptation](docs/new_hall_adaptation_round1.md) | Versioned human-label snapshots, candidate training and limits of partial-source comparisons. |
| [Performance notes](docs/performance.md) | Dated throughput measurements and optimization tradeoffs. |

Research experiments and their limitations live in topical `docs/` guides and [experiment history](docs/agent_history.md). Contributor/agent rules live in [AGENTS.md](AGENTS.md).

Run the test suite in the configured environment with:

```powershell
python -m pytest tests -q
```
