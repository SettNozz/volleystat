# Volleystat - Agent Context

Updated: 2026-12-20. Code, CLI `--help`, tests and config override prose. Dated experiments and measurements: `docs/agent_history.md` and topic docs. This file holds rules, entry points and invariants only.

## Mission and priorities

Offline-first volleyball analytics for fixed-camera 4K video. Accuracy over runtime. Workstation: RTX 5070 Ti 16 GB (Blackwell sm_120; torch >= 2.7 cu128, tested 2.7.1+cu128), i9-10900F, 32 GB RAM. Work stays in 2D image/court coordinates.

Outputs: ball trajectory (selected and reconstructed); poses and stable court-side/team identities; calibrated court/net; FSM rallies and contacts; event and rally-spotting predictions; match analytics; viewer JSON and annotated video.

## Non-negotiable data rules

- Authoritative human labels: completed sources in `data/full_video_gold`.
- Preserved base dataset `data/event_clips_three_full_gold_causal_120f_v1`: 414 clips (410 core four-class) from `j0gRhgFCgIs_4_4k`, `j3BO9GgUFBI_3_4k`, `Khe4P8QcJkg_5_4k`. `Khe4P8QcJkg_5_4k` is the primary cross-video validation source (`data/event_clips_4k_gold_v1/split_policy.json`).
- Production event models add partial human labels from `en9RD3w5Kw8`; training provenance, source groups and measured limits are in `docs/new_hall_adaptation_round1.md`. Partial adaptation does not make that recording completed gold.
- Older 430-clip `data/event_clips_4k_gold_v1` stays unchanged. Do not confuse it with the 414-clip base or the adaptation export.
- Split by complete `source_video`. Never random-split adjacent clips across train/validation/test.
- Human labels are trusted. FSM/model labels are weak labels and keep provenance.
- Reconstructed occluded-ball coordinates are derived data, never detector ground truth. Never add them as YOLO boxes or train the detector on them.
- Keep observed/reconstructed distinction, method, confidence and `ball_out_of_frame` state.
- Ball outside camera: `ball=None`, `ball_out_of_frame=true`. Never interpolate through off-camera periods. Reconstruct only plausible in-play gaps.
- Players, net, posts and objects can occlude the ball; player bbox/keypoints are sufficient occlusion evidence. Contacts can involve hands, forearms, body or legs.
- Several balls may exist between rallies. Track candidates; keep one active match ball via existing selection logic.
- `data/`, `models/`, `results/`, MLflow storage and `court_calibration*.json` are local/gitignored. Do not delete, overwrite or bulk-regenerate without explicit scope.

## Production entry points

Inputs above 30 fps are prepared at 30000/1001 fps; lower rates stay unchanged. `--native-fps` opts out; `--fps-cache-dir` / `VOLLEYSTAT_FPS_CACHE_DIR` picks derivative storage. Never relabel native detections as inference on re-encoded bytes; keep the source frame mapping. `docs/frame_rate_preparation.md`; replay: `scripts/replay_video_fps.py --help`.

```powershell
python analyze_video.py --video "C:\path\game.webm" --output "results\game"
python analyze_video.py --help
python viewer.py            # http://localhost:5050
python scripts/interactive_court_calibration.py -i "C:\path\game.webm"
python scripts/run_sam_net_detection.py --video game.webm --calibration court_calibration.json --validate
python scripts/export_vertical_video.py results\game\game_annotations.json   # 9:16 ball-following clip, no inference
```

Key options (verify exact arguments with `--help` before any long job): `--ball-ensemble`, `--ball-imgsz N`, `--no-ball-dp`, `--ball-reconstruction off|conservative|contact-aware|flight-aware|compare`, `--reconstruction-contacts <JSON>`, `--reconstruction-affects-fsm`, `--ball-smooth N|light|moderate|strong|off`, `--no-static-suppression`, `--no-net-detection`, `--match-config <JSON>`, `--no-model-registry`, `--contact-spotter <CKPT>`, `--no-contact-side`, `--no-player-identity`, `--player-identity-side a|b`, `--player-identity-seed <JSON>`, `--player-identity-method rally-lineup|roster-discovery|seed-frame`, `--no-player-substitutions`, `--player-reid-assets <DIR>`, `--player-reid-device auto|cpu|cuda`, `--no-model-prefetch`, `--no-video`.

Launcher: `scripts/start_viewer.ps1` restarts only this checkout's viewer (default 5050) and interrupts analysis running in it; unrelated listeners are refused. `scripts/install_viewer_shortcut.ps1` installs the CourtSense shortcut.

GPU rules (numbers and rejected options: `docs/performance.md`):

- `src/pipeline/model_prefetch.py` runs decode and missing ball/pose inference ahead of the loop. Only the main thread touches SQLite, ByteTrack, gate and FSM.
- Pose CUDA graph (`src/detection/pose_gpu.py`) is captured only in `prepare()`, before other CUDA threads start. Never capture mid-run.
- Do not edit hashed sources (`PoseTracker`, `detect_ball_on_video.py`, `player_reid_encoder.py`) for speed. Ball batch 8 and OSNet batch 128 are cache keys.
- OSNet channels_last/FP16 and TensorRT pose change embeddings or keys. Ask before either.
- GPU reruns are not bit-identical even serially. Judge speed against a serial control run; replay hypotheses through the cache.

## Pipeline architecture

```text
Video -> GameAnalyzer
  -> model registry resolution + provenance
  -> ball YOLO candidates (+ optional tiled ensemble) -> BallTrackGate
  -> static-source suppression -> BallTrajectoryDP -> optional gap reconstruction
  -> contact-preserving smoothing
  -> YOLO11m-pose + ByteTrack + CourtPlayerGate -> calibrated net/court team divider
  -> offline OSNet roster identity and real-team membership -> per-side cap (roster first)
  -> clean IntegratedVolleyballFSM replay -> event model + match analytics
  -> rally-lineup roster, substitutions, side switches -> contact authors
  -> contact side proposals -> annotation-based rendering
  -> *_stats.json, *_annotations.json, *_analyzed.mp4 -> viewer.py
```

Main code: `analyze_video.py` (CLI); `src/pipeline/game_analyzer.py` (frame loop, `_run_offline_passes`, export) with mixins in `src/pipeline/analyzer/`; `src/detection/` (player_pose, net_detector, pose_gpu, sam_pose_recovery); `src/tracking/` (ball gates, DP, reconstruction, smoother, FSM, match analytics, identity, contact author/side, substitutions); `src/models/` (inference_cache, model_registry, player_reid_encoder); `src/video/` (lens correction); `viewer.py` + `src/viewer_app/` + `viewer/templates/` + `viewer/static/` (`docs/viewer_features.md`).

## Ball trajectory invariants

- `ball_detector` is the user-promoted new-hall adaptation (MLflow `volleystat_ball_detector_1920`). Trained at 1920; since 2026-11-30 it runs at imgsz 3840 by user decision (new-hall recall; costs old-hall/sub-4K recall, union with 1920 measured best): `docs/ball_native_resolution.md`. The previous 1920 and 1280 models remain available. Deployment, regression limits and rollback metadata: `docs/new_hall_adaptation_round1.md`. Weights and imgsz are in the ball cache key. Registry downloads are cached per MLflow name; offline selection must match the configured pin, while a reachable registry's other bytes are flagged `sha256_mismatch`.
- Static-source suppression runs before the global solver and again on the selected trajectory where needed.
- DP chooses candidate identity. The smoother refines coordinate noise only and never smooths across contacts, gaps, restarts or impossible jumps. Default `moderate` (7 frames).
- Reconstruction default `off`. `compare` stores conservative/contact-aware variants and outputs conservative. `flight-aware` adds bounded airborne fits; derived points never carry detector boxes (`docs/new_hall_adaptation.md`).
- Reconstruction affects FSM only with `--reconstruction-affects-fsm`, and then only accepted high-confidence points enter clean replay.
- `ball_size` (longer side of the selected box, px) exists only on observed detections. It is a measurement, not a label.
- FSM/events, viewer, Parquet features and analytics consume the same final accepted trajectory per run.
- After clean FSM replay, recompute `pose_f` and event predictions from final ball coordinates and saved poses, with fresh temporal history. Normalized features keep off-camera gaps and reset velocity at gaps and new tracks. Existing feature files and checkpoints need an explicit versioned refresh.

## Pose, court, and net

- YOLO11m-pose + ByteTrack, 17 COCO keypoints. `CourtPlayerGate` filters spectators/benches with hysteresis.
- Before membership and caps: reject tiny full-body pose outliers (local perspective, at least three on-court references; partial poses abstain); reconcile same-frame fragments by joint/scale agreement, with donors kept in `pose_repair` (strict replay fails on missing crops). `docs/player_pose_filtering.md`.
- Confirmed tracks keep real-team membership through jumps; raw ID gaps or teleports reset it. Roster resolution precedes caps and final features/FSM. `team` = court side; `team_id` = real team. `docs/player_team_membership.md`.
- Six is a per-side cap, never a visible-player quota.
- Prior-only net candidates cannot bootstrap a roster or borrow a missing server's ID without independent membership or three strong frozen-gallery observations. Keep the pre-prior `team_geometry`.
- After occlusion, recover opponent membership from recent appearance, motion, gallery support and three distinct observations (`player_roster_handoff.py`). Never backfill the previous owner or duplicate an occupied roster ID.
- Poses beyond sideline tolerance need a nearby court observation on the same continuous tracklet (past or future) before clean FSM replay.
- Team split uses foot projection and the calibrated net-floor line. Never revert to raw `y < net_y`.
- `team_a`/`team_b` are court sides. Stable real-team identity comes from `team_identity_map` and can change across set-side switches.
- Calibration is mandatory per camera placement, scaled to native resolution. Named setups: `configs/court_setups.json`; match/set mappings: shaped like `configs/match_config.example.json`.
- SAM detects net tape; optional isolated SAM3 worker detects post X; Hough is fallback. Physical net height projects tape to floor; implausible post spacing needs visual review.
- SAM3 post path is not end-to-end validated: the last tested machine fell back to `hough_post_x_physical_height` (14.08 m warning) because `SAM3_PYTHON` was unset.

## Event data and models

Core taxonomy (single-label, four classes): `serve | reception | pass | attack`. Raw `other`, `free_ball`, `dig`, `block` and richer semantics stay in annotations; collapse rules are in `action_recognition/event_clips/config.py`. Feature schema `resolution_normalized_v2` (10 trajectory + 8 pose channels). Confirm manifest and feature sidecar before training.

Base dataset: `data/event_clips_three_full_gold_causal_120f_v1/{manifest.json,features/}`.

```powershell
python -m action_recognition.training.train_event_sequence `
  --manifest data\event_clips_three_full_gold_causal_120f_v1\manifest.json `
  --features-dir data\event_clips_three_full_gold_causal_120f_v1\features `
  --model multiscale --sequence-len 120 --short-sequence-len 60 `
  --val-stems Khe4P8QcJkg_5_4k `
  --checkpoint-dir action_recognition\models\experiments_4k_gold_transformer `
  --epochs 50 --seed 42
```

- Run cross-video selection before `--final-fit`. Do not resurrect merged_v4/merged_v5 metrics as current results.
- Before any training or feature refresh, print and verify manifest path, feature path, source videos, label provenance, schema, split policy and clip counts.
- Adaptation export keeps base normalization and the inactive-channel mask. Never rewrite base features; never call an adaptation training-fit score held-out accuracy.

## Human annotation

- Contact author and movement review share the confirmed roster in `action_recognition.annotator.contact_author_annotator` (`docs/contact_author_annotation.md`).
- Clip annotator (Flask): `python -m action_recognition.annotator.event_clip_annotator --manifest data\event_clips_4k_gold_v1\manifest.json` (port 5056). Full-video annotator: `python -m action_recognition.annotator.full_video_annotator --manifest ...` (port 5058).
- Sets: `scripts/evaluation/prepare_annotation_collection.py`, then `action_recognition.annotator.annotation_collection --collection <JSON>`. Completion is explicit human status, never inferred (`docs/new_hall_adaptation.md`).
- Exporter: `python -m action_recognition.annotator.export_full_video_annotations --help`.
- Never rewrite human source annotations implicitly. Exact-duplicate collapse belongs only in exported datasets.
- `contact_review_annotator.py` records `label_source: "model"`, `verified: false`. Nothing is promoted into a dataset automatically (`docs/contact_review_workflow.md`).

## Rally spotting

Implementation: `action_recognition/rally_spotting/` (not the removed `spotting/`). Taxonomy: `serve_contact | reception_contact | followup_contact | rally_end`. Split unit is the full source video. Human labels by default; weak FSM labels need `--allow-weak-labels`. `action_recognition/hierarchical/` is experimental.

```powershell
python -m action_recognition.rally_spotting.prepare --help
python -m action_recognition.rally_spotting.train --help
python scripts/inference/predict_rally_spotting_results.py --help
```

## Model registry

`configs/model_registry.json` lists every production model: `ball_detector`, `ball_detector_tiled`, `pose_estimator`, `player_reid`, `event_sequence`, `contact_spotter`, `contact_author`, `net_sam` (plus legacy `spotting`). Each entry pins `sha256` of its fallback; `files` pins companions.

MLflow alias `production` is authoritative when reachable; otherwise the local fallback is used. Every run records source, version/path and sha256.

```powershell
python scripts/models/run_mlflow_server.py          # mlflow.db + mlartifacts/ in repo root
python scripts/models/register_models.py --all      # backs up main + companion files
python scripts/models/verify_models.py [--restore]  # pins/backup check; restores missing files only
```

- Never register bytes that differ from a pin. When promoting, change `fallback` and `sha256` together. Run `verify_models.py` after any model-file change.
- Explicit model CLI paths override the registry.
- Before removing a worktree, `rmdir` its junctions. Never `git worktree remove --force` while a junction exists (2026-11-08 incident; `docs/agent_history.md`).

## Viewer and artifacts

Output for `game.webm --output results/game`: `results/game/game_stats.json`, `game_annotations.json`, `game_analyzed.mp4`. The viewer reads actual annotations, never redrawn guesses. Full UI and feature detail: `docs/viewer_features.md`.

- Dropped files: `/api/upload_video` copies to `data/uploads/`. Ball batch is chosen automatically (prefer compatible cached detections; reduce on CUDA OOM).
- Court preview shows the same upper tape, mesh bottom and divider as the final result. Confirmed geometry is job-local `court_calibration.json`; net detection is off for that job; shared calibrations and setups are unchanged.
- A manual correction persists tape endpoints, mesh bottom and court-centre divider together. Explicit tape endpoints keep native X.
- Wide/fisheye correction prepares a separate video before analysis. Calibrate the corrected image; never reuse raw-image detections on corrected pixels (`docs/lens_correction.md`).
- Result URL: `http://localhost:5050/load?video=game&results_dir=results/game`. Library: `/library` (JSON `/api/library`) lists every `<stem>_stats.json` under `results/`; blocked entries are shown, not hidden.

## Tests and validation

```powershell
$env:PYTHONPATH=(Resolve-Path 'volley_env_311/Lib/site-packages').Path
$env:PYTHONUTF8='1'
$py=(Resolve-Path '.python/cpython-3.11.14-windows-x86_64-none/python.exe').Path
& $py -m pytest tests -q
```

Run the tests for the changed subsystem (e.g. `tests/test_ball_trajectory_dp.py`, `test_player_pose.py`, `test_model_registry.py`, `test_viewer_upload_workflow.py`). `.pytest_cache` access warnings are not failures.

## Working rules

- Every video hypothesis first reuses existing annotations and model-output caches: replay with `--require-model-cache`, or `scripts/apply_player_identity.py apply --require-model-cache` for ID-only work. Never rerun compatible YOLO/OSNet/SAM inference to change tracking, geometry, smoothing, seeds, roster or decoding.
- New inputs are captured automatically in `data/inference_cache`; only missing stages run. Never fabricate raw detections from derived annotations (`docs/model_output_cache.md`).
- Default output is JSON + original-video viewer. Render only with `--render-video`; never an MP4 per hypothesis.
- Cache provenance and human-label provenance stay separate.
- Inspect `git status` before edits and preserve unrelated changes. Use `apply_patch` for edits. Prefer `rg` for search.
- Do not commit, push, merge, open PRs, retrain or rewrite datasets unless asked.
- Treat data/model mutations as material. Keep old artifacts; write versioned directories. Never overwrite source annotations or results by default.
- Stop and ask only for critical ambiguity: destructive target, authoritative dataset conflict, human-label rewrite, external publication, or a choice that changes experiment meaning. Ordinary implementation details: inspect code and tests, then proceed.
- README holds the user-facing workflow. Update README and this file together when commands or architecture change.
- `CLAUDE.md` imports this file and stays a thin compatibility entry.
- This file loads into every session. Put dated notes in `docs/agent_history.md` or a topic doc; leave at most a one-line pointer here.

## graphify

Graph: `graphify-out/`. Read `graphify-out/GRAPH_REPORT.md` and query before broad searches. Interpreter: `.graphify_python`.

```powershell
$py=(Get-Content -Raw '.graphify_python').Trim()
& $py -m graphify query "question" --budget 1200
```

Prefer facts from current `src/`, `action_recognition/`, `scripts/`, `tests/` and root config/docs over `.runs/` snapshots. If an incremental update refuses (shrink guard), keep the existing graph; never `--force` without approval. After code changes, attempt `graphify update .` and report a refusal honestly.

## Production subsystems (summary)

Default-on stages after the core pipeline. Details live in the linked docs and `docs/agent_history.md`.

- **Model-output cache** (always on): `src/models/inference_cache.py` binds raw ball, pose, OSNet, event and contact outputs to video bytes, weights, settings and runtime. New weights invalidate only their stage. `scripts/model_cache.py inspect|import-reid`.
- **Contact spotter** (`--contact-spotter`; viewer resolves registry `contact_spotter`): replaces `all_events`, `rallies`, `service_attempts`, `rally_lifecycle` (serve-anchored; recovered serves stay `inferred`). FSM versions stay in `*_fsm`; spotter writes `team: null`. Production `court_relative_v3` needs the analysis calibration. Events under 0.2 s merge (`MERGE_SECONDS`). A final-fit checkpoint has no held-out score: quote leave-one-video-out results only. `scripts/apply_spotter_rallies.py` rebuilds a result. `docs/production_contact_spotter.md`.
- **Player identity** (default on, side b, P1-P6): `osnet_tracklet_roster_v5` (`src/tracking/player_roster_discovery.py`) names players before the FSM; after the final rallies `rally_lineup_v1` (`src/tracking/player_rally_roster.py`) replaces it with the six people of each rally. Lineups never change inside a rally; after a side switch the roster follows the near court side and new people get new IDs. Fallback to v5 plus `presence_handoff_v1` is recorded in `player_identity.rally_lineup.reason`. `seed-frame` is the oldest method. `poses[].id` stays raw; `player_id` and `identity` stay separate; unknown is null / `P?`, never a recycled ID. Substitutions get the next ID (P7+) and are stored in `player_identity.substitutions`. Assets install once via `scripts/models/install_player_reid.py`; no runtime downloads. Judge changes with `scripts/evaluation/evaluate_player_identity_movement.py` before changing defaults. Jersey OCR is opt-in. `docs/player_identity_workflow.md`.
- **Contact author** (default on; registry `contact_author`, pinned SHA256): `src/tracking/contact_author_runtime.py`. `--no-contact-author` / `--legacy` restore the heuristic. Cache-only replay: `scripts/apply_player_contacts.py`. Reviews append to `<stem>_player_contact_reviews.jsonl`, bound to SHA256 of both analysis files. Near-side threshold `NEAR_SIDE_THRESHOLD = 0.45` (user decision 2026-12-08). A near-side serve with no pose within 0.8 body heights of the ball takes the roster ID that appears after the serve (`offframe_server_visibility_v1`). Eligibility guards are `review_flags` only; `--hard-guards` restores them. `docs/contact_author_production.md`, `docs/player_contacts.md`.
- **Contact side** (default on, `--no-contact-side`): `src/tracking/contact_side.py`, after the spotter, no inference. Ball box size against net-plane size per possession. Adds `side*` fields and a `contact_side_v1` report. Never writes `team`. Abstains without net geometry or on a non-end-on camera. `docs/team_attribution.md`.
- **Viewer player views, statistics, moments**: highlights and statistics derive from saved contacts, reviews, FSM attempts and the point ledger with no inference. Unknowns are excluded from totals; never infer a team to fill a list. Ambiguous joins abstain; confirming a winner never verifies a contact outcome. Names and jersey stay in per-browser `localStorage`. `docs/viewer_features.md`, `docs/statistics_evidence.md`, `docs/contact_moments_and_authors_20261113.md`.
- **Pose input and net floor**: default `--pose-imgsz 2560`. `GameAnalyzer._validated_net_floor` falls back to the homography world-y=0 line (`calibrated_court_midline_fallback`) when the detected divider fails the post-spacing gate. Do not make the court-midline divider the default without asking; the user draws it by hand when needed.
- **SAM pose recovery** (`--person-masks <jsonl>`): keypoints come only from YOLO crops; `source=sam_guided_yolo_pose` with negative mask-track IDs. `docs/sam_people_masks.md`.
- **Calibration order**: `scripts/interactive_court_calibration.py` writes corners in a different order than `GameAnalyzer._load_calibration` expects. Always run `scripts/normalize_calibration.py` and check `world y=-9 < y=0 < y=+9` in image rows. 4K gold uses `configs/court_setups.json:setup_1` via `scripts/evaluation/build_setup_calibration.py`, never root `court_calibration.json`.
- **Viewer team names**: `team_names.js` owns browser-local team labels. Keep unknown sides unknown; escape names in templates.

## Settled findings (do not re-propose)

- Team side from 2D court geometry tops out at ~0.715 vs 406 human labels. Do not derive side from geometry again (`docs/team_attribution.md`).
- Ball-size side is a real depth cue, but the contact author's side decision was right more often on the development videos. Do not overrule the author with it, or write it into `team`, without a held-out comparison on unseen sources.
- Spotter typing (0.92 accuracy) beats detection (0.86 F1). No two-stage detector + clip classifier; the cost is false positives (`docs/contact_detection_vs_typing.md`).
- j3's weak precision is warm-up labelled `non_game`, not weak detection. Do not build a warm-up gate; use `--match-config` or more `non_game` data.
- Pose effect on the spotter is zero within seed noise (gain only in `block`). Measure with `--zero-pose-channels` on the same analyses.
- Fair FSM baseline: 0.1561 core macro F1 (`results/gold_pose_fsm_20261028_v1`). Never quote the pose-less 0.034 floor as FSM quality.
- Reviewed-queue sparse contact-only targets over-fire and were not promoted.
- Archived, not usable: STES RGB spotting, offline clip-classifier team/pose features, contact-candidate pooling (branch `archive/research-snapshot-2026-10-30`).
- Contact-author and identity numbers come from development videos and sparse checks. No untouched final test; never quote them as full-match, per-person or unseen-camera accuracy.
- Poses, reconstructed ball points, latent MIL actors and contact-lab peaks are derived data: never detector labels, contact evidence or a replacement for `all_events`.

## Research pointers

- New-hall training and promotion: `docs/new_hall_adaptation_round1.md`. Camera-invariant spotter channels and augmentation: `docs/new_hall_generalization.md`.
- Dated experiments (annotation projects, benchmarks, measured numbers, artifact paths, ports): `docs/agent_history.md`. Read the matching section before touching contact-author work, volleyball contact lab, P4 corrections, per-player contacts, pose completion, SAM people masks, dense contact spotting, player identity pilot/roster, or the model-output cache.

Repo layout and docs: `README.md` (overview, quick start), `docs/usage.md` (setup, viewer/CLI), `docs/performance.md` (throughput).
