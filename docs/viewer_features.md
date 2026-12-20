# Viewer features and artifact workflows

Moved verbatim from AGENTS.md on 2026-12-13. Binding rules are summarized in AGENTS.md; this file holds the full feature detail.

## Viewer and artifacts

For `game.webm --output results/game`:

```text
results/game/game_stats.json
results/game/game_annotations.json
results/game/game_analyzed.mp4
```

Viewer reads actual annotations, not redrawn guesses. It supports ball/trail, reconstruction provenance, players, net/court, FSM/events, attack heatmap, match analytics, upload jobs, persisted result restore, and court editing.
Events starts enabled as a compact upper-left video card, including saved substitutions; other overlays start off in the transparent video gear menu. Attack origins lives in Visual Stats.

Viewer uploads select the ball batch automatically. Prefer compatible cached detections before sizing from available GPU memory. Reduce the batch on CUDA memory exhaustion. Explicit CLI batches remain supported.

New analysis accepts a dropped video file: `/api/upload_video` copies it to
`data/uploads/` (same name + size reuses the copy) because browsers never expose
a dropped file's path. The court preview opens automatically after upload/reuse
or a committed path change. It can preview a source frame and adjust saved court
lines/corners and net tape before processing; a magnifier shows a native-res
crop (`/api/analysis_calibration/frame`) around the active handle. Confirmed geometry is stored as a job-local
`court_calibration.json`; net detection is disabled for that job and its floor
divider follows the edited court centre line. Shared calibrations and saved
camera setups are not modified unless the user saves a preset.

The editor is a three-step workflow: court lines, net tape, check & save preset.
Three sides build the fourth (`solveCourtFromThreeSides` in `court_geometry.js`).
Three lines give 6 of the 8 homography constraints; square pixels and a centred
optical axis leave only the focal length. It is fitted to the shared default,
taken from a GoPro lens profile, or assumed (0.6 of the frame width; 0.35 after a
manual wide correction), so the side is labelled an estimate. Placing a 3 m line or
the built side by two handles gives an exact four-line solution without a camera
model (`solveCourtFromReference`); a focal length alone cannot absorb a crop-shifted
optical centre. Do not derive it from net height: on saved
calibrations that missed the far corners by 100+ px or had no solution. Opening a
calibration never moves its corners. A chosen preset counts as confirmed and keeps its
far line through later edits; the shared default does not.
Presets use `/api/court_setups` (`configs/court_setups.json`) and store both tape
ends, lens settings and profile checksum. Preview rejects a preset whose lens
settings differ in either direction (`setup_rejected`).
Preview must show the same upper tape, lower mesh edge and player divider as
the final result. Explicit tape endpoints retain their native X coordinates;
manual net geometry bypasses automatic detection, including floor refresh.
Optional Wide/fisheye correction (`src/video/lens_correction.py`) prepares a separate
video before analysis; preview and export share the same maps. Calibrate the corrected
image, bind handles to the lens settings, and use that video for inference and playback.
Never reuse raw-image detections on corrected pixels. See `docs/lens_correction.md`.
Preparation prefers the optional CUDA NV12 backend (`src/video/lens_gpu.py`);
HERO10 Wide/SuperView presets and backend versions are bound to calibration/cache
identity. Full-range 8-bit `yuvj420p` is GPU-compatible; retain the H.264 VUI range
flag and its versioned color-metadata identity. Keep VP9 presentation handling on the FFmpeg bridge. See the lens docs
for measurements, HyperSmooth crop assumptions and CPU fallback.
Saving a manual viewer correction must persist tape endpoints, mesh bottom and
the court-centre divider together; reloading must preserve all three lines.

Existing result URL:

```text
http://localhost:5050/load?video=game&results_dir=results/game
```

Result library (`/library`, JSON at `/api/library`) indexes every `<stem>_stats.json` under `results/`. Entries without stats are listed as blocked, not hidden. Persisted upload jobs open through `/results/<job_id>`; all other directories through `/load`. `python viewer.py --port 5051` runs a second instance.


- **Viewer player views**: **Player highlights** and **Player statistics** derive
  per-roster counts/outcomes from saved contacts, reviews, FSM attempts and the
  point ledger without inference; unknowns are excluded from totals. With both
  teams selected, unknown-team contacts are listed as `—`; selecting one team
  excludes them. Never infer a team to fill the list. `?player=Pn` adds a
  personal panel above the team table. Top navigation uses **Video Analysis**,
  **Visual Stats** and **Player statistics** through shared `viewer_nav.html`.
  One wide video-side block switches between **Team lineup** (default),
  **Set analysis** and **Player highlights**; Events is an enabled upper-left
  video card that retains incoming/outgoing substitution information. The standalone Player
  contacts panel and rally-clip strip are removed. `player_profiles.js` shares
  browser-local name/jersey/position and source-scoped photo choices across views;
  Change photo exists only inside Edit players. `viewer_roster.js` reads
  `/api/player_roster/<job>` and follows saved substitution intervals, while
  Events merges substitutions without changing original contact indexes.
  `/player-highlights/<job>` opens highlights in the main
  viewer; `viewer_highlights.js` shares its video/overlays and reads saved
  moments from `/api/player_highlights/<job>` (`src/viewer_app/player_highlights.py`;
  uncertain suggestions only with `suggestions=1`). Space outside interactive
  controls and dialogs toggles playback. Name, jersey and position
  (outside/middle/setter/opposite/libero) are per-browser `localStorage`, never
  written to results.
- **Vertical rally export**: the row under the playback controls selects the
  rally at the current video position; choosing another one moves the video.
  **Export 9:16** posts its index to `/api/vertical_export/<job>` and renders in
  the background, one clip at a time (`src/viewer_app/vertical_exports.py`,
  `viewer_vertical_export.js`). Files go to `vertical/` next to the analysis.
  Their name carries a digest of the analysis, range and settings, so repeats
  reuse the file and nothing is overwritten.
- **Viewer names and controls**: `team_names.js` owns browser-local result-scoped team labels and live `team-names-changed` updates; `viewer_controls.css` styles native selects with a progressive `base-select` picker and native fallback. Keep unknown sides unknown and escape names in HTML templates.
