# Ball and contact adaptation to a new hall

The first change is opt-in reconstruction of supported airborne ball gaps. It
does not change model weights, detector confidence thresholds, the default
reconstruction mode, existing human labels or saved production analyses.

## Supported flights

Select **Ball gap reconstruction → Supported flights** in the upload page, or
pass `--ball-reconstruction flight-aware` to `analyze_video.py`. Use a fresh
output directory and compatible cached model outputs. Raw ball/pose inference
does not need to run again for this geometry change. New final-trajectory
features can require their own missing event/contact model outputs; a strict
`--require-model-cache` replay must fail rather than silently infer them.

After conservative reconstruction, `src/tracking/ball_flight_reconstructor.py`
fits two-dimensional quadratic motion using observed anchors on both sides.
Limits use seconds and resolution-scaled pixels: at most 0.6 seconds missing,
at least three observations spanning 0.05 seconds on each side, and at most
eight support observations per side within 0.3 seconds. Fit RMS, residuals,
vertical acceleration, horizontal curvature, speed and prediction uncertainty
must pass bounds. Known contact frames divide support windows. Explicit
off-camera frames, unsupported endpoints and fitted paths leaving the image
are rejected. With net geometry, the whole missing path must remain clearly
above the tape. This deliberately leaves many occlusions and contact gaps empty.

Accepted points have `ball_source: reconstructed_flight`, `ball_interp: true`,
`ball_size: null`, `ball_raw: null` and `ball_flight_fit` provenance. Confidence
is a heuristic capped at 0.72, below the existing 0.8 FSM acceptance threshold.
An accepted detector restart retains `ball_raw_new` while the displayed path
can join across that supported flight. Observed coordinates are preserved.
These coordinates must never become detector training boxes.

The full pipeline recomputes downstream features from its final trajectory.
`scripts/reconstruct_ball_gaps.py --mode flight-aware` is geometry review only:
its saved events/features have not been recomputed. The `review_only` marker
makes this explicit. `--review-selection flight` selects flight-filled segments
for its optional comparison video; the active flight path is gold.

## Local review package: 2026-11-27

Source group: `en9RD3w5Kw8`, including every cut and corrected transform of that
original YouTube video. Source analysis:
`results/viewer/job_1795774017048865700`. The package is
`data/new_hall_review_20261127_v1`; it contains native-resolution JPEG frames,
source/model fingerprints, cached model proposals and separate review outputs.
It does not rewrite the source analysis, raw model cache, current training
dataset or `data/full_video_gold`.

`prepare_ball_domain_review.py` verifies source video bytes and reads existing
SQLite ball proposals and contact probabilities in read-only mode. It freezes
the source's already decoded events rather than rerunning neural inference or
Viterbi. Its package is created only in a new output directory:

```powershell
python scripts/evaluation/prepare_ball_domain_review.py --help
python -m action_recognition.annotator.ball_frame_annotator `
  --manifest data/new_hall_review_20261127_v1/manifest.json `
  --contacts-url http://localhost:5063 --port 5062
python -m action_recognition.annotator.contact_review_annotator `
  --annotations-dir results/viewer/job_1795774017048865700 `
  --candidates-dir data/new_hall_review_20261127_v1 `
  --output data/new_hall_review_20261127_v1/contact_reviews.json --port 5063
```

Run the two annotators in separate terminals. Ball review defaults to
`ball_reviews.json` beside its manifest. Both apps bind to localhost by default.

- **Ball review:** draw boxes around every visible volleyball, including spare
  balls; optionally identify the active match ball, otherwise leave it unknown.
  Use zoom/magnifier for small balls. Model hints start hidden and never become
  labels automatically. **Enter** saves and advances; **0** explicitly records
  no visible ball. **Unsure** stays unverified. **N/P** skip without labeling.
  Existing image/manifest fingerprints must match before saving.
- **Contact review:** confirm, reject, retype and adjust contact time/side; add
  missed contacts after inspecting neighboring frames. The queue contains proposals,
  not exhaustive labels. Human decisions are written only to the separate
  review file. Whole-video completion is needed before measuring event recall.

The initial package has 64 ball frames and 211 contact candidates from saved
probabilities, threshold 0.2 with a roughly 1/6-second NMS radius. The source
has 126 decoded contact proposals (144 events including 18 inferred serves).
Threshold sweeps 0.05/0.1/0.15/0.2 gave 232/226/219/211 candidates but the same
19 set candidates. Lower thresholds alone did not reveal more set peaks.
None of these counts measures contact accuracy.

Geometry-only replay accepted 185 flight gaps, adding 1,682 derived coordinates.
The two supplied set-to-attack examples improved coordinate coverage:

| Clip time / inclusive frames | Saved coordinates | With supported flights |
|---|---:|---:|
| 86.34 s / 5175–5271 | 60 / 97 | 89 / 97 |
| 92.99 s / 5574–5654 | 51 / 81 | 81 / 81 |

The final eight-frame gap before the first attack remains missing: the fit
failed motion/error constraints. At the second apex, cached detector proposals
were near the fitted path in only 2 of 30 missing frames. This is evidence of
detector misses in that window, not proof of exact reconstructed positions.
Coverage is not recall or localization accuracy; human labels are still needed.
The same two coverage counts were verified after conservative reconstruction
followed by the flight pass, matching production pass order.

`trajectory_review.json` freezes saved events. `render_flight_review.py` renders
before/after pairs from those saved coordinates without neural inference.
`audit_v2.json` corrects the initial audit's source-group name; the original
manifest already uses the canonical group. No source files were overwritten.

## Training and independent validation

The user requested training on the first partial human review on 2026-11-28.
The original preparation state below is historical; the versioned candidate
protocol and artifact location are in [round 1](new_hall_adaptation_round1.md).

No training or dataset feature refresh has run. The active checkpoint dataset
remains `data/event_clips_three_full_gold_causal_120f_v1`; completed human sources
in `data/full_video_gold` remain authoritative.

The first new-hall source remains `split: unassigned` while human review is
pending. The user confirmed a separate recording on YouTube; its URL is still
pending. Reserve that entire second source for independent validation, including
all cuts and corrected transforms. Never distribute adjacent clips from one
recording across training and validation.

Before any requested fine-tuning, print and verify manifest/features paths,
source groups, human-label provenance, schema, split policy and clip counts.
Export reviewed detector boxes and contact labels into fresh versioned datasets.
Keep old-hall training coverage to check regressions. Compare detector recall
and localization separately from tracking/reconstruction; compare contact type,
timing, precision and recall on a fully labeled held-out source. Promote models
only after cross-video evaluation; do not claim improvements from these previews.

## Multi-recording preparation

The additional sources supplied on 2026-11-27 are `zQwKVRi92yk` from the same
hall with a lower camera and `ots3jpQUUAc` / `f-Kf59dsKE4` from a second hall.
New media and derived review packages live at
`D:/videos_for_analysis_TM/review_20261127_v1`, keeping large writes off C:.

`scripts/evaluation/prepare_annotation_collection.py --help` describes the plan
and output arguments. Preparation uses complete downloaded source files,
hashes them, prepares the first match's set cuts with NVDEC/NVENC or verified stream copy,
and samples native ball-review images without running neural inference.
Set boundaries are editorial cuts in visually reviewed breaks, rather than
YouTube's mistaken score-derived chapters. The original source files remain
available. The second set's existing 64-frame packet and candidate queue stay
in place. A collection is published only after all seven video units and ball
packages have been prepared.

```powershell
python -m action_recognition.annotator.full_video_annotator `
  --manifest D:/videos_for_analysis_TM/review_20261127_v1/prepared/event_manifest.json `
  --output D:/videos_for_analysis_TM/review_20261127_v1/prepared/full_video_annotations.json `
  --port 5065
python -m action_recognition.annotator.annotation_collection `
  --collection D:/videos_for_analysis_TM/review_20261127_v1/prepared/collection.json `
  --port 5064
```

The full-video manifest's `videos` list preserves `source_video_group`, source
hashes, nominal offsets, hall/camera scope and unassigned splits. Existing human
review completion survives restart; changed declared source fingerprints are
refused. Playback bookmarks are browser-local. A frame link selects the exact
video unit and seeks its native frame. Annotation controls ignore unloaded
media. Ball review distinguishes unknown absence, occlusion, out-of-play and
explicit off-camera state without inventing coordinates.

The initial collection contains 448 ball frames. Human reviews remain separate
from all model proposals. `zQwKVRi92yk` is reserved for independent validation;
the two second-hall sources remain unassigned. Actual train/validation/test
selection and versioned label/feature exports happen only after human review.
All cuts of `en9RD3w5Kw8` must stay in one split. An exporter that groups only
by a cut's filename must be adapted to the canonical source group before use.

`scripts/evaluation/copy_annotation_set.py` can prepare an interval by stream
copy when HDD write throughput is limiting. It publishes only after exact
decoded-pixel equality at four sample positions proves a constant source-frame
offset and the presentation duration matches. A `.source_alignment.json`
sidecar records the verified offset. VP9 MP4 packet counts may include edit-list
preroll; a verified sidecar is required before accepting a count mismatch.
No re-encoded or guessed coordinates become human labels through this check.
