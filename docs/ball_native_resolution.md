# Ball detector at native 4K width (imgsz 3840)

Since 2026-11-30 the `ball_detector` registry entry runs at imgsz 3840 instead
of 1920 (user decision). Weights are unchanged (trained at 1920); weights and
imgsz are part of the ball cache key, so earlier 1920 captures are not reused.
Automatic ball batches scale with the input area (about 2 GiB per frame at
3840, `_select_ball_batch`).

## Why

Stage diagnosis on new halls (`D:/videos_for_analysis_TM/stage_diagnosis_20261129_v1`)
showed the Friday hall losing the ball in the detector: small far balls
(~25-30 px in 4K) on an orange wooden wall and orange floor gave no candidate
at all in 28 of 63 reviewed visible frames. At 1920 such a ball is ~12-15 px
at the network input.

End-to-end replay with the v2 models, which never trained on either hall
(`D:/videos_for_analysis_TM/ball_imgsz3840_e2e_20261130_v1/REPORT.md`):

| Human-label metric | Friday 1920 | Friday 3840 | BavUA 1920 | BavUA 3840 |
|---|---:|---:|---:|---:|
| Observed ball in rally frames | 0.52 | 0.79 | 0.875 | 0.909 |
| Contact F1 (+/-6 frames) | 0.58 | 0.73 | 0.85 | 0.85 |
| Contact recall | 0.49 | 0.80 | 0.94 | 0.94 |
| Predicted rallies (human serves) | 13 (26) | 23 (26) | - | 19 (21) |

Friday's remaining wrong selections are real balls on the neighbouring court;
an exclusion region (docs/exclusion_regions.md) addresses those.

## Known cost: the old hall and sub-4K input

Frame-level check of the production weights on existing human frames
(`.../ball_imgsz3840_e2e_20261130_v1/gold_check/`, centre match, conf 0.15;
all groups were seen in training, so this compares input sizes only):

| Group | 1920 recall / F1 | 3840 recall / F1 | 1920+3840 union recall / F1 |
|---|---:|---:|---:|
| Old hall GoPro 4K replay (768) | 0.907 / 0.867 | 0.823 / 0.810 | 0.912 / 0.893 |
| video001, 1280x720 (147) | 0.925 / 0.913 | 0.891 / 0.806 | 0.939 / 0.873 |
| en9 4K (191) | 0.866 / 0.820 | 0.937 / 0.719 | 0.951 / 0.792 |
| BavUA 4K (96) | 0.750 / 0.756 | 0.817 / 0.797 | 0.883 / 0.869 |
| Friday 4K (95) | 0.542 / 0.604 | 0.864 / 0.346 | 0.898 / 0.498 |

Friday/en9 precision is understated: reviewers boxed one ball per frame while
other real balls are visible. In the old 1 m camera hall the ball is often
large and close; at 3840 it exceeds the training size range and recall drops.
Sub-4K video is upsampled (720p by 3x). A union of 1920 and 3840 candidates
recovers both and is the measured best candidate source; it is not
implemented in the pipeline yet. End-to-end impact of 3840 on the gold
videos has not been measured.

## Rollback

Set `ball_detector.imgsz` back to 1920 in `configs/model_registry.json`
(and `_BALL_IMGSZ` in `src/pipeline/analyzer/defaults.py`). Cached 1920 ball
outputs remain valid under their own key. `--ball-imgsz N` overrides per run.
