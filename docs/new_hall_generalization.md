# New-hall generalization: court-relative spotter channels (2026-11-30)

Goal: contact detection that transfers to a new hall and camera placement
(the new halls film from ~3 m; most training data came from ~1 m) without
labelling every hall. Two measures, user-authorized as experiment-only
(candidates, no production change):

* **A. `court_relative_v3` channels** (`action_recognition/rally_spotting/court_features.py`):
  feet through the court homography in metres; the airborne ball relative to
  the net at its own image column (lateral metres on the net line, height in
  net heights above the tape, velocity in net heights per second); turn angle
  and speed change; body-relative pose cues of the player nearest the ball;
  near/far on-court player counts. Detector box size is left out because the
  gold analyses predate `ball_size`. 20 channels.
* **B. Geometric augmentation** (`augment_annotations`): the whole analysis is
  re-projected through a random perspective warp (each frame corner moves up
  to 8 %, zoom 0.85-1.15) with independent calibration jitter (sigma 8 px);
  box sizes scale with the local area change. Four views per source; each
  epoch draws one view per source, so step counts match the unaugmented runs.

`ContactSpotter` loads either schema from the checkpoint's `feature_names`;
v2 checkpoints behave as before.

## Protocol

`scripts/evaluation/hall_holdout_spotter.py`, outputs in
`D:/videos_for_analysis_TM/hall_holdout_spotter_20261130_v1`.

* Leave-one-hall-out: each new hall (Friday, BavUA, en9) is held out entirely;
  training uses the three gold videos plus the other two halls (partial human
  labels: contacts and explicit between-rally ranges, everything else ignored).
* From scratch, same recipe for every variant: TCN 64 hidden, dilations to 64,
  window 240 / stride 30, contact repeat 3, AdamW 1e-3, 8 epochs, five seeds
  averaged, decode constraints counted from the gold phase tracks.
* cuDNN non-deterministic for the folds (one epoch 135 s -> 7 s; a check run
  gave F1 0.706 vs 0.705).
* Inputs: Friday and BavUA from the imgsz 3840 analyses
  (`ball_imgsz3840_e2e_20261130_v1`), en9 from its round-1 analysis.
* Score: human contacts in the reviewed span, +/-6 frames, one-to-one;
  "typed" also requires the six-type label.

## Results (held-out hall)

| Held out | v2 F1 / typed | v2+aug | v3 | v3+aug |
|---|---:|---:|---:|---:|
| Friday | 0.674 / 0.644 | 0.689 / 0.637 | 0.762 / 0.720 | **0.770 / 0.730** |
| BavUA | 0.710 / 0.621 | 0.737 / 0.654 | **0.855** / 0.779 | 0.849 / **0.786** |
| en9 | 0.761 / 0.690 | **0.777 / 0.711** | 0.738 / 0.681 | 0.769 / 0.708 |
| **Mean** | 0.715 / 0.652 | 0.734 / 0.667 | 0.785 / 0.727 | **0.796 / 0.741** |

v3 mostly removes false positives next to real contacts (duplicates):
Friday 45 -> 22, BavUA 97 -> 38 within 18 frames of a human contact. On en9
plain v3 lost serve recall (0.95 -> 0.67); augmentation restored most of it
(0.86).

Old hall, gold `Khe4P8QcJkg_5_4k` held out (trained on the other two gold
videos and all three halls): v2 F1 0.921 / typed micro 0.821 / macro 0.733;
v3+aug 0.908 / 0.830 / 0.772. No material regression.

## Candidate

`contact_spotter_v3_aug_all_halls.pt` in the experiment directory: v3+aug on
all six sources, deterministic, five seeds, SHA256
`51fb5f22272cfd512dabd7a07d856bb481cdcaa3b3abd2cd44b89c99e3cbd8d6`. It loads
through `ContactSpotter.run` on full analyses (schema `court_relative_v3`,
decode ok). It has no held-out score of its own; quote the folds above. Its
training-fit on BavUA/Friday (recall 1.0, precision 0.64/0.55) is
memorisation, and the lower precision than the held-out folds is a warning:
check it on an independently labelled segment before any promotion. Not
registered or promoted.

## Independent test: hall B (2026-12-07)

`ots3jpQUUAc` 15:00-25:00 (hall B: elevated, oblique, fisheye; never used in
any training or adaptation). The user calibrated the court in the viewer and
labelled 97 contacts and 17 pause ranges afterwards; production and candidate
predictions were saved before labelling
(`D:/videos_for_analysis_TM/holdout_hallB_ots3_20261130_v1`). Production run:
ball v3 at imgsz 3840, production spotter `spotter_20261129_v1`.

| Model (none saw hall B) | F1 / typed | with W=12 merge | block-aware merge |
|---|---:|---:|---:|
| Production spotter (warm-started adaptation) | 0.764 / 0.659 | 0.904 / 0.794 | 0.879 / 0.773 |
| v3+aug all-halls candidate (deterministic) | 0.742 / 0.666 | 0.915 / 0.830 | 0.848 / 0.762 |
| Same-recipe fold: v2 | 0.690 / 0.596 | 0.869 / 0.765 | 0.854 / 0.744 |
| Same-recipe fold: v2+aug | 0.709 / 0.637 | 0.875 / 0.802 | - |
| Same-recipe fold: v3 | 0.762 / 0.691 | 0.881 / 0.806 | - |
| Same-recipe fold: v3+aug | 0.774 / 0.696 | 0.904 / 0.809 | 0.856 / 0.770 |

* With the same from-scratch recipe, v3+aug beats v2 on hall B as in the
  folds (+0.08 F1, +0.10 typed). The warm-started production spotter matches
  v3+aug; the shipped candidate scores 0.032 below the fold model trained on
  the same sources, which bounds seed/run noise at roughly that size.
* **Event merge.** Most false positives are second events within a few frames
  of a real contact. Keeping only the most confident event within 12 frames
  (W tuned on the friday/bavua/en9 folds only, then applied unchanged) lifts
  every model on hall B to 0.87-0.92 F1. On gold Khe4 it raises detection F1
  (v2 0.921 -> 0.936, v3+aug 0.908 -> 0.919) but lowers typed macro F1
  (0.733 -> 0.695, 0.772 -> 0.694) because real attack->block pairs merge.
  Exempting blocks keeps gold macro unchanged but gives back about half of the
  hall-B gain. Not implemented in production.
* Pose on hall B repeats the far-side gap (median 3 far players). Contact side
  abstains (`camera_not_end_on`); contact-author side 0.894 on 94 matches.

## Production recipe: gold pretrain + fine-tune (2026-12-07)

`hall_holdout_spotter.py twostage`: stage 1 gold only, from scratch, 8 epochs,
lr 1e-3; stage 2 gold + training halls, 4 epochs, lr 1e-4, clip 1, stride 60,
normalisation frozen from stage 1 (the adaptation round-3 recipe). Three
independent 3-member ensembles per cell, each new hall held out in turn,
hall B never trained on. Six workers ran in parallel (the TCN is CPU-bound;
GPU 17 % -> 80 %). Mean (min-max) over runs, F1 / typed F1:

| Held out | v2 raw | v3+aug raw | v2 + 0.2 s merge | v3+aug + 0.2 s merge |
|---|---:|---:|---:|---:|
| Hall B | 0.732 / 0.634 | 0.767 / 0.721 | 0.854 (0.841-0.874) / 0.747 | 0.835 (0.802-0.856) / 0.787 |
| Friday | 0.736 / 0.691 | 0.755 / 0.711 | 0.784 / 0.742 | 0.779 / 0.734 |
| BavUA | 0.758 / 0.658 | 0.872 / 0.787 | 0.848 / 0.741 | 0.913 / 0.828 |
| en9 | 0.786 / 0.730 | 0.821 / 0.758 | 0.886 / 0.826 | 0.891 / 0.832 |
| **Mean** | 0.753 / 0.678 | 0.804 / 0.744 | 0.843 / 0.764 | 0.855 / 0.795 |

With the production merge most of the detection gain is shared by both
schemas (+0.012 mean F1); v3+aug keeps a typing gain (+0.031 typed, +0.040
on hall B) and a large BavUA gain, and is level on Friday/en9. On hall B
detection is 0.019 lower, inside the run spread. Gold is in stage 1 of every
run, so this experiment has no gold regression check (see the from-scratch
Khe4 fold above).

## From scratch vs two-stage (2026-12-07)

`--recipe scratch`: one stage on gold + training halls together (8 epochs,
lr 1e-3, stride 30), no intermediate checkpoint. Same three runs per cell;
the gold Khe4 fold leaves Khe4 out of every stage, including the two-stage
pretrain. Mean over runs with the production 0.2 s merge, F1 / typed F1
(gold also typed macro):

| Variant / recipe | New halls mean | Hall B | Friday | BavUA | en9 | Gold Khe4 |
|---|---:|---:|---:|---:|---:|---:|
| v2 two-stage | 0.843 / 0.764 | 0.854 / 0.747 | 0.784 / 0.742 | 0.848 / 0.741 | 0.886 / 0.826 | 0.941 / 0.843, m 0.819 |
| v2 scratch | 0.830 / 0.750 | 0.853 / 0.757 | 0.731 / 0.699 | 0.863 / 0.735 | 0.871 / 0.808 | 0.944 / 0.841, m 0.782 |
| v3+aug two-stage | 0.855 / 0.795 | 0.835 / 0.787 | 0.779 / 0.734 | 0.913 / 0.828 | 0.891 / 0.832 | 0.920 / 0.821, m 0.753 |
| **v3+aug scratch** | **0.861 / 0.803** | 0.848 / 0.789 | 0.797 / 0.745 | 0.919 / 0.855 | 0.880 / 0.823 | 0.917 / 0.824, m 0.751 |

* For v3+aug the recipe barely matters; from scratch is marginally best on
  new halls with a tighter hall-B spread (0.84-0.86). For v2 the two-stage
  recipe is clearly better (Friday 0.731 -> 0.784).
* Trade-off: v3+aug is +0.02-0.04 on new halls (mostly typing) and about
  -0.02 F1 / -0.02 typed on the old 1 m gold hall in every run. A likely
  cause is the gold calibration itself (its court quad covers a thin band and
  reads a 14.7 m net span), which the court-relative channels depend on.

Shippable from-scratch candidate: `contact_spotter_v3_aug_scratch_all_halls_3m.pt`
(gold + friday + bavua + en9, 3 members, deterministic, SHA256
`ff9aa130a579d279aa9936b5321430faaae2fb88c6a9f199d418b461a26e6c80`). Hall B
through `ContactSpotter.run` with the merge, same saved analysis: production
spotter F1 0.862 / typed 0.756 (90 TP / 22 FP / 7 FN); candidate 0.860 / 0.792
(89 / 21 / 8). It has no gold score of its own (gold is in its training);
the Khe4 fold above estimates about -0.02 F1 there. Not promoted.

## Limits

One 5-seed ensemble per cell; seed variance was not measured, so the en9
differences (+/-0.03) are within plausible noise, Friday/BavUA (+0.08/+0.14)
are not. Three partial halls, one camera each; en9 is a different camera
type (broadcast upload). Folds use the analyses' own court calibration;
BavUA's is an analyst estimate. The four-class sequence model was not
changed.
