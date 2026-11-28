# New-hall adaptation, round 1

Experiment workspace: `D:/videos_for_analysis_TM/adaptation_20261128_v1`.
The run produced adaptation candidates, subsequently promoted by explicit user
request. Original human review files, completed gold datasets and existing
analyses are preserved. Production deployment is described below.

## Frozen human inputs

- Ball review: 191 verified frames from sets 1, 2 and 3 of `en9RD3w5Kw8`;
  142 human boxes and 49 explicitly empty frames. Set 2 contains 63 saved
  reviews out of its 64-frame queue. Unsaved/unverified rows are excluded.
- Contacts: 123 human annotations in the first set, ending at 607.17 seconds;
  121 unique contact timestamps. Twenty explicit between-rally ranges provide
  phase labels. Conflicting raw types or sides are masked in the affected
  target dimension; original annotations remain intact.
- All four sets share the original source group `en9RD3w5Kw8` and belong to
  adaptation training. `zQwKVRi92yk` remains reserved for independent validation.
  It has no human labels yet. The two hall-B recordings remain unused.
- Immutable snapshots, source manifest fingerprints, image fingerprints and
  output provenance live inside the experiment directory.

## Detector candidate

`scripts/evaluation/adapt_new_hall.py --help` describes dataset preparation,
training, scoring and a bounded feature-video preparation command.

The detector starts from the pinned production 1920 checkpoint. It receives
all 191 new human frames plus 384 sampled legacy human frames, with seed 42.
GoPro chapter/part names are grouped by original recording number. The legacy
`video001` source is excluded entirely from this adaptation's loss; its 147
legacy validation images serve as a regression check. That source was seen by
the starting checkpoint, so this is not an untouched validation set.

The fixed budget is 12 epochs at 1920, batch 4, AdamW learning rate 0.0001,
reduced scale/mosaic augmentation, and no early stopping. `last.pt` is the
candidate; legacy regression metrics do not select a checkpoint. Before/after
scores use the same pixels, confidence thresholds and one-to-one IoU matching.
Exactly duplicated legacy label rows count once during scoring, consistent
with the detector loader. No detector target comes from interpolation,
reconstruction, model predictions or active-ball guesses.

## Event candidates

`scripts/evaluation/adapt_new_hall_events.py --help` describes partial-target
export and warm starts of the contact spotter and four-class sequence model.

The first set has no compatible ball/pose capture. Only the reviewed prefix,
plus five seconds of context, needs a new capture. A separate feature video
uses the existing manual Wide profile (112.5 degrees, balance 0.5), CUDA remap,
NVDEC and NVENC. Even native frames become 29.97 fps, matching temporal sampling
of the old event datasets. Native human timestamps divide by two with nearest
frame rounding; source annotations never change. The saved manual court setup
from the same fixed camera is copied into the experiment. This is not factory
lens calibration.

The first analysis uses the detector candidate. Missing raw ball/pose outputs
are captured into an experiment-local inference cache. Player identity,
contact-author inference and automatic net detection are disabled. Ball
reconstruction stays off. Geometry and final accepted observations supply
features, never human targets.

New continuous targets contain only human contacts and explicit human phase
ranges. All other time remains `IGNORE_INDEX`, including the rest of the
unreviewed source. Overlapping incompatible targets are masked. Identical
timestamp annotations merge with all source IDs retained. A dig/set conflict
can retain the agreed four-class `pass` target while masking its raw subtype;
a side conflict does not invent a team.

Both event models retain their starting normalization. The spotter also
retains its decoder grammar and ensemble members. Completed old gold sources
provide replay. The sequence model uses the unchanged 414-clip active manifest
as replay (410 core-class examples), plus versioned causal 120-frame features
for the new contacts. No active feature files are refreshed in place.
The sequence checkpoint's inactive-channel mask is frozen too, and is applied
after normalization in training and evaluation exactly as in streaming. This
base checkpoint masks all eight pose channels; newly present poses do not
silently enter that classifier. The contact spotter retains its full feature
contract and can use its pose channels.

## Reading results

Machine-readable comparison files are written under the experiment directory.
New-hall numbers are **training fit**, not a generalization estimate. Old gold
numbers are **regression checks**, because the starting models saw those sources.
For contact spotting, the user-reported first ten minutes form the comparison
scope; later footage remains unscored. Before/after event models use identical
detector/pose features, so that comparison isolates their changed weights.

Independent new-hall accuracy requires human labels from the reserved recording.
These checks must not be quoted as unseen-camera accuracy.

## Production promotion

The user explicitly requested production use on 2026-11-28, after the detector
regression and additional contact predictions were reported. All three model
families use their `production` aliases at registry version 2. The permanent
local bundle is `models/new_hall_20261128_v1`, including pinned deployment
sidecars. Inference does not depend on the temporary D: experiment directory.

Viewer uploads resolve the contact spotter at job start, so it follows the
same production registry policy as ball and sequence models. If MLflow is
unavailable, only cached bytes matching the configured pin are eligible;
otherwise the pinned local fallback is used. A stale or newer staging cache
cannot silently replace the selected production model.

The preserved three-video base dataset has 414 clips, 410 core examples. The
adaptation export adds 121 unique human contacts: 535 manifest clips, 531 core
examples. The source project contains 123 annotations, with conflicting
dimensions masked during export. `zQwKVRi92yk` remains reserved for validation.

Measured new-source training-fit results: detector box F1 0.212 -> 0.823;
sequence type accuracy 0.289 -> 0.826; typed contact F1 0.660 -> 0.862 at
about +/-0.2 seconds. Detector legacy-source F1 drops 0.932 -> 0.880, and
new-source unmatched/wrong-type contact predictions increase 20 -> 37.
This promotion is a user-authorized deployment decision, not independent
validation of the new hall or a claim that every model improved on every hall.

Previous weights and registry versions remain available. The permanent bundle
contains `previous_model_registry.json` and `previous_aliases.json` for rollback.
Restore only the three affected logical model entries and their previous
`production` aliases, then restart the viewer when no analysis is running.
