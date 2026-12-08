# Player height as a contact-author feature — 2026-12-08

Question: does metric player height, from the pose skeleton and the court
homography, raise near-side exact-person accuracy of the contact-author ranker?

## Height estimator

`scripts/evaluation/player_height_separability.py` (annotations only, no
inference):

- World -> image homography from `court_corners` (front-left, front-right,
  back-right, back-left = world y -9 .. +9).
- Pinhole camera with the principal point at the image centre: the focal length
  is chosen so that world `(0, 0, net_height_m)` projects onto the tape
  (`net_tape_top`, else the calibrated `net_y`). Tape residual is 0 px on every
  video.
- Standing poses only: shoulders, hips, knees and ankles at confidence >= 0.5;
  both knee angles >= 160 deg; torso near vertical; both ankles on one level;
  box away from the frame edge. The ankle midpoint gives the floor position. The
  shoulder-midpoint height above it is solved from the camera; stature =
  shoulder / 0.818.

Absolute values read about 5–10 cm high (1.7–2.3 m). Four development videos
(`LdOg`, `qDzH`, `QhqM`, `TcUru`) have no measured tape and assume 2.43 m.
Within-video differences are what matter.

Separability by automatic roster ID (leave-one-tracklet-out nearest median;
chance 1/6):

| Source | frame sd | tracklet sd within ID | sd between IDs | nearest-ID |
|---|---:|---:|---:|---:|
| j0g (4K, gold) | 0.030 m | 0.050 m | 0.087 m | 180/337 (53%) |
| en9 set 1 (Hall A) | 0.034 m | 0.040 m | 0.040 m | 100/164 (61%) |
| BavUA GX010428 (superview) | 0.067 m | 0.168 m | 0.150 m | 34/126 (27%) |

BavUA superview is not a pinhole image: the estimate drifts 8.5 cm per metre of
court depth.

## Ranker experiment

`scripts/evaluation/contact_author_height_feature.py`:

- Inputs: the frozen 2026-11-14 comparison features (1,137 contacts, 585 named
  near-side authors, known-contact control).
- For each contact and roster option, the actor pose the runtime already selected
  gives a raw track. Its standing height within ±15 s is compared with the
  person's whole-video height.
- Columns added: `|track - person|`, the signed difference, and the standing
  frame count.
- Both arms use the identical LOVO refit (`fit_rankers`, training rosters
  human + auto + auto+gallery) and argmax decoding (`raw_hgb`).
- Output: `results/player_height_20261208_v1/lovo_v2/`.

Before any fitting, the true author's track differs from that person by a
median of 3.5 cm, against 9.1 cm for other options. The true author has the
smallest difference in only 29% of contacts (about 20% by chance).

| Roster | baseline | + height | paired |
|---|---:|---:|---|
| automatic + gallery (production) | 438/585 | 439 | +7/−6, p=1.0 |
| automatic | 430 | 431 | +5/−4, p=1.0 |
| human photos | 479 | 472 | +2/−9, p=0.065 |

## Decision

No gain; not promoted. No held-out run: nothing on development data to confirm.

- The ranker's errors are mostly confusions between people whose heights differ
  by less than the tracklet noise (4–5 cm). Teammates on these teams span only
  4–9 cm sd.
- Height is also unmeasurable at the contact itself: the player jumps, crouches
  or reaches.
- The other promising use is roster discovery (merging tracklets). The
  nearest-ID rates above (53–61% on pinhole cameras) are far below OSNet.
