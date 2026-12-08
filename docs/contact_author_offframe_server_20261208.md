# Off-frame server rule — 2026-12-08

## Problem

Held-out near-side serves (en9 set 1 + BavUA GX010428, user-labelled blind)
were wrong 5/16 times. Three were BavUA: on the GoPro superview the near end
line lies below the image, so the server is not visible. The ranker then chose a
player at the net (about 1 body height from the ball), or the production
distance guard abstained. The other two were a substitute missing from the
automatic roster (en9 P7) and a gallery confusion (P3 → P4).

## Rule

`src/tracking/contact_author_runtime.py`: `serve_visibility()` plus the
`serve_visibility` argument of `ContactAuthorModel.predict_features`. Method
`offframe_server_visibility_v1`.

Conditions:

- the contact is a serve;
- the team HMM says near side;
- no candidate pose is within `OFFFRAME_SERVE_DISTANCE = 0.8` body heights of the
  ball.

When all three hold, the author becomes the on-court roster ID with the largest
gain in visibility share, from ±15 frames around the serve to 1–10 s after it.
The rule uses no labels or inference, only saved identity IDs.

## Measured

Rule-only diagnostic (`scripts/evaluation/contact_author_serve_offframe.py`,
plain argmax):

- Dev LOVO serves 91 → 92/100.
- Held-out serves 11 → 14/16.
- When it fired: correct 12/12.
- Thresholds 0.6–0.9 give the same result.

Production path (`scripts/evaluation/check_offframe_server_runtime.py`,
promoted final fit with guards; output
`results/contact_author_offframe_server_20261208_v1/report.json`):

| Split | Named authors | Serves | Fired / correct |
|---|---|---|---|
| held-out en9 + BavUA | 113 → 116 / 140 | 10 → 13 / 16 | 3 / 3 |
| dev (in-sample for the final fit) | 393 → 402 / 585 | 56 → 65 / 100 | 9 / 9 |

Every firing replaced an abstention (`label: null` from the 0.35 body-height
guard), never an existing answer.

Caveats:

- The rule was designed after inspecting the held-out serve errors, so held-out
  is not blind for it. Development (9/9) is the independent support.
- No firing came from en9, whose camera sees the whole near court.

Not fixed: substitutes missing from the roster (en9, Khe4, TcUru P7) and the
X6J P1 ↔ P13 gallery confusion.

The production guards leave many serves unresolved: dev serves are 56/100
with guards against 91/100 for plain argmax.
