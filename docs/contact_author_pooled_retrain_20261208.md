# Contact author: pooled retraining and error anatomy — 2026-12-08

Experiment only. Nothing was promoted.

Data: 15 sources with human author labels.
- 10 development videos: 585 named contacts.
- 5 blind held-out halls: en9 set 1, BavUA GX010428, yQ, Friday, Hall B set 1;
  295 named contacts. See [held-out check](contact_author_holdout_20261208_v2.md).

## Pooled retraining (leave one source out)

Script: `scripts/evaluation/contact_author_pooled_retrain.py`. Output:
`results/contact_author_pooled_retrain_20261208_v1/`.

Each source is scored by models fitted without it.

Settings:
- Rankers: HGB soft, seeds 42/43/44, trained on the human, auto and
  auto+gallery rosters.
- Team model: ExtraTrees plus rally transitions.
- Decoding: ranked argmax, other team below 0.5.
- Scoring: automatic + gallery roster.

| Model | Dev (585) | Held-out (295) | Held-out side, all contacts |
|---|---|---|---|
| shipped (LOVO fold / final fit) | 437 | 254 | 552/577 |
| rankers refitted, development only | 438 | 256 | 552/577 |
| rankers refitted, all 14 other sources | 435 | 258 | 552/577 |
| rankers + team model, all 14 other sources | 433 | 257 | 552/577 |

About 50% more training labels changes the result by ±4 contacts. The ranker
is not limited by data.

## Where the errors are

Shipped model, automatic + gallery roster, 880 named contacts. Diagnostic
scripts were not kept.

| Error | Dev | Held-out |
|---|---|---|
| Person has no automatic ID under photo naming (mostly evaluation naming; best one-to-one naming recovers 41 on dev) | 59 | 6 |
| Near-side player called other team | 36 | 10 |
| Wrong teammate | 53 | 25 |

Wrong-teammate cases:
- In 65 of 78, the predicted player is closer to the ball in 2D. Both are
  close: median 0.20 vs 0.22 body heights.
- In 41 of 78, the true and the predicted candidates are the **same pose**. The
  touching body was found, but the gallery match gave that pose two IDs and the
  ranker named the wrong one.
- A same-pose top-2 occurs on 480 contacts in all. There the ranker is right
  404 times. Picking the lower OSNet appearance distance instead gives 386, and
  an oracle choice between the two gives 426.

## Tested and rejected

Ball-size depth check:
- Idea: the true author's ratio of ball box size to body-box height should be
  constant.
- Result: the ratio is the same for the true author and for nearby rivals. Log
  ratio median −2.24, IQR −2.44..−2.04 for authors; median −2.24, IQR
  −2.48..−1.99 for rivals.
- In swaps the true author's ratio was closer to typical in only 22/78 cases.
- Body-box height depends on posture too much.

Also rejected earlier: track-identity fusion (2026-11-14: 415 vs 437 on dev),
metric height, rule decoding, and more data (above).

## Conclusion

The remaining errors are mostly identity errors, not "who touched" errors:
- a pose with an uncertain ID;
- a person split across two automatic IDs, or missing from the roster (Hall B);
- side mistakes.

A further gain needs a better identity cue for a single pose. The obvious
candidate is the jersey number: the opt-in TrOCR jersey reads already exist.
Another ranker feature or more labels will not do it.
