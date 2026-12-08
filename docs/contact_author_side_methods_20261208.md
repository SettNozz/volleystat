# Contact author: near player sent to the other team — 2026-12-08

The question is how to stop calling a near-side player's touch "other team".

Experiment on 15 author-labelled sources: 1,714 contacts, 880 named near-side
authors and 834 far-side contacts.
- Development: the ten videos; scored by the LOVO fold.
- Held-out: five blind halls; scored by the final fit.

Every parameter is chosen leave one source out.

Script: `scripts/evaluation/contact_author_side_methods.py`. Outputs:
- `results/contact_author_side_methods_20261208_v2/` (table, summary);
- production path: `results/contact_author_near_threshold_20261208_{0.5,0.45}/`.

## Errors at the shipped threshold (near posterior < 0.5 → other team)

- 46 near → other and 48 far → near.
- Both are dig (18 / 17), attack (12 / 12) and set (9 / 10).
- In 42 of the 46, a near-side pose is within 0.3 body heights of the ball.
  But 77% of far contacts also have one: players overlap at the net in 2D.
- 29 of the 46 have a posterior between 0.3 and 0.5.

## Methods (all 1,714 contacts)

| Method | Near → other | Far → near | Named correct | All correct |
|---|---|---|---|---|
| shipped, posterior ≥ 0.5 | 46 | 48 | 691 | 1477 |
| **posterior ≥ 0.45 (threshold chosen LOSO: 0.44–0.46 in every fold)** | **29–30** | **57–58** | **701–703** | 1477–1480 |
| posterior ≥ 0.40 | 24 | 62 | 706 | 1478 |
| logistic stack: posterior + ranker scores + distance | 43 | 43 | 693 | 1484 |
| logistic stack + ball-size side | 41 | 44 | 695 | 1485 |
| HGB stack + ball-size side + ball-size motion | 41 | 40 | 697 | 1491 |
| override: near pose ≤ d body heights and ranker ≥ s | 38 | 67 | 698 | 1465 |

## Cues that do not help

Ball size against the net-plane size (`contact_side`):
- available on only 8 of 15 sources: four development videos lack net floor
  geometry, and en9/BavUA/Friday fail the size-agreement check;
- where available, 84% per contact and 88% per possession, against 94% for the
  HMM;
- on the HMM's errors it is right 32/55.

FSM `current_team` at the contact: chance level.

Ball-size motion (box growth before and shrink after the contact, no
calibration needed) separates sides on these contacts:
- serve depart +0.22 vs −0.09;
- reception approach +0.11 vs −0.11;
- attack depart +0.07 vs −0.04.

The HMM already gets serves and receptions right, and the motion cue is flat on
digs and sets, so its net gain is small.

## Production path (runtime ranked + off-frame server rule)

`check_offframe_server_runtime.py --near-threshold`. The runtime constant is
`NEAR_SIDE_THRESHOLD`. Its default is 0.45 since 2026-12-08, by user decision.

| Split | Threshold | Named correct | Near → other | Far → near |
|---|---|---|---|---|
| Held-out, 5 halls | 0.50 | 258 / 295 | 10 | 15 / 282 |
| Held-out, 5 halls | 0.45 | **261 / 295** | **6** | 18 / 282 |
| Dev (in-sample) | 0.50 | 507 / 585 | 16 | 18 / 552 |
| Dev (in-sample) | 0.45 | 508 / 585 | 15 | 23 / 552 |

## Conclusion

Lowering the threshold to 0.45 removes about a third of the near → other
errors, with total side errors unchanged. It trades them for a similar number
of far contacts given to a near player, which add opponent touches to player
statistics.

The stacked HGB is the only method that reduces both kinds of error, by about
5–8 each. It needs a new model artifact and is not promoted.

Decision 2026-12-08: the user chose 0.45 as the runtime default. Reports
record it in `parameters.near_side_threshold`.
