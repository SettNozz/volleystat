# Contact-author held-out check on three more halls — 2026-12-08

## Data

The user labelled contact authors blind, in the contact-author annotator.
Nothing was trained on these sources. The promoted model
(`expanded_20261106_v1`) never saw them, and the off-frame server rule was
designed before these labels existed.

| Source | Contacts | Contact source | Named authors | Other team |
|---|---|---|---|---|
| `yQ_S7lJgteg_2_4k` | 145 | contact spotter `spotter_20261208_v3aug`, both sides queued | 74 | 71 |
| Friday TM training | 53 near-side + 64 far-side | human event labels | 45 | 64 |
| Hall B `ots3jpQUUAc` 15:00–25:00, set 1 | 38 near-side + 27 far-side | human event labels | 36 | 27 |

Notes on the data:
- yQ has no human contact labels; the `human_393` rows for it are model/FSM
  imports. Its project was prepared with `prepare_contact_author_holdout.py
  --spotter-source`, which queues every spotter event, and the human answered
  with player, other team or not a contact.
- On yQ the spotter's ball-size side agreed with the human 131/145 (90%).
- Hall B stops at frame 10005: the set ends there and the teams swap sides.
  The cutoff is recorded in `annotation_hallB/evaluation_scope.json`, and
  `contact_author_rule_decoding_holdout.py` honours it.

Outputs:
- `results/contact_author_holdout_20261208_v2/` (features, rows, summary)
- `results/contact_author_offframe_server_20261208_v3/report.json`

## Results (named authors exact)

Roster variants, plain argmax:

| Roster | yQ | Friday | Hall B | Total |
|---|---|---|---|---|
| automatic | 69/74 | 41/45 | 21/36 | 131/155 |
| automatic + identity gallery (production) | 70/74 | 41/45 | 24/36 | **135/155 (87.1%)** |
| human photos | 67/74 | 38/45 | 18/36 | 123/155 |

- Rule decoding (`frozen`, `all`, ...) changes nothing on the gallery roster.
- With human photos, rule decoding gains up to +9, but that roster is still
  below the automatic one.

Production runtime (`check_offframe_server_runtime.py`, ranked + off-frame
server rule), all five held-out halls:

| Source | Named | Base | With rule | Serves | Fired / correct |
|---|---|---|---|---|---|
| en9 set 1 | 68 | 58 | 58 | 7 → 7 / 9 | 0 |
| BavUA GX010428 | 72 | 61 | 64 | 4 → 7 / 7 | 3 / 3 |
| yQ | 74 | 70 | 71 | 12 → 13 / 13 | 2 / 2 |
| Hall B set 1 | 36 | 24 | 24 | 3 → 3 / 5 | 0 |
| Friday | 45 | 41 | 41 | 10 → 10 / 10 | 1 / 1 |
| **Total** | 295 | 254 | **258 (87.5%)** | 36 → 40 / 44 | 6 / 6 |

- The rule's three new firings (yQ 2, Friday 1) are blind, and all are correct.
- One yQ firing fixed a wrong answer (P2 → P4); the other two agreed with the
  model.

## Hall B errors (12 of 36)

- 8 are roster errors, not ranker errors:
  - one person (human P14) is split into two automatic IDs, P2 and P7. The
    four contacts given to P7 are wrong under one-to-one naming, and would
    split the player's statistics in the viewer;
  - one person (human P15) has no automatic ID, so their four contacts went to
    teammates.
- The other 4 are confusions between teammates.
- The far side was correct 27/27.

On yQ and Friday, the errors are mostly near/far mistakes (other team chosen
for a near-side player: 4 of 8) and single teammate swaps.
