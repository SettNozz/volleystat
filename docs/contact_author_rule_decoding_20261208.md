# Contact-author rule decoding — 2026-12-08

Question: do volleyball rules, applied when choosing the contact author, raise
the near-side exact-person accuracy without new inference?

## Protocol

- Script: `scripts/evaluation/contact_author_rule_decoding.py` (cache-only, no
  training). Inputs: the frozen feature pickles of
  `results/contact_author_methods_20261114_v1/features/` and the stored LOVO fold
  models of `contact_expanded_training_20261106_v1/authors_all_sides`. Same 1,137
  human contacts and 585 named near-side authors as
  `docs/contact_author_method_comparison_20261114.md`; known-contact control.
- Team decisions are unchanged (team HMM posterior >= 0.5). Rules only reassign
  the person among near-side contacts.
- `argmax` reproduces the comparison exactly: 437/585 (automatic + gallery),
  483/585 (human photo roster).
- Output: `results/contact_author_rule_decoding_20261208_v1/` (`summary.json`,
  `rows/`, `frozen_config.json`).

Rules:

- `repeat`: Viterbi over each near-side possession; the same person twice in a
  row costs `repeat` (log units), except after a block touch.
- `setter`: unsupervised per-video setter prior, the mean normalised person
  distribution over this video's near-side `set` contacts; `set` emissions are
  multiplied by prior^`setter_beta`. No labels.
- `serve`: near-side serves form serving terms (broken by a far-side serve or a
  gap above 36 s); one server per term; a side-out between terms penalises the
  same server. Viterbi over terms.

How often human truth breaks each rule: repeat 6/259 consecutive pairs, split
serving term 0/27, same server after a side-out 1/35.

## Results (585 named, LOVO)

| Roster | Decode | Exact person | Paired vs argmax | set | reception |
|---|---|---:|---|---:|---:|
| automatic + gallery | argmax | 437 (74.7%) | — | 94/147 | 87/101 |
| automatic + gallery | repeat | 442 | +6/−1, p=0.13 | 97 | 88 |
| automatic + gallery | setter | 441 | +5/−1, p=0.22 | 98 | 87 |
| automatic + gallery | serve | 436 | +0/−1 | 94 | 87 |
| automatic + gallery | **repeat + setter** | **445 (76.1%)** | **+9/−1, p=0.021** | 100 | 88 |
| human photos | argmax | 483 (82.6%) | — | 115/147 | 87/101 |
| human photos | **repeat + setter** | **491 (83.9%)** | +11/−3, p=0.057 | 122 | 87 |

A grid over repeat 1–8, setter 0.5–2 and serve 2–4 stays at +3..+8
(automatic) and −1..+8 (human): the gain does not hinge on tuning. No video gets
worse with repeat + setter on the automatic roster.

Findings:

- The gain is real but small (+8, 1.4 pp), mostly on `set`. It does not touch
  the roster gap (437 → 483), which remains the main lever.
- The serve rule gives nothing: serve errors are a whole serving term given to
  the wrong automatic ID (TcUru P8 → P6 four times, X6J P13 → P1), and pooling
  wrong evidence does not fix it. Far serves predicted as near also break terms.
- A three-touch limit is not checkable on these labels: 7 human possessions
  have four touches because the opponent touch between them is unlabelled.

## Held-out check (2026-12-08)

Sources never used for author training or method selection: `en9RD3w5Kw8`
set 1 (Hall A, 2–607 s) and BavUA `GX010428` (full chapter). Contact
time/type/side are the human event labels; near-side authors were labelled
blind in the contact-author annotator (68 + 72 = 140 named, all `player`);
far-side contacts (120) are other team from the human side labels. Automatic
roster from `scripts/apply_player_identity.py apply` on the saved analyses
(en9: older 2026-11-28 ball model; BavUA: ball imgsz 3840). Model: promoted
final fit `expanded_20261106_v1`. Scripts: `prepare_contact_author_holdout.py`,
`contact_author_rule_decoding_holdout.py`; output
`results/contact_author_rule_decoding_20261208_v1/holdout/`.

| Roster | argmax | frozen repeat + setter | Paired |
|---|---:|---:|---|
| automatic | 121/140 (86.4%) | 120 | +0/−1 |
| automatic + gallery (production) | 119/140 (85.0%) | 120 | +1/−0 |
| human photos | 103/140 (73.6%) | 106 | +3/−0, p=0.25 |

- Held-out accuracy is higher than the development mean (85% vs 75%): both
  automatic rosters name cleanly (auto→human identity on all twelve IDs).
- The frozen decode changes 1–3 of 140 answers: no measurable effect.
  Development + held-out on the production roster: +10/−1.
- Human-photo en9 is an annotation artefact: the hand-drawn P7 substitute box
  is about 2× wider than the others (background and neighbours), and its
  generic embedding attracts 23 contacts. Not a decoding result.

## Decision

Not promoted. `repeat + setter` (repeat 4, setter 1) is frozen in
`frozen_config.json` for a held-out source that method selection never saw.
All ten sources here are development data. A +1.4 pp effect needs roughly 350
named near-side contacts to reach p < 0.05; a 10-minute segment (~45 named)
can show only direction and absence of harm.
