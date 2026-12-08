"""Volleyball-rule joint decoding of contact authors (cache-only experiment).

Replays the frozen 2026-11-14 contact-author comparison features
(``results/contact_author_methods_20261114_v1/features/*.pkl``) with the stored
leave-one-video-out (LOVO) fold models, and replaces the per-contact argmax by a
joint decode that uses volleyball rules:

- ``repeat``: one player cannot touch twice in a row within a near-side
  possession (a block touch does not count). Viterbi over each possession.
- ``setter``: an unsupervised per-video setter prior. The soft distribution of
  person scores over this video's ``set`` contacts (no labels) reweights the
  ``set`` emissions; optionally discourages the setter on receptions.
- ``serve``: consecutive near-side serves with no far-side serve between them
  are one serving term and share one server; adjacent terms have different
  servers (rotation). Viterbi over terms.

Team decisions (near side vs other team) are unchanged: rules only reassign the
person among near-side contacts. Known-contact control as in the comparison:
human contact frames/types are supplied. No model is trained here; no source
annotation, cache, model or dataset is written.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import itertools
import json
import pickle
from pathlib import Path
import sys

import numpy as np

WORKTREE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKTREE))

from src.tracking.contact_author_person_ranker import base_type, chain_posterior, rally_chains  # noqa: E402

EPS = 1e-6


# ---------------------------------------------------------------- inputs

def load_models(fold_path: Path, sources):
    import joblib
    folds = joblib.load(fold_path)
    lovo = {}
    for (train, family, view), value in folds.items():
        if family != "hgb" or view != "soft" or len(train) != 9:
            continue
        held = sorted(set(sources) - {str(t) for t in train})
        if len(held) == 1:
            rankers, teams, _, transitions = value
            lovo[held[0]] = {"heads": rankers, "team_models": teams, "transitions": transitions}
    return lovo


def model_scores(bundle, features, contacts, vid):
    emission = np.mean([m.predict_proba(features["global_features"])[:, 1] for m in bundle["team_models"]], axis=0)
    posterior = chain_posterior(contacts, emission, bundle["transitions"], {vid})
    scores = [np.mean([m.predict_proba(x)[:, 1] for m in bundle["heads"]], axis=0)
              for x in features["candidate_features"]]
    return posterior, scores


def load_item(path):
    with Path(path).open("rb") as stream:
        return pickle.load(stream)


def prepare(items, lovo, variant, fps):
    """Per-video decoding inputs: contacts, near posterior, normalised person probabilities."""
    out = {}
    for vid, item in items.items():
        features = item["variants"][variant]["features"]
        posterior, scores = model_scores(lovo[vid], features, item["contacts"], vid)
        people = list(features["options"][:-1])
        probs = np.array([np.clip(np.asarray(s[:-1], float), EPS, None) for s in scores])
        probs = probs / probs.sum(axis=1, keepdims=True)
        out[vid] = {"contacts": item["contacts"], "truth": item["truth"], "posterior": np.asarray(posterior),
                    "people": people, "probs": probs, "mapping": item["mapping"],
                    "human": variant == "human_photos", "fps": fps.get(vid, 30.)}
    return out


# ---------------------------------------------------------------- decoding

def viterbi(log_emit, pair_penalty):
    """log_emit: [T, K]; pair_penalty(t, a, b) -> additive log term for step t-1 -> t."""
    T, K = log_emit.shape
    score = log_emit[0].copy(); back = np.zeros((T, K), int)
    for t in range(1, T):
        trans = np.array([[pair_penalty(t, a, b) for b in range(K)] for a in range(K)])
        total = score[:, None] + trans
        back[t] = total.argmax(axis=0)
        score = total.max(axis=0) + log_emit[t]
    path = [int(score.argmax())]
    for t in range(T - 1, 0, -1):
        path.append(int(back[t][path[-1]]))
    return path[::-1]


def possessions(contacts, near):
    """Runs of consecutive near-side contacts inside one rally chain."""
    runs = []
    for chain in rally_chains(contacts):
        current = []
        for i in chain:
            if near[i]:
                current.append(i)
            elif current:
                runs.append(current); current = []
        if current:
            runs.append(current)
    return runs


def serve_terms(contacts, near, fps=30., max_gap_s=36.):
    """Near-side serves grouped into serving terms, with the reason each term ended.

    A term ends at a far-side serve (side-out: the next near term has a new,
    rotated server), or when the next near serve comes more than ``max_gap_s``
    later (unseen rallies, a timeout or a set break: the server may or may not
    change). Returns ``(terms, side_out)``; ``side_out[j]`` says whether a
    far-side serve separates term ``j`` from term ``j + 1``.
    """
    order = sorted(range(len(contacts)), key=lambda i: contacts[i]["frame"])
    terms, side_out, current, far_seen = [], [], [], False
    for i in order:
        if base_type(contacts[i]["type"]) != "serve":
            continue
        if not near[i]:
            far_seen = True
            continue
        if current and (far_seen or contacts[i]["frame"] - contacts[current[-1]]["frame"] > max_gap_s * fps):
            terms.append(current); side_out.append(far_seen); current = []
        far_seen = False
        current.append(i)
    if current:
        terms.append(current)
    return terms, side_out


def setter_prior(data, near):
    """Unsupervised: mean person distribution over this video's near-side set contacts."""
    rows = [data["probs"][i] for i, c in enumerate(data["contacts"])
            if near[i] and base_type(c["type"]) == "set"]
    if len(rows) < 3:
        return None
    q = np.mean(rows, axis=0)
    return q / q.sum()


def decode(data, cfg):
    contacts, probs = data["contacts"], data["probs"]
    near = data["posterior"] >= .5
    log_p = np.log(probs + EPS)
    emit = log_p.copy()
    if cfg.get("setter_beta"):
        q = setter_prior(data, near)
        if q is not None:
            for i, c in enumerate(contacts):
                t = base_type(c["type"])
                if t == "set":
                    emit[i] += cfg["setter_beta"] * np.log(q + EPS)
                elif t in {"reception", "serve"} and cfg.get("setter_reception"):
                    emit[i] += cfg["setter_reception"] * np.log(1 - q + EPS)
    choice = emit.argmax(axis=1)
    fixed = {}
    if cfg.get("serve_term"):
        terms, side_out = serve_terms(contacts, near, data["fps"], cfg.get("serve_gap_s", 36.))
        if terms:
            term_emit = np.array([emit[t].sum(axis=0) for t in terms])
            adjacent = cfg.get("serve_adjacent", 0.)
            path = viterbi(term_emit, lambda t, a, b: -adjacent if a == b and side_out[t - 1] else 0.)
            for term, k in zip(terms, path):
                for i in term:
                    choice[i] = k; fixed[i] = k
    if cfg.get("repeat"):
        for run in possessions(contacts, near):
            if len(run) < 2:
                continue
            e = emit[run].copy()
            for j, i in enumerate(run):
                if i in fixed:
                    e[j] = -1e9; e[j, fixed[i]] = 0.
            def pen(t, a, b, run=run):
                if a != b or base_type(contacts[run[t - 1]]["type"]) == "block":
                    return 0.
                return -cfg["repeat"]
            for j, k in zip(run, viterbi(e, pen)):
                choice[j] = k
    out = []
    for i in range(len(contacts)):
        out.append("other_team" if not near[i] else data["people"][choice[i]])
    return out


# ---------------------------------------------------------------- scoring

def label(pred, data):
    if pred == "other_team" or data["human"]:
        return pred
    return data["mapping"].get(pred, "unmapped:" + pred)


def rows_for(decoded, data, vid):
    rows = []
    for c, pred in zip(data["truth"], decoded):
        truth = c["author"]["player_id"] if c["author"]["decision"] == "player" else "other_team"
        rows.append({"video_id": vid, "id": c["id"], "frame": c["frame"], "type": c["type"],
                     "truth": truth, "predicted": label(pred, data), "raw": pred})
    return rows


def score(rows):
    named = [r for r in rows if r["truth"] != "other_team"]
    assigned = [r for r in rows if r["predicted"] != "other_team"]
    correct = sum(r["truth"] == r["predicted"] for r in named)
    return {"named": len(named), "correct": correct, "recall": correct / max(len(named), 1),
            "precision": correct / max(len(assigned), 1),
            "author_or_other": sum(r["truth"] == r["predicted"] for r in rows) / max(len(rows), 1)}


def by_type(rows):
    out = {}
    for t in sorted({base_type(r["type"]) for r in rows}):
        part = [r for r in rows if base_type(r["type"]) == t and r["truth"] != "other_team"]
        if part:
            out[t] = [sum(r["truth"] == r["predicted"] for r in part), len(part)]
    return out


def paired(a, b):
    """Named contacts: (b right & a wrong, a right & b wrong), exact two-sided sign test p."""
    from math import comb
    key = {r["id"]: r for r in a}
    win = lose = 0
    for r in b:
        if r["truth"] == "other_team":
            continue
        x, y = key[r["id"]]["predicted"] == r["truth"], r["predicted"] == r["truth"]
        win += y and not x; lose += x and not y
    n = win + lose; k = min(win, lose)
    p = min(1., 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.
    return win, lose, p


# ---------------------------------------------------------------- diagnostics

def truth_rule_check(items, fps):
    """How often human truth itself violates each rule (rules must be near-true)."""
    repeat = repeat_total = term_split = term_total = adj_same = adj_total = 0
    for vid, item in items.items():
        contacts = item["contacts"]
        authors = [c["author"]["player_id"] if c["author"]["decision"] == "player" else None for c in item["truth"]]
        near = np.array([a is not None for a in authors])
        for run in possessions(contacts, near):
            for a, b in zip(run, run[1:]):
                if base_type(contacts[a]["type"]) == "block":
                    continue
                repeat_total += 1; repeat += authors[a] == authors[b]
        terms, side_out = serve_terms(contacts, near, fps.get(vid, 30.))
        for t in terms:
            if len(t) > 1:
                term_total += 1; term_split += len({authors[i] for i in t}) > 1
        for t1, t2, out in zip(terms, terms[1:], side_out):
            if out:
                adj_total += 1; adj_same += authors[t1[0]] == authors[t2[0]]
    return {"repeat_violations": [repeat, repeat_total], "split_terms": [term_split, term_total],
            "adjacent_terms_same_server": [adj_same, adj_total]}


CONFIGS = {
    "argmax": {},
    "repeat": {"repeat": 4.},
    "setter": {"setter_beta": 1.},
    "setter_rec": {"setter_beta": 1., "setter_reception": 1.},
    "serve": {"serve_term": True, "serve_adjacent": 4.},
    "repeat_setter": {"repeat": 4., "setter_beta": 1.},
    "all": {"repeat": 4., "setter_beta": 1., "serve_term": True, "serve_adjacent": 4.},
    "all_rec": {"repeat": 4., "setter_beta": 1., "setter_reception": 1., "serve_term": True, "serve_adjacent": 4.},
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True, help="Main checkout holding results/")
    p.add_argument("--features", type=Path, default=None)
    p.add_argument("--folds", type=Path, default=None)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--ground-truth", type=Path, default=None, help="Benchmark ground_truth.json (fps only)")
    p.add_argument("--variants", nargs="*", default=["auto_gallery", "human_photos"])
    p.add_argument("--grid", action="store_true", help="Also report a small dev-set sensitivity grid")
    args = p.parse_args()
    features = args.features or args.root / "results/contact_author_methods_20261114_v1/features"
    folds = args.folds or (args.root / "results/worktrees/contact-author-learning/results/"
                           "contact_expanded_training_20261106_v1/authors_all_sides/fold_models.joblib")
    items = {path.stem: load_item(path) for path in sorted(features.glob("*.pkl"))}
    lovo = load_models(folds, list(items))
    gt = args.ground_truth or args.root / "results/contact_system_benchmark_20261114_v1/ground_truth.json"
    videos = json.loads(gt.read_bytes())["videos"]
    videos = videos.values() if isinstance(videos, dict) else videos
    fps = {v["video_id"]: float(v["fps"]) for v in videos}
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {"truth_rule_check": truth_rule_check(items, fps), "results": {}}
    print("truth rule check:", summary["truth_rule_check"])
    configs = dict(CONFIGS)
    if args.grid:
        for r, b, s in itertools.product((1., 2., 4., 8.), (.5, 1., 2.), (2., 4.)):
            configs[f"grid_r{r:g}_b{b:g}_s{s:g}"] = {"repeat": r, "setter_beta": b, "serve_term": True,
                                                     "serve_adjacent": s}
    for variant in args.variants:
        data = prepare(items, lovo, variant, fps)
        all_rows = {}
        for name, cfg in configs.items():
            rows = []
            for vid, d in data.items():
                rows.extend(rows_for(decode(d, cfg), d, vid))
            all_rows[name] = rows
        base = all_rows["argmax"]
        for name, rows in all_rows.items():
            s = score(rows); w, l, pv = paired(base, rows)
            s.update({"vs_argmax": {"win": w, "lose": l, "p": pv}, "by_type": by_type(rows),
                      "per_video": {vid: score([r for r in rows if r["video_id"] == vid])["correct"]
                                    for vid in data}})
            summary["results"][f"{variant}/{name}"] = s
            print(f"{variant:13} {name:24} {s['correct']:4d}/{s['named']} {s['recall']:.3f} "
                  f"prec {s['precision']:.3f} +{w}/-{l} p={pv:.3f}  "
                  + " ".join(f"{t}:{a}/{n}" for t, (a, n) in s["by_type"].items()), flush=True)
            if not name.startswith("grid_"):
                (args.output / "rows").mkdir(exist_ok=True)
                (args.output / "rows" / f"{variant}__{name}.json").write_text(json.dumps(rows, indent=1))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
