"""Prepare a blind contact-author project from HUMAN contact labels of held-out sources.

``--spotter-source`` instead queues every contact-spotter event of a saved result
(both sides) for a source with no human contact labels; see ``spotter_contacts``.

For each source: a saved analysis with an automatic roster (``player_identity``)
and the source's human ``full_video_annotations.json``. Contact time/type/side
come from the human event labels (frame = round(time_seconds * analysis fps)).
Only near-side (``team_b``) contacts enter the annotation queue; far-side
(``team_a``) contacts are recorded in ``other_team_contacts.json`` as other-team
authors from the same human labels. Sources used for contact-author method
selection (the 2026-11-14 benchmark manifest) are refused by name and hash.

No inference, no training, no source rewrite. Author labels start empty.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from action_recognition.annotator.contact_author_dataset import (SCHEMA, AnnotationStore, fingerprint_file,  # noqa: E402
                                                                 now, write_new)
from action_recognition.annotator.contact_author_expansion import proposed_roster  # noqa: E402
from src.tracking.player_contacts import CONTACT_TYPES  # noqa: E402

NEAR, FAR = "team_b", "team_a"
# Serves recovered from the serve-probability peak are part of the production list.
SPOTTER_SOURCES = {"dense_contact_spotter", "spotter_serve_probability_peak"}


def human_contacts(labels_path, stem, fps, available):
    """Human contacts on the analysis timebase, one row per analysis frame.

    Labels that land on one analysis frame are one contact: their types are
    joined ("dig / set"). If they disagree on the side, the contact is queued
    as near-side with ``side_conflict`` so the author decision (a player or
    "other team") resolves it. Human source labels are never rewritten.
    """
    data = json.loads(Path(labels_path).read_bytes())
    groups = {}
    for a in data["annotations"]:
        kind = a.get("event_type")
        if kind not in CONTACT_TYPES or a.get("label_source") != "human" or a.get("team_side") not in {NEAR, FAR}:
            raise ValueError(f"Unexpected human label: {a.get('annotation_id')} {kind} {a.get('team_side')}")
        frame = int(round(float(a["time_seconds"]) * fps))
        if frame not in available:
            raise ValueError(f"Human contact outside the analysed frames: {a['annotation_id']} f{frame}")
        groups.setdefault(frame, []).append(a)
    rows = []
    for frame, labels in sorted(groups.items()):
        types = sorted({a["event_type"] for a in labels})
        sides = {a["team_side"] for a in labels}
        ids = [a["annotation_id"] for a in labels]
        key = f"{stem}:{frame}:{','.join(ids)}"
        rows.append({"id": f"{stem}:human:f{frame}:" + hashlib.sha256(key.encode()).hexdigest()[:10],
                     "video_id": stem, "frame": frame, "type": " / ".join(types), "raw_types": types,
                     "clip_ids": [], "annotation_ids": ids, "original_frames": [a.get("frame") for a in labels],
                     "review_ids": [], "timing_verified": True, "timing_source": "human_full_video_annotation",
                     "event_label_source": "human", "event_verified": True, "author_label_source": None,
                     "team": "b" if NEAR in sides else "a", "side_conflict": len(sides) > 1})
    return rows, data


def spotter_contacts(stats_path, stem, available):
    """Contact-spotter events of a saved result, all queued for a human decision.

    For a source without human contact labels. The side is not trusted: every
    event is queued, and the human answers with a player, "other team" or "not a
    contact". The automatic ball-size side stays only as ``side_hint``.
    """
    stats = json.loads(Path(stats_path).read_bytes())
    spotter = stats.get("contact_spotter") or {}
    if not spotter.get("diagnostics"):
        raise ValueError(f"{stem}: stats carry no contact-spotter run")
    rows = []
    for index, e in enumerate(stats["all_events"]):
        frame = int(e["frame"])
        if e["type"] not in CONTACT_TYPES or e.get("source") not in SPOTTER_SOURCES or frame not in available:
            raise ValueError(f"{stem}: unexpected spotter event {index} {e['type']} f{frame}")
        key = f"{stem}:{frame}:{index}"
        rows.append({"id": f"{stem}:spotter:f{frame}:" + hashlib.sha256(key.encode()).hexdigest()[:10],
                     "video_id": stem, "frame": frame, "type": e["type"], "raw_types": [e["type"]],
                     "clip_ids": [], "annotation_ids": [], "original_frames": [frame], "review_ids": [],
                     "event_index": index, "timing_verified": False, "timing_source": "contact_spotter",
                     "event_label_source": "model", "event_verified": False, "author_label_source": None,
                     "spotter_confidence": e.get("confidence"), "side_hint": e.get("side"), "spotter_source": e.get("source"),
                     "team": "b", "side_conflict": False})
    return rows, {"checkpoint": spotter.get("checkpoint")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", nargs=3, action="append", default=[],
                   metavar=("STEM", "ANNOTATIONS_JSON", "HUMAN_LABELS_JSON"),
                   help="Source name, saved *_annotations.json with player_identity, human full_video_annotations.json")
    p.add_argument("--spotter-source", nargs=3, action="append", default=[],
                   metavar=("STEM", "ANNOTATIONS_JSON", "STATS_JSON"),
                   help="Source without human contact labels: queue every contact-spotter event of the saved "
                        "result (both sides); the human decides player / other team / not a contact")
    p.add_argument("--benchmark-manifest", type=Path, required=True,
                   help="2026-11-14 author benchmark manifest; its sources are refused")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if not args.source and not args.spotter_source:
        p.error("give --source or --spotter-source")
    if args.output.exists():
        raise SystemExit("Choose a fresh project directory")
    bench = json.loads(args.benchmark_manifest.read_bytes())
    used_names = {s["video_id"] for s in bench["sources"]}
    used_hashes = {s["video_sha256"] for s in bench["sources"]}
    sources, videos, queue, other, summary = [fingerprint_file(args.benchmark_manifest)], {}, [], [], {}
    jobs = [(s, "human") for s in args.source] + [(s, "spotter") for s in args.spotter_source]
    for (stem, ann_path, labels_path), kind in jobs:
        ann_path, labels_path = Path(ann_path), Path(labels_path)
        ann = json.loads(ann_path.read_bytes())
        identity = ann.get("player_identity") or {}
        if not identity.get("gallery_keys"):
            raise ValueError(f"{stem}: analysis has no automatic roster (player_identity.gallery_keys)")
        video = Path(ann["original_video_path"])
        video_source = fingerprint_file(video)
        if stem in used_names or video.stem in used_names or video_source["sha256"] in used_hashes:
            raise ValueError(f"{stem}: source was used for contact-author method selection")
        cap = cv2.VideoCapture(str(video))
        try:
            ok = cap.isOpened() and (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) \
                == (ann["frame_width"], ann["frame_height"]) and abs(cap.get(cv2.CAP_PROP_FPS) - ann["fps"]) <= .05
        finally:
            cap.release()
        if not ok:
            raise ValueError(f"{stem}: video geometry/fps differ from the analysis")
        available = {r["f"] for r in ann["frames"]}
        if kind == "human":
            rows, _ = human_contacts(labels_path, stem, float(ann["fps"]), available)
        else:
            rows, _ = spotter_contacts(labels_path, stem, available)
        near = [r for r in rows if r["team"] == "b"]
        far = [{**r, "author": {"decision": "other_team", "label_source": "human_event_team_side",
                                "verified": True}} for r in rows if r["team"] == "a"]
        roster = proposed_roster(ann, near[0]["frame"])
        ann_source, labels_source = fingerprint_file(ann_path), fingerprint_file(labels_path)
        sources.extend((ann_source, labels_source))
        queue.extend(near); other.extend(far)
        videos[stem] = {"video_id": stem, "name": stem, "fps": ann["fps"], "width": ann["frame_width"],
                        "height": ann["frame_height"], "num_frames": max(available) + 1,
                        "video_source": video_source, "annotations_source": ann_source,
                        ("human_event_labels" if kind == "human" else "spotter_events"): labels_source,
                        "contact_source": kind, "target_side": "b", "initial_roster": roster,
                        "contact_count": len(near)}
        summary[stem] = {"contact_source": kind, "near_contacts": len(near), "other_team_contacts": len(far),
                         "proposed_people": len(roster["players"]),
                         "near_per_type": dict(Counter(r["type"] for r in near))}
        print(f"{stem}: {len(near)} near-side contacts to label, {len(far)} other-team, "
              f"{len(roster['players'])} roster cards", flush=True)
        del ann
    args.output.mkdir(parents=True)
    scope = {"preparation": "contact_author_holdout_human_contacts_v1",
             "purpose": "held-out evaluation of frozen contact-author decoding (2026-12-08)",
             "label_provenance": "human contact time/type/side (--source) or unverified contact-spotter "
                                 "events of both sides (--spotter-source); author labels start empty",
             "excluded_sources": sorted(used_names), "model_inference": False, "training": False,
             "source_rewrite": False, "videos": summary}
    project = {"schema": SCHEMA, "created_at": now(), "source_manifest_sha256": sources[0]["sha256"],
               "source_scope": scope, "sources": sources, "videos": videos, "contacts": queue, "excluded": [],
               "initial_author_labels": 0, "training": False,
               "evaluation_scope": "held-out sources never used for contact-author training or method selection",
               "roster_policy": "per-video confirmed people; automatic photo proposals, explicit substitutes"}
    write_new(args.output / "project.json", project)
    write_new(args.output / "other_team_contacts.json", other)
    AnnotationStore(args.output).initialize()
    print(json.dumps({"project": str(args.output.resolve()), "queue": len(queue), "other_team": len(other)}, indent=2))
    print(f'Open: python -m action_recognition.annotator.contact_author_annotator --project "{args.output.resolve()}" --port 5070')


if __name__ == "__main__":
    main()
