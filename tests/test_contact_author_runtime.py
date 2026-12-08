"""Promoted author contract, source-bound setup, replay and default integration."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pytest

from src.tracking import contact_author_runtime as runtime


class ProbabilityHead:
    def __init__(self, constant=None): self.constant = constant
    def predict_proba(self, x):
        p = np.full(len(x), self.constant) if self.constant is not None else np.asarray(x)[:, 0]
        return np.stack([1-p, p], axis=1)


@pytest.fixture
def model(tmp_path):
    manifest = {"schema": "contact_author_expanded_candidate_v2", "selected_stage": "authors_all_sides",
        "selected_method": "expanded_soft_hgb", "source_videos": ["training"],
        "feature_views": {"all_sides": {"soft_columns": ["x"], "global_columns": ["g"]}}}
    path = tmp_path/"model.joblib"
    joblib.dump({"manifest": manifest, "heads": {"all_sides/hgb_soft": [ProbabilityHead() for _ in range(3)]},
        "team_models": [ProbabilityHead(.9) for _ in range(3)], "transitions": {}}, path)
    return runtime.ContactAuthorModel(path, expected_sha256=runtime.sha(path))


def pose(x=10, raw=1):
    return {"id": raw, "team": "a", "player_id": "old_wrong_id", "bb": [x, 0, x+20, 100],
        "kp": [[x+10, 30, .9] for _ in range(17)]}


def annotations():
    return {"fps": 30, "frame_width": 200, "frame_height": 200,
        "frames": [{"f": i, "poses": [pose(), pose(80, 2)], "ball": [20, 30]} for i in range(31)]}


def test_checksum_is_checked_before_deserializing(tmp_path, monkeypatch):
    path = tmp_path/"model.joblib"; path.write_bytes(b"not a model")
    monkeypatch.setattr(joblib, "load", lambda *_: pytest.fail("untrusted pickle was opened"))
    with pytest.raises(ValueError, match="checksum"): runtime.ContactAuthorModel(path)


def test_frozen_head_choice_and_feature_order_guard(model):
    features = {"columns": ["x"], "global_columns": ["g"], "global_features": np.ones((1, 1)),
        "candidate_features": [np.array([[.1], [.8], [.4]])], "options": ["P1", "P8", "other_team"],
        "evidence": [{pid: {"distance_body_heights": .1} for pid in ("P1", "P8")}]}
    result = model.predict_features(features, [{"frame": 10, "type": "pass", "video_id": "test"}])
    assert result[0]["label"] == "P8"
    # P8 was substituted off at frame 10: the best on-court player gets the contact.
    benched = model.predict_features(features, [{"frame": 10, "type": "pass", "video_id": "test"}],
                                     on_court={"P8": [[0, 5], [20, 40]]}, guards=True)
    assert benched[0]["label"] == "P1" and benched[0]["scores"][1] == pytest.approx(.8)
    features["columns"] = ["different"]
    with pytest.raises(ValueError, match="schema"): model.predict_features(features, [])


def test_features_ignore_author_targets_and_leave_source_poses_untouched():
    ann = annotations(); before = deepcopy(ann)
    roster = {"players": [{"player_id": p, "references": [{"frame": 15, "bbox": pose(x)["bb"]}]}
        for p, x in (("P1", 10), ("P8", 80))]}
    contacts = [{"frame": 15, "type": "attack", "video_id": "test"}]
    _, requests, _ = runtime.crop_requests(ann, contacts, roster)
    vectors = {p["key"]: np.array([1., 0.], np.float32) if p["bb"][0] == 10 else np.array([0., 1.], np.float32)
        for players in requests.values() for p in players}
    first = runtime.build_features(ann, contacts, roster, vectors)
    contacts[0]["author"] = {"player_id": "P8"}
    second = runtime.build_features(ann, contacts, roster, vectors)
    np.testing.assert_array_equal(first["candidate_features"], second["candidate_features"])
    assert ann == before and first["evidence"][0]["P1"]["raw_track_id"] == 1


def test_hard_guards_stop_borrowing_another_stable_roster_players_touch(model):
    setter = {"frame": 10, "distance_body_heights": .08,
              "roster_support": {"player_id": "P5", "strong_frames": 11}}
    features = {"columns": ["x"], "global_columns": ["g"], "global_features": np.ones((1, 1)),
        "candidate_features": [np.array([[.28], [.95], [.04]])], "options": ["P5", "P6", "other_team"],
        "evidence": [{"P5": deepcopy(setter), "P6": deepcopy(setter)}]}
    before = deepcopy(features)
    result = model.predict_features(features, [{"frame": 10, "type": "set", "video_id": "unseen"}], guards=True)[0]
    assert result["label"] == "P5" and result["actor"] == setter
    assert result["scores"][1] == pytest.approx(.95)
    assert result["eligibility_rejections"] == {"P6": "observed_roster_conflict"}
    assert features["evidence"] == before["evidence"]
    # A benched or physically distant alternative must not inherit this touch.
    result = model.predict_features(features, [{"frame": 10, "type": "set", "video_id": "unseen"}],
                                    on_court={"P5": [[20, 30]]}, guards=True)[0]
    assert result["label"] is None
    features["evidence"][0]["P5"]["distance_body_heights"] = .8
    assert model.predict_features(features, [{"frame": 10, "type": "set", "video_id": "unseen"}], guards=True)[0]["label"] is None


def test_near_side_threshold_is_045(tmp_path):
    def labelled(p_near):
        manifest = {"schema": "contact_author_expanded_candidate_v2", "selected_stage": "authors_all_sides",
            "selected_method": "expanded_soft_hgb", "source_videos": ["training"],
            "feature_views": {"all_sides": {"soft_columns": ["x"], "global_columns": ["g"]}}}
        path = tmp_path/f"model_{p_near}.joblib"
        joblib.dump({"manifest": manifest, "heads": {"all_sides/hgb_soft": [ProbabilityHead() for _ in range(3)]},
            "team_models": [ProbabilityHead(p_near) for _ in range(3)], "transitions": {}}, path)
        model = runtime.ContactAuthorModel(path, expected_sha256=runtime.sha(path))
        features = {"columns": ["x"], "global_columns": ["g"], "global_features": np.ones((1, 1)),
            "candidate_features": [np.array([[.9], [.1], [.04]])], "options": ["P1", "P2", "other_team"],
            "evidence": [{"P1": {"frame": 10, "distance_body_heights": .1}}]}
        contacts = [{"frame": 10, "type": "dig", "video_id": "unseen"}]
        return model.predict_features(features, contacts)[0]["label"]
    assert runtime.NEAR_SIDE_THRESHOLD == pytest.approx(.45)
    assert labelled(.47) == "P1"
    assert labelled(.43) == "other_team"


def test_hard_guards_abstain_on_missing_ball_or_unconfirmed_replacement(model):
    features = {"columns": ["x"], "global_columns": ["g"], "global_features": np.ones((1, 1)),
        "candidate_features": [np.array([[.9], [.1], [.04]])], "options": ["P1", "P2", "other_team"],
        "evidence": [{"P1": {"distance_body_heights": .8}, "P2": {"distance_body_heights": .1}}]}
    contacts = [{"frame": 10, "type": "attack", "video_id": "unseen"}]
    assert model.predict_features(features, contacts, guards=True)[0]["label"] is None
    features["evidence"] = [{}]
    assert model.predict_features(features, contacts, guards=True)[0]["label"] is None


def test_default_ranking_keeps_guard_reasons_as_review_flags_only(model):
    features = {"columns": ["x"], "global_columns": ["g"], "global_features": np.ones((1, 1)),
        "candidate_features": [np.array([[.28], [.95], [.04]])], "options": ["P5", "P6", "other_team"],
        "evidence": [{"P5": {"frame": 10, "distance_body_heights": .08},
                      "P6": {"frame": 10, "distance_body_heights": .08, "roster_support": {"player_id": "P5"}}}]}
    contacts = [{"frame": 10, "type": "set", "video_id": "unseen"}]
    result = model.predict_features(features, contacts, on_court={"P6": [[20, 30]]})[0]
    assert result["label"] == "P6" and result["model_player_id"] == "P6"
    assert result["review_flags"] == {"P6": "off_court"} and result["eligibility_rejections"] == {}
    assert result["confidence"] == pytest.approx(result["near_side_score"] * .95)
    assert result["score_margin"] == pytest.approx(.95 - .28)
    # Missing evidence is a flag, not an abstention.
    features["evidence"] = [{}]
    result = model.predict_features(features, contacts)[0]
    assert result["label"] == "P6" and result["review_flags"] == {"P6": "no_observed_contact_evidence"}


def test_automatic_roster_adds_spread_strong_identity_gallery_views():
    def view(x, reason, distance, pid="P1"):
        p = pose(x); p.update(team="b", player_id=pid, identity={"reason": reason, "appearance_distance": distance})
        return p
    frames = [{"f": 0, "poses": [view(10, "associated", .1)]},
              {"f": 50, "poses": [view(10, "associated", .05)]},        # too close to the seed frame
              {"f": 200, "poses": [view(10, "associated", .2)]},
              {"f": 300, "poses": [view(10, "occluded_appearance_only", .01)]},  # weak association
              {"f": 400, "poses": [view(10, "associated", .1, pid="P2")]}]       # other person's pose
    ann = {"frames": frames, "player_identity": {"side": "b", "seed": {"assignments": {"0:0": "P1"}},
        "gallery_keys": {"P1": ["0:0", "50:0", "200:0", "300:0", "400:0"]}}}
    before = deepcopy(ann)
    roster = runtime.photo_roster(ann)
    refs = roster["players"][0]["references"]
    assert [r["frame"] for r in refs] == [0, 200]
    assert refs[1]["source"] == "identity_pass_gallery" and roster["gallery"]["per_person"] == runtime.GALLERY_VIEWS
    assert ann == before


@pytest.mark.parametrize("break_support", [None, "weak", "unknown", "disagreement", "teleport", "gap", "single", "raw_none"])
def test_roster_constraints_need_strong_continuous_observations(break_support):
    frames = []
    for f in (8, 9, 10):
        p = pose(); p.update(team="b", player_id="P5", identity={"reason": "associated", "appearance_distance": .12})
        if break_support == "weak": p["identity"]["appearance_distance"] = .5
        if break_support == "unknown": p["player_id"] = None
        if break_support == "disagreement" and f == 8: p["player_id"] = "P6"
        if break_support == "teleport" and f == 10: p["bb"] = [1000, 0, 1020, 100]
        if break_support == "raw_none": p["id"] = None
        frames.append({"f": f if break_support != "gap" or f != 10 else 30, "poses": [p]})
    if break_support == "single": frames = frames[-1:]
    observations, tracks = runtime.track_segments(frames, 30)
    f = frames[-1]["f"]
    support = runtime.observed_roster_support({"frame": f, "pose_index": 0}, f, observations, tracks)
    if break_support is None:
        assert support["player_id"] == "P5" and support["strong_frames"] == 3
    else:
        assert support is None


def test_five_player_setup_keeps_actual_ids_and_substitute_references():
    ann = {"frames": [{"f": 0, "poses": [pose(i*30, i) for i in range(5)]}],
        "player_identity": {"side": "b", "max_on_court": 5, "seed": {"assignments":
            {f"0:{i}": p for i, p in enumerate(("P1", "P2", "P3", "P7", "P8"))}, "label_source": "human", "verified": True}}}
    roster = runtime.photo_roster(ann)
    assert roster["max_on_court"] == 5 and len(roster["players"]) == 5
    assert "P6" not in [p["player_id"] for p in roster["players"]]
    explicit = {**roster, "video_sha256": "wrong"}
    with pytest.raises(ValueError, match="another source"): runtime.photo_roster(ann, explicit, "actual")


def test_cache_only_missing_crop_never_loads_encoder_or_decodes_video(model, monkeypatch):
    from src.models import inference_cache as ic
    ann = annotations(); roster = {"schema": "contact_author_photo_roster_v1", "video_sha256": "source", "side": "b",
        "players": [{"player_id": "P1", "references": [{"frame": 15, "bbox": pose()["bb"]}]}]}
    monkeypatch.setattr(ic, "FrozenOSNet", lambda *_a, **_kw: SimpleNamespace())
    monkeypatch.setattr(ic, "osnet_feature_store", lambda *_a: SimpleNamespace(get=lambda *_a: None))
    monkeypatch.setattr(runtime, "NewlineCompatibleFeatures", lambda s: s)
    cache = SimpleNamespace(source={"sha256": "source"}, require=False)
    with pytest.raises(ic.CacheMiss, match="missing OSNet"):
        model.attribute(ann, [{"frame": 15, "type": "attack"}], roster=roster, cache=cache,
            require_cache=True, images=lambda *_: pytest.fail("video was decoded"))


def test_wrong_source_is_rejected_before_cache_or_image_access(model):
    ann = annotations(); ann["model_cache"] = {"source": {"kind": "video", "sha256": "original"}}
    with pytest.raises(ValueError, match="different sources"):
        model.attribute(ann, [{"frame": 15, "type": "attack"}], cache=SimpleNamespace(source={"sha256": "other"}))


def test_no_supported_contacts_produces_an_explicit_empty_report(model):
    ann = annotations(); roster = {"schema": "contact_author_photo_roster_v1", "video_sha256": "source", "side": "b",
        "players": [{"player_id": "P1", "references": [{"frame": 15, "bbox": pose()["bb"]}]}]}
    report = model.attribute(ann, [{"frame": 15, "type": "not_a_contact"}], roster=roster,
        cache=SimpleNamespace(source={"sha256": "source"}))
    assert not report["contacts"] and report["attribution"]["status"] == "no_contacts"


def test_pipeline_preserves_learned_report_in_paired_exports(tmp_path, monkeypatch):
    from src.pipeline.game_analyzer import GameAnalyzer, GameStats
    from src.tracking.player_contacts import build_player_contacts
    analyzer = GameAnalyzer.__new__(GameAnalyzer); analyzer.enable_contact_author = True
    analyzer.model_provenance = {}; analyzer.calibration = None; analyzer.net_height_m = 2.34
    stats = GameStats(video_name="test", fps=30); stats.frame_annotations = annotations()["frames"]
    stats.all_events = [{"frame": 15, "type": "attack"}]
    predicted = build_player_contacts(stats.all_events, stats.frame_annotations, 30)
    predicted.update(method=runtime.METHOD, attribution={"status": "completed", "model_resolution": {"sha256": "sha"}})
    monkeypatch.setattr(runtime, "attribute_contacts", lambda *_a, **kw: deepcopy(predicted) if kw["enabled"] else pytest.fail("default disabled"))
    analyzer._apply_contact_authors(stats, "test.webm", 200, 200)
    analyzer._save_and_print(stats, tmp_path, "test")
    for suffix in ("annotations", "stats"):
        data = json.loads((tmp_path/f"test_{suffix}.json").read_bytes())
        assert data["player_contacts"] == predicted
    assert stats.models["contact_author"]["sha256"] == "sha"


def serve_annotations():
    """P2 serves from outside the frame and walks onto the court afterwards."""
    frames = []
    for f in range(0, 400):
        poses = [dict(pose(10, 1), player_id="P1")]
        if f >= 40:
            poses.append(dict(pose(80, 2), player_id="P2"))
        frames.append({"f": f, "poses": poses, "ball": [150, 20]})
    return {"fps": 30, "frames": frames}


def serve_features(distance):
    return {"columns": ["x"], "global_columns": ["g"], "global_features": np.ones((1, 1)),
        "candidate_features": [np.array([[.9], [.1], [.04]])], "options": ["P1", "P2", "other_team"],
        "evidence": [{"P1": {"distance_body_heights": distance}}]}


def test_serve_visibility_rewards_people_who_appear_after_the_serve():
    contacts = [{"frame": 20, "type": "serve"}, {"frame": 20, "type": "set"}]
    gain = runtime.serve_visibility(serve_annotations(), contacts, ["P1", "P2"])
    assert set(gain) == {0}  # only serves
    assert gain[0]["P1"] == pytest.approx(0) and gain[0]["P2"] == pytest.approx(1)


def test_offframe_server_replaces_a_distant_candidate(model):
    contacts = [{"frame": 20, "type": "serve", "video_id": "unseen"}]
    visibility = runtime.serve_visibility(serve_annotations(), contacts, ["P1", "P2"])
    features = serve_features(1.2)
    result = model.predict_features(features, contacts, serve_visibility=visibility)[0]
    assert result["label"] == "P2" and result["actor"] is None
    assert result["serve_rule"]["method"] == runtime.OFFFRAME_SERVE_METHOD
    assert result["serve_rule"]["replaced_label"] == "P1"  # the distant ranked choice
    # With hard guards the distant P1 abstains first; the rule fills the gap.
    guarded = model.predict_features(features, contacts, guards=True, serve_visibility=visibility)[0]
    assert guarded["label"] == "P2" and guarded["serve_rule"]["replaced_label"] is None
    # A player the guards bench as off court cannot be the off-frame server.
    benched = model.predict_features(features, contacts, on_court={"P2": [[200, 400]]}, guards=True,
                                     serve_visibility=visibility)[0]
    assert benched["label"] is None and "serve_rule" not in benched


def test_offframe_server_keeps_a_visible_server_and_other_contacts(model):
    contacts = [{"frame": 20, "type": "serve", "video_id": "unseen"}]
    visibility = runtime.serve_visibility(serve_annotations(), contacts, ["P1", "P2"])
    near = model.predict_features(serve_features(.1), contacts, serve_visibility=visibility)[0]
    assert near["label"] == "P1" and "serve_rule" not in near
    attack = [{"frame": 20, "type": "attack", "video_id": "unseen"}]
    assert "serve_rule" not in model.predict_features(serve_features(1.2), attack, serve_visibility={})[0]


def test_offframe_server_never_overrides_the_other_team(model):
    model.bundle["team_models"] = [ProbabilityHead(.1) for _ in range(3)]
    contacts = [{"frame": 20, "type": "serve", "video_id": "unseen"}]
    visibility = runtime.serve_visibility(serve_annotations(), contacts, ["P1", "P2"])
    result = model.predict_features(serve_features(1.2), contacts, serve_visibility=visibility)[0]
    assert result["label"] == "other_team" and "serve_rule" not in result
