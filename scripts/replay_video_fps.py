"""Create a 29.97 fps viewer result from cached final ball/pose observations."""

import argparse
import copy
from fractions import Fraction
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.video.frame_rate import prepare_video_fps, _sha
from src.video.frame_rate_replay import sample_observations, resample_identity


def replay(path, output, fps_cache_dir=None):
    from src.models.inference_cache import ModelOutputCache, CachedForward, model_spec, file_digest
    from src.models.model_registry import resolve_model
    from src.pipeline.game_analyzer import GameAnalyzer, GameStats

    started = time.monotonic()
    if output.exists():
        raise FileExistsError("Choose a fresh output directory")
    stem = path.name.removesuffix("_annotations.json")
    stats_path = path.with_name(stem+"_stats.json")
    annotation_hash, stats_hash = _sha(path), _sha(stats_path)
    ann = json.loads(path.read_text(encoding="utf-8"))
    original = json.loads(stats_path.read_text(encoding="utf-8"))
    source = Path(ann["original_video_path"])
    print("Preparing playback video; source observations remain authoritative", flush=True)
    video, preparation = prepare_video_fps(source, directory=fps_cache_dir)
    stride = preparation.get("source_frame_stride")
    if not stride:
        raise ValueError("Cached-observation replay requires an exact integer frame stride")
    source_identity = original["model_cache"]["source"]
    if source_identity.get("sha256") != preparation["source_sha256"]:
        raise ValueError("Saved observations do not belong to the prepared video's source")
    fps = float(Fraction(preparation["fps"]))
    frames = sample_observations(ann["frames"], stride, ann["fps"])
    if len(frames) != preparation["frames"]:
        raise ValueError("Playback and observation frame counts disagree")
    mapping = {"source_video_path": str(source), "source_video_sha256": preparation["source_sha256"],
               "stride": stride, "frame_count": len(frames), "source_fps": ann["fps"], "fps": fps}
    spotter = resolve_model("contact_spotter")
    analyzer = GameAnalyzer(calibration_path=str(path.parent/"court_calibration.json"),
        enable_net_detection=False, output_video=False, normalize_fps=False,
        contact_spotter_path=str(spotter.path), model_prefetch=False)
    for name in ("ball_detector", "pose_estimator", "event_sequence"):
        if original["models"].get(name, {}).get("sha256") != analyzer.model_provenance.get(name, {}).get("sha256"):
            raise ValueError(f"FPS-only replay requires unchanged {name} weights")
    analyzer.calibration = analyzer._scale_calibration(ann["frame_width"], ann["frame_height"])
    analyzer._configure_ball_selection_for(ann["frame_width"])
    analyzer._fps_preparation = preparation
    stats = GameStats(video_name=video.name, fps=fps, total_frames=len(frames), processed_frames=len(frames),
        ball_detected_frames=sum(r.get("ball") is not None for r in frames), frame_annotations=frames,
        player_identity=resample_identity(ann.get("player_identity") or {}, stride, frames), source_frame_mapping=mapping)
    stats.models = copy.deepcopy(original["models"])
    stats.models.update(analyzer.model_provenance)
    stats.models["contact_spotter"] = spotter.as_dict()
    analyzer.model_provenance = copy.deepcopy(stats.models)
    # Bind original observations/embeddings to original bytes. The playback derivative
    # never receives a fabricated raw ball/pose cache under its own SHA256.
    cache = ModelOutputCache(source, source_identity=source_identity)
    analyzer._model_cache = cache
    predictor = analyzer._event_predictor
    if predictor is not None:
        predictor.model = CachedForward(predictor.model, cache, model_spec(
            analyzer.model_provenance["event_sequence"]["path"],
            backend=file_digest(ROOT/"action_recognition/models/sequence_event_model.py")))
    try:
        print(f"Temporal replay: {ann['fps']:.5f} -> {fps:.5f} fps, {len(frames)} frames; no YOLO/OSNet/SAM", flush=True)
        analyzer._run_temporal_passes(stats, fps)
        analyzer.require_model_cache = True
        analyzer._apply_contact_authors(stats, str(video), ann["frame_width"], ann["frame_height"])
        forbidden = {k: v for k,v in cache.computed.items() if k not in {"neural_logits", "contact_probabilities"} and v}
        if forbidden:
            raise RuntimeError(f"Unexpected model computation: {forbidden}")
        output.mkdir(parents=True)
        provenance = {"method": "fps30_saved_observation_replay_v1", "source_annotations": str(path),
            "source_annotations_sha256": annotation_hash, "source_stats_sha256": stats_hash,
            "source_frame_mapping": mapping, "preparation": preparation,
            "observations": "Accepted source ball coordinates, boxes and poses sampled exactly; derived ball provenance retained",
            "recomputed": ["FSM", "match_analytics", "pose_features", "event_sequence", "contact_spotter", "contact_side", "contact_author", "attack_heatmap"],
            "reused": ["ball_detection", "pose_detection", "trajectory_selection", "trajectory_smoothing", "player_identity", "OSNet_embeddings"],
            "human_event_ground_truth": False, "model_cache": cache.summary()}
        (output/"fps_replay_provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
        (output/"frame_rate_preprocessing.json").write_text(json.dumps(preparation, indent=2), encoding="utf-8")
        (output/"court_calibration.json").write_bytes((path.parent/"court_calibration.json").read_bytes())
        stats.processing_time_sec = time.monotonic()-started
        analyzer._save_and_print(stats, output, stem, original_video_path=str(video))
        assert _sha(path) == annotation_hash and _sha(stats_path) == stats_hash
        print(json.dumps({"output": str(output), "fps": fps, "frames": len(frames),
                          "events": len(stats.all_events), "cache": cache.summary()}), flush=True)
    finally:
        cache.db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="Fresh result directory")
    parser.add_argument("--fps-cache-dir", type=Path)
    args = parser.parse_args()
    replay(args.annotations.resolve(), args.output.resolve(), args.fps_cache_dir)


if __name__ == "__main__":
    main()
