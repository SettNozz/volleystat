#!/usr/bin/env python3
"""
Volleyball Game Analyzer — CLI entry point.

Usage:
    # Analyze a video file:
    python analyze_video.py --video path/to/game.mp4

    # Analyze a directory of frames (for testing):
    python analyze_video.py --frames data/dataset_30_sec/frames/

    # With options:
    python analyze_video.py --video game.mp4 --output results/ --duration 60
    python analyze_video.py --video game.mp4 --skip-frames 1 --no-video
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.pipeline.game_analyzer import GameAnalyzer
from src.utils.path_utils import local_path_from_uri


def _load_reconstruction_contacts(path: str, source_stem: str):
    """Load contact hints from full-video labels, a manifest, or a plain list."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, list):
        records = payload
    else:
        records = (
            payload.get("events")
            or payload.get("annotations")
            or payload.get("clips")
            or []
        )
    hints = []
    seen = set()
    for record in records:
        if not isinstance(record, dict):
            continue
        record_stem = str(record.get("source_stem") or "")
        if record_stem and record_stem != source_stem:
            continue
        frame = record.get("frame", record.get("contact_frame"))
        if frame is None:
            continue
        frame = int(frame)
        if frame in seen:
            continue
        seen.add(frame)
        hints.append({
            "frame": frame,
            "label": str(
                record.get("type")
                or record.get("primary_event_type")
                or record.get("event_type")
                or "other"
            ),
        })
    return hints


def main():
    parser = argparse.ArgumentParser(
        description="Analyze volleyball game video and extract statistics.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Input source (mutually exclusive)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", metavar="PATH", help="Input video file")
    src.add_argument("--frames", metavar="DIR", help="Directory of frame images (JPG/PNG)")

    # Output
    parser.add_argument("--output", default="results", metavar="DIR",
                        help="Output directory (default: results/)")
    parser.add_argument('--model-cache-dir', metavar='DIR',
                        help='Persistent model-output cache (default data/inference_cache)')
    parser.add_argument('--native-fps', action='store_true',
                        help='Keep native frame rate instead of preparing a 29.97 fps analysis video')
    parser.add_argument('--fps-cache-dir', metavar='DIR',
                        help='Prepared 29.97 fps video cache (or VOLLEYSTAT_FPS_CACHE_DIR)')
    parser.add_argument('--require-model-cache', action='store_true',
                        help='Replay only: fail on missing model outputs instead of running inference')

    # Calibration
    parser.add_argument("--calibration", default="court_calibration.json", metavar="PATH",
                        help="Court calibration JSON (default: court_calibration.json)")
    parser.add_argument("--net-y", type=float, default=None, metavar="PX",
                        help="Override net Y pixel position (useful when calibration is from different camera)")
    parser.add_argument(
        "--net-profile",
        choices=("mixed", "men"),
        default="mixed",
        help="Net height profile: mixed=2.34 m (default), men=2.43 m",
    )
    parser.add_argument(
        "--net-height-m",
        type=float,
        default=None,
        metavar="M",
        help="Explicit net height in meters; overrides --net-profile",
    )
    parser.add_argument(
        "--no-net-detection",
        action="store_true",
        help="Reuse saved calibration without SAM/Hough net refresh",
    )

    # Processing options
    parser.add_argument("--duration", type=float, default=None, metavar="SEC",
                        help="Process only first N seconds of video (default: full)")
    parser.add_argument("--fps", type=float, default=30.0,
                        help="FPS for frames mode (default: 30.0)")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="Max frames to process in frames mode")
    parser.add_argument("--skip-frames", type=int, default=0, metavar="N",
                        help="Skip N frames between detections for speed (default: 0)")

    # Model overrides
    parser.add_argument("--ball-model", default=None, metavar="PATH",
                        help="Override ball detection model path (keeps the registry "
                             "imgsz unless --ball-imgsz is given)")
    parser.add_argument("--ball-imgsz", type=int, default=None, metavar="N",
                        help="Ball YOLO input size (default: the ball_detector registry "
                             "entry, 3840 for the current model; use 1280 with "
                             "models/best_fullframe). Part of the ball cache key")
    parser.add_argument("--pose-model", default=None, metavar="PATH",
                        help="Override pose estimation model path")
    parser.add_argument("--pose-imgsz", type=int, default=2560,
                        help="YOLO-pose input size (default 2560 for small/far 4K players)")
    parser.add_argument("--person-masks", default=None, metavar="JSONL",
                        help="Completed SAM people masks for optional crop-based YOLO-pose recovery")
    parser.add_argument("--no-player-identity", action="store_true",
                        help="Disable default offline OSNet roster IDs; keep raw tracker IDs")
    parser.add_argument("--player-identity-side", choices=("a", "b"), default="b",
                        help="Court side for roster identities (default b, near team)")
    parser.add_argument("--player-identity-seed", metavar="JSON",
                        help="Per-video verified seed or roster with confirmed new-player anchors; default initial P1-P6")
    parser.add_argument("--player-identity-method", choices=("rally-lineup", "roster-discovery", "seed-frame"),
                        default="rally-lineup",
                        help="rally-lineup (default): six players of every rally, substitutions and side switches "
                             "between rallies; roster-discovery: constant players from tracklets of the whole "
                             "video; seed-frame: the older tracker started from one complete frame")
    parser.add_argument("--no-player-substitutions", action="store_true",
                        help="Keep the six-player whole-video roster; no rally lineups or substitutions between rallies "
                             "or give substitutes new IDs (P7, P8, ...)")
    parser.add_argument("--player-reid-assets", metavar="DIR",
                        help="Override pinned OSNet bundle (osnet.py + osnet_msmt17.pth)")
    parser.add_argument("--player-reid-device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="OSNet inference device (default auto)")
    parser.add_argument("--contact-spotter", default=None, metavar="CHECKPOINT",
                        help="Dense contact spotter checkpoint from "
                             "scripts/models/train_contact_spotter.py. Its typed "
                             "contacts replace the FSM's in all_events; the FSM's "
                             "are kept in all_events_fsm. Rallies are rebuilt "
                             "from them, each opening on its serve (FSM rallies "
                             "kept in rallies_fsm); score and the attack heatmap "
                             "stay FSM-derived")
    parser.add_argument("--contact-author-model", metavar="MODEL", help="Override promoted contact-author model path")
    parser.add_argument("--contact-author-roster", metavar="JSON", help="Source-bound near-side identity photos, including substitutes or five-player training")
    parser.add_argument("--no-contact-author", action="store_true", help="Use legacy geometric player-contact proposals")
    parser.add_argument("--no-contact-side", action="store_true",
                        help="Do not propose which side of the net made each contact "
                             "(ball box size against the net-plane size, plus possession "
                             "order; adds side fields, never changes team)")
    parser.add_argument("--ball-ensemble", action="store_true",
                        help="Collect ball candidates from a second, tiled detector "
                             "(union recall 0.93 vs 0.72, roughly half the speed)")
    parser.add_argument("--no-ball-dp", action="store_true",
                        help="Keep the live per-frame gate instead of re-picking the "
                             "ball trajectory globally after the video is read")
    parser.add_argument(
        "--ball-reconstruction",
        choices=("off", "conservative", "contact-aware", "flight-aware", "compare"),
        default="off",
        help=(
            "Offline detector-gap reconstruction. compare stores both variants "
            "and uses conservative as active output; flight-aware also fits "
            "supported airborne gaps up to 0.6 seconds (default: off)"
        ),
    )
    parser.add_argument(
        "--reconstruction-contacts",
        default=None,
        metavar="JSON",
        help="Optional human contact labels/manifest used as contact-aware hints",
    )
    parser.add_argument(
        "--reconstruction-affects-fsm",
        action="store_true",
        help="Allow only >=0.8-confidence reconstructed points into clean FSM pass",
    )
    parser.add_argument(
        "--ball-smooth",
        default="moderate",
        metavar="N|PRESET",
        help=(
            "Smooth the chosen ball trajectory with a local quadratic fit: a "
            "frame count (odd) or light/moderate/strong/off. The fit never "
            "crosses a detected contact, so hits stay angular "
            "(default: moderate = 7 frames)"
        ),
    )
    parser.add_argument(
        "--no-model-registry",
        action="store_true",
        help="Skip the local MLflow registry and load the configured local files "
             "directly (configs/model_registry.json). Explicit --ball-model / "
             "--pose-model / --event-checkpoint bypass the registry anyway",
    )
    parser.add_argument(
        "--no-static-suppression",
        action="store_true",
        help="Keep detections that sit motionless for seconds (a spare ball on "
             "the floor, a bag, a lamp). On by default: those are what drag the "
             "trajectory into a scribble",
    )
    parser.add_argument("--ball-batch-size", type=int, default=8, metavar="N",
                        help="Ball YOLO GPU batch size (default: 8; part of the ball "
                             "cache key, so changing it recomputes cached ball outputs)")
    parser.add_argument("--no-model-prefetch", action="store_true",
                        help="Run decoding and ball/pose inference serially in the "
                             "analysis loop instead of ahead on background threads "
                             "(debugging; same model calls and cache keys either way)")

    # Output flags
    video_flags = parser.add_mutually_exclusive_group()
    video_flags.add_argument('--render-video', action='store_true',
                             help='Explicitly render annotated video/frames; default JSON + original-video viewer')
    video_flags.add_argument("--no-video", action="store_true",
                             help="JSON + original-video viewer (default; kept for compatibility)")
    parser.add_argument("--event-checkpoint", default=None, metavar="PATH",
                        help="Validated event model override (default: four-class "
                             "Transformer trained on both full-video gold datasets)")
    parser.add_argument("--no-event-overlay", action="store_true",
                        help="Disable event model overlay on video")
    parser.add_argument(
        "--match-config",
        default=None,
        metavar="PATH",
        help="Optional JSON with manual phase/set segments and team_identity_map",
    )

    args = parser.parse_args()
    if args.person_masks and not args.video:
        parser.error("--person-masks requires --video for exact source-frame validation")
    if args.player_identity_seed and (not args.video or args.no_player_identity):
        parser.error("--player-identity-seed requires --video and enabled player identity")
    if args.pose_imgsz <= 0:
        parser.error("--pose-imgsz must be positive")
    if args.video:
        args.video = str(local_path_from_uri(args.video))
        if not Path(args.video).is_file():
            parser.error(f"video file not found: {args.video}")

    print("\nVolleyball Game Analyzer")
    print("=" * 45)
    if args.video:
        print(f"Input video  : {args.video}")
    else:
        print(f"Input frames : {args.frames}")
    print(f"Output dir   : {args.output}")
    print(f"Calibration  : {args.calibration}")
    net_height_m = args.net_height_m
    if net_height_m is None:
        net_height_m = 2.34 if args.net_profile == "mixed" else 2.43
    print(f"Net height   : {net_height_m:.2f} m ({args.net_profile})")
    if args.skip_frames:
        print(f"Skip frames  : every {args.skip_frames+1}th frame processed")
    if args.duration:
        print(f"Duration     : first {args.duration}s only")
    print("=" * 45)

    event_ckpt = None if args.no_event_overlay else args.event_checkpoint
    match_config = {}
    if args.match_config:
        match_config = json.loads(Path(args.match_config).read_text(encoding="utf-8"))
    contact_hints = []
    if args.reconstruction_contacts:
        source_stem = Path(args.video).stem if args.video else Path(args.frames).name
        contact_hints = _load_reconstruction_contacts(
            args.reconstruction_contacts, source_stem,
        )
        print(f"Contact hints : {len(contact_hints)}")
    analyzer = GameAnalyzer(
        calibration_path=args.calibration,
        ball_model_path=args.ball_model,
        ball_imgsz=args.ball_imgsz,
        pose_model_path=args.pose_model,
        pose_imgsz=args.pose_imgsz,
        person_masks_path=args.person_masks,
        enable_player_identity=not args.no_player_identity,
        player_identity_side=args.player_identity_side,
        player_identity_seed=args.player_identity_seed,
        player_identity_method=args.player_identity_method,
        enable_player_substitutions=not args.no_player_substitutions,
        player_reid_assets=args.player_reid_assets,
        player_reid_device=args.player_reid_device,
        enable_contact_author=not args.no_contact_author,
        enable_contact_side=not args.no_contact_side,
        contact_author_model=args.contact_author_model,
        contact_author_roster=args.contact_author_roster,
        output_video=args.render_video,
        model_cache_dir=args.model_cache_dir,
        normalize_fps=not args.native_fps,
        fps_cache_dir=args.fps_cache_dir,
        require_model_cache=args.require_model_cache,
        skip_frames=args.skip_frames,
        net_y_override=args.net_y,
        event_checkpoint_path=event_ckpt,
        ball_ensemble=args.ball_ensemble,
        ball_trajectory_dp=not args.no_ball_dp,
        ball_batch_size=args.ball_batch_size,
        model_prefetch=not args.no_model_prefetch,
        net_height_m=net_height_m,
        match_segments=match_config.get("segments", []),
        team_identity_map=match_config.get("team_identity_map", {}),
        ball_reconstruction_mode=args.ball_reconstruction,
        reconstruction_affects_fsm=args.reconstruction_affects_fsm,
        reconstruction_contact_hints=contact_hints,
        enable_net_detection=not args.no_net_detection,
        ball_smooth_window=args.ball_smooth,
        suppress_static_ball_sources=not args.no_static_suppression,
        use_model_registry=not args.no_model_registry,
        contact_spotter_path=args.contact_spotter,
    )

    if args.video:
        stats = analyzer.process_video(
            video_path=args.video,
            output_dir=args.output,
            max_duration_sec=args.duration,
        )
    else:
        stats = analyzer.process_frames(
            frames_dir=args.frames,
            output_dir=args.output,
            fps=args.fps,
            max_frames=args.max_frames,
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
