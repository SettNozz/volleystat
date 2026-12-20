"""Resample saved final observations without manufacturing detector labels."""

import copy
import math


def sample_observations(frames, stride, source_fps):
    if stride < 1 or source_fps <= 0:
        raise ValueError("Invalid resampling cadence")
    by_frame = {int(row["f"]): row for row in frames}
    if len(by_frame) != len(frames) or sorted(by_frame) != list(range(len(frames))):
        raise ValueError("FPS replay requires complete ordered source observations")
    sampled = []
    previous = -1
    for source_frame in range(0, len(frames), stride):
        row = copy.deepcopy(by_frame[source_frame])
        row.update(f=len(sampled), t=source_frame/source_fps, source_f=source_frame)
        row["source_ball_new"] = row.get("ball_new")
        interval = [by_frame[f] for f in range(previous + 1, source_frame + 1)]
        reset = previous < 0 or any(
            p.get("ball_new") or p.get("ball_out_of_frame") or p.get("ball") is None for p in interval)
        row["ball_new"] = True if row.get("ball") is not None and reset else None
        for key in ("pose_f", "event_model", "event_model_decision", "ev", "state", "score", "match_phase"):
            row.pop(key, None)
        sampled.append(row)
        previous = source_frame
    return sampled


def resample_identity(identity, stride, frames):
    """Retain accepted identities; retime source-bound anchors and intervals."""
    report = copy.deepcopy(identity)
    if report.get("seed"):
        seed = report["seed"]
        assignments = seed.get("assignments") or {}
        if any(int(key.split(":")[0]) % stride for key in assignments):
            raise ValueError("Roster seed falls on a dropped frame; choose retained human/photo anchors")
        seed["frame"] = int(seed["frame"]) // stride
        seed["assignments"] = {f"{int(k.split(':')[0])//stride}:{k.split(':')[1]}": v for k,v in assignments.items()}
    if report.get("gallery_keys"):
        report["gallery_keys"] = {
            pid: [f"{int(k.split(':')[0])//stride}:{k.split(':')[1]}" for k in keys
                  if int(k.split(":")[0]) % stride == 0]
            for pid, keys in report["gallery_keys"].items()}
        if any(not keys for keys in report["gallery_keys"].values()):
            raise ValueError("Resampling removed every gallery anchor for a player")
    # Reports describe accepted source observations, not a new identity experiment.
    source_reports = {k: report.pop(k) for k in ("roster_discovery", "tracklet_consistency", "team_membership") if k in report}

    def retime(value):
        if isinstance(value, list):
            return [retime(v) for v in value]
        if isinstance(value, dict):
            return {k: (math.ceil(v/stride) if k in {"start_frame", "end_frame", "frame", "first_frame", "last_frame",
                                                     "exit_frame", "entry_frame", "previous_rally_end", "next_rally_start"}
                        and isinstance(v, (int, float)) else
                        [math.ceil(f/stride) for f in v] if k == "window" else
                        {pid: [[math.ceil(f/stride) for f in run] for run in runs] for pid, runs in v.items()}
                        if k in {"on_court", "lineup", "stints"} and isinstance(v, dict) else retime(v)) for k,v in value.items()}
        return value

    if "substitutions" in report:
        report["substitutions"] = retime(report["substitutions"])
        report["substitutions"]["reused_from_source"] = True
        for person in report["substitutions"].get("players") or []:
            # The original reference box can fall on a dropped frame.
            keys = report["gallery_keys"][person["player_id"]]
            person["reference_key"] = keys[len(keys)//2]
    if "rally_lineup" in report:
        report["rally_lineup"] = retime(report["rally_lineup"])
    poses = [p for row in frames for p in row.get("poses") or []]
    assigned = sum(bool(p.get("player_id")) for p in poses)
    report.update(observations=len(poses), assigned=assigned, coverage=assigned/max(1, len(poses)),
        fps_replay={"method": "sampled_accepted_source_identities", "source_frame_stride": stride,
                    "source_reports": source_reports, "identity_inference_rerun": False})
    return report
