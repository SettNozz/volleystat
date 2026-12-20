"""Background 9:16 rally exports for the results page.

Files go to ``vertical/`` next to the analysis. The name carries a digest of
everything that shapes the picture, so a repeated request reuses the finished
file and a changed analysis never overwrites or returns an old one.
"""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import threading

from src.video.vertical_export import (
    DEFAULT_SMOOTH_SECONDS, DEFAULT_ZOOM, VERSION, export_vertical,
)

# Serve preparation before the first contact, reaction after the last one.
LEAD_SECONDS = 2.0
TAIL_SECONDS = 2.0

_lock = threading.Lock()
_exports: dict[str, dict] = {}
# One render at a time: each already decodes 4K and encodes on every core.
_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vertical-export")


def rally_window(stats, index):
    """Padded clip window in seconds for one entry of the viewer's rally list."""
    rallies = stats.get("rallies") or []
    if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(rallies):
        raise ValueError("Unknown rally")
    fps = float(stats["fps"])
    first, last = rallies[index].get("start_frame"), rallies[index].get("end_frame")
    if first is None or last is None or last < first:
        raise ValueError("This rally has no saved start and end")
    end = last / fps + TAIL_SECONDS
    if stats.get("total_frames"):
        end = min(end, stats["total_frames"] / fps)
    return max(0.0, first / fps - LEAD_SECONDS), end


def start_export(annotations_path, video_path, stats, index):
    """Queue one rally, or return the export that already exists for it."""
    annotations_path, video_path = Path(annotations_path), Path(video_path)
    start, end = rally_window(stats, index)
    source = annotations_path.stat()
    identity = [VERSION, str(annotations_path.resolve()), source.st_mtime_ns, source.st_size,
                str(video_path), start, end, DEFAULT_ZOOM, DEFAULT_SMOOTH_SECONDS]
    export_id = hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:12]
    stem = annotations_path.name.removesuffix("_annotations.json")
    output = annotations_path.parent / "vertical" / f"{stem}_rally{index + 1:02d}_{export_id}.mp4"

    with _lock:
        current = _exports.get(export_id)
        if current and current["status"] in {"queued", "running"}:
            return dict(current)
        state = {"id": export_id, "rally": index, "path": str(output), "progress": 0, "status": "queued"}
        if output.is_file():
            state.update(status="done", progress=100)
        _exports[export_id] = state
        if state["status"] == "queued":
            _pool.submit(_run, export_id, annotations_path, output, video_path, start, end)
        return dict(state)


def export_state(export_id):
    with _lock:
        state = _exports.get(export_id)
        return dict(state) if state else None


def _update(export_id, **values):
    with _lock:
        _exports[export_id].update(values)


def _run(export_id, annotations_path, output, video_path, start, end):
    _update(export_id, status="running")
    try:
        export_vertical(
            annotations_path, output, video_path=video_path, start=start, end=end,
            progress=lambda done, total: _update(export_id, progress=round(100 * done / total)))
    except Exception as error:  # Reported in the page; the server must survive.
        _update(export_id, status="error", message=str(error) or type(error).__name__)
    else:
        _update(export_id, status="done", progress=100)
