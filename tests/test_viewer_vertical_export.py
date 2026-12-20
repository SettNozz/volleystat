import json
from pathlib import Path
import threading
import time

import pytest

import viewer
from src.viewer_app import vertical_exports

FPS = 30.0
PLAYABLE = {"status": "playable_rally", "is_playable": True}


def wait_done(client, job_id, state):
    for _ in range(200):
        if state["status"] not in {"queued", "running"}:
            return state
        time.sleep(0.01)
        state = client.get(f"/api/vertical_export/{job_id}/{state['id']}").get_json()
    raise AssertionError("export did not finish")


@pytest.fixture
def client(tmp_path, monkeypatch):
    video = tmp_path / "game.mp4"
    video.write_bytes(b"video")
    annotations = tmp_path / "game_annotations.json"
    annotations.write_text("{}")
    stats = tmp_path / "game_stats.json"
    stats.write_text(json.dumps({
        "fps": FPS, "total_frames": 600, "rally_lifecycle": {"playable_rallies": 2},
        "rallies": [
            {"start_frame": 30, "end_frame": 150, "lifecycle": PLAYABLE},
            # Hidden by the viewer, so it must not shift the rally numbers.
            {"start_frame": 200, "end_frame": 210, "lifecycle": {"status": "serve_fault"}},
            {"start_frame": 450, "end_frame": 580, "lifecycle": PLAYABLE},
        ]}))
    monkeypatch.setitem(viewer.jobs, "job_test", {
        "status": "done", "stats_path": str(stats), "annotations_path": str(annotations),
        "original_video_path": str(video), "job_id": "job_test"})
    monkeypatch.setattr(vertical_exports, "_exports", {})
    calls = []

    def render(annotations_path, output_path, *, start, end, progress, **_):
        calls.append((start, end))
        progress(1, 2)
        Path(output_path).parent.mkdir(exist_ok=True)
        Path(output_path).write_bytes(b"clip")

    monkeypatch.setattr(vertical_exports, "export_vertical", render)
    with viewer.app.test_client() as test_client:
        test_client.calls = calls
        yield test_client


def test_rally_is_padded_rendered_once_and_downloadable(client):
    url = "/api/vertical_export/job_test"
    state = wait_done(client, "job_test", client.post(url, json={"rally": 1}).get_json())
    assert state["status"] == "done"
    # 450/30 - 2 s before the serve; the tail stops at the end of the video.
    assert client.calls == [(13.0, 20.0)]
    response = client.get(f"{url}/{state['id']}/file")
    assert response.data == b"clip"
    assert "game_rally02_" in response.headers["Content-Disposition"]
    assert client.post(url, json={"rally": 1}).get_json()["status"] == "done"
    assert len(client.calls) == 1


def test_changed_analysis_gets_a_new_file(client):
    url = "/api/vertical_export/job_test"
    first = wait_done(client, "job_test", client.post(url, json={"rally": 0}).get_json())
    assert client.calls == [(0.0, 7.0)]
    Path(viewer.jobs["job_test"]["annotations_path"]).write_text('{"changed": true}')
    second = wait_done(client, "job_test", client.post(url, json={"rally": 0}).get_json())
    assert first["path"] != second["path"]
    assert Path(first["path"]).is_file() and Path(second["path"]).is_file()


def test_repeated_click_joins_the_running_export(client, monkeypatch):
    release, calls = threading.Event(), []

    def slow(*_, **__):
        calls.append(1)
        release.wait(5)

    monkeypatch.setattr(vertical_exports, "export_vertical", slow)
    url = "/api/vertical_export/job_test"
    first = client.post(url, json={"rally": 0}).get_json()
    second = client.post(url, json={"rally": 0}).get_json()
    release.set()
    assert first["id"] == second["id"]
    wait_done(client, "job_test", second)
    assert len(calls) == 1


def test_render_error_is_reported_and_can_be_retried(client, monkeypatch):
    working = vertical_exports.export_vertical

    def broken(*_, **__):
        raise ValueError("No ball positions in the selected range")

    monkeypatch.setattr(vertical_exports, "export_vertical", broken)
    url = "/api/vertical_export/job_test"
    state = wait_done(client, "job_test", client.post(url, json={"rally": 0}).get_json())
    assert (state["status"], state["message"]) == ("error", "No ball positions in the selected range")
    assert client.get(f"{url}/{state['id']}/file").status_code == 404
    monkeypatch.setattr(vertical_exports, "export_vertical", working)
    assert wait_done(client, "job_test", client.post(url, json={"rally": 0}).get_json())["status"] == "done"


@pytest.mark.parametrize("rally", [2, -1, None, "0", True])
def test_unknown_rally_is_rejected(client, rally):
    response = client.post("/api/vertical_export/job_test", json={"rally": rally})
    assert response.status_code == 400 and not client.calls


def test_missing_video_and_job_are_reported(client):
    Path(viewer.jobs["job_test"]["original_video_path"]).unlink()
    assert client.post("/api/vertical_export/job_test", json={"rally": 0}).status_code == 409
    assert client.post("/api/vertical_export/nope", json={"rally": 0}).status_code == 404
    assert client.get("/api/vertical_export/job_test/nope").status_code == 404
