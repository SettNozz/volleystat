"""Windows launcher integration checks using isolated local ports."""

from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

import pytest


ROOT = Path(__file__).resolve().parents[1]
POWERSHELL = shutil.which("powershell.exe")
pytestmark = pytest.mark.skipif(
    sys.platform != "win32" or not POWERSHELL,
    reason="The desktop launcher requires Windows PowerShell.",
)


def _free_port():
    with socket.socket() as connection:
        connection.bind(("127.0.0.1", 0))
        return connection.getsockname()[1]


def _owner(port):
    result = subprocess.run(
        [POWERSHELL, "-NoProfile", "-Command",
         f"Get-NetTCPConnection -State Listen -LocalPort {port} "
         "-ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique"],
        capture_output=True, text=True, timeout=15,
    )
    return int(result.stdout.strip()) if result.stdout.strip() else None


def _wait_for_server(process, port, log_path, previous_owner=None):
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        if process.poll() is not None:
            pytest.fail(log_path.read_text(errors="replace"))
        try:
            with urlopen(f"http://127.0.0.1:{port}/", timeout=1) as response:
                assert response.status == 200
            owner = _owner(port)
            if owner and owner != previous_owner:
                return owner
        except OSError:
            pass
        time.sleep(0.2)
    pytest.fail("Server did not become ready: " + log_path.read_text(errors="replace"))


def _stop_tree(process):
    if process.poll() is None:
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            capture_output=True, timeout=15,
        )
        process.wait(timeout=15)


def _launch(port, log):
    return subprocess.Popen(
        [POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
         str(ROOT / "scripts/start_viewer.ps1"), "-Port", str(port), "-NoBrowser"],
        cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )


@pytest.mark.parametrize("legacy", [False, True])
def test_second_launch_replaces_viewer_process(tmp_path, legacy):
    port = _free_port()
    first_path, second_path = tmp_path / "first.log", tmp_path / "second.log"
    with first_path.open("w") as first_log, second_path.open("w") as second_log:
        if legacy:
            first = subprocess.Popen(
                [sys.executable, "viewer.py", "--port", str(port)],
                cwd=ROOT, stdout=first_log, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        else:
            first = _launch(port, first_log)
        second = None
        try:
            first_owner = _wait_for_server(first, port, first_path)
            second = _launch(port, second_log)
            second_owner = _wait_for_server(second, port, second_path, first_owner)
            assert second_owner != first_owner
            first.wait(timeout=15)
            assert "Stopping viewer" in second_path.read_text(errors="replace")
        finally:
            if second is not None:
                _stop_tree(second)
            _stop_tree(first)


@pytest.mark.parametrize("other_checkout", [False, True])
def test_unrelated_listener_is_not_stopped(tmp_path, other_checkout):
    port = _free_port()
    log_path = tmp_path / "http.log"
    command = [sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1"]
    if other_checkout:
        other_viewer = tmp_path / "viewer.py"
        other_viewer.write_text(
            "from http.server import HTTPServer, SimpleHTTPRequestHandler\n"
            f"HTTPServer(('127.0.0.1', {port}), SimpleHTTPRequestHandler).serve_forever()\n",
            encoding="utf-8",
        )
        command = [sys.executable, str(other_viewer)]
    with log_path.open("w") as log:
        server = subprocess.Popen(
            command,
            cwd=tmp_path, stdout=log, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        try:
            original_owner = _wait_for_server(server, port, log_path)
            result = subprocess.run(
                [POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                 str(ROOT / "scripts/start_viewer.ps1"), "-Port", str(port), "-NoBrowser"],
                cwd=ROOT, capture_output=True, text=True, timeout=30,
            )
            assert result.returncode != 0
            assert "belongs to another application" in result.stdout + result.stderr
            assert server.poll() is None
            assert _owner(port) == original_owner
        finally:
            _stop_tree(server)
