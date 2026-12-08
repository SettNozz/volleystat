"""Automatic ball batch sizing scales with the detector input area."""

import types

import pytest


class _NoCachedStages:
    class _Rows:
        def fetchall(self):
            return []

    def __init__(self):
        self.db = types.SimpleNamespace(execute=lambda *args, **kwargs: self._Rows())


@pytest.mark.parametrize("imgsz, expected", [(1920, 16), (3840, 6)])
def test_batch_from_free_memory_scales_with_input_area(monkeypatch, imgsz, expected):
    torch = pytest.importorskip("torch")
    from src.pipeline.game_analyzer import GameAnalyzer

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (14 * 1024 ** 3, 16 * 1024 ** 3))
    analyzer = GameAnalyzer.__new__(GameAnalyzer)
    analyzer.skip_frames = 0
    analyzer.ball_detector_2 = None
    analyzer._ball_specs = {"primary": {"backend": "b", "settings": {"imgsz": imgsz, "batch_size": 1}}}

    analyzer._select_ball_batch(_NoCachedStages(), limit=100)

    # 12 GiB usable: 0.5 GiB per frame at 1920 (capped at 16), 2 GiB at 3840.
    assert analyzer.ball_batch_size == expected
    assert analyzer._ball_specs["primary"]["settings"] == {"imgsz": imgsz, "batch_size": expected}
