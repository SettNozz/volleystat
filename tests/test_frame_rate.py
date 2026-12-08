"""Frame cadence, elapsed-time preservation and source-bound cache reuse."""

from copy import deepcopy
from fractions import Fraction
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from src.video import frame_rate as fr
from src.video.frame_rate_replay import sample_observations, resample_identity
from src.models.frame_mapped_features import FrameMappedFeatures
from src.models.inference_cache import ModelOutputCache, ObservationFeatures


def test_cadence_preserves_ntsc_even_frames_and_leaves_low_rate_unchanged(monkeypatch, tmp_path):
    assert fr.fps_filter(Fraction(60000,1001))[1] == 2
    assert fr.fps_filter(Fraction(60))[1] is None
    for rate in (24, 25, Fraction(30000,1001), 30):
        monkeypatch.setattr(fr, 'probe_video', lambda path: {'r_frame_rate': str(rate)})
        assert fr.prepare_video_fps(tmp_path/'video.mp4') == ((tmp_path/'video.mp4').resolve(), {})


def test_resampling_keeps_observations_and_resets_history_across_dropped_gaps():
    frames = [{'f': f, 'ball': [f, 4], 'poses': [{'id': 7}], 'ball_size': 10,
               'ball_reconstructed': False} for f in range(7)]
    frames[1].update(ball=None, ball_out_of_frame=True)
    frames[3]['ball_new'] = True
    original = deepcopy(frames)
    result = sample_observations(frames, 2, 60000/1001)
    assert [r['source_f'] for r in result] == [0, 2, 4, 6]
    assert [r['f'] for r in result] == [0, 1, 2, 3]
    assert [r['ball_new'] for r in result] == [True, True, True, None]
    assert result[3]['t'] == pytest.approx(6/(60000/1001))
    for row in result:
        for field in ('ball', 'ball_size', 'ball_reconstructed', 'poses'):
            assert row[field] == frames[row['source_f']][field]
    assert frames == original
    with pytest.raises(ValueError, match='complete ordered'):
        sample_observations(frames[1:], 2, 60)


def test_identity_anchors_follow_source_frames_without_reassigning_people():
    original = {'seed': {'frame': 4, 'assignments': {'4:0': 'P1'}},
                'gallery_keys': {'P1': ['2:0', '3:0', '4:0']}, 'roster_discovery': {'native': True}}
    result = resample_identity(original, 2, [{'poses': [{'player_id': 'P1'}]}])
    assert result['seed']['assignments'] == {'2:0': 'P1'}
    assert result['gallery_keys'] == {'P1': ['1:0', '2:0']}
    assert original['seed']['frame'] == 4
    assert result['fps_replay']['identity_inference_rerun'] is False


def test_frame_mapping_uses_native_embedding_key_and_rejects_wrong_source(tmp_path):
    source = tmp_path/'source.mp4'; source.write_bytes(b'source identity')
    cache = ModelOutputCache(source, tmp_path/'cache')
    try:
        store = ObservationFeatures(cache, {'test': True}, 100, 100)
        box = [1, 2, 30, 40]
        store.put(6, box, np.array([1., 2.], dtype=np.float32))
        mapped = FrameMappedFeatures(store, {'stride': 2, 'frame_count': 5,
            'source_video_sha256': cache.source['sha256']})
        assert np.array_equal(mapped.get(3, box), [1., 2.])
        assert mapped.get(4, box) is None
        with pytest.raises(ValueError, match='different source'):
            FrameMappedFeatures(store, {'stride': 2, 'frame_count': 5, 'source_video_sha256': 'wrong'})
        with pytest.raises(ValueError, match='outside'):
            mapped.get(5, box)
    finally:
        cache.db.close()


def test_production_prepares_high_rate_before_opening_model_cache(tmp_path, monkeypatch):
    import cv2
    from src.pipeline.game_analyzer import GameAnalyzer

    source, prepared = tmp_path/'native.mp4', tmp_path/'prepared.mp4'
    opened = []

    class Capture:
        def __init__(self, path):
            self.path = path
            self.released = False
            opened.append(self)
        def isOpened(self): return True
        def get(self, key):
            return {cv2.CAP_PROP_FPS: 60000/1001 if self.path == str(source) else 30000/1001,
                    cv2.CAP_PROP_FRAME_COUNT: 30, cv2.CAP_PROP_FRAME_WIDTH: 100,
                    cv2.CAP_PROP_FRAME_HEIGHT: 80}[key]
        def release(self): self.released = True

    monkeypatch.setattr(cv2, 'VideoCapture', Capture)
    monkeypatch.setattr(fr, 'prepare_video_fps', lambda path, **kwargs: (prepared, {'frames': 30}))
    analyzer = GameAnalyzer.__new__(GameAnalyzer)
    analyzer.normalize_fps = True
    analyzer._emit_progress = lambda **kwargs: None
    seen = []
    def stop_at_cache(*args):
        seen.append(args)
        raise RuntimeError('stopped before inference')
    analyzer._prepare_model_cache = stop_at_cache
    with pytest.raises(RuntimeError, match='stopped before inference'):
        analyzer.process_video(str(source), str(tmp_path/'result'))
    assert seen == [(prepared, 30000/1001, 100, 80, 30)]
    assert all(cap.released for cap in opened)
    assert analyzer.analysis_video_path == str(prepared)
    assert json.loads((tmp_path/'result/frame_rate_preprocessing.json').read_text()) == {'frames': 30}


def test_viewer_uses_prepared_video_for_completed_job(tmp_path, monkeypatch):
    import viewer
    from src.pipeline import game_analyzer

    prepared = str(tmp_path/'prepared.mp4')
    class Analyzer:
        def __init__(self, **kwargs): pass
        def process_video(self, **kwargs): self.analysis_video_path = prepared
    monkeypatch.setattr(game_analyzer, 'GameAnalyzer', Analyzer)
    (tmp_path/'results').mkdir()
    monkeypatch.setattr(viewer, 'RESULTS_DIR', tmp_path/'results')
    monkeypatch.setattr(viewer, '_contact_spotter_checkpoint', lambda: None)
    try:
        viewer._run_analysis('test_fps30', str(tmp_path/'source.mp4'), 0)
        job = viewer.jobs['test_fps30']
        assert job['status'] == 'done'
        assert job['video_path'] == prepared
        assert job['original_video_path'] == prepared
    finally:
        viewer.jobs.pop('test_fps30', None)


@pytest.mark.skipif(not shutil.which('ffmpeg'), reason='FFmpeg unavailable')
def test_physical_conversion_preserves_duration_dimensions_audio_and_cache(tmp_path):
    source = tmp_path/'source.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i',
        'testsrc2=size=160x90:rate=60000/1001:duration=1.001', '-f', 'lavfi', '-i',
        'sine=frequency=440:duration=1.001', '-c:v', 'libx264', '-c:a', 'aac', '-shortest', str(source)], check=True)
    before = fr._sha(source)
    output, metadata = fr.prepare_video_fps(source, directory=tmp_path/'prepared', encoder='libx264')
    assert metadata['frames'] == 30
    assert metadata['source_frame_stride'] == 2
    assert (metadata['frame_width'], metadata['frame_height']) == (160, 90)
    assert float(fr.probe_video(output)['duration']) == pytest.approx(1.001, abs=.04)
    audio = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'a:0', '-show_entries',
        'stream=codec_name', '-of', 'json', str(output)], capture_output=True, text=True, check=True)
    assert json.loads(audio.stdout)['streams'][0]['codec_name'] == 'aac'
    timestamp = output.stat().st_mtime_ns
    repeated, cached = fr.prepare_video_fps(source, directory=tmp_path/'prepared', encoder='libx264')
    assert repeated == output and cached['reused'] is True
    assert output.stat().st_mtime_ns == timestamp
    assert fr._sha(source) == before
