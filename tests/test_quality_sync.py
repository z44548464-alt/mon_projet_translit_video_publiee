from pathlib import Path

import pytest

from src.audio_synchronizer import AudioSynchronizer
from src.video_quality import VideoQualityChecker


def test_atempo_normal_speed():
    assert AudioSynchronizer._atempo_chain(1.0) == "atempo=1.000000"


def test_atempo_fast_speed():
    assert AudioSynchronizer._atempo_chain(2.5) == (
        "atempo=2.0,atempo=1.250000"
    )


def test_atempo_slow_speed():
    assert AudioSynchronizer._atempo_chain(0.25) == (
        "atempo=0.5,atempo=0.500000"
    )


def test_atempo_rejects_zero():
    with pytest.raises(ValueError):
        AudioSynchronizer._atempo_chain(0)


def test_quality_checker_has_no_fixed_portrait_or_fps_requirement():
    checker = VideoQualityChecker()

    assert checker.minimum_width is None
    assert checker.minimum_height is None
    assert checker.minimum_fps is None


def test_quality_checker_compares_output_with_original(monkeypatch, tmp_path):
    checker = VideoQualityChecker()
    source = tmp_path / "source.mp4"
    final = tmp_path / "final.mp4"
    source.touch()
    final.touch()
    source_meta = {
        "width": 1920, "height": 1080, "fps": 25.0,
        "duration_seconds": 10.0, "audio_present": True,
        "audio_sample_rate": 48000, "audio_channels": 2,
        "audio_channel_layout": "stereo", "sample_aspect_ratio": "1:1",
        "display_aspect_ratio": "16:9", "subtitle_streams": 0,
    }
    final_meta = dict(source_meta, file=str(final))
    monkeypatch.setattr(checker.analyzer, "analyze", lambda path: source_meta if Path(path) == source else final_meta)
    monkeypatch.setattr(checker, "_audio_bitrate", lambda path: 192000)

    result = checker.check(final, original_path=source)
    assert result["valid"] is True
    assert result["errors"] == []


def test_quality_checker_rejects_aspect_ratio_change(monkeypatch, tmp_path):
    checker = VideoQualityChecker()
    source = tmp_path / "source.mp4"
    final = tmp_path / "final.mp4"
    source.touch()
    final.touch()
    source_meta = {
        "width": 1920, "height": 1080, "fps": 25.0,
        "duration_seconds": 10.0, "audio_present": True,
        "audio_sample_rate": 48000, "audio_channels": 2,
        "audio_channel_layout": "stereo", "sample_aspect_ratio": "1:1",
        "display_aspect_ratio": "16:9", "subtitle_streams": 0,
    }
    final_meta = dict(source_meta, display_aspect_ratio="9:16")
    monkeypatch.setattr(checker.analyzer, "analyze", lambda path: source_meta if Path(path) == source else final_meta)
    monkeypatch.setattr(checker, "_audio_bitrate", lambda path: 192000)

    result = checker.check(final, original_path=source)
    assert result["valid"] is False
    assert any("rapport d'aspect affiché" in error for error in result["errors"])
