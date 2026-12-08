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
    valid_audio = {
        "channels": 2, "sample_rate": 48000, "channel_layout": "stereo",
        "duration_seconds": 10.0, "integrated_lufs": -16.0,
        "true_peak_dbtp": -2.0, "loudness_range_lu": 5.0,
        "rms_dbfs": -18.0, "sample_peak_dbfs": -2.0,
        "clipped_samples": 0, "stereo_correlation": 0.5,
    }
    monkeypatch.setattr(checker.audio_analyzer, "analyze", lambda path: valid_audio)
    monkeypatch.setattr(checker, "_decode_all_streams", lambda path: (True, ""))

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
    valid_audio = {
        "channels": 2, "sample_rate": 48000, "channel_layout": "stereo",
        "duration_seconds": 10.0, "integrated_lufs": -16.0,
        "true_peak_dbtp": -2.0, "loudness_range_lu": 5.0,
        "rms_dbfs": -18.0, "sample_peak_dbfs": -2.0,
        "clipped_samples": 0, "stereo_correlation": 0.5,
    }
    monkeypatch.setattr(checker.audio_analyzer, "analyze", lambda path: valid_audio)
    monkeypatch.setattr(checker, "_decode_all_streams", lambda path: (True, ""))

    result = checker.check(final, original_path=source)
    assert result["valid"] is False
    assert any("rapport d'aspect affiché" in error for error in result["errors"])


def test_quality_manifest_rejects_missing_segment_file_and_source_id(tmp_path):
    checker = VideoQualityChecker(verify_decode=False)
    errors = checker._validate_segment_manifest(
        [{
            "segment_id": "translation-000001",
            "start": 0.0,
            "end": 1.0,
            "text": "Bonjour.",
            "source_segment_ids": ["whisper-1"],
            "audio_file": str(tmp_path / "missing.wav"),
        }],
        ["whisper-1", "whisper-2"],
        2.0,
    )
    assert any("Fichier audio individuel absent" in error for error in errors)
    assert any("Couverture Whisper/TTS différente de 100 %" in error for error in errors)


def test_quality_manifest_rejects_unintended_speech_overlap(tmp_path):
    clip = tmp_path / "clip.wav"
    clip.write_bytes(b"not-empty-for-manifest")
    errors = VideoQualityChecker._validate_segment_manifest(
        [
            {"segment_id": "one", "start": 0.0, "end": 1.0, "text": "Un",
             "source_segment_ids": ["a"], "audio_file": str(clip)},
            {"segment_id": "two", "start": 0.9, "end": 1.5, "text": "Deux",
             "source_segment_ids": ["b"], "audio_file": str(clip)},
        ],
        ["a", "b"],
        2.0,
    )
    assert any("Chevauchement vocal non autorisé" in error for error in errors)
