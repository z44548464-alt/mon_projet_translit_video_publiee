import pytest

from src.voice_segments_worker import _validate_segments


def _segment(segment_id="translation-000001", source_ids=None, start=0.0, end=1.0):
    return {
        "segment_id": segment_id,
        "start": start,
        "end": end,
        "text": "Phrase française.",
        "source_segment_ids": source_ids if source_ids is not None else ["whisper-000001"],
        "source_segment_count": len(source_ids if source_ids is not None else ["whisper-000001"]),
    }


def test_worker_requires_unique_translation_and_source_ids():
    segments = [
        _segment("translation-1", ["whisper-1"]),
        _segment("translation-2", ["whisper-2"], 2.0, 3.0),
    ]
    assert len(_validate_segments(segments, 5.0)) == 2

    with pytest.raises(ValueError, match="Identifiant vocal dupliqué"):
        _validate_segments([_segment(), _segment()], 5.0)

    with pytest.raises(ValueError, match="Segment source dupliqué"):
        _validate_segments([
            _segment("translation-1", ["same"]),
            _segment("translation-2", ["same"], 2.0, 3.0),
        ], 5.0)


def test_worker_fails_missing_source_mapping_or_empty_audio_text():
    with pytest.raises(ValueError, match="Identifiants source absents"):
        _validate_segments([_segment(source_ids=[])], 5.0)
    with pytest.raises(ValueError, match="vide"):
        bad = _segment()
        bad["text"] = "  "
        _validate_segments([bad], 5.0)


def test_worker_rejects_segment_outside_video_duration():
    with pytest.raises(ValueError, match="Horodatage invalide"):
        _validate_segments([_segment(start=4.5, end=5.1)], 5.0)


def test_worker_accepts_different_tts_windows_without_dropping_units():
    segments = [
        _segment("translation-1", ["whisper-1", "whisper-2"], 0.0, 1.5),
        _segment("translation-2", ["whisper-3"], 2.5, 3.0),
        _segment("translation-3", ["whisper-4"], 4.0, 4.5),
    ]
    cleaned = _validate_segments(segments, 6.0)
    assert [x["segment_id"] for x in cleaned] == [
        "translation-1", "translation-2", "translation-3"
    ]
    assert sum(x["source_segment_count"] for x in cleaned) == 4


def test_worker_speed_up_handles_variable_tts_clip_duration_without_pitch_resampling():
    import shutil
    import torch
    from src.voice_segments_worker import speed_up

    if not shutil.which("ffmpeg"):
        pytest.skip("FFmpeg absent")
    sr = 24000
    t = torch.arange(sr, dtype=torch.float32) / sr
    wav = torch.sin(2 * torch.pi * 220 * t).unsqueeze(0)
    sped = speed_up(wav, sr, 1.10)
    assert sped.shape[0] == 1
    assert 0.89 < sped.shape[1] / sr < 0.93


def test_worker_segment_level_normalization_avoids_peak_clipping():
    import torch
    from src.voice_segments_worker import _normalize_clip_level

    wav = torch.full((1, 1000), 0.05, dtype=torch.float32)
    normalized, gain_db, rms_before = _normalize_clip_level(wav, -24.0, 6.0)
    assert rms_before > 0
    assert normalized.abs().max().item() <= 0.98
    assert abs(gain_db) <= 6.0


def test_tensor_wav_writer_emits_real_pcm24_without_codec_parameter_fallback(tmp_path):
    import shutil
    import subprocess
    import torch
    from src.voice_segments_worker import _write_tensor_wav

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg/FFprobe absent")
    sample_rate = 24000
    t = torch.arange(sample_rate, dtype=torch.float32) / sample_rate
    wav = torch.stack([
        0.1 * torch.sin(2 * torch.pi * 220 * t),
        0.08 * torch.sin(2 * torch.pi * 330 * t),
    ])
    output = tmp_path / "stereo.wav"
    _write_tensor_wav(output, wav, sample_rate, codec="pcm_s24le")
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
         "stream=codec_name,sample_rate,channels", "-of", "default=noprint_wrappers=1", str(output)],
        capture_output=True, text=True, check=True,
    ).stdout
    assert "codec_name=pcm_s24le" in probe
    assert "sample_rate=24000" in probe
    assert "channels=2" in probe


def test_fit_clip_to_slot_rechecks_ffmpeg_duration_and_never_truncates():
    import shutil
    import torch
    from src.voice_segments_worker import fit_clip_to_slot

    if not shutil.which("ffmpeg"):
        pytest.skip("FFmpeg absent")
    sr = 24000
    t = torch.arange(sr, dtype=torch.float32) / sr
    wav = (0.1 * torch.sin(2 * torch.pi * 220 * t)).unsqueeze(0)
    slot_samples = int(sr * 0.93)
    fitted, effective_speedup = fit_clip_to_slot(
        wav, sr, slot_samples=slot_samples, max_speedup=1.20,
    )
    assert fitted.shape[-1] <= slot_samples
    assert fitted.shape[-1] > 0
    assert 1.0 < effective_speedup <= 1.20 + 1e-6


def test_fit_clip_to_slot_fails_when_max_speedup_cannot_fit_without_cutting():
    import torch
    from src.voice_segments_worker import fit_clip_to_slot

    wav = torch.ones((1, 24000), dtype=torch.float32)
    with pytest.raises(RuntimeError, match="facteur minimal"):
        fit_clip_to_slot(wav, 24000, slot_samples=18000, max_speedup=1.20)


def test_fit_clip_to_slot_does_not_modify_clip_that_already_fits():
    import torch
    from src.voice_segments_worker import fit_clip_to_slot

    wav = torch.ones((1, 12000), dtype=torch.float32)
    fitted, speedup = fit_clip_to_slot(wav, 24000, slot_samples=18000, max_speedup=1.20)
    assert fitted is wav
    assert speedup == 1.0


def test_fit_clip_to_slot_retries_when_first_atempo_pass_is_still_too_long(monkeypatch):
    import torch
    import src.voice_segments_worker as worker

    wav = torch.ones((1, 24000), dtype=torch.float32)
    produced_lengths = iter([22100, 21900])
    requested_factors = []

    def fake_speed_up(current, sample_rate, factor):
        requested_factors.append(factor)
        length = next(produced_lengths)
        return current[:, :1].expand(1, length).contiguous()

    monkeypatch.setattr(worker, "speed_up", fake_speed_up)
    fitted, effective_speedup = worker.fit_clip_to_slot(
        wav, 24000, slot_samples=22000, max_speedup=1.20,
    )

    assert len(requested_factors) == 2
    assert all(1.0 < factor <= 1.20 for factor in requested_factors)
    assert fitted.shape[-1] == 21900
    assert fitted.shape[-1] <= 22000
    assert effective_speedup <= 1.20
