import pytest

from src.audio_separator import AudioSeparator


def test_separator_default_configuration():
    separator = AudioSeparator()

    assert separator.model == "htdemucs"
    assert separator.device == "auto"


def test_separator_rejects_invalid_device():
    with pytest.raises(ValueError):
        AudioSeparator(device="unknown")


def test_separator_rejects_missing_audio(tmp_path):
    separator = AudioSeparator()

    with pytest.raises(FileNotFoundError):
        separator.separate(
            tmp_path / "inexistant.wav",
            tmp_path / "separated"
        )


def test_separator_resolves_cpu_without_torch(monkeypatch):
    separator = AudioSeparator(device="cpu")

    assert separator._resolve_device() == "cpu"


def test_separator_requires_matching_stereo_channel_count():
    source = {"sample_rate": 48000, "channels": 2, "duration": 5.0}
    vocals = {"sample_rate": 44100, "channels": 2, "duration": 5.01}
    accompaniment = {"sample_rate": 44100, "channels": 2, "duration": 5.0}
    AudioSeparator._validate_stem_pair(source, vocals, accompaniment)

    mono_vocals = dict(vocals, channels=1)
    mono_accompaniment = dict(accompaniment, channels=1)
    with pytest.raises(RuntimeError, match="nombre de canaux source"):
        AudioSeparator._validate_stem_pair(source, mono_vocals, mono_accompaniment)


def test_separator_rejects_duration_mismatch_between_stems():
    source = {"sample_rate": 48000, "channels": 2, "duration": 5.0}
    vocals = {"sample_rate": 44100, "channels": 2, "duration": 5.5}
    accompaniment = {"sample_rate": 44100, "channels": 2, "duration": 5.0}
    with pytest.raises(RuntimeError, match="Durée du stem"):
        AudioSeparator._validate_stem_pair(source, vocals, accompaniment)
