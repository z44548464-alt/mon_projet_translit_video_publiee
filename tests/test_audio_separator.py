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
