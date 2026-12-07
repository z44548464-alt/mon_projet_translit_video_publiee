from pathlib import Path

import pytest

from src.audio_extractor import AudioExtractor
from src.transcriber import Transcriber


def test_transcriber_initialization():
    transcriber = Transcriber(model_size="small")

    assert transcriber.model_size == "small"
    assert transcriber._model is None


def test_transcriber_rejects_missing_audio():
    transcriber = Transcriber()

    with pytest.raises(FileNotFoundError):
        transcriber.transcribe("audio_inexistant.wav")


def test_audio_extractor_rejects_missing_video(tmp_path):
    extractor = AudioExtractor()

    with pytest.raises(FileNotFoundError):
        extractor.extract(
            tmp_path / "video_inexistante.mp4",
            tmp_path / "audio.wav"
        )


def test_save_transcription(tmp_path):
    result = {
        "language": "fr",
        "text": "Bonjour",
        "segments": []
    }

    output = Transcriber.save_result(
        result,
        tmp_path / "transcription.json"
    )

    assert output.exists()
    assert "Bonjour" in output.read_text(encoding="utf-8")
