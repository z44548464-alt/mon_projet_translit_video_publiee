from pathlib import Path

import pytest

from src.subtitle_generator import SubtitleGenerator
from src.video_editor import VideoEditor
from src.voice_generator import VoiceGenerator


def test_subtitle_timestamp():
    generator = SubtitleGenerator()

    assert generator._timestamp(65.5) == "00:01:05,500"


def test_subtitle_generation(tmp_path):
    generator = SubtitleGenerator()

    transcription = {
        "segments": [
            {
                "start": 0,
                "end": 3,
                "text": "Bonjour et bienvenue dans cette vidéo."
            }
        ]
    }

    output = generator.generate(
        transcription,
        tmp_path / "subtitles.srt"
    )

    assert output.exists()
    assert "Bonjour" in output.read_text(encoding="utf-8-sig")


def test_video_editor_configuration():
    editor = VideoEditor()

    assert editor.width == 1080
    assert editor.height == 1920
    assert editor.fps == 30


def test_voice_generator_rejects_language():
    with pytest.raises(ValueError):
        VoiceGenerator(language="de")
