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


def test_video_editor_does_not_force_output_format():
    editor = VideoEditor()

    assert editor.width is None
    assert editor.height is None
    assert editor.fps is None


def test_voice_generator_rejects_language():
    with pytest.raises(ValueError):
        VoiceGenerator(language="de")


def test_video_editor_rejects_burned_subtitle_input(tmp_path):
    video = tmp_path / "input.mp4"
    voice = tmp_path / "voice.wav"
    subtitle = tmp_path / "captions.srt"
    output = tmp_path / "output.mp4"
    video.write_bytes(b"not a real video")
    voice.write_bytes(b"not a real audio")
    subtitle.write_text("1\\n00:00:00,000 --> 00:00:01,000\\nText\\n", encoding="utf-8")

    with pytest.raises(ValueError, match="sous-titres incrustés sont désactivés"):
        VideoEditor().render(video, voice, output, subtitle_path=subtitle)
