import pytest

from src.storage_r2 import ALLOWED_KEYS


def test_only_two_r2_video_keys():
    assert ALLOWED_KEYS == {
        "video_pas_traite.mp4",
        "video_traite.mp4",
    }


def test_no_history_or_audio_in_r2():
    assert "historique_videos.json" not in ALLOWED_KEYS
    assert "audio.mp3" not in ALLOWED_KEYS
    assert "frames/" not in ALLOWED_KEYS
