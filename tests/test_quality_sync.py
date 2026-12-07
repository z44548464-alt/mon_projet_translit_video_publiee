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


def test_quality_checker_configuration():
    checker = VideoQualityChecker()

    assert checker.minimum_width == 1080
    assert checker.minimum_height == 1920
    assert checker.minimum_fps == 24
