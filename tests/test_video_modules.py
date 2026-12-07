from src.video_analyzer import VideoAnalyzer
from src.video_processor import VideoProcessor


def test_video_processor_configuration():
    processor = VideoProcessor()

    assert processor.width == 1080
    assert processor.height == 1920
    assert processor.fps == 30


def test_analyzer_exists():
    analyzer = VideoAnalyzer()
    assert analyzer is not None
