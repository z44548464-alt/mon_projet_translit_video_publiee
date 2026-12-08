from pathlib import Path

import pytest

from src.video_analyzer import VideoAnalyzer
from src.video_processor import VideoProcessor


def test_video_processor_does_not_force_output_format():
    processor = VideoProcessor()
    assert processor.width is None
    assert processor.height is None
    assert processor.fps is None


def test_video_processor_copies_the_original_unchanged(tmp_path):
    source = tmp_path / "source.bin"
    output = tmp_path / "copy.bin"
    source.write_bytes(b"original-stream-data\x00\x01")

    result = VideoProcessor(width=1080, height=1920, fps=30).process(source, output)

    assert result == output
    assert output.read_bytes() == source.read_bytes()


def test_video_processor_rejects_same_source_and_destination(tmp_path):
    source = tmp_path / "source.bin"
    source.write_bytes(b"x")
    with pytest.raises(ValueError):
        VideoProcessor().process(source, source)


def test_video_processor_rejects_missing_source(tmp_path):
    with pytest.raises(FileNotFoundError):
        VideoProcessor().process(tmp_path / "missing.mp4", tmp_path / "out.mp4")


def test_analyzer_exists():
    analyzer = VideoAnalyzer()
    assert analyzer is not None
