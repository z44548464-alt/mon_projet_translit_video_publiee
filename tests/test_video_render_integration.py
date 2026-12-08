import shutil
import subprocess
from pathlib import Path

import pytest

from src.video_editor import VideoEditor
from src.video_quality import VideoQualityChecker


pytestmark = pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
    reason="FFmpeg/FFprobe absent",
)


def _run(*args):
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *map(str, args)],
        check=True, capture_output=True, text=True,
    )


def _make_source(path: Path, width: int, height: int, channels: int, rate: int):
    video = f"color=c=0x203040:s={width}x{height}:r=24:d=4"
    if channels == 1:
        audio = f"sine=frequency=440:duration=4:sample_rate={rate}"
    else:
        audio = f"aevalsrc=0.08*sin(2*PI*220*t)|0.06*sin(2*PI*330*t):s={rate}:d=4:c=stereo"
    _run(
        "-f", "lavfi", "-i", video,
        "-f", "lavfi", "-i", audio,
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ar", str(rate), "-ac", str(channels), path,
    )


def _make_voice(path: Path):
    _run(
        "-f", "lavfi", "-i", "sine=frequency=260:duration=4:sample_rate=24000",
        "-ac", "1", "-c:a", "pcm_s16le", path,
    )


def _make_music(path: Path, channels: int):
    if channels == 1:
        source = "sine=frequency=130:duration=4:sample_rate=32000"
    else:
        source = "aevalsrc=0.06*sin(2*PI*130*t)|0.04*sin(2*PI*170*t):s=32000:d=4:c=stereo"
    _run("-f", "lavfi", "-i", source, "-c:a", "pcm_s24le", path)


@pytest.mark.parametrize(
    "width,height,channels,rate",
    [
        (320, 180, 2, 44100),   # 16:9 Stereo, 44.1 kHz
        (180, 320, 1, 48000),   # 9:16 Mono, 48 kHz
        (240, 240, 2, 48000),   # 1:1 Stereo, 48 kHz
    ],
)
def test_render_preserves_geometry_fps_duration_and_audio_format(
    tmp_path, width, height, channels, rate
):
    source = tmp_path / "source.mp4"
    voice = tmp_path / "voice.wav"
    music = tmp_path / "music.wav"
    output = tmp_path / "dubbed.mp4"
    _make_source(source, width, height, channels, rate)
    _make_voice(voice)
    _make_music(music, channels)

    VideoEditor().render(
        source, voice, output, music_path=music, music_volume=0.25,
    )
    result = VideoQualityChecker().check(output, original_path=source)

    assert result["valid"], result["errors"]
    assert result["full_decode_ok"] is True
    assert result["metadata"]["width"] == width
    assert result["metadata"]["height"] == height
    assert result["metadata"]["fps"] == pytest.approx(24.0, abs=0.02)
    assert result["metadata"]["duration_seconds"] == pytest.approx(4.0, abs=0.05)
    assert result["metadata"]["audio_channels"] == channels
    assert result["metadata"]["audio_sample_rate"] == rate
    assert result["metadata"]["subtitle_streams"] == 0
    assert result["audio_metrics"]["integrated_lufs"] == pytest.approx(-16.0, abs=1.0)
    assert result["audio_metrics"]["true_peak_dbtp"] <= -1.3
    assert result["audio_metrics"]["clipped_samples"] == 0
    if channels == 2:
        assert result["audio_metrics"]["stereo_correlation"] is not None
