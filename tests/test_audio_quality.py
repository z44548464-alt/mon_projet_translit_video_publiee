import shutil
import subprocess
from pathlib import Path

import pytest

from src.audio_quality import AudioQualityAnalyzer


pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg absent")


def _ffmpeg(*args):
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *map(str, args)], check=True)


def test_audio_analyzer_measures_ebu_r128_rms_and_stereo_correlation(tmp_path):
    audio = tmp_path / "stereo.wav"
    _ffmpeg(
        "-f", "lavfi", "-i",
        "aevalsrc=0.20*sin(2*PI*220*t)|0.10*sin(2*PI*330*t):s=48000:d=4:c=stereo",
        "-c:a", "pcm_s24le", audio,
    )

    analyzer = AudioQualityAnalyzer()
    metrics = analyzer.analyze(audio)

    assert metrics["channels"] == 2
    assert metrics["sample_rate"] == 48000
    assert -30 < metrics["integrated_lufs"] < -5
    assert metrics["true_peak_dbtp"] < 0
    assert metrics["rms_dbfs"] < 0
    assert metrics["clipped_samples"] == 0
    assert metrics["stereo_correlation"] is not None
    assert metrics["stereo_correlation"] < 0.999


def test_audio_analyzer_detects_clipping_and_loudness_out_of_target():
    analyzer = AudioQualityAnalyzer(target_lufs=-16, true_peak_limit_dbtp=-1.5)
    errors = analyzer.validate({
        "integrated_lufs": -8.0,
        "true_peak_dbtp": -0.1,
        "clipped_samples": 4,
        "channels": 2,
        "stereo_correlation": 1.0,
    })
    assert any("Loudness hors cible" in error for error in errors)
    assert any("True Peak excessif" in error for error in errors)
    assert any("Écrêtage détecté" in error for error in errors)
