import shutil
import subprocess

import pytest

from src.voice_quality import VoiceQualityAnalyzer, speaking_rate_wpm


pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg absent")


def _tone(path, frequency):
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", f"sine=frequency={frequency}:duration=3:sample_rate=24000",
        "-ac", "1", "-c:a", "pcm_s16le", str(path),
    ], check=True)


def test_voice_analyzer_compares_f0_and_timbre_without_identity_claim(tmp_path):
    reference = tmp_path / "reference.wav"
    dubbed = tmp_path / "dubbed.wav"
    _tone(reference, 220)
    _tone(dubbed, 180)

    result = VoiceQualityAnalyzer.compare(reference, dubbed)
    assert result["reference"]["median_f0_hz"] == pytest.approx(220, abs=4)
    assert result["dubbed"]["median_f0_hz"] == pytest.approx(180, abs=4)
    assert result["median_f0_delta_hz"] < 0
    assert result["identity_similarity_score"] is None
    assert result["identity_claim_supported"] is False


def test_speaking_rate_uses_actual_timeline_duration():
    rate = speaking_rate_wpm(["one two three four five"], 10.0)
    assert rate == pytest.approx(30.0)
    assert speaking_rate_wpm([""], 10.0) == 0.0
    assert speaking_rate_wpm(["one"], 0.0) is None
