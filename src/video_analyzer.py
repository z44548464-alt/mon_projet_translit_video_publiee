from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any


class VideoAnalyzer:
    def __init__(self):
        self._check_ffprobe()

    @staticmethod
    def _check_ffprobe():
        try:
            subprocess.run(
                ["ffprobe", "-version"],
                capture_output=True,
                check=True,
            )
        except (FileNotFoundError, subprocess.CalledProcessError) as exc:
            raise RuntimeError("ffprobe est absent. Installe FFmpeg.") from exc

    def analyze(self, video_path: str | Path) -> dict[str, Any]:
        path = Path(video_path)
        if not path.is_file():
            raise FileNotFoundError(f"Vidéo introuvable : {path}")

        result = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_streams", "-show_format",
                "-of", "json", str(path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(result.stdout)
        streams = data.get("streams", [])
        video_stream = next(
            (stream for stream in streams if stream.get("codec_type") == "video"),
            None,
        )
        audio_stream = next(
            (stream for stream in streams if stream.get("codec_type") == "audio"),
            None,
        )

        if video_stream is None:
            raise ValueError("Aucun flux vidéo détecté.")

        duration_value = data.get("format", {}).get("duration")
        if duration_value in (None, "N/A"):
            duration_value = video_stream.get("duration", 0)
        duration = float(duration_value or 0)

        fps_value = video_stream.get("avg_frame_rate", "0/1")
        try:
            numerator, denominator = fps_value.split("/")
            fps = float(numerator) / float(denominator) if float(denominator) else 0
        except (ValueError, ZeroDivisionError):
            fps = 0.0

        return {
            "file": str(path),
            "duration_seconds": duration,
            "width": int(video_stream.get("width", 0)),
            "height": int(video_stream.get("height", 0)),
            "fps": round(fps, 6),
            "video_codec": video_stream.get("codec_name"),
            "pixel_format": video_stream.get("pix_fmt"),
            "sample_aspect_ratio": video_stream.get("sample_aspect_ratio"),
            "display_aspect_ratio": video_stream.get("display_aspect_ratio"),
            "audio_present": audio_stream is not None,
            "audio_codec": audio_stream.get("codec_name") if audio_stream else None,
            "audio_sample_rate": (
                int(audio_stream["sample_rate"])
                if audio_stream and str(audio_stream.get("sample_rate", "")).isdigit()
                else None
            ),
            "audio_channels": int(audio_stream.get("channels", 0)) if audio_stream else None,
            "audio_channel_layout": audio_stream.get("channel_layout") if audio_stream else None,
            "subtitle_streams": sum(
                1 for stream in streams if stream.get("codec_type") == "subtitle"
            ),
            "format": data.get("format", {}).get("format_name"),
        }
