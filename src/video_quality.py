from __future__ import annotations

import subprocess
from pathlib import Path

from src.video_analyzer import VideoAnalyzer


class VideoQualityChecker:

    def __init__(
        self,
        minimum_width: int = 1080,
        minimum_height: int = 1920,
        minimum_fps: float = 24,
        minimum_audio_bitrate: int = 96000
    ):
        self.minimum_width = minimum_width
        self.minimum_height = minimum_height
        self.minimum_fps = minimum_fps
        self.minimum_audio_bitrate = minimum_audio_bitrate
        self.analyzer = VideoAnalyzer()

    def check(self, video_path: str | Path) -> dict:
        path = Path(video_path)

        metadata = self.analyzer.analyze(path)
        errors = []
        warnings = []

        if metadata["width"] < self.minimum_width:
            errors.append("Largeur vidéo insuffisante.")

        if metadata["height"] < self.minimum_height:
            errors.append("Hauteur vidéo insuffisante.")

        if metadata["fps"] < self.minimum_fps:
            warnings.append("Fréquence d'images inférieure à 24 FPS.")

        if not metadata["audio_present"]:
            errors.append("Aucune piste audio.")

        if metadata["duration_seconds"] <= 0:
            errors.append("Durée vidéo invalide.")

        audio_bitrate = None

        result = subprocess.run(
            [
                "ffprobe",
                "-v", "error",
                "-select_streams", "a:0",
                "-show_entries", "stream=bit_rate",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(path)
            ],
            capture_output=True,
            text=True
        )

        if result.returncode == 0 and result.stdout.strip():
            try:
                audio_bitrate = int(result.stdout.strip())
                if audio_bitrate < self.minimum_audio_bitrate:
                    warnings.append("Débit audio faible.")
            except ValueError:
                warnings.append("Débit audio non déterminé.")

        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
            "metadata": metadata,
            "audio_bitrate": audio_bitrate
        }
