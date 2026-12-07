from __future__ import annotations

import subprocess
from pathlib import Path


class AudioExtractor:
    """Extrait une piste audio normalisée pour la transcription."""

    def extract(
        self,
        video_path: str | Path,
        output_path: str | Path
    ) -> Path:
        source = Path(video_path)
        destination = Path(output_path)

        if not source.is_file():
            raise FileNotFoundError(f"Vidéo introuvable : {source}")

        destination.parent.mkdir(parents=True, exist_ok=True)

        command = [
            "ffmpeg",
            "-y",
            "-i", str(source),
            "-vn",
            "-ac", "1",
            "-ar", "16000",
            "-c:a", "pcm_s16le",
            str(destination)
        ]

        subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True
        )

        if not destination.is_file() or destination.stat().st_size == 0:
            raise RuntimeError("L'extraction audio a échoué.")

        return destination
