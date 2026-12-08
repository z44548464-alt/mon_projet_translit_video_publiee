from __future__ import annotations

import subprocess
from pathlib import Path


class AudioExtractor:
    """Extract source audio for ASR or high-quality voice reference.

    ``extract`` intentionally creates a mono/16 kHz analysis copy for Whisper.
    ``extract_reference`` preserves the source sample rate and channel count.
    """

    def extract(
        self,
        video_path: str | Path,
        output_path: str | Path,
    ) -> Path:
        return self._run(
            video_path,
            output_path,
            ["-ac", "1", "-ar", "16000"],
            description="extraction audio pour transcription",
        )

    def extract_reference(
        self,
        video_path: str | Path,
        output_path: str | Path,
    ) -> Path:
        # Do not force -ac/-ar here: FFmpeg keeps the source channel layout
        # and sample rate while converting the compressed source to PCM WAV.
        return self._run(
            video_path,
            output_path,
            [],
            description="extraction audio haute qualité",
        )

    @staticmethod
    def _run(
        video_path: str | Path,
        output_path: str | Path,
        audio_options: list[str],
        description: str,
    ) -> Path:
        source = Path(video_path)
        destination = Path(output_path)
        if not source.is_file():
            raise FileNotFoundError(f"Vidéo introuvable : {source}")

        destination.parent.mkdir(parents=True, exist_ok=True)
        command = [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(source),
            "-map", "0:a:0", "-vn",
            *audio_options,
            "-c:a", "pcm_s16le",
            str(destination),
        ]
        subprocess.run(command, check=True, capture_output=True, text=True)

        if not destination.is_file() or destination.stat().st_size == 0:
            raise RuntimeError(f"L'{description} a échoué.")
        return destination
