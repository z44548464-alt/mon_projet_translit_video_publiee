from __future__ import annotations

import subprocess
from pathlib import Path


class VideoProcessor:
    def __init__(
        self,
        width: int = 1080,
        height: int = 1920,
        fps: int = 30
    ):
        self.width = width
        self.height = height
        self.fps = fps

    def process(
        self,
        input_path: str | Path,
        output_path: str | Path
    ) -> Path:
        source = Path(input_path)
        destination = Path(output_path)

        if not source.is_file():
            raise FileNotFoundError(source)

        destination.parent.mkdir(parents=True, exist_ok=True)

        # Ajuste la vidéo au format vertical 9:16.
        # Le cadrage central remplit l'image sans déformation.
        video_filter = (
            f"scale={self.width}:{self.height}:"
            "force_original_aspect_ratio=increase,"
            f"crop={self.width}:{self.height},"
            f"fps={self.fps},"
            "setsar=1"
        )

        command = [
            "ffmpeg",
            "-y",
            "-i", str(source),
            "-map", "0:v:0",
            "-map", "0:a?",
            "-vf", video_filter,
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "20",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "192k",
            "-ar", "44100",
            "-movflags", "+faststart",
            str(destination)
        ]

        subprocess.run(command, check=True)

        if not destination.is_file() or destination.stat().st_size == 0:
            raise RuntimeError("La vidéo préparée est vide.")

        return destination
