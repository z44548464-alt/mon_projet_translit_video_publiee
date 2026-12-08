from __future__ import annotations

import shutil
from pathlib import Path


class VideoProcessor:
    """Non-destructive video pass-through.

    The source picture is never resized, cropped, reframed or frame-rate
    converted. ``width``, ``height`` and ``fps`` remain accepted only for
    backwards compatibility with older callers; they are intentionally not
    applied.
    """

    def __init__(
        self,
        width: int | None = None,
        height: int | None = None,
        fps: int | None = None,
    ):
        self.width = width
        self.height = height
        self.fps = fps

    def process(
        self,
        input_path: str | Path,
        output_path: str | Path,
    ) -> Path:
        source = Path(input_path)
        destination = Path(output_path)

        if not source.is_file():
            raise FileNotFoundError(source)
        if source.resolve() == destination.resolve():
            raise ValueError("Le fichier source et la destination doivent être différents.")

        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)

        if not destination.is_file() or destination.stat().st_size == 0:
            raise RuntimeError("La copie vidéo est vide.")

        return destination
