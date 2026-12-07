from __future__ import annotations

import shutil
from pathlib import Path

import yt_dlp

from src.logger import logger


def download_video(video: dict, destination_dir: Path) -> Path:
    if not shutil.which("ffmpeg"):
        raise RuntimeError(
            "FFmpeg est introuvable. Installe-le avant le téléchargement."
        )

    destination_dir.mkdir(parents=True, exist_ok=True)

    output_template = str(
        destination_dir / "video_pas_traite.%(ext)s"
    )

    options = {
        "format": (
            "bestvideo[ext=mp4]+bestaudio[ext=m4a]/"
            "best[ext=mp4]/best"
        ),
        "outtmpl": output_template,
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": False,
        "no_warnings": False,
        "retries": 3,
        "fragment_retries": 3,
        "postprocessors": [
            {
                "key": "FFmpegVideoRemuxer",
                "preferedformat": "mp4",
            }
        ],
    }

    logger.info("Téléchargement de : %s", video["url"])

    with yt_dlp.YoutubeDL(options) as ydl:
        ydl.download([video["url"]])

    output = destination_dir / "video_pas_traite.mp4"

    if not output.exists():
        alternatives = list(
            destination_dir.glob("video_pas_traite.*")
        )

        if len(alternatives) == 1:
            alternatives[0].rename(output)

    if not output.exists():
        raise RuntimeError(
            "Le téléchargement n'a pas produit video_pas_traite.mp4."
        )

    if output.stat().st_size == 0:
        raise RuntimeError("La vidéo téléchargée est vide.")

    logger.info(
        "Vidéo originale téléchargée : %s (%d octets)",
        output.name,
        output.stat().st_size,
    )

    return output
