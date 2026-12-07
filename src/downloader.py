from __future__ import annotations

import os
import shutil
from pathlib import Path

import yt_dlp

from src.logger import logger


def download_video(video: dict, destination_dir: Path) -> Path:
    if not shutil.which("ffmpeg"):
        raise RuntimeError("FFmpeg est introuvable.")

    destination_dir.mkdir(parents=True, exist_ok=True)
    output = destination_dir / "video_pas_traite.mp4"
    for old in destination_dir.glob("video_pas_traite.*"):
        old.unlink()

    base_options = {
        "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "outtmpl": str(destination_dir / "video_pas_traite.%(ext)s"),
        "merge_output_format": "mp4",
        "noplaylist": True,
        "retries": 5,
        "fragment_retries": 5,
        "sleep_interval_requests": 1,
        "extractor_args": {
            "youtube": {"player_client": ["tv", "web_safari", "mweb", "android"]}
        },
    }

    # Proxy optionnel
    if os.getenv("YT_PROXY"):
        base_options["proxy"] = os.environ["YT_PROXY"]

    # Tentatives dans l'ordre : sans cookies, fichier cookies, cookies navigateur
    attempts = [{}]
    if Path("cookies.txt").exists():
        attempts.append({"cookiefile": "cookies.txt"})
    attempts.append({"cookiesfrombrowser": ("chrome",)})

    last_error = None
    for extra in attempts:
        try:
            logger.info("Téléchargement de %s (%s)", video["url"], list(extra) or "sans cookies")
            with yt_dlp.YoutubeDL({**base_options, **extra}) as ydl:
                ydl.download([video["url"]])
            break
        except Exception as exc:
            last_error = exc
            logger.warning("Échec : %s", exc)
    else:
        raise RuntimeError(f"Tous les essais ont échoué : {last_error}")

    if not output.exists():
        found = list(destination_dir.glob("video_pas_traite.*"))
        if len(found) == 1:
            found[0].rename(output)

    if not output.exists() or output.stat().st_size == 0:
        raise RuntimeError("Téléchargement vide ou introuvable.")

    logger.info("Vidéo téléchargée : %s (%d octets)", output.name, output.stat().st_size)
    return output
