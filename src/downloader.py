from __future__ import annotations

import os
import random
from pathlib import Path, PurePosixPath

import cloudinary
import cloudinary.api
import requests

from src.logger import logger


def _configure_cloudinary() -> None:
    cloud_name = os.getenv("CLOUDINARY_CLOUD_NAME", "").strip()
    api_key = os.getenv("CLOUDINARY_API_KEY", "").strip()
    api_secret = os.getenv("CLOUDINARY_API_SECRET", "").strip()

    if not all((cloud_name, api_key, api_secret)):
        raise RuntimeError(
            "Configuration Cloudinary incomplète."
        )

    cloudinary.config(
        cloud_name=cloud_name,
        api_key=api_key,
        api_secret=api_secret,
        secure=True,
    )


def select_random_video() -> dict:
    """
    Sélection aléatoire d'une vidéo MP4 dans
    le véritable dossier Cloudinary videos/.
    """

    _configure_cloudinary()

    resources = []
    next_cursor = None

    logger.info(
        "Recherche des vidéos dans le dossier Cloudinary : videos"
    )

    while True:
        options = {"max_results": 500}

        if next_cursor:
            options["next_cursor"] = next_cursor

        response = cloudinary.api.resources_by_asset_folder(
            "videos",
            **options,
        )

        for item in response.get("resources", []):

            if item.get("resource_type") != "video":
                continue

            if item.get("type") != "upload":
                continue

            if item.get("format", "").lower() != "mp4":
                continue

            if not item.get("secure_url"):
                continue

            resources.append(item)

        next_cursor = response.get("next_cursor")

        if not next_cursor:
            break

    if not resources:
        raise RuntimeError(
            "Aucune vidéo MP4 trouvée dans le dossier Cloudinary/videos. "
            "Vérifie que tes vidéos sont des ressources upload de type video."
        )

    selected = random.choice(resources)

    public_id = selected["public_id"]

    filename = (
        selected.get("display_name")
        or selected.get("filename")
        or PurePosixPath(public_id).name
    )

    filename = Path(filename).stem

    title = filename.replace("_", " ").strip()

    if not title:
        title = "Educational video"

    video = {
        "video_id": public_id,
        "title": title,
        "filename": filename + ".mp4",
        "url": selected["secure_url"],
        "channel_name": "Cloudinary",
        "source": "cloudinary",
    }

    logger.info("Vidéo sélectionnée : %s", filename)
    logger.info("Public ID : %s", public_id)

    return video


def download_video(video: dict, destination_dir: Path) -> Path:

    if not video.get("url"):
        raise ValueError("URL Cloudinary absente.")

    destination_dir.mkdir(parents=True, exist_ok=True)

    output = destination_dir / "video_pas_traite.mp4"

    for old in destination_dir.glob("video_pas_traite.*"):
        old.unlink()

    logger.info(
        "Téléchargement depuis Cloudinary : %s",
        video.get("filename", video["video_id"]),
    )

    try:
        with requests.get(
            video["url"],
            stream=True,
            timeout=(30, 300),
        ) as response:

            response.raise_for_status()

            with output.open("wb") as file:
                for chunk in response.iter_content(
                    chunk_size=1024 * 1024
                ):
                    if chunk:
                        file.write(chunk)

    except Exception:
        output.unlink(missing_ok=True)
        raise

    if not output.exists() or output.stat().st_size == 0:
        raise RuntimeError(
            "Téléchargement Cloudinary vide ou introuvable."
        )

    logger.info(
        "Téléchargement terminé : %s (%d octets)",
        output.name,
        output.stat().st_size,
    )

    return output
