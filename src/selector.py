from __future__ import annotations

from typing import Any

import yt_dlp

from src.config import config
from src.history import VideoHistory
from src.logger import logger


def _extract_channel_entries(channel: dict[str, Any]) -> list[dict]:
    options = {
        "extract_flat": True,
        "quiet": True,
        "no_warnings": True,
        "ignoreerrors": True,
        "playlistend": 30,
    }

    with yt_dlp.YoutubeDL(options) as ydl:
        result = ydl.extract_info(channel["url"], download=False)

    if not result:
        return []

    entries = result.get("entries") or []

    return [
        entry for entry in entries
        if entry and entry.get("id")
    ]


def _get_video_details(
    entry: dict,
    channel: dict[str, Any],
) -> dict | None:
    video_id = str(entry["id"])

    url = entry.get("url") or entry.get("webpage_url")
    if not url or not str(url).startswith("http"):
        url = f"https://www.youtube.com/watch?v={video_id}"

    options = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
    }

    try:
        with yt_dlp.YoutubeDL(options) as ydl:
            info = ydl.extract_info(url, download=False)

        if not info:
            return None

        duration = info.get("duration")
        if duration is None:
            return None

        minimum = config.settings["sources"].get(
            "minimum_duration_seconds", 15
        )
        maximum = config.settings["sources"].get(
            "maximum_duration_seconds", 600
        )

        if not minimum <= duration <= maximum:
            return None

        return {
            "video_id": str(info.get("id", video_id)),
            "url": info.get("webpage_url") or url,
            "title": info.get("title") or "Sans titre",
            "duration": int(duration),
            "upload_date": info.get("upload_date") or "",
            "channel_name": channel["name"],
            "channel_url": channel["url"],
        }

    except Exception as exc:
        logger.warning(
            "Impossible de récupérer les détails de %s : %s",
            video_id,
            exc,
        )
        return None


def select_video(history: VideoHistory | None = None) -> dict | None:
    history = history or VideoHistory()
    candidates = []

    for channel in config.active_channels:
        logger.info("Recherche dans la chaîne : %s", channel["name"])

        try:
            entries = _extract_channel_entries(channel)
        except Exception as exc:
            logger.exception(
                "Erreur pendant la lecture de %s : %s",
                channel["name"],
                exc,
            )
            continue

        for entry in entries:
            video_id = str(entry["id"])

            if history.contains(video_id):
                continue

            details = _get_video_details(entry, channel)

            if details and not history.contains(details["video_id"]):
                candidates.append(details)

    if not candidates:
        logger.info("Aucune nouvelle vidéo admissible trouvée.")
        return None

    candidates.sort(
        key=lambda item: item.get("upload_date", ""),
        reverse=True,
    )

    selected = candidates[0]

    logger.info(
        "Vidéo sélectionnée : %s (%s)",
        selected["title"],
        selected["video_id"],
    )

    return selected
