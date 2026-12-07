from __future__ import annotations

from datetime import datetime, time
from zoneinfo import ZoneInfo

from src.config import config
from src.logger import logger


def _parse_time(value: str) -> time:
    try:
        return time.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"Heure invalide dans settings.yaml : {value}") from exc


def is_allowed_now(now: datetime | None = None) -> bool:
    if not config.respect_deure:
        logger.info("Respect des horaires désactivé.")
        return True

    timezone = ZoneInfo(config.timezone)
    current = now.astimezone(timezone) if now else datetime.now(timezone)
    current_time = current.time().replace(tzinfo=None)

    windows = config.settings.get("schedule", {}).get("windows", [])

    if not windows:
        logger.warning("Aucune fenêtre horaire configurée.")
        return False

    for window in windows:
        start = _parse_time(window["start"])
        end = _parse_time(window["end"])

        if start <= end:
            allowed = start <= current_time <= end
        else:
            # Fenêtre traversant minuit, par exemple 22:00 -> 02:00.
            allowed = current_time >= start or current_time <= end

        if allowed:
            logger.info("Exécution autorisée par la fenêtre %s - %s", start, end)
            return True

    logger.info("En dehors des fenêtres horaires.")
    return False
