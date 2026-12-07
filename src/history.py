from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from src.config import config
from src.logger import logger


class VideoHistory:
    def __init__(self, path: Path | None = None):
        self.path = path or config.history_file
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data = self._load()

    def _load(self) -> Any:
        if not self.path.exists():
            return []

        try:
            with self.path.open("r", encoding="utf-8") as file:
                data = json.load(file)

            if not isinstance(data, (list, dict)):
                raise ValueError("Format d'historique JSON non reconnu.")

            return data

        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Historique JSON invalide : {self.path}"
            ) from exc

    def _entries(self) -> list[dict]:
        if isinstance(self.data, list):
            return [x for x in self.data if isinstance(x, dict)]

        for key in ("videos", "historique", "history", "pipeline_videos"):
            value = self.data.get(key)
            if isinstance(value, list):
                return [x for x in value if isinstance(x, dict)]

        return []

    def contains(self, video_id: str) -> bool:
        return any(
            str(item.get("video_id", "")) == str(video_id)
            for item in self._entries()
        )

    def processed_ids(self) -> set[str]:
        return {
            str(item["video_id"])
            for item in self._entries()
            if item.get("video_id")
        }

    def add(self, record: dict) -> None:
        video_id = record.get("video_id")

        if not video_id:
            raise ValueError("Une entrée d'historique doit avoir video_id.")

        if self.contains(str(video_id)):
            logger.info("Vidéo déjà présente dans l'historique : %s", video_id)
            return

        if isinstance(self.data, list):
            self.data.append(record)
        else:
            target_key = None

            for key in ("videos", "historique", "history", "pipeline_videos"):
                if isinstance(self.data.get(key), list):
                    target_key = key
                    break

            if target_key is None:
                target_key = "pipeline_videos"
                self.data[target_key] = []

            self.data[target_key].append(record)

        self.save()

    def save(self) -> None:
        fd, temporary_path = tempfile.mkstemp(
            prefix="historique_",
            suffix=".tmp",
            dir=str(self.path.parent),
        )

        try:
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                json.dump(
                    self.data,
                    file,
                    ensure_ascii=False,
                    indent=2,
                )
                file.flush()
                os.fsync(file.fileno())

            os.replace(temporary_path, self.path)
            logger.info("Historique sauvegardé : %s", self.path)

        except Exception:
            if os.path.exists(temporary_path):
                os.unlink(temporary_path)
            raise
