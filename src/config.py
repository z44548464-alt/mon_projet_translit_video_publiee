from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv


ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_FILE = ROOT_DIR / "config" / "settings.yaml"

load_dotenv(ROOT_DIR / ".env")


def env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default

    value = value.strip().lower()

    if value in {"1", "true", "yes", "oui", "on"}:
        return True

    if value in {"0", "false", "no", "non", "off"}:
        return False

    raise ValueError(f"Valeur booléenne invalide pour {name}: {value}")


def read_yaml(path: Path = CONFIG_FILE) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Configuration introuvable : {path}")

    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}

    if not isinstance(data, dict):
        raise ValueError("Le fichier settings.yaml doit contenir un objet YAML.")

    return data


@dataclass(frozen=True)
class AppConfig:
    root_dir: Path
    settings: dict[str, Any]

    publication: bool
    respect_deure: bool
    lg_voix: str

    youtube_channels: list[dict[str, Any]]
    timezone: str

    r2_account_id: str
    r2_access_key_id: str
    r2_secret_access_key: str
    r2_bucket_name: str

    @property
    def r2_endpoint_url(self) -> str:
        if not self.r2_account_id:
            return ""

        return (
            f"https://{self.r2_account_id}.r2.cloudflarestorage.com"
        )

    @property
    def original_video_key(self) -> str:
        return self.settings["storage"]["original_key"]

    @property
    def processed_video_key(self) -> str:
        return self.settings["storage"]["processed_key"]

    @property
    def history_file(self) -> Path:
        relative = self.settings["history"]["file"]
        return self.root_dir / relative

    @property
    def active_channels(self) -> list[dict[str, Any]]:
        return [
            channel
            for channel in self.youtube_channels
            if channel.get("enabled", True)
        ]

    def validate_r2(self) -> None:
        missing = []

        if not self.r2_account_id:
            missing.append("R2_ACCOUNT_ID")
        if not self.r2_access_key_id:
            missing.append("R2_ACCESS_KEY_ID")
        if not self.r2_secret_access_key:
            missing.append("R2_SECRET_ACCESS_KEY")
        if not self.r2_bucket_name:
            missing.append("R2_BUCKET_NAME")

        if missing:
            raise RuntimeError(
                "Configuration R2 incomplète : " + ", ".join(missing)
            )


def load_config() -> AppConfig:
    settings = read_yaml()

    sources = settings.get("sources", {})
    voice = settings.get("voice", {})
    project = settings.get("project", {})

    channels = sources.get("youtube_channels", [])
    if not isinstance(channels, list):
        raise ValueError("sources.youtube_channels doit être une liste.")

    supported_languages = voice.get(
        "supported_languages", ["en", "fr", "es", "ar"]
    )

    language = os.getenv(
        "LG_VOIX",
        voice.get("default_language", "fr")
    ).strip().lower()

    if language not in supported_languages:
        raise ValueError(
            f"Langue vocale non supportée : {language}. "
            f"Langues autorisées : {supported_languages}"
        )

    storage = settings.get("storage", {})
    if storage.get("original_key") != "video_pas_traite.mp4":
        raise ValueError("La clé R2 originale doit être video_pas_traite.mp4.")

    if storage.get("processed_key") != "video_traite.mp4":
        raise ValueError("La clé R2 finale doit être video_traite.mp4.")

    publication_default = settings.get(
        "publication", {}
    ).get("enabled_by_default", False)

    return AppConfig(
        root_dir=ROOT_DIR,
        settings=settings,
        publication=env_bool("PUBLICATION", publication_default),
        respect_deure=env_bool("RESPECT_DEURE", True),
        lg_voix=language,
        youtube_channels=channels,
        timezone=os.getenv(
            "TIMEZONE",
            project.get("timezone", "Africa/Casablanca")
        ),
        r2_account_id=os.getenv("R2_ACCOUNT_ID", "").strip(),
        r2_access_key_id=os.getenv("R2_ACCESS_KEY_ID", "").strip(),
        r2_secret_access_key=os.getenv(
            "R2_SECRET_ACCESS_KEY", ""
        ).strip(),
        r2_bucket_name=os.getenv("R2_BUCKET_NAME", "").strip(),
    )


config = load_config()
