from __future__ import annotations

import os
import time
from pathlib import Path

import requests


GRAPH_VERSION = os.getenv("GRAPH_VERSION", "v26.0")
GRAPH_URL = f"https://graph.facebook.com/{GRAPH_VERSION}"


class FacebookPublisher:
    def __init__(self, logger=None):
        self.logger = logger
        self.page_id = os.getenv("PAGE_ID", "").strip()
        self.token = os.getenv("PAGE_ACCESS_TOKEN", "").strip()
        self.enabled = os.getenv("FACEBOOK_ENABLED", "1").lower() in {
            "1", "true", "yes", "oui"
        }

    def log(self, message: str):
        if self.logger:
            try:
                self.logger.info(message)
                return
            except Exception:
                pass
        print(f"[FACEBOOK] {message}")

    @staticmethod
    def response_data(response):
        try:
            return response.json()
        except ValueError:
            return {"message": response.text[:500]}

    @staticmethod
    def explain_error(data):
        error = data.get("error", {})
        if isinstance(error, dict):
            return (
                error.get("message")
                or error.get("error_user_msg")
                or str(error)
            )
        return str(data)

    def publish_reel(self, video_path: Path, caption: str = "") -> str | None:
        video_path = Path(video_path)

        if not self.enabled:
            self.log("Publication désactivée dans FACEBOOK_ENABLED.")
            return None

        if not self.page_id or not self.token:
            self.log("PAGE_ID ou PAGE_ACCESS_TOKEN absent.")
            return None

        if not video_path.is_file() or video_path.stat().st_size == 0:
            self.log(f"Fichier vidéo invalide : {video_path}")
            return None

        video_id = None

        try:
            # 1. Initialisation de l'upload
            self.log("Étape 1/3 : initialisation du Reel Facebook.")

            response = requests.post(
                f"{GRAPH_URL}/{self.page_id}/video_reels",
                data={
                    "upload_phase": "start",
                    "access_token": self.token,
                },
                timeout=60,
            )

            data = self.response_data(response)
            video_id = data.get("video_id")
            upload_url = data.get("upload_url")

            if not response.ok or not video_id or not upload_url:
                self.log(
                    "Échec initialisation : "
                    + self.explain_error(data)
                )
                return None

            # 2. Envoi du fichier vidéo
            file_size = video_path.stat().st_size
            self.log(
                f"Étape 2/3 : envoi de la vidéo "
                f"({file_size / (1024 * 1024):.2f} Mo)."
            )

            with video_path.open("rb") as video_file:
                upload_response = requests.post(
                    upload_url,
                    data=video_file,
                    headers={
                        "Authorization": f"OAuth {self.token}",
                        "offset": "0",
                        "file_size": str(file_size),
                    },
                    timeout=900,
                )

            upload_data = self.response_data(upload_response)

            if not upload_response.ok or not upload_data.get("success"):
                self.log(
                    f"Échec upload HTTP {upload_response.status_code} : "
                    f"{self.explain_error(upload_data)}"
                )
                return None

            # 3. Publication
            self.log("Étape 3/3 : publication du Reel.")

            finish_response = requests.post(
                f"{GRAPH_URL}/{self.page_id}/video_reels",
                data={
                    "upload_phase": "finish",
                    "video_id": video_id,
                    "video_state": "PUBLISHED",
                    "description": (caption or "")[:2200],
                    "access_token": self.token,
                },
                timeout=90,
            )

            finish_data = self.response_data(finish_response)

            if not finish_response.ok or "error" in finish_data:
                self.log(
                    "Échec publication : "
                    + self.explain_error(finish_data)
                )
                return None

            self.log(f"Reel envoyé à Facebook : {video_id}")

            # Vérification du traitement par Facebook
            for attempt in range(20):
                status_response = requests.get(
                    f"{GRAPH_URL}/{video_id}",
                    params={
                        "fields": "status",
                        "access_token": self.token,
                    },
                    timeout=30,
                )

                status_data = self.response_data(status_response)
                status = status_data.get("status", {})
                video_status = (
                    status.get("video_status")
                    if isinstance(status, dict)
                    else None
                )

                self.log(
                    f"Vérification Facebook {attempt + 1}/20 : "
                    f"{video_status or 'en traitement'}"
                )

                if video_status == "ready":
                    self.log("Reel Facebook prêt.")
                    return video_id

                if video_status in ("error", "expired"):
                    self.log(f"Traitement Facebook échoué : {video_status}")
                    return None

                time.sleep(6)

            self.log(
                "Publication envoyée, mais le statut final "
                "n'a pas été confirmé dans le délai prévu."
            )
            return video_id

        except requests.RequestException as exc:
            self.log(f"Erreur réseau Facebook : {exc}")
            return None

        except Exception as exc:
            self.log(
                f"Erreur Facebook : {type(exc).__name__}: {exc}"
            )
            return None
