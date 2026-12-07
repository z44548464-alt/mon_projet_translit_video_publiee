from __future__ import annotations

import os
from pathlib import Path

from src.config import config
from src.publishers.facebook import FacebookPublisher
from src.publishers.tiktok import TikTokPublisher


class PublicationManager:
    def __init__(self):
        self.settings = config.settings
        self.platform_settings = (
            self.settings.get("publication", {}).get("platforms", {})
        )

    def log(self, message):
        print(f"[PUBLICATION] {message}", flush=True)

    def platform_enabled(self, name):
        # Les plateformes désactivées dans YAML ne sont jamais activées
        # par une variable d'environnement.
        yaml_enabled = bool(self.platform_settings.get(name, False))

        env_name = f"{name.upper()}_ENABLED"
        env_value = os.getenv(env_name)

        if env_value is None:
            return yaml_enabled

        return yaml_enabled and env_value.strip().lower() in {
            "1", "true", "yes", "oui"
        }

    def publish_all(self, video_path, titles=None, caption=""):
        video_path = Path(video_path)
        results = {}

        # Verrou global : aucune publication si PUBLICATION=false.
        if not config.publication:
            self.log("PUBLICATION=false : toutes les publications sont bloquées.")
            return {
                "youtube": None,
                "facebook": None,
                "tiktok": None,
                "instagram": None,
            }

        if not video_path.is_file() or video_path.stat().st_size == 0:
            raise FileNotFoundError(f"Vidéo finale introuvable : {video_path}")

        titles = titles or []

        # YouTube
        if self.platform_enabled("youtube"):
            self.log("Publication YouTube.")

            try:
                from publie_video_youtub import publier_short_youtube

                results["youtube"] = publier_short_youtube(
                    chemin_video=str(video_path),
                    titres=titles,
                    legende=caption,
                    ctx=None,
                )
            except Exception as exc:
                self.log(f"YouTube : erreur {type(exc).__name__}: {exc}")
                results["youtube"] = None
        else:
            self.log("YouTube désactivé.")
            results["youtube"] = None

        # Facebook
        if self.platform_enabled("facebook"):
            self.log("Publication Facebook.")

            try:
                publisher = FacebookPublisher()
                results["facebook"] = publisher.publish_reel(
                    video_path=video_path,
                    caption=caption,
                )
            except Exception as exc:
                self.log(f"Facebook : erreur {type(exc).__name__}: {exc}")
                results["facebook"] = None
        else:
            self.log("Facebook désactivé.")
            results["facebook"] = None

        # TikTok
        if self.platform_enabled("tiktok"):
            self.log("Publication TikTok.")

            try:
                publisher = TikTokPublisher()
                results["tiktok"] = publisher.publish(
                    video_path=video_path,
                    titles=titles,
                    caption=caption,
                )
            except Exception as exc:
                self.log(f"TikTok : erreur {type(exc).__name__}: {exc}")
                results["tiktok"] = False
        else:
            self.log("TikTok désactivé.")
            results["tiktok"] = None

        # Instagram reste volontairement désactivé.
        results["instagram"] = None
        self.log("Instagram ignoré : URL publique R2 non configurée.")

        self.log(f"Résultats : {results}")
        return results
