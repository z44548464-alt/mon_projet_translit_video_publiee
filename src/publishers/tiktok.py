from __future__ import annotations

import tempfile
from pathlib import Path

from publie_video_tiktok_2 import publier_video_tiktok


class TikTokContext:
    def __init__(self, output_dir=None):
        self.output_dir = Path(output_dir) if output_dir else Path(tempfile.gettempdir())

    def log(self, message, level="INFO"):
        print(f"[TIKTOK][{level}] {message}", flush=True)


class TikTokPublisher:
    def publish(self, video_path: Path, titles=None, caption="", logger=None):
        video_path = Path(video_path)

        if not video_path.is_file() or video_path.stat().st_size == 0:
            print("[TIKTOK][ERROR] Vidéo introuvable ou vide.")
            return False

        try:
            # Tous les fichiers de diagnostic sont temporaires.
            with tempfile.TemporaryDirectory(prefix="tiktok_debug_") as temp_dir:
                context = TikTokContext(temp_dir)

                result = publier_video_tiktok(
                    chemin_video=str(video_path),
                    titres=titles or [],
                    legende=caption or "",
                    ctx=context,
                )

                return bool(result)

        except Exception as exc:
            print(
                f"[TIKTOK][ERROR] {type(exc).__name__}: {exc}",
                flush=True,
            )
            return False
