cat > src/storage_cloudinary.py <<'PY'
from __future__ import annotations

import os
from pathlib import Path

import cloudinary
import cloudinary.uploader


class CloudinaryStorage:
    def __init__(self):
        self.cloud_name = os.getenv("CLOUDINARY_CLOUD_NAME", "").strip()
        self.api_key = os.getenv("CLOUDINARY_API_KEY", "").strip()
        self.api_secret = os.getenv("CLOUDINARY_API_SECRET", "").strip()

        missing = [
            name
            for name, value in (
                ("CLOUDINARY_CLOUD_NAME", self.cloud_name),
                ("CLOUDINARY_API_KEY", self.api_key),
                ("CLOUDINARY_API_SECRET", self.api_secret),
            )
            if not value
        ]

        if missing:
            raise RuntimeError(
                "Secrets Cloudinary manquants : " + ", ".join(missing)
            )

        cloudinary.config(
            cloud_name=self.cloud_name,
            api_key=self.api_key,
            api_secret=self.api_secret,
            secure=True,
        )

        self.assets = {
            "video_pas_traite.mp4": "meta-video-pipeline/video_pas_traite",
            "video_traite.mp4": "meta-video-pipeline/video_traite",
        }

    def upload_video(
        self,
        file_path: str | Path,
        object_key: str,
    ) -> str:
        path = Path(file_path)

        if object_key not in self.assets:
            raise ValueError(
                f"Nom de fichier non autorisé : {object_key}"
            )

        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(
                f"Vidéo absente ou vide : {path}"
            )

        public_id = self.assets[object_key]

        print(
            f"[CLOUDINARY] Upload de {object_key} "
            f"({path.stat().st_size / (1024 * 1024):.2f} MB)"
        )

        result = cloudinary.uploader.upload_large(
            str(path),
            resource_type="video",
            public_id=public_id,
            overwrite=True,
            invalidate=True,
            chunk_size=20_000_000,
            timeout=900,
        )

        if result.get("public_id") != public_id:
            raise RuntimeError(
                "Cloudinary n'a pas confirmé le bon public_id."
            )

        if result.get("format") != "mp4":
            raise RuntimeError(
                "Cloudinary n'a pas confirmé le format MP4."
            )

        url = result.get("secure_url")

        if not url:
            raise RuntimeError(
                "Cloudinary n'a pas retourné d'URL sécurisée."
            )

        print(f"[CLOUDINARY] Upload terminé : {object_key}")

        return url
PY
