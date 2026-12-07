from __future__ import annotations

from pathlib import Path

import boto3
from botocore.config import Config

from src.config import config
from src.logger import logger


ALLOWED_KEYS = {
    "video_pas_traite.mp4",
    "video_traite.mp4",
}


class R2Storage:
    def __init__(self):
        config.validate_r2()

        self.client = boto3.client(
            "s3",
            endpoint_url=config.r2_endpoint_url,
            aws_access_key_id=config.r2_access_key_id,
            aws_secret_access_key=config.r2_secret_access_key,
            region_name="auto",
            config=Config(
                signature_version="s3v4",
                retries={"max_attempts": 3, "mode": "standard"},
            ),
        )

        self.bucket = config.r2_bucket_name

    def upload_video(self, file_path: Path, object_key: str) -> str:
        file_path = Path(file_path)

        if object_key not in ALLOWED_KEYS:
            raise ValueError(
                f"Clé R2 interdite : {object_key}"
            )

        if not file_path.is_file():
            raise FileNotFoundError(file_path)

        if file_path.stat().st_size == 0:
            raise ValueError("Impossible d'envoyer un fichier vide.")

        logger.info(
            "Upload R2 : %s -> %s",
            file_path.name,
            object_key,
        )

        self.client.upload_file(
            str(file_path),
            self.bucket,
            object_key,
            ExtraArgs={"ContentType": "video/mp4"},
        )

        logger.info("Upload R2 terminé : %s", object_key)

        return (
            f"https://{self.bucket}."
            f"{config.r2_account_id}.r2.cloudflarestorage.com/"
            f"{object_key}"
        )
