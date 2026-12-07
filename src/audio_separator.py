from __future__ import annotations

import subprocess
import sys
from pathlib import Path


class AudioSeparator:
    """
    Sépare une piste audio en voix et accompagnement avec Demucs.
    Les fichiers produits restent dans le dossier temporaire.
    """

    def __init__(
        self,
        model: str = "htdemucs",
        device: str = "auto"
    ):
        if device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device doit être auto, cpu ou cuda.")

        self.model = model
        self.device = device

    def _resolve_device(self) -> str:
        if self.device != "auto":
            return self.device

        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def separate(
        self,
        audio_path: str | Path,
        output_dir: str | Path
    ) -> dict[str, Path]:
        source = Path(audio_path).resolve()
        destination = Path(output_dir).resolve()

        if not source.is_file():
            raise FileNotFoundError(f"Audio introuvable : {source}")

        destination.mkdir(parents=True, exist_ok=True)

        command = [
            sys.executable,
            "-m",
            "demucs.separate",
            "--two-stems=vocals",
            "-n", self.model,
            "-d", self._resolve_device(),
            "-o", str(destination),
            str(source)
        ]

        subprocess.run(command, check=True)

        track_dir = destination / self.model / source.stem
        vocals = track_dir / "vocals.wav"
        accompaniment = track_dir / "no_vocals.wav"

        if not vocals.is_file():
            raise RuntimeError(
                f"Demucs n'a pas produit la piste vocale : {vocals}"
            )

        if not accompaniment.is_file():
            raise RuntimeError(
                f"Demucs n'a pas produit l'accompagnement : {accompaniment}"
            )

        return {
            "vocals": vocals,
            "accompaniment": accompaniment
        }
