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

    @staticmethod
    def _probe_audio(path: Path) -> dict:
        result = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "a:0",
                "-show_entries", "stream=sample_rate,channels,channel_layout",
                "-show_entries", "format=duration", "-of", "json", str(path),
            ], capture_output=True, text=True, check=True,
        )
        import json
        data = json.loads(result.stdout)
        streams = data.get("streams", [])
        if not streams:
            raise RuntimeError(f"Piste audio absente dans le stem Demucs : {path}")
        stream = streams[0]
        info = {
            "sample_rate": int(stream.get("sample_rate") or 0),
            "channels": int(stream.get("channels") or 0),
            "channel_layout": stream.get("channel_layout"),
            "duration": float(data.get("format", {}).get("duration") or 0),
        }
        if info["sample_rate"] <= 0 or info["channels"] <= 0 or info["duration"] <= 0:
            raise RuntimeError(f"Métadonnées invalides pour le stem Demucs : {path}")
        return info

    @staticmethod
    def _validate_stem_pair(source: dict, vocals: dict, accompaniment: dict) -> None:
        if vocals["channels"] != accompaniment["channels"]:
            raise RuntimeError("Demucs a produit des stems avec un nombre de canaux différent.")
        if vocals["sample_rate"] != accompaniment["sample_rate"]:
            raise RuntimeError("Demucs a produit des stems avec des fréquences différentes.")
        if vocals["channels"] != source["channels"]:
            raise RuntimeError(
                "Demucs a modifié le nombre de canaux source "
                f"({source['channels']} → {vocals['channels']}). "
                "La séparation est refusée pour éviter une perte Stereo/Dual Mono."
            )
        for label, stem in (("vocals", vocals), ("accompaniment", accompaniment)):
            if abs(stem["duration"] - source["duration"]) > 0.10:
                raise RuntimeError(
                    f"Durée du stem {label} différente de l'audio source : "
                    f"{stem['duration']:.3f}s contre {source['duration']:.3f}s."
                )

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
        source_info = self._probe_audio(source)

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

        vocals_info = self._probe_audio(vocals)
        accompaniment_info = self._probe_audio(accompaniment)
        self._validate_stem_pair(source_info, vocals_info, accompaniment_info)

        return {
            "vocals": vocals,
            "accompaniment": accompaniment
        }
