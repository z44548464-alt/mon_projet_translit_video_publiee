from __future__ import annotations

import json
import subprocess
from pathlib import Path


class AudioSynchronizer:
    """Conservative tempo adjustment that preserves the input audio format."""

    @staticmethod
    def _atempo_chain(factor: float) -> str:
        if factor <= 0:
            raise ValueError("Facteur audio invalide.")
        filters = []
        while factor > 2:
            filters.append("atempo=2.0")
            factor /= 2
        while factor < 0.5:
            filters.append("atempo=0.5")
            factor /= 0.5
        filters.append(f"atempo={factor:.6f}")
        return ",".join(filters)

    @staticmethod
    def _metadata(path: Path) -> dict:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
            capture_output=True, text=True, check=True,
        )
        data = json.loads(result.stdout)
        audio = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)
        if not audio:
            raise ValueError("Le fichier ne contient aucune piste audio.")
        duration = float(data.get("format", {}).get("duration") or audio.get("duration") or 0)
        return {
            "duration": duration,
            "sample_rate": int(audio.get("sample_rate") or 48000),
            "channels": int(audio.get("channels") or 1),
        }

    @staticmethod
    def _duration(path: Path) -> float:
        return AudioSynchronizer._metadata(path)["duration"]

    def synchronize(
        self,
        voice_path: str | Path,
        target_duration: float,
        output_path: str | Path,
        maximum_tempo_change: float = 1.15,
    ) -> Path:
        source = Path(voice_path).resolve()
        output = Path(output_path).resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        if target_duration <= 0:
            raise ValueError("Durée cible invalide.")
        if maximum_tempo_change < 1.0:
            raise ValueError("maximum_tempo_change doit être supérieur ou égal à 1.")

        metadata = self._metadata(source)
        source_duration = metadata["duration"]
        if source_duration <= 0:
            raise ValueError("La voix ne contient aucune durée exploitable.")
        factor = source_duration / target_duration
        if factor < 1 / maximum_tempo_change or factor > maximum_tempo_change:
            raise ValueError(
                f"Durée vocale trop différente : facteur {factor:.2f}. "
                "La synchronisation est refusée pour éviter une voix artificielle. "
                "Il faut régénérer ou répartir la voix en segments."
            )

        output.parent.mkdir(parents=True, exist_ok=True)
        audio_filter = self._atempo_chain(factor)
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-i", str(source),
                "-af", f"{audio_filter},apad,atrim=duration={target_duration:.6f}",
                "-t", f"{target_duration:.6f}",
                "-ar", str(metadata["sample_rate"]),
                "-ac", str(metadata["channels"]),
                "-c:a", "pcm_s16le", str(output),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        if not output.is_file() or output.stat().st_size == 0:
            raise RuntimeError("Synchronisation audio échouée.")
        return output
