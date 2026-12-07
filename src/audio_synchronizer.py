from __future__ import annotations

import subprocess
from pathlib import Path


class AudioSynchronizer:

    @staticmethod
    def _atempo_chain(factor: float) -> str:
        if factor <= 0:
            raise ValueError("Facteur audio invalide.")

        filters = []

        # FFmpeg accepte chaque facteur atempo entre 0.5 et 2.
        while factor > 2:
            filters.append("atempo=2.0")
            factor /= 2

        while factor < 0.5:
            filters.append("atempo=0.5")
            factor /= 0.5

        filters.append(f"atempo={factor:.6f}")

        return ",".join(filters)

    @staticmethod
    def _duration(path: Path) -> float:
        result = subprocess.run(
            [
                "ffprobe",
                "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(path)
            ],
            capture_output=True,
            text=True,
            check=True
        )

        return float(result.stdout.strip())

    def synchronize(
        self,
        voice_path: str | Path,
        target_duration: float,
        output_path: str | Path
    ) -> Path:

        source = Path(voice_path).resolve()
        output = Path(output_path).resolve()

        if not source.is_file():
            raise FileNotFoundError(source)

        if target_duration <= 0:
            raise ValueError("Durée cible invalide.")

        source_duration = self._duration(source)

        if source_duration <= 0:
            raise ValueError("La voix ne contient aucune durée exploitable.")

        factor = source_duration / target_duration

        # Évite une transformation excessive de la voix.
        if factor < 0.80 or factor > 1.25:
            raise ValueError(
                f"Durée vocale trop différente : facteur {factor:.2f}. "
                "Il faut régénérer ou répartir la voix en segments."
            )

        output.parent.mkdir(parents=True, exist_ok=True)

        audio_filter = self._atempo_chain(factor)

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i", str(source),
                "-af",
                f"{audio_filter},apad,atrim=duration={target_duration}",
                "-t", str(target_duration),
                "-ar", "44100",
                "-ac", "2",
                "-c:a", "pcm_s16le",
                str(output)
            ],
            check=True
        )

        if not output.is_file() or output.stat().st_size == 0:
            raise RuntimeError("Synchronisation audio échouée.")

        return output
