from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from src.video_analyzer import VideoAnalyzer


class VideoQualityChecker:
    """Validate a dubbed video against its source, not against a preset format."""

    def __init__(
        self,
        minimum_width: int | None = None,
        minimum_height: int | None = None,
        minimum_fps: float | None = None,
        minimum_audio_bitrate: int = 96000,
        dimension_tolerance: int = 0,
        fps_tolerance: float = 0.02,
        duration_tolerance: float = 0.15,
    ):
        # Legacy arguments remain accepted, but a fixed 1080x1920 / 24 FPS
        # threshold would incorrectly reject valid source videos.
        self.minimum_width = minimum_width
        self.minimum_height = minimum_height
        self.minimum_fps = minimum_fps
        self.minimum_audio_bitrate = minimum_audio_bitrate
        self.dimension_tolerance = dimension_tolerance
        self.fps_tolerance = fps_tolerance
        self.duration_tolerance = duration_tolerance
        self.analyzer = VideoAnalyzer()

    @staticmethod
    def _audio_bitrate(path: Path) -> int | None:
        result = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "a:0",
                "-show_entries", "stream=bit_rate",
                "-of", "default=noprint_wrappers=1:nokey=1", str(path),
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0 or not result.stdout.strip():
            return None
        try:
            return int(result.stdout.strip())
        except ValueError:
            return None

    def check(
        self,
        video_path: str | Path,
        original_path: str | Path | None = None,
        expected_segments: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        path = Path(video_path)
        metadata = self.analyzer.analyze(path)
        errors: list[str] = []
        warnings: list[str] = []
        original_metadata = None

        if metadata["width"] <= 0 or metadata["height"] <= 0:
            errors.append("Dimensions vidéo invalides.")
        if not metadata["audio_present"]:
            errors.append("Aucune piste audio.")
        if metadata["duration_seconds"] <= 0:
            errors.append("Durée vidéo invalide.")
        if metadata["subtitle_streams"]:
            warnings.append(
                "Le fichier contient une piste de sous-titres sélectionnable. "
                "Aucun sous-titre n'est incrusté par le pipeline."
            )

        if original_path is not None:
            original_metadata = self.analyzer.analyze(original_path)
            for key, label in (("width", "largeur"), ("height", "hauteur")):
                if abs(metadata[key] - original_metadata[key]) > self.dimension_tolerance:
                    errors.append(
                        f"La {label} finale ({metadata[key]}) diffère de l'original "
                        f"({original_metadata[key]})."
                    )

            original_fps = float(original_metadata.get("fps") or 0)
            final_fps = float(metadata.get("fps") or 0)
            if original_fps and abs(final_fps - original_fps) > self.fps_tolerance:
                errors.append(
                    f"La cadence finale ({final_fps:.6f} FPS) diffère de "
                    f"l'original ({original_fps:.6f} FPS)."
                )

            original_duration = float(original_metadata["duration_seconds"])
            final_duration = float(metadata["duration_seconds"])
            if abs(final_duration - original_duration) > self.duration_tolerance:
                errors.append(
                    f"La durée finale ({final_duration:.3f}s) diffère de "
                    f"l'original ({original_duration:.3f}s)."
                )

            for key, label in (
                ("audio_sample_rate", "fréquence d'échantillonnage"),
                ("audio_channels", "nombre de canaux"),
                ("audio_channel_layout", "disposition des canaux"),
            ):
                expected = original_metadata.get(key)
                actual = metadata.get(key)
                if expected is not None and actual != expected:
                    errors.append(
                        f"Le {label} final ({actual}) diffère de l'original ({expected})."
                    )

            for key, label in (
                ("sample_aspect_ratio", "rapport d'aspect des pixels"),
                ("display_aspect_ratio", "rapport d'aspect affiché"),
            ):
                original_ratio = original_metadata.get(key)
                final_ratio = metadata.get(key)
                if original_ratio and final_ratio and original_ratio != final_ratio:
                    errors.append(
                        f"Le {label} final ({final_ratio}) diffère de "
                        f"l'original ({original_ratio})."
                    )

        if expected_segments is not None:
            if not expected_segments:
                errors.append("Aucun segment vocal attendu n'a été fourni au contrôle.")
            else:
                previous_end = -1.0
                for index, segment in enumerate(expected_segments):
                    try:
                        start = float(segment["start"])
                        end = float(segment["end"])
                        text = str(segment.get("text", "")).strip()
                    except (KeyError, TypeError, ValueError):
                        errors.append(f"Métadonnées invalides pour le segment vocal {index + 1}.")
                        continue
                    if not text or start < 0 or end <= start:
                        errors.append(f"Segment vocal vide ou horodatage invalide : {index + 1}.")
                    if start < previous_end - 0.01:
                        errors.append(f"Chevauchement détecté au segment vocal {index + 1}.")
                    if end > metadata["duration_seconds"] + self.duration_tolerance:
                        errors.append(f"Le segment vocal {index + 1} dépasse la durée vidéo.")
                    previous_end = max(previous_end, end)

        audio_bitrate = self._audio_bitrate(path)
        if audio_bitrate is not None and audio_bitrate < self.minimum_audio_bitrate:
            warnings.append("Débit audio faible.")
        elif audio_bitrate is None:
            warnings.append("Débit audio non déterminé par FFprobe.")

        return {
            "valid": not errors,
            "errors": errors,
            "warnings": warnings,
            "metadata": metadata,
            "original_metadata": original_metadata,
            "audio_bitrate": audio_bitrate,
        }
