from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from src.audio_quality import AudioQualityAnalyzer
from src.video_analyzer import VideoAnalyzer


class VideoQualityChecker:
    """Measure the exported video and decoded audio against its source."""

    def __init__(
        self,
        minimum_width: int | None = None,
        minimum_height: int | None = None,
        minimum_fps: float | None = None,
        minimum_audio_bitrate: int = 96000,
        dimension_tolerance: int = 0,
        fps_tolerance: float = 0.02,
        duration_tolerance: float = 0.15,
        target_lufs: float = -16.0,
        true_peak_limit_dbtp: float = -1.5,
        loudness_range_lu: float = 11.0,
        loudness_tolerance_lu: float = 1.0,
        true_peak_tolerance_db: float = 0.2,
        verify_decode: bool = True,
    ):
        # Legacy thresholds remain accepted; source values are the specification.
        self.minimum_width = minimum_width
        self.minimum_height = minimum_height
        self.minimum_fps = minimum_fps
        self.minimum_audio_bitrate = minimum_audio_bitrate
        self.dimension_tolerance = dimension_tolerance
        self.fps_tolerance = fps_tolerance
        self.duration_tolerance = duration_tolerance
        self.verify_decode = verify_decode
        self.analyzer = VideoAnalyzer()
        self.audio_analyzer = AudioQualityAnalyzer(
            target_lufs=target_lufs,
            true_peak_limit_dbtp=true_peak_limit_dbtp,
            loudness_range_lu=loudness_range_lu,
            loudness_tolerance_lu=loudness_tolerance_lu,
            true_peak_tolerance_db=true_peak_tolerance_db,
        )

    @staticmethod
    def _audio_bitrate(path: Path) -> int | None:
        result = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "a:0",
                "-show_entries", "stream=bit_rate",
                "-of", "default=noprint_wrappers=1:nokey=1", str(path),
            ], capture_output=True, text=True,
        )
        if result.returncode != 0 or not result.stdout.strip():
            return None
        try:
            return int(result.stdout.strip())
        except ValueError:
            return None

    @staticmethod
    def _decode_all_streams(path: Path) -> tuple[bool, str]:
        try:
            result = subprocess.run(
                [
                    "ffmpeg", "-v", "error", "-i", str(path),
                    "-map", "0:v:0", "-map", "0:a:0", "-f", "null", "-",
                ], capture_output=True, text=True,
            )
        except FileNotFoundError:
            return False, "FFmpeg introuvable pour le test de décodage complet."
        if result.returncode != 0:
            return False, (result.stderr or "Décodage audio/vidéo échoué.")[-2500:]
        return True, ""

    @staticmethod
    def _validate_segment_manifest(
        expected_segments: list[dict[str, Any]],
        expected_source_segment_ids: list[str] | None,
        duration: float,
    ) -> list[str]:
        errors: list[str] = []
        seen_segment_ids: set[str] = set()
        generated_source_ids: list[str] = []
        previous_end = -1.0
        for index, segment in enumerate(expected_segments, start=1):
            try:
                start = float(segment["start"])
                end = float(segment["end"])
                text = str(segment.get("text", "")).strip()
            except (KeyError, TypeError, ValueError):
                errors.append(f"Métadonnées invalides pour le segment vocal {index}.")
                continue
            segment_id = str(segment.get("segment_id", "")).strip()
            if not segment_id or segment_id in seen_segment_ids:
                errors.append(f"Identifiant TTS absent ou dupliqué au segment {index}.")
            else:
                seen_segment_ids.add(segment_id)
            if not text or start < 0 or end <= start:
                errors.append(f"Segment vocal vide ou horodatage invalide : {segment_id or index}.")
            if start < previous_end - 1e-6:
                errors.append(f"Chevauchement vocal non autorisé avant {segment_id or index}.")
            if end > duration + 1e-6:
                errors.append(f"Le segment vocal {segment_id or index} dépasse la durée vidéo.")
            previous_end = max(previous_end, end)

            ids = segment.get("source_segment_ids")
            if not isinstance(ids, list) or not ids:
                errors.append(f"Aucun identifiant Whisper lié au segment TTS {segment_id or index}.")
            else:
                generated_source_ids.extend(str(value) for value in ids)

            clip = Path(str(segment.get("audio_file", ""))) if segment.get("audio_file") else None
            if clip is None or not clip.is_file() or clip.stat().st_size == 0:
                errors.append(f"Fichier audio individuel absent ou vide pour {segment_id or index}.")

        if len(generated_source_ids) != len(set(generated_source_ids)):
            errors.append("Un segment Whisper est relié à plusieurs sorties TTS.")
        if expected_source_segment_ids is not None:
            if len(expected_source_segment_ids) != len(set(expected_source_segment_ids)):
                errors.append("La liste de référence Whisper contient des identifiants dupliqués.")
            if generated_source_ids != expected_source_segment_ids:
                missing = sorted(set(expected_source_segment_ids) - set(generated_source_ids))
                unexpected = sorted(set(generated_source_ids) - set(expected_source_segment_ids))
                errors.append(
                    "Couverture Whisper/TTS différente de 100 %. "
                    f"Manquants={missing}; inattendus={unexpected}."
                )
        return errors

    def check(
        self,
        video_path: str | Path,
        original_path: str | Path | None = None,
        expected_segments: list[dict[str, Any]] | None = None,
        expected_source_segment_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        path = Path(video_path)
        metadata = self.analyzer.analyze(path)
        errors: list[str] = []
        warnings: list[str] = []
        original_metadata = None
        original_audio_metrics = None

        if metadata["width"] <= 0 or metadata["height"] <= 0:
            errors.append("Dimensions vidéo invalides.")
        if not metadata["audio_present"]:
            errors.append("Aucune piste audio.")
        if metadata["duration_seconds"] <= 0:
            errors.append("Durée vidéo invalide.")
        if metadata["subtitle_streams"]:
            errors.append(
                "Le fichier final contient une piste de sous-titres sélectionnable ; "
                "le pipeline doit exporter uniquement la vidéo et la piste audio."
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
                errors.extend(self._validate_segment_manifest(
                    expected_segments, expected_source_segment_ids,
                    float(metadata["duration_seconds"]),
                ))

        audio_metrics = None
        if metadata["audio_present"]:
            try:
                audio_metrics = self.audio_analyzer.analyze(path)
                errors.extend(self.audio_analyzer.validate(audio_metrics))
            except Exception as exc:
                errors.append(f"Analyse audio finale impossible : {exc}")

            if original_path is not None and original_metadata and original_metadata.get("audio_present"):
                try:
                    original_audio_metrics = self.audio_analyzer.analyze(original_path)
                except Exception as exc:
                    warnings.append(f"Mesure audio source indisponible : {exc}")

        if audio_metrics and original_audio_metrics:
            if original_audio_metrics.get("channels") == 2 and audio_metrics.get("channels") == 2:
                before = original_audio_metrics.get("stereo_correlation")
                after = audio_metrics.get("stereo_correlation")
                if before is not None and after is not None:
                    # A near-perfect correlation can signal a collapsed dual-mono export
                    # when the source actually contains distinct L/R information.
                    if abs(float(before)) < 0.98 and float(after) > 0.9999:
                        errors.append(
                            "La sortie stéréo semble être devenue du Dual Mono alors que "
                            "la source contenait une information gauche/droite distincte."
                        )

        audio_bitrate = self._audio_bitrate(path)
        if audio_bitrate is not None and audio_bitrate < self.minimum_audio_bitrate:
            warnings.append("Débit audio faible.")
        elif audio_bitrate is None:
            warnings.append("Débit audio non déterminé par FFprobe.")

        decode_ok = None
        decode_error = None
        if self.verify_decode:
            decode_ok, decode_error = self._decode_all_streams(path)
            if not decode_ok:
                errors.append(f"Le fichier MP4 ne se décode pas intégralement : {decode_error}")

        return {
            "valid": not errors,
            "errors": errors,
            "warnings": warnings,
            "metadata": metadata,
            "original_metadata": original_metadata,
            "audio_metrics": audio_metrics,
            "original_audio_metrics": original_audio_metrics,
            "audio_bitrate": audio_bitrate,
            "full_decode_ok": decode_ok,
        }
