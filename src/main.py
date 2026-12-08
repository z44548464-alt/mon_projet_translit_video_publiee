from __future__ import annotations

import base64
import json
import os
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from src.config import config
from src.history import VideoHistory
from src.logger import logger
from src.planner import is_allowed_now
from src.downloader import select_random_video
from src.downloader import download_video
from src.storage_cloudinary import CloudinaryStorage
from src.video_analyzer import VideoAnalyzer
from src.audio_extractor import AudioExtractor
from src.transcriber import Transcriber
from src.translator import Translator
from src.video_editor import VideoEditor
from src.video_quality import VideoQualityChecker
from src.audio_separator import AudioSeparator
from src.audio_quality import AudioQualityAnalyzer
from src.voice_quality import VoiceQualityAnalyzer, speaking_rate_wpm


def log(message: str):
    logger.info(message)


def get_voice_reference(
    temporary_dir: Path,
    source_vocals: Path,
) -> Path:
    """
    Priorité :
    1. VOICE_REFERENCE_AUDIO : fichier local fourni par l'utilisateur.
    2. VOICE_REFERENCE_AUDIO_B64 : fichier encodé dans un secret GitHub.
    3. Audio source : uniquement avec autorisation explicite.
    """

    reference_path = os.getenv("VOICE_REFERENCE_AUDIO", "").strip()

    if reference_path:
        path = Path(reference_path).expanduser().resolve()

        if not path.is_file():
            raise FileNotFoundError(
                f"VOICE_REFERENCE_AUDIO introuvable : {path}"
            )

        return path

    encoded = os.getenv("VOICE_REFERENCE_AUDIO_B64", "").strip()

    if encoded:
        try:
            audio_bytes = base64.b64decode(encoded, validate=True)
        except Exception as exc:
            raise RuntimeError(
                "VOICE_REFERENCE_AUDIO_B64 est invalide."
            ) from exc

        if not audio_bytes:
            raise RuntimeError("L'échantillon vocal encodé est vide.")

        reference = temporary_dir / "voice_reference.wav"
        reference.write_bytes(audio_bytes)

        return reference

    allow_source_voice = os.getenv(
        "ALLOW_SOURCE_VOICE_CLONING", "false"
    ).strip().lower() in {"1", "true", "yes", "oui"}

    if allow_source_voice:
        log(
            "Utilisation de la voix source comme référence, "
            "conformément à ALLOW_SOURCE_VOICE_CLONING."
        )
        return source_vocals

    raise RuntimeError(
        "Aucun échantillon vocal autorisé n'est configuré. "
        "Définis VOICE_REFERENCE_AUDIO ou "
        "VOICE_REFERENCE_AUDIO_B64 avec un échantillon dont tu as "
        "les droits, ou active ALLOW_SOURCE_VOICE_CLONING uniquement "
        "si tu as l'autorisation nécessaire."
    )


def generate_synchronized_voice(
    work: Path,
    translated: dict,
    duration: float,
    reference_audio: Path,
    output_path: Path,
) -> list[dict]:
    """Generate one audited TTS clip per translated unit and a full timeline."""

    voice_python = os.getenv("VOICE_PYTHON", "").strip()
    if not voice_python:
        raise RuntimeError("La variable VOICE_PYTHON n'est pas définie.")

    worker = Path(__file__).with_name("voice_segments_worker.py")
    if not worker.is_file():
        raise FileNotFoundError(f"Worker vocal introuvable : {worker}")
    if not reference_audio.is_file() or reference_audio.stat().st_size == 0:
        raise FileNotFoundError(f"Référence vocale absente ou vide : {reference_audio}")

    expected_segments = translated.get("segments", [])
    if not isinstance(expected_segments, list) or not expected_segments:
        raise RuntimeError("Aucun segment traduit à générer.")
    expected_by_id: dict[str, dict] = {}
    expected_source_ids: list[str] = []
    for index, segment in enumerate(expected_segments, start=1):
        segment_id = str(segment.get("segment_id", "")).strip()
        source_ids = segment.get("source_segment_ids")
        if not segment_id or segment_id in expected_by_id:
            raise RuntimeError(f"Identifiant de traduction absent ou dupliqué au segment {index}.")
        if not isinstance(source_ids, list) or not source_ids:
            raise RuntimeError(f"Aucun identifiant Whisper associé à {segment_id}.")
        expected_by_id[segment_id] = segment
        expected_source_ids.extend(str(value) for value in source_ids)
    if len(expected_source_ids) != len(set(expected_source_ids)):
        raise RuntimeError("Les identifiants Whisper apparaissent plusieurs fois dans la traduction.")

    timings_file = work / "timings.json"
    request_file = work / "voice_request.json"
    segment_audio_dir = work / "tts_segments"
    audio_settings = config.settings.get("audio", {})
    request = {
        "segments": expected_segments,
        "duration": duration,
        "language": config.lg_voix,
        "reference_audio": str(reference_audio),
        "output": str(output_path),
        "timings": str(timings_file),
        "segments_output_dir": str(segment_audio_dir),
        "max_speedup": float(os.getenv("TTS_MAX_SPEEDUP", audio_settings.get("max_tts_speedup", 1.20))),
        "target_segment_rms_dbfs": float(os.getenv("TTS_SEGMENT_TARGET_RMS_DBFS", audio_settings.get("segment_target_rms_dbfs", -24.0))),
        "max_segment_gain_db": float(os.getenv("TTS_MAX_SEGMENT_GAIN_DB", audio_settings.get("max_segment_gain_db", 6.0))),
    }
    request_file.write_text(json.dumps(request, ensure_ascii=False, indent=2), encoding="utf-8")

    subprocess.run([voice_python, str(worker), "--input", str(request_file)], check=True)
    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError("Le fichier vocal synchronisé n'a pas été créé.")
    if not timings_file.is_file() or timings_file.stat().st_size == 0:
        raise RuntimeError("Le manifeste de synchronisation TTS est absent ou vide.")

    timings = json.loads(timings_file.read_text(encoding="utf-8"))
    if not isinstance(timings, list) or len(timings) != len(expected_segments):
        raise RuntimeError(
            "Le moteur vocal n'a pas généré exactement un résultat pour chaque unité : "
            f"{len(timings) if isinstance(timings, list) else 'format invalide'} "
            f"pour {len(expected_segments)} unités."
        )

    actual_by_id: dict[str, dict] = {}
    for index, actual in enumerate(timings, start=1):
        if not isinstance(actual, dict):
            raise RuntimeError(f"Manifest TTS invalide au segment {index}.")
        segment_id = str(actual.get("segment_id", "")).strip()
        if not segment_id or segment_id in actual_by_id:
            raise RuntimeError(f"Identifiant TTS absent ou dupliqué au segment {index}.")
        actual_by_id[segment_id] = actual
    if set(actual_by_id) != set(expected_by_id):
        missing = sorted(set(expected_by_id) - set(actual_by_id))
        unexpected = sorted(set(actual_by_id) - set(expected_by_id))
        raise RuntimeError(f"Couverture TTS incorrecte. Manquants={missing}; inattendus={unexpected}.")

    validated: list[dict] = []
    generated_source_ids: list[str] = []
    previous_end = -1.0
    audio_probe = AudioQualityAnalyzer()
    for expected in expected_segments:
        segment_id = str(expected["segment_id"])
        actual = actual_by_id[segment_id]
        if not str(actual.get("text", "")).strip():
            raise RuntimeError(f"Segment vocal {segment_id} vide ou invalide.")
        expected_ids = [str(value) for value in expected["source_segment_ids"]]
        actual_ids = actual.get("source_segment_ids", [])
        if actual_ids != expected_ids:
            raise RuntimeError(f"Traçabilité Whisper perdue pour le segment vocal {segment_id}.")
        generated_source_ids.extend(actual_ids)

        try:
            start, end = float(actual["start"]), float(actual["end"])
            slot_end = float(actual["slot_end"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(f"Horodatage TTS invalide pour {segment_id}.") from exc
        if start < 0 or end <= start or end > duration + 1e-6 or slot_end < end - 1e-6:
            raise RuntimeError(f"Horodatage TTS hors limites pour {segment_id}.")
        if start < previous_end - 1e-6:
            raise RuntimeError(f"Chevauchement TTS détecté avant {segment_id}.")

        clip_path = Path(str(actual.get("audio_file", "")))
        if not clip_path.is_file() or clip_path.stat().st_size == 0:
            raise RuntimeError(f"Fichier audio individuel manquant ou vide pour {segment_id}: {clip_path}")
        clip_meta = audio_probe.probe(clip_path)
        expected_clip_duration = end - start
        if abs(clip_meta["duration_seconds"] - expected_clip_duration) > max(0.02, 2 / clip_meta["sample_rate"]):
            raise RuntimeError(
                f"Durée du WAV individuel incohérente pour {segment_id}: "
                f"{clip_meta['duration_seconds']:.4f}s au lieu de {expected_clip_duration:.4f}s."
            )
        validated.append({**actual, "audio_file": str(clip_path), "words": []})
        previous_end = end

    if generated_source_ids != expected_source_ids or len(set(generated_source_ids)) != len(generated_source_ids):
        raise RuntimeError("Couverture des segments Whisper non intégrale ou dupliquée dans le TTS.")

    timeline_meta = audio_probe.probe(output_path)
    if abs(timeline_meta["duration_seconds"] - duration) > max(0.02, 2 / timeline_meta["sample_rate"]):
        raise RuntimeError(
            f"Durée du WAV TTS complet incorrecte : {timeline_meta['duration_seconds']:.4f}s "
            f"pour une vidéo de {duration:.4f}s."
        )
    return validated


def build_title_and_caption(
    video: dict,
) -> tuple[list[str], str]:

    # Le titre vient exclusivement du nom du fichier Cloudinary.
    title = str(
        video.get("title") or "Educational video"
    ).strip()

    # Traduction du titre vers la langue cible.
    translated_title = title

    try:
        translator = Translator(
            target_language=config.lg_voix,
        )

        result = translator.translate({
            "segments": [
                {
                    "start": 0.0,
                    "end": 5.0,
                    "text": title,
                    "words": [],
                }
            ],
            "duration": 5.0,
        })

        translated_title = (
            str(result.get("text") or "").strip() or title
        )

    except Exception as exc:
        log(f"Traduction du titre ignorée : {exc}")

    # Pas de description inventée ni de hashtags ajoutés.
    # La légende correspond au titre traduit.
    titles = [translated_title]
    caption = translated_title

    log(f"Titre original : {title}")
    log(f"Titre traduit : {translated_title}")

    return titles, caption


def process_one_video(
    video: dict,
    history: VideoHistory,
) -> dict:
    video_id = str(video["video_id"])

    log("=" * 65)
    log(f"VIDÉO : {video.get('title', 'Sans titre')}")
    log(f"ID : {video_id}")
    log("LANGUE SOURCE : en")
    log(f"LANGUE CIBLE : {config.lg_voix}")
    log("=" * 65)

    storage = CloudinaryStorage()

    with tempfile.TemporaryDirectory(
        prefix="meta_video_pipeline_"
    ) as temporary:
        work = Path(temporary)

        # -------------------------------------------------
        # 1. Téléchargement
        # -------------------------------------------------

        original = download_video(video, work)

        # Vérification du fichier original.
        analyzer = VideoAnalyzer()
        original_info = analyzer.analyze(original)

        if not original_info["audio_present"]:
            raise RuntimeError(
                "La vidéo source ne contient aucune piste audio."
            )

        duration = original_info["duration_seconds"]

        if duration <= 0:
            raise RuntimeError("Durée vidéo invalide.")

        log(
            f"Vidéo source : {original_info['width']}x"
            f"{original_info['height']} - {duration:.2f}s"
        )

        # -------------------------------------------------
        # 2. Upload de l'original vers Cloudinary
        # -------------------------------------------------

        storage.upload_video(
            original,
            config.original_video_key,
        )

        # -------------------------------------------------
        # 3. Extraction audio native et séparation voix / fond
        # -------------------------------------------------

        source_audio_native = work / "source_audio_native.wav"
        AudioExtractor().extract_reference(original, source_audio_native)

        log("Séparation de la voix originale et de l'accompagnement...")
        separated_audio = AudioSeparator(
            model=os.getenv("DEMUCS_MODEL", "htdemucs"),
            device=os.getenv("DEMUCS_DEVICE", "auto"),
        ).separate(source_audio_native, work / "separated_audio")

        # Whisper reçoit une copie mono/16 kHz dédiée à l'analyse.
        extracted_audio = work / "source_vocals_asr.wav"
        AudioExtractor().extract(separated_audio["vocals"], extracted_audio)

        # -------------------------------------------------
        # 4. Transcription anglaise
        # -------------------------------------------------

        log("Transcription de la voix anglaise séparée...")

        transcription = Transcriber(
            model_size=os.getenv("WHISPER_MODEL", "small"),
            device="cpu",
            compute_type="int8",
        ).transcribe(
            extracted_audio,
            language="en",
        )

        if not transcription.get("text", "").strip():
            raise RuntimeError(
                "Aucun texte exploitable n'a été transcrit."
            )

        log(
            f"Transcription terminée : "
            f"{len(transcription.get('segments', []))} segments."
        )

        # -------------------------------------------------
        # 5. Traduction
        # -------------------------------------------------

        log(f"Traduction vers {config.lg_voix}...")

        translated = Translator(
            target_language=config.lg_voix,
            device="cpu",
        ).translate(transcription)

        translated_text = str(
            translated.get("text", "")
        ).strip()

        if not translated_text:
            raise RuntimeError("La traduction est vide.")

        # -------------------------------------------------
        # 6 et 7. Génération vocale synchronisée
        # -------------------------------------------------

        reference_audio = get_voice_reference(
            work,
            separated_audio["vocals"],
        )

        synchronized_voice = work / "synchronized_voice.wav"

        log("Génération de la voix segment par segment...")
        generated_timings = generate_synchronized_voice(
            work=work,
            translated=translated,
            duration=duration,
            reference_audio=reference_audio,
            output_path=synchronized_voice,
        )

        # -------------------------------------------------
        # 8. Montage : image originale inchangée + nouvelle voix
        # -------------------------------------------------

        final_video = work / "video_traite.mp4"
        audio_settings = config.settings.get("audio", {})
        music_volume = float(os.getenv(
            "BACKGROUND_AUDIO_VOLUME", audio_settings.get("background_music_volume", 0.25)
        ))
        target_lufs = float(os.getenv("TARGET_LUFS", audio_settings.get("target_integrated_lufs", -16.0)))
        true_peak_limit = float(os.getenv("TARGET_TRUE_PEAK_DBTP", audio_settings.get("true_peak_limit_dbtp", -1.5)))
        loudness_range = float(os.getenv("TARGET_LOUDNESS_RANGE_LU", audio_settings.get("loudness_range_lu", 11.0)))
        loudness_tolerance = float(os.getenv("LOUDNESS_TOLERANCE_LU", audio_settings.get("loudness_tolerance_lu", 1.0)))
        true_peak_tolerance = float(os.getenv("TRUE_PEAK_TOLERANCE_DB", audio_settings.get("true_peak_tolerance_db", 0.2)))
        log(
            "Remplacement de la voix sans recadrage ni sous-titres. "
            f"Cible loudness : {target_lufs:.1f} LUFS / TP ≤ {true_peak_limit:.1f} dBTP."
        )

        VideoEditor(
            target_lufs=target_lufs,
            true_peak_limit_dbtp=true_peak_limit,
            loudness_range_lu=loudness_range,
            loudness_tolerance_lu=loudness_tolerance,
            true_peak_tolerance_db=true_peak_tolerance,
        ).render(
            video_path=original,
            voice_path=synchronized_voice,
            output_path=final_video,
            music_path=separated_audio["accompaniment"],
            music_volume=music_volume,
        )

        # -------------------------------------------------
        # 9. Contrôle qualité comparatif
        # -------------------------------------------------

        log("Contrôle qualité comparatif de la vidéo finale...")
        quality = VideoQualityChecker(
            target_lufs=target_lufs,
            true_peak_limit_dbtp=true_peak_limit,
            loudness_range_lu=loudness_range,
            loudness_tolerance_lu=loudness_tolerance,
            true_peak_tolerance_db=true_peak_tolerance,
        ).check(
            final_video,
            original_path=original,
            expected_segments=generated_timings,
            expected_source_segment_ids=[
                source_id
                for segment in translated["segments"]
                for source_id in segment["source_segment_ids"]
            ],
        )

        voice_characteristics = None
        try:
            voice_characteristics = VoiceQualityAnalyzer.compare(
                separated_audio["vocals"], synchronized_voice
            )
            source_speech_duration = sum(
                max(0.0, float(item["end"]) - float(item["start"]))
                for item in transcription.get("segments", [])
            )
            dubbed_speech_duration = sum(
                max(0.0, float(item["end"]) - float(item["start"]))
                for item in generated_timings
            )
            voice_characteristics["source_speaking_rate_wpm"] = speaking_rate_wpm(
                [item.get("text", "") for item in transcription.get("segments", [])],
                source_speech_duration,
            )
            voice_characteristics["dubbed_speaking_rate_wpm"] = speaking_rate_wpm(
                [item.get("text", "") for item in translated.get("segments", [])],
                dubbed_speech_duration,
            )
            log(
                "Comparaison acoustique (pas une vérification d'identité) : "
                f"F0 médiane source={voice_characteristics['reference']['median_f0_hz']:.1f} Hz, "
                f"doublage={voice_characteristics['dubbed']['median_f0_hz']:.1f} Hz; "
                f"centroïde spectral source={voice_characteristics['reference']['median_spectral_centroid_hz']:.1f} Hz, "
                f"doublage={voice_characteristics['dubbed']['median_spectral_centroid_hz']:.1f} Hz."
            )
        except Exception as exc:
            log(f"AVERTISSEMENT : caractéristiques vocales non mesurables : {exc}")

        for warning in quality.get("warnings", []):
            log(f"AVERTISSEMENT QUALITÉ : {warning}")

        if not quality["valid"]:
            raise RuntimeError(
                "Vidéo rejetée par le contrôle qualité : "
                + " | ".join(quality["errors"])
            )

        # -------------------------------------------------
        # 12. Upload de la vidéo finale
        # -------------------------------------------------

        storage.upload_video(
            final_video,
            config.processed_video_key,
        )

        log("Vidéo finale enregistrée dans Cloudinary.")

        # -------------------------------------------------
        # 13. Publication
        # -------------------------------------------------

        titles, caption = build_title_and_caption(video)

        publication_results = {
            "youtube": None,
            "facebook": None,
            "tiktok": None,
            "instagram": None,
        }

        if config.publication:
            log("PUBLICATION=true : lancement des publications.")

            from src.publishers.manager import PublicationManager

            publication_results = PublicationManager().publish_all(
                video_path=final_video,
                titles=titles,
                caption=caption,
            )
        else:
            log(
                "PUBLICATION=false : aucune publication. "
                "La vidéo finale et l'historique seront conservés."
            )

        # -------------------------------------------------
        # 14. Historique
        # -------------------------------------------------

        now = datetime.now(
            ZoneInfo(config.timezone)
        ).isoformat()

        record = {
            "video_id": video_id,
            "source_url": video.get("url"),
            "source_channel": video.get("channel_name"),
            "source_title": video.get("title"),
            "target_language": config.lg_voix,
            "source_language": "en",
            "duration_seconds": duration,
            "voice_characteristics": voice_characteristics,
            "status": "completed",
            "cloudinary_original_key": config.original_video_key,
            "cloudinary_processed_key": config.processed_video_key,
            "publication_enabled": config.publication,
            "publication_results": publication_results,
            "processed_at": now,
        }

        history.add(record)

        log("Historique sauvegardé.")
        log(f"Traitement terminé pour {video_id}.")

        return record


def main() -> int:
    log("DÉMARRAGE META VIDEO PIPELINE")

    log(f"Langue cible : {config.lg_voix}")
    log(f"Publication globale : {config.publication}")
    log(f"Respect des horaires : {config.respect_deure}")

    # Vérification des horaires.
    if not is_allowed_now():
        log(
            "En dehors de la fenêtre autorisée. "
            "Aucun traitement lancé."
        )
        return 0

    history = VideoHistory()

    # Sélection aléatoire depuis Cloudinary.
    try:
        video = select_random_video()
    except Exception:
        logger.exception(
            "Impossible de sélectionner une vidéo dans Cloudinary."
        )
        return 1

    try:
        process_one_video(video, history)
    except Exception:
        logger.exception(
            "ÉCHEC DU TRAITEMENT DE LA VIDÉO %s",
            video.get("video_id"),
        )
        return 1

    log("PIPELINE TERMINÉ AVEC SUCCÈS.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
