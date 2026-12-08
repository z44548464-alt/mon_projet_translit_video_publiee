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
    """
    Génère la voix segment par segment dans l'environnement Chatterbox
    et retourne les temps réels de chaque phrase.
    """

    voice_python = os.getenv("VOICE_PYTHON", "").strip()

    if not voice_python:
        raise RuntimeError("La variable VOICE_PYTHON n'est pas définie.")

    worker = Path(__file__).with_name("voice_segments_worker.py")

    if not worker.is_file():
        raise FileNotFoundError(f"Worker vocal introuvable : {worker}")

    timings_file = work / "timings.json"
    request_file = work / "voice_request.json"

    request_file.write_text(
        json.dumps(
            {
                "segments": translated["segments"],
                "duration": duration,
                "language": config.lg_voix,
                "reference_audio": str(reference_audio),
                "output": str(output_path),
                "timings": str(timings_file),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    subprocess.run(
        [voice_python, str(worker), "--input", str(request_file)],
        check=True,
    )

    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError("Le fichier vocal n'a pas été créé.")

    timings = json.loads(timings_file.read_text(encoding="utf-8"))
    expected_segments = translated.get("segments", [])
    if not isinstance(timings, list) or len(timings) != len(expected_segments):
        raise RuntimeError(
            "Le moteur vocal n'a pas généré exactement un résultat pour "
            f"chaque segment : {len(timings) if isinstance(timings, list) else 'format invalide'} "
            f"pour {len(expected_segments)} segments."
        )

    validated = []
    for index, (expected, actual) in enumerate(zip(expected_segments, timings)):
        if not isinstance(actual, dict) or not str(actual.get("text", "")).strip():
            raise RuntimeError(f"Segment vocal {index + 1} vide ou invalide.")
        expected_ids = expected.get("source_segment_ids", [])
        actual_ids = actual.get("source_segment_ids", [])
        if expected_ids and actual_ids != expected_ids:
            raise RuntimeError(
                f"Traçabilité source perdue pour le segment vocal {index + 1}."
            )
        start, end = float(actual.get("start", -1)), float(actual.get("end", -1))
        if start < 0 or end <= start or end > duration + 0.05:
            raise RuntimeError(f"Horodatage vocal invalide pour le segment {index + 1}.")
        validated.append({**actual, "words": []})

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
        music_volume = float(os.getenv("BACKGROUND_AUDIO_VOLUME", "0.25"))
        log("Remplacement de la voix sans recadrage ni sous-titres...")

        VideoEditor().render(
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
        quality = VideoQualityChecker().check(
            final_video,
            original_path=original,
            expected_segments=generated_timings,
        )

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
