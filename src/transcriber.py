from __future__ import annotations

from pathlib import Path
from typing import Any


class Transcriber:
    """
    Transcription locale avec faster-whisper.
    Le modèle est chargé uniquement au premier appel.
    """

    def __init__(
        self,
        model_size: str = "small",
        device: str = "auto",
        compute_type: str = "int8"
    ):
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self._model = None

    def _load_model(self):
        if self._model is not None:
            return

        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "Installe faster-whisper : pip install faster-whisper"
            ) from exc

        self._model = WhisperModel(
            self.model_size,
            device=self.device,
            compute_type=self.compute_type
        )

    def transcribe(
        self,
        audio_path: str | Path,
        language: str | None = None
    ) -> dict[str, Any]:
        path = Path(audio_path)

        if not path.is_file():
            raise FileNotFoundError(f"Audio introuvable : {path}")

        self._load_model()

        segments, info = self._model.transcribe(
            str(path),
            language=language,
            beam_size=5,
            vad_filter=True,
            word_timestamps=True
        )

        results = []
        previous_start = -1.0

        for index, segment in enumerate(segments, start=1):
            start = float(segment.start)
            end = float(segment.end)
            text = str(segment.text or "").strip()
            if not text:
                raise RuntimeError(
                    f"Whisper a retourné un segment vide à l'index {index}; "
                    "la couverture stricte des segments ne peut pas être garantie."
                )
            if start < 0 or end <= start or end > float(info.duration) + 0.05:
                raise RuntimeError(f"Whisper a retourné un horodatage invalide au segment {index}.")
            if start < previous_start:
                raise RuntimeError("Whisper a retourné des segments hors ordre chronologique.")

            words = []
            if segment.words:
                for word in segment.words:
                    word_start, word_end = float(word.start), float(word.end)
                    word_text = str(word.word or "")
                    if word_end > word_start and word_text.strip():
                        words.append({"start": word_start, "end": word_end, "text": word_text})

            results.append({
                "id": f"whisper-{index:06d}",
                "start": start,
                "end": end,
                "text": text,
                "words": words,
            })
            previous_start = start

        return {
            "language": info.language,
            "language_probability": float(info.language_probability),
            "duration": float(info.duration),
            "segments": results,
            "text": " ".join(
                item["text"] for item in results
            ).strip()
        }

    @staticmethod
    def save_result(
        result: dict[str, Any],
        output_path: str | Path
    ) -> Path:
        import json

        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)

        destination.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

        return destination
