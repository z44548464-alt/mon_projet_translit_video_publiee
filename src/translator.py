from __future__ import annotations

import json
from pathlib import Path
from typing import Any


SOURCE_LANGUAGE = "en"

MODEL_BY_LANGUAGE = {
    "fr": "Helsinki-NLP/opus-mt-en-fr",
    "es": "Helsinki-NLP/opus-mt-en-es",
    "ar": "Helsinki-NLP/opus-mt-en-ar",
}


class Translator:
    """
    Traduit une transcription anglaise vers la langue définie par LG_VOIX.

    Langues cibles :
        en : aucune traduction
        fr : anglais vers français
        es : anglais vers espagnol
        ar : anglais vers arabe

    Les timestamps des segments sont conservés.
    """

    def __init__(
        self,
        target_language: str,
        device: str = "auto",
        batch_size: int = 8
    ):
        target_language = target_language.lower().strip()

        if target_language not in {"en", "fr", "es", "ar"}:
            raise ValueError(
                "LG_VOIX doit être en, fr, es ou ar."
            )

        if device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device doit être auto, cpu ou cuda.")

        self.target_language = target_language
        self.device = device
        self.batch_size = batch_size
        self.model_name = MODEL_BY_LANGUAGE.get(target_language)

        self._tokenizer = None
        self._model = None
        self._torch = None

    def _load_model(self):
        if self.target_language == "en":
            return

        if self._model is not None:
            return

        try:
            import torch
            from transformers import MarianMTModel, MarianTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Installe transformers, sentencepiece et torch."
            ) from exc

        selected_device = self.device

        if selected_device == "auto":
            selected_device = (
                "cuda" if torch.cuda.is_available() else "cpu"
            )

        if selected_device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA demandé mais aucun GPU compatible n'est disponible."
            )

        self._torch = torch
        self.device = selected_device

        self._tokenizer = MarianTokenizer.from_pretrained(
            self.model_name
        )

        self._model = MarianMTModel.from_pretrained(
            self.model_name
        ).to(self.device)

        self._model.eval()

    def _translate_batch(self, texts: list[str]) -> list[str]:
        if not texts:
            return []

        self._load_model()

        encoded = self._tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        )

        encoded = {
            key: value.to(self.device)
            for key, value in encoded.items()
        }

        with self._torch.inference_mode():
            generated = self._model.generate(
                **encoded,
                max_new_tokens=512,
                num_beams=4
            )

        return self._tokenizer.batch_decode(
            generated,
            skip_special_tokens=True
        )

    def translate(
        self,
        transcription: dict[str, Any]
    ) -> dict[str, Any]:
        if not isinstance(transcription, dict):
            raise TypeError("La transcription doit être un dictionnaire.")

        segments = transcription.get("segments", [])

        if not isinstance(segments, list):
            raise ValueError("Le champ segments doit être une liste.")

        # Si la cible est l'anglais, on conserve le texte original.
        if self.target_language == "en":
            return {
                **transcription,
                "source_language": SOURCE_LANGUAGE,
                "language": "en",
                "target_language": "en",
                "translation_applied": False
            }

        valid_segments = []

        for segment in segments:
            if not isinstance(segment, dict):
                raise ValueError("Segment de transcription invalide.")

            text = str(segment.get("text", "")).strip()

            if text:
                valid_segments.append((segment, text))

        translated_texts = []

        for start in range(0, len(valid_segments), self.batch_size):
            batch = valid_segments[
                start:start + self.batch_size
            ]

            texts = [text for _, text in batch]
            translated_texts.extend(
                self._translate_batch(texts)
            )

        translated_segments = []

        for (original, _), translated in zip(
            valid_segments,
            translated_texts
        ):
            translated_segments.append({
                "start": original.get("start"),
                "end": original.get("end"),
                "text": translated.strip(),
                # Les anciens mots anglais ne sont pas réutilisés :
                # leurs timestamps ne correspondent pas à la traduction.
                "words": []
            })

        return {
            "source_language": SOURCE_LANGUAGE,
            "language": self.target_language,
            "target_language": self.target_language,
            "translation_applied": True,
            "duration": transcription.get("duration"),
            "text": " ".join(
                segment["text"]
                for segment in translated_segments
            ).strip(),
            "segments": translated_segments
        }

    @staticmethod
    def save_result(
        result: dict[str, Any],
        output_path: str | Path
    ) -> Path:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)

        destination.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

        return destination
