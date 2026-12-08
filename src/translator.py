from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any


SOURCE_LANGUAGE = "en"
MODEL_BY_LANGUAGE = {
    "fr": "Helsinki-NLP/opus-mt-en-fr",
    "es": "Helsinki-NLP/opus-mt-en-es",
    "ar": "Helsinki-NLP/opus-mt-en-ar",
}
DEFAULT_GLOSSARY = Path(__file__).resolve().parent.parent / "config" / "terminology.json"


class Translator:
    """Context-window translation with stable timestamps and terminology.

    Adjacent ASR segments are grouped into small translation units before
    translation, allowing the MT model to see neighboring sentence context
    rather than isolated fragments. Every non-empty source segment is linked
    to exactly one output unit through ``source_segment_ids``.
    """

    def __init__(
        self,
        target_language: str,
        device: str = "auto",
        batch_size: int = 8,
        context_segments: int = 3,
        max_context_gap: float = 1.5,
        max_context_chars: int = 360,
        glossary_path: str | Path | None = None,
    ):
        target_language = target_language.lower().strip()
        if target_language not in {"en", "fr", "es", "ar"}:
            raise ValueError("LG_VOIX doit être en, fr, es ou ar.")
        if device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device doit être auto, cpu ou cuda.")
        if batch_size < 1 or context_segments < 1 or max_context_gap < 0 or max_context_chars < 1:
            raise ValueError("Paramètres de contexte de traduction invalides.")

        self.target_language = target_language
        self.device = device
        self.batch_size = batch_size
        self.context_segments = context_segments
        self.max_context_gap = max_context_gap
        self.max_context_chars = max_context_chars
        self.model_name = MODEL_BY_LANGUAGE.get(target_language)
        self.glossary_path = Path(glossary_path) if glossary_path else DEFAULT_GLOSSARY
        self._glossary = self._load_glossary()
        self._tokenizer = None
        self._model = None
        self._torch = None

    def _load_glossary(self) -> dict[str, dict[str, Any]]:
        if not self.glossary_path.is_file():
            return {}
        try:
            raw = json.loads(self.glossary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Glossaire terminologique illisible : {self.glossary_path}") from exc
        language_terms = raw.get(self.target_language, {})
        if not isinstance(language_terms, dict):
            raise ValueError("Le glossaire doit contenir un dictionnaire par langue.")
        return language_terms

    def _load_model(self):
        if self.target_language == "en" or self._model is not None:
            return
        try:
            import torch
            from transformers import MarianMTModel, MarianTokenizer
        except ImportError as exc:
            raise RuntimeError("Installe transformers, sentencepiece et torch.") from exc

        selected_device = self.device
        if selected_device == "auto":
            selected_device = "cuda" if torch.cuda.is_available() else "cpu"
        if selected_device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA demandé mais aucun GPU compatible n'est disponible.")

        self._torch = torch
        self.device = selected_device
        self._tokenizer = MarianTokenizer.from_pretrained(self.model_name)
        self._model = MarianMTModel.from_pretrained(self.model_name).to(self.device)
        self._model.eval()

    def _translate_batch(self, texts: list[str]) -> list[str]:
        if not texts:
            return []
        self._load_model()
        encoded = self._tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=False,
        )
        token_count = int(encoded["input_ids"].shape[1])
        if token_count > 512:
            raise RuntimeError(
                "Une unité de traduction dépasse 512 tokens. Le traitement est arrêté "
                "plutôt que de tronquer silencieusement une partie de la phrase. "
                "Réduis la taille des unités de contexte ou améliore le découpage ASR."
            )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        with self._torch.inference_mode():
            generated = self._model.generate(
                **encoded,
                max_new_tokens=512,
                num_beams=4,
            )
        return self._tokenizer.batch_decode(generated, skip_special_tokens=True)

    @staticmethod
    def _source_segments(transcription: dict[str, Any]) -> list[dict[str, Any]]:
        source_segments = transcription.get("segments", [])
        if not isinstance(source_segments, list):
            raise ValueError("Le champ segments doit être une liste.")
        result = []
        seen_ids: set[str] = set()
        duration_value = transcription.get("duration")
        duration = float(duration_value) if duration_value not in (None, "") else None
        if duration is not None and (not math.isfinite(duration) or duration <= 0):
            raise ValueError("Durée de transcription invalide.")
        for index, segment in enumerate(source_segments):
            if not isinstance(segment, dict):
                raise ValueError(f"Segment de transcription invalide à l'index {index}.")
            text = str(segment.get("text", "")).strip()
            if not text:
                raise ValueError(
                    f"Le segment Whisper {index + 1} est vide : couverture stricte impossible."
                )
            try:
                start = float(segment["start"])
                end = float(segment["end"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Horodatage invalide pour le segment {index}.") from exc
            if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
                raise ValueError(f"Intervalle temporel invalide pour le segment {index}.")
            if duration is not None and end > duration + 0.05:
                raise ValueError(
                    f"Le segment Whisper {index + 1} dépasse la durée de l'audio "
                    f"({end:.3f}s > {duration:.3f}s)."
                )
            segment_id = str(segment.get("id") or f"source-{index + 1}").strip()
            if not segment_id:
                raise ValueError(f"Identifiant absent pour le segment source {index + 1}.")
            if result and start < result[-1]["start"]:
                raise ValueError("Les segments sources ne sont pas dans l'ordre chronologique.")
            if segment_id in seen_ids:
                raise ValueError(f"Identifiant de segment source dupliqué : {segment_id}.")
            seen_ids.add(segment_id)
            source_words = []
            raw_words = segment.get("words", [])
            if raw_words is not None and not isinstance(raw_words, list):
                raise ValueError(f"Alignement mot à mot invalide pour {segment_id}.")
            for word_index, word in enumerate(raw_words or [], start=1):
                if not isinstance(word, dict):
                    raise ValueError(f"Mot aligné invalide dans {segment_id}, position {word_index}.")
                word_text = str(word.get("text", "")).strip()
                try:
                    word_start = float(word["start"])
                    word_end = float(word["end"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"Horodatage de mot invalide dans {segment_id}.") from exc
                if not word_text or not math.isfinite(word_start) or not math.isfinite(word_end):
                    raise ValueError(f"Texte/horodatage de mot invalide dans {segment_id}.")
                if word_start < start - 0.05 or word_end <= word_start or word_end > end + 0.05:
                    raise ValueError(f"Alignement de mot hors du segment source {segment_id}.")
                source_words.append({
                    "start": word_start, "end": word_end, "text": word_text,
                    "source_segment_id": segment_id,
                })
            result.append({
                "id": segment_id,
                "start": start,
                "end": end,
                "text": text,
                "words": source_words,
            })
        return result

    def _build_context_units(self, segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
        units: list[dict[str, Any]] = []
        current: list[dict[str, Any]] = []
        current_chars = 0

        def flush():
            nonlocal current, current_chars
            if not current:
                return
            unit_index = len(units) + 1
            units.append({
                "segment_id": f"translation-{unit_index:06d}",
                "start": (
                    min(word["start"] for item in current for word in item["words"])
                    if all(item["words"] for item in current)
                    else min(item["start"] for item in current)
                ),
                "end": (
                    max(word["end"] for item in current for word in item["words"])
                    if all(item["words"] for item in current)
                    else max(item["end"] for item in current)
                ),
                "text": " ".join(item["text"] for item in current),
                "source_segment_ids": [item["id"] for item in current],
                "source_segment_count": len(current),
                "source_words": [word for item in current for word in item["words"]],
                "word_alignment_available": all(item["words"] for item in current),
            })
            current = []
            current_chars = 0

        for segment in segments:
            gap = segment["start"] - current[-1]["end"] if current else 0.0
            new_size = current_chars + len(segment["text"]) + (1 if current else 0)
            should_flush = bool(current) and (
                len(current) >= self.context_segments
                or gap > self.max_context_gap
                or new_size > self.max_context_chars
                or segment["start"] < current[-1]["start"]
            )
            if should_flush:
                flush()
            current.append(segment)
            current_chars += len(segment["text"]) + (1 if len(current) > 1 else 0)
        flush()
        return units

    def _normalize_glossary(self, source_text: str, translated_text: str) -> str:
        normalized = translated_text
        source_lower = source_text.casefold()
        for english_term, definition in self._glossary.items():
            source_term_pattern = rf"(?<!\w){re.escape(english_term.casefold())}(?!\w)"
            if not re.search(source_term_pattern, source_lower) or not isinstance(definition, dict):
                continue
            preferred = str(definition.get("preferred", "")).strip()
            if not preferred:
                continue
            aliases = definition.get("aliases", [])
            for alias in aliases if isinstance(aliases, list) else []:
                alias = str(alias).strip()
                if alias and alias.casefold() != preferred.casefold():
                    pattern = rf"(?<!\w){re.escape(alias)}(?!\w)"
                    normalized = re.sub(pattern, lambda _: preferred, normalized, flags=re.IGNORECASE)
        return normalized

    def translate(self, transcription: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(transcription, dict):
            raise TypeError("La transcription doit être un dictionnaire.")

        source_segments = self._source_segments(transcription)
        if not source_segments:
            raise ValueError("La transcription ne contient aucun segment parlé exploitable.")

        if self.target_language == "en":
            passthrough = []
            for segment in source_segments:
                passthrough.append({
                    "segment_id": f"translation-{len(passthrough) + 1:06d}",
                    "start": segment["start"],
                    "end": segment["end"],
                    "text": segment["text"],
                    "words": [],
                    "source_segment_ids": [segment["id"]],
                    "source_segment_count": 1,
                    "source_words": segment["words"],
                    "word_alignment_available": bool(segment["words"]),
                })
            return {
                **transcription,
                "source_language": SOURCE_LANGUAGE,
                "language": "en",
                "target_language": "en",
                "translation_applied": False,
                "segments": passthrough,
                "text": " ".join(item["text"] for item in passthrough),
            }

        units = self._build_context_units(source_segments)
        translated_texts: list[str] = []
        for offset in range(0, len(units), self.batch_size):
            batch = units[offset:offset + self.batch_size]
            batch_results = self._translate_batch([unit["text"] for unit in batch])
            if len(batch_results) != len(batch):
                raise RuntimeError(
                    "Le moteur de traduction a retourné un nombre de résultats "
                    f"inattendu : {len(batch_results)} pour {len(batch)} unités."
                )
            translated_texts.extend(batch_results)

        if len(translated_texts) != len(units):
            raise RuntimeError("Certaines unités de traduction n'ont pas été retournées.")

        translated_segments = []
        covered_ids: list[str] = []
        for index, unit in enumerate(units):
            translated = str(translated_texts[index] or "").strip()
            if not translated:
                raise RuntimeError(
                    "Une unité parlée a reçu une traduction vide : "
                    + ", ".join(unit["source_segment_ids"])
                )
            translated = self._normalize_glossary(unit["text"], translated)
            covered_ids.extend(unit["source_segment_ids"])
            translated_segments.append({
                "segment_id": unit["segment_id"],
                "start": unit["start"],
                "end": unit["end"],
                "text": translated,
                "words": [],
                "source_segment_ids": unit["source_segment_ids"],
                "source_segment_count": unit["source_segment_count"],
                "source_words": unit["source_words"],
                "word_alignment_available": unit["word_alignment_available"],
            })

        expected_ids = [segment["id"] for segment in source_segments]
        if covered_ids != expected_ids:
            raise RuntimeError(
                "Couverture de traduction incomplète ou désordonnée. "
                f"Attendu={expected_ids}, obtenu={covered_ids}."
            )

        return {
            "source_language": SOURCE_LANGUAGE,
            "language": self.target_language,
            "target_language": self.target_language,
            "translation_applied": True,
            "duration": transcription.get("duration"),
            "source_segment_count": len(source_segments),
            "translation_unit_count": len(translated_segments),
            "text": " ".join(segment["text"] for segment in translated_segments).strip(),
            "segments": translated_segments,
        }

    @staticmethod
    def save_result(result: dict[str, Any], output_path: str | Path) -> Path:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return destination
