import pytest

from src.translator import Translator, MODEL_BY_LANGUAGE


def test_supported_languages():
    assert set(MODEL_BY_LANGUAGE) == {"fr", "es", "ar"}


@pytest.mark.parametrize("language", ["fr", "es", "ar", "en"])
def test_supported_target_languages(language):
    translator = Translator(target_language=language)
    assert translator.target_language == language


def test_rejects_unsupported_language():
    with pytest.raises(ValueError):
        Translator(target_language="de")


def test_english_does_not_translate():
    translator = Translator(target_language="en")

    original = {
        "language": "en",
        "text": "Hello world",
        "duration": 5.0,
        "segments": [
            {
                "start": 0.0,
                "end": 2.0,
                "text": "Hello world",
                "words": []
            }
        ]
    }

    result = translator.translate(original)

    assert result["translation_applied"] is False
    assert result["text"] == "Hello world"
    assert result["segments"][0]["start"] == 0.0


def test_translator_does_not_load_model_for_english():
    translator = Translator(target_language="en")
    translator._load_model()

    assert translator._model is None


def test_save_translation(tmp_path):
    translator = Translator(target_language="en")

    result = {
        "source_language": "en",
        "target_language": "en",
        "translation_applied": False,
        "text": "Hello",
        "segments": []
    }

    output = translator.save_result(
        result,
        tmp_path / "translation.json"
    )

    assert output.exists()
    assert "Hello" in output.read_text(encoding="utf-8")


def test_context_translation_groups_neighboring_segments(monkeypatch):
    translator = Translator(target_language="fr", context_segments=3)
    seen_batches = []

    def fake_translate(texts):
        seen_batches.extend(texts)
        return ["Le système nerveux transmet les signaux."]

    monkeypatch.setattr(translator, "_translate_batch", fake_translate)
    source = {
        "duration": 6.0,
        "segments": [
            {"id": "a", "start": 0.0, "end": 1.0, "text": "The nervous system"},
            {"id": "b", "start": 1.1, "end": 2.0, "text": "transmits signals"},
        ],
    }

    result = translator.translate(source)

    assert seen_batches == ["The nervous system transmits signals"]
    assert result["source_segment_count"] == 2
    assert result["segments"][0]["source_segment_ids"] == ["a", "b"]
    assert result["segments"][0]["source_segment_count"] == 2


def test_translation_fails_when_model_drops_a_context_result(monkeypatch):
    translator = Translator(target_language="fr", context_segments=1)
    monkeypatch.setattr(translator, "_translate_batch", lambda texts: [])
    source = {
        "segments": [
            {"start": 0.0, "end": 1.0, "text": "The heart"},
            {"start": 2.0, "end": 3.0, "text": "pumps blood"},
        ]
    }

    with pytest.raises(RuntimeError, match="nombre de résultats inattendu"):
        translator.translate(source)


def test_translation_rejects_duplicate_source_ids():
    translator = Translator(target_language="en")
    source = {
        "segments": [
            {"id": "same", "start": 0.0, "end": 1.0, "text": "First"},
            {"id": "same", "start": 1.0, "end": 2.0, "text": "Second"},
        ]
    }
    with pytest.raises(ValueError, match="dupliqué"):
        translator.translate(source)


def test_translator_rejects_blank_whisper_segment():
    translator = Translator(target_language="en")
    with pytest.raises(ValueError, match="segment Whisper 2 est vide"):
        translator.translate({
            "duration": 3.0,
            "segments": [
                {"id": "one", "start": 0.0, "end": 1.0, "text": "First sentence"},
                {"id": "two", "start": 1.0, "end": 2.0, "text": "  "},
            ],
        })


def test_translation_units_have_stable_unique_ids(monkeypatch):
    translator = Translator(target_language="fr", context_segments=1)
    monkeypatch.setattr(translator, "_translate_batch", lambda texts: ["Un.", "Deux."])
    result = translator.translate({
        "duration": 4.0,
        "segments": [
            {"id": "whisper-1", "start": 0.0, "end": 1.0, "text": "One"},
            {"id": "whisper-2", "start": 2.0, "end": 3.0, "text": "Two"},
        ],
    })
    assert [item["segment_id"] for item in result["segments"]] == [
        "translation-000001", "translation-000002"
    ]
    assert [item["source_segment_ids"] for item in result["segments"]] == [
        ["whisper-1"], ["whisper-2"]
    ]


def test_french_glossary_contains_anatomical_terms():
    translator = Translator(target_language="fr")
    assert translator._glossary["femur"]["preferred"] == "fémur"
    assert translator._glossary["sciatic nerve"]["preferred"] == "nerf sciatique"
    assert translator._glossary["hamstrings"]["preferred"] == "ischio-jambiers"


def test_translator_preserves_whisper_word_level_timestamps(monkeypatch):
    translator = Translator(target_language="fr", context_segments=1)
    monkeypatch.setattr(translator, "_translate_batch", lambda texts: ["Le nerf sciatique."])
    result = translator.translate({
        "duration": 2.0,
        "segments": [{
            "id": "whisper-1", "start": 0.0, "end": 1.5, "text": "The sciatic nerve",
            "words": [
                {"start": 0.1, "end": 0.5, "text": "The"},
                {"start": 0.5, "end": 1.0, "text": "sciatic"},
                {"start": 1.0, "end": 1.4, "text": "nerve"},
            ],
        }],
    })
    unit = result["segments"][0]
    assert unit["word_alignment_available"] is True
    assert len(unit["source_words"]) == 3
    assert unit["source_words"][-1]["end"] == 1.4
