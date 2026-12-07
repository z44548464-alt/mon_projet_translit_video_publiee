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
