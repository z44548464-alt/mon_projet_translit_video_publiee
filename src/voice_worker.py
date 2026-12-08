from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torchaudio

from chatterbox.mtl_tts import ChatterboxMultilingualTTS


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", required=True)
    args = parser.parse_args()

    data = json.loads(
        Path(args.input).read_text(encoding="utf-8")
    )

    text = data["text"].strip()
    language = data["language"]
    reference = Path(data["reference_audio"])
    output = Path(data["output"])

    if not text:
        raise ValueError("Le texte à prononcer est vide.")

    if language not in {"en", "fr", "es", "ar"}:
        raise ValueError("Langue non supportée.")

    if not reference.is_file():
        raise FileNotFoundError(reference)

    output.parent.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Chargement Chatterbox V3 sur {device}...")

    # model = ChatterboxMultilingualTTS.from_pretrained(
    #     device=device,
    #     t3_model="v3"
    # )
    model = ChatterboxMultilingualTTS.from_pretrained(
        device=device
    )

    print("Génération de la voix...")

    audio = model.generate(
        text,
        language_id=language,
        audio_prompt_path=str(reference),
        exaggeration=0.5,
        cfg_weight=0.3
    )

    if audio.ndim == 1:
        audio = audio.unsqueeze(0)

    torchaudio.save(
        str(output),
        audio.detach().cpu(),
        model.sr
    )

    if not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError("Le fichier vocal n'a pas été créé.")

    print(f"Voix générée : {output}")


if __name__ == "__main__":
    main()
