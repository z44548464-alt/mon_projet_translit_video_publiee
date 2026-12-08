from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torchaudio
import perth

# Perth masque parfois l'erreur d'import et expose la classe à None.
# Détecter ce cas ici avec un message explicite avant le chargement du modèle.
if not callable(perth.PerthImplicitWatermarker):
    try:
        from perth.perth_net.perth_net_implicit.perth_watermarker import (
            PerthImplicitWatermarker,
        )
    except Exception as exc:
        raise RuntimeError(
            "PerthImplicitWatermarker ne peut pas être importé. "
            "Vérifie l'installation de resemble-perth et setuptools."
        ) from exc

    # Utilise la classe officielle importée directement ; aucun watermarker
    # factice ni désactivation du watermark n'est autorisé.
    perth.PerthImplicitWatermarker = PerthImplicitWatermarker

if not callable(perth.PerthImplicitWatermarker):
    raise RuntimeError("Perth watermarker invalide ou non appelable.")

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

    print(f"Chargement Chatterbox Multilingual V3 sur {device}...", flush=True)

    model = ChatterboxMultilingualTTS.from_pretrained(
        device=device,
        t3_model="v3",
    )

    print("Génération de la voix...", flush=True)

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

    print(f"Voix générée : {output}", flush=True)


if __name__ == "__main__":
    main()
