from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

_token = os.environ.pop("HF_TOKEN", "").strip()
if _token:
    os.environ["HF_TOKEN"] = _token

import torch
import torchaudio
import perth

if not callable(perth.PerthImplicitWatermarker):
    from perth.perth_net.perth_net_implicit.perth_watermarker import (
        PerthImplicitWatermarker,
    )
    perth.PerthImplicitWatermarker = PerthImplicitWatermarker

from chatterbox.mtl_tts import ChatterboxMultilingualTTS


MAX_SPEEDUP = 1.20
MIN_CLIP_RMS = 1e-5


def speed_up(wav, sr: int, factor: float):
    """Speed up a clip without changing pitch; caller bounds the factor."""
    if factor < 1.0 or factor > 2.0:
        raise ValueError(f"Facteur atempo hors limites : {factor:.3f}")
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "in.wav", Path(tmp) / "out.wav"
        torchaudio.save(str(src), wav, sr, encoding="PCM_F", bits_per_sample=32)
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(src),
             "-filter:a", f"atempo={factor:.6f}", "-c:a", "pcm_f32le", str(dst)],
            check=True,
            capture_output=True,
            text=True,
        )
        result, _ = torchaudio.load(str(dst))
    return result


def _validate_segments(segments: list[dict], duration: float) -> list[dict]:
    if duration <= 0:
        raise ValueError("Durée vidéo invalide.")
    cleaned = []
    previous_start = -1.0
    seen_ids: set[str] = set()
    for index, segment in enumerate(segments):
        text = str(segment.get("text", "")).strip()
        if not text:
            raise ValueError(f"Segment de traduction vide à l'index {index}.")
        start = float(segment["start"])
        end = float(segment["end"])
        if start < 0 or end <= start or end > duration + 0.05:
            raise ValueError(f"Horodatage invalide pour le segment {index + 1}.")
        if start < previous_start:
            raise ValueError("Les segments traduits ne sont pas dans l'ordre chronologique.")
        ids = segment.get("source_segment_ids", [])
        if not isinstance(ids, list):
            raise ValueError(f"Identifiants source invalides pour le segment {index + 1}.")
        for source_id in ids:
            source_id = str(source_id)
            if source_id in seen_ids:
                raise ValueError(f"Segment source dupliqué : {source_id}.")
            seen_ids.add(source_id)
        cleaned.append({**segment, "text": text, "start": start, "end": end})
        previous_start = start
    if not cleaned:
        raise ValueError("Aucun segment à prononcer.")
    return cleaned


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    args = parser.parse_args()
    data = json.loads(Path(args.input).read_text(encoding="utf-8"))

    duration = float(data["duration"])
    segments = _validate_segments(data["segments"], duration)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ChatterboxMultilingualTTS.from_pretrained(device=device, t3_model="v3")
    model.prepare_conditionals(data["reference_audio"], exaggeration=0.5)
    sr = int(model.sr)
    if sr <= 0:
        raise RuntimeError("Fréquence d'échantillonnage TTS invalide.")

    total_samples = round(duration * sr)
    track = torch.zeros(1, total_samples, dtype=torch.float32)
    timings = []
    cursor = 0.0

    for index, segment in enumerate(segments):
        print(f"Segment {index + 1}/{len(segments)}", flush=True)
        wav = model.generate(
            segment["text"],
            language_id=data["language"],
            exaggeration=0.5,
            cfg_weight=0.3,
        ).detach().cpu().float()
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)
        if wav.ndim != 2 or wav.shape[1] == 0:
            raise RuntimeError(f"Le TTS a produit un audio vide au segment {index + 1}.")
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        if not torch.isfinite(wav).all():
            raise RuntimeError(f"Le TTS a produit des valeurs non finies au segment {index + 1}.")
        rms = torch.sqrt(torch.mean(wav ** 2)).item()
        if rms < MIN_CLIP_RMS:
            raise RuntimeError(f"Le TTS a produit un segment silencieux : {index + 1}.")

        requested_start = float(segment["start"])
        start = max(requested_start, cursor)
        next_start = (
            float(segments[index + 1]["start"])
            if index + 1 < len(segments) else duration
        )
        if start >= duration or start >= next_start:
            raise RuntimeError(
                f"Le segment {index + 1} ne dispose plus de fenêtre temporelle. "
                "Aucun mot ne sera supprimé pour forcer la synchronisation."
            )

        slot = next_start - start
        clip_duration = wav.shape[1] / sr
        if clip_duration > slot:
            required_speed = clip_duration / slot
            if required_speed > MAX_SPEEDUP:
                raise RuntimeError(
                    f"Segment {index + 1} trop long pour son créneau "
                    f"({clip_duration:.2f}s pour {slot:.2f}s, facteur "
                    f"{required_speed:.2f}). Traitement arrêté pour éviter "
                    "la coupure de mots ou une accélération artificielle."
                )
            wav = speed_up(wav, sr, required_speed)
            clip_duration = wav.shape[1] / sr

        # A very short edge fade suppresses clicks at concatenation points.
        # The fade is deliberately brief so it does not mask word onsets/ends.
        fade_samples = min(round(0.008 * sr), max(0, wav.shape[1] // 4))
        if fade_samples > 0:
            ramp = torch.linspace(0.0, 1.0, fade_samples, dtype=wav.dtype).unsqueeze(0)
            wav[:, :fade_samples] *= ramp
            wav[:, -fade_samples:] *= torch.flip(ramp, dims=[1])

        start_sample = round(start * sr)
        end_sample = start_sample + wav.shape[1]
        if end_sample > total_samples:
            raise RuntimeError(
                f"Le segment {index + 1} dépasse la durée de la vidéo ; "
                "aucune troncature automatique n'est autorisée."
            )
        if start_sample < round(cursor * sr):
            raise RuntimeError(f"Chevauchement détecté au segment {index + 1}.")

        track[:, start_sample:end_sample] = wav[:, :]
        actual_end = end_sample / sr
        timings.append({
            "start": start,
            "end": actual_end,
            "text": segment["text"],
            "source_segment_ids": segment.get("source_segment_ids", []),
            "source_segment_count": segment.get("source_segment_count", len(segment.get("source_segment_ids", []))),
        })
        cursor = actual_end

    # A single gentle peak guard; never clip sample data or trim the timeline.
    peak = torch.max(torch.abs(track)).item()
    if peak > 0.98:
        track = track * (0.98 / peak)

    output = Path(data["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(str(output), track.contiguous(), sr, encoding="PCM_S", bits_per_sample=24)

    timings_path = Path(data["timings"])
    timings_path.parent.mkdir(parents=True, exist_ok=True)
    timings_path.write_text(json.dumps(timings, ensure_ascii=False, indent=2), encoding="utf-8")

    if not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError("Le fichier vocal final est vide.")
    if len(timings) != len(segments):
        raise RuntimeError("Le nombre de segments vocaux générés est incomplet.")


if __name__ == "__main__":
    main()
