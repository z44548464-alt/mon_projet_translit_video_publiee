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


def speed_up(wav, sr, factor):
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "in.wav", Path(tmp) / "out.wav"
        torchaudio.save(str(src), wav, sr)
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
             "-filter:a", f"atempo={factor:.4f}", str(dst)],
            check=True,
        )
        result, _ = torchaudio.load(str(dst))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    args = parser.parse_args()
    data = json.loads(Path(args.input).read_text(encoding="utf-8"))

    duration = float(data["duration"])
    segments = [s for s in data["segments"] if s["text"].strip()]
    if not segments:
        raise ValueError("Aucun segment à prononcer.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ChatterboxMultilingualTTS.from_pretrained(
        device=device, t3_model="v3"
    )
    model.prepare_conditionals(data["reference_audio"], exaggeration=0.5)
    sr = model.sr

    clips, timings, cursor = [], [], 0.0

    for i, segment in enumerate(segments):
        print(f"Segment {i + 1}/{len(segments)}", flush=True)
        wav = model.generate(
            segment["text"].strip(),
            language_id=data["language"],
            exaggeration=0.5,
            cfg_weight=0.3,
        ).detach().cpu()
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)

        start = max(float(segment["start"]), cursor)
        limit = (
            float(segments[i + 1]["start"])
            if i + 1 < len(segments) else duration
        )
        slot = max(limit - start, 0.1)
        length = wav.shape[1] / sr

        # Accélérer un peu seulement si la phrase dépasse son créneau
        if length > slot:
            wav = speed_up(wav, sr, min(length / slot, 1.35))

        cursor = start + wav.shape[1] / sr
        clips.append((start, wav))
        timings.append({"start": start, "end": cursor,
                        "text": segment["text"]})

    track = torch.zeros(1, round(max(cursor, duration) * sr))
    for start, wav in clips:
        a = round(start * sr)
        n = min(wav.shape[1], track.shape[1] - a)
        track[:, a:a + n] = wav[:, :n]

    # Si le total dépasse la vidéo, compresser sans couper de phrases
    if cursor > duration:
        ratio = cursor / duration
        print(f"Accélération globale : {ratio:.2f}", flush=True)
        track = speed_up(track, sr, ratio)
        for t in timings:
            t["start"] /= ratio
            t["end"] /= ratio

    size = round(duration * sr)
    track = torch.nn.functional.pad(
        track, (0, max(0, size - track.shape[1]))
    )[:, :size]

    torchaudio.save(data["output"], track, sr)
    Path(data["timings"]).write_text(
        json.dumps(timings, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
