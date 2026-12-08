from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any


MAX_SPEEDUP = 1.20
MIN_CLIP_RMS = 1e-5


def _write_tensor_wav(path: Path, wav, sample_rate: int, codec: str = "pcm_f32le") -> None:
    """Write a CPU tensor through FFmpeg without TorchCodec format ambiguity."""
    import torch

    tensor = wav.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 2 or tensor.shape[0] < 1 or tensor.shape[1] < 1:
        raise ValueError("Tensor audio invalide pour l'écriture WAV.")
    # FFmpeg raw PCM input is interleaved frame-major.
    raw = tensor.transpose(0, 1).contiguous().numpy().astype("<f4", copy=False).tobytes()
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "f32le", "-ar", str(sample_rate),
             "-ac", str(tensor.shape[0]), "-i", "pipe:0", "-c:a", codec, str(path)],
            input=raw, check=True, capture_output=True,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("FFmpeg est nécessaire pour écrire les fichiers WAV TTS.") from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or b"").decode("utf-8", errors="replace")[-1500:]
        raise RuntimeError(f"Écriture WAV impossible : {detail}") from exc
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Le fichier WAV n'a pas été créé : {path}")


def speed_up(wav, sr: int, factor: float):
    """Speed up a clip without changing pitch; caller bounds the factor."""
    if not math.isfinite(factor) or factor < 1.0 or factor > 2.0:
        raise ValueError(f"Facteur atempo hors limites : {factor!r}")
    import torchaudio

    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "in.wav", Path(tmp) / "out.wav"
        _write_tensor_wav(src, wav, sr, codec="pcm_f32le")
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", str(src),
                 "-filter:a", f"atempo={factor:.8f}", "-c:a", "pcm_f32le", str(dst)],
                check=True, capture_output=True, text=True,
            )
        except FileNotFoundError as exc:
            raise RuntimeError("FFmpeg est nécessaire pour ajuster la durée TTS.") from exc
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"Échec atempo : {(exc.stderr or str(exc))[-1500:]}") from exc
        result, _ = torchaudio.load(str(dst))
    return result


def fit_clip_to_slot(wav, sr: int, slot_samples: int, max_speedup: float):
    """Fit a complete TTS waveform into its slot without truncating samples.

    FFmpeg's atempo output length is sample-quantized and can differ slightly
    from the ideal duration. Re-measure each result and, when budget remains,
    apply a small additional pitch-preserving stretch. The *measured total*
    speed-up is capped; if the cap is insufficient, fail explicitly.
    """
    if sr <= 0 or slot_samples <= 0:
        raise ValueError("Fréquence ou fenêtre audio invalide pour la synchronisation.")
    if not math.isfinite(max_speedup) or not 1.0 <= max_speedup <= 1.5:
        raise ValueError("max_speedup doit être compris entre 1.0 et 1.5.")

    original_samples = int(wav.shape[-1])
    if original_samples <= 0:
        raise ValueError("Le segment TTS ne contient aucun échantillon.")
    if original_samples <= slot_samples:
        return wav, 1.0

    theoretical_speedup = original_samples / slot_samples
    # A tiny numerical tolerance is allowed only for comparison; no samples
    # are removed and the actual ending must still be inside the slot.
    if theoretical_speedup > max_speedup + 1e-9:
        raise RuntimeError(
            "Segment TTS trop long pour son créneau : "
            f"{original_samples / sr:.3f}s pour {slot_samples / sr:.3f}s, "
            f"facteur minimal {theoretical_speedup:.3f} > maximum {max_speedup:.3f}. "
            "Production arrêtée sans couper de mot ni écraser le segment suivant."
        )

    result = wav
    # Re-measure after every atempo pass. A single theoretical pass is not
    # enough because atempo can return a duration a few samples over target.
    for _attempt in range(5):
        current_samples = int(result.shape[-1])
        if current_samples <= slot_samples:
            measured_speedup = original_samples / current_samples
            if measured_speedup > max_speedup + 1e-6:
                raise RuntimeError(
                    "L'ajustement temporel dépasserait la vitesse maximale autorisée "
                    f"({measured_speedup:.3f}x > {max_speedup:.3f}x)."
                )
            return result, measured_speedup

        measured_speedup = original_samples / current_samples
        remaining_budget = max_speedup / measured_speedup
        if remaining_budget <= 1.0 + 1e-7:
            break

        needed_factor = current_samples / slot_samples
        # Small margin compensates for atempo's sample/block rounding. It is
        # bounded by the remaining total speed-up budget.
        requested_factor = min(remaining_budget, needed_factor * 1.01)
        if requested_factor <= 1.0 + 1e-7:
            break
        previous_samples = current_samples
        result = speed_up(result, sr, requested_factor)
        if int(result.shape[-1]) >= previous_samples:
            break

    final_samples = int(result.shape[-1])
    final_duration = final_samples / sr
    slot_duration = slot_samples / sr
    effective_speedup = original_samples / max(final_samples, 1)
    raise RuntimeError(
        "L'ajustement temporel FFmpeg n'a pas tenu dans le créneau "
        f"après {5} tentatives pour le segment : {final_duration:.4f}s générées, "
        f"{slot_duration:.4f}s disponibles (vitesse mesurée "
        f"{effective_speedup:.3f}x / maximum {max_speedup:.3f}x). "
        "Aucun échantillon n'a été tronqué. Augmente le créneau ou ajuste "
        "TTS_MAX_SPEEDUP si la diction reste intelligible."
    )


def _validate_segments(segments: list[dict], duration: float) -> list[dict]:
    if not isinstance(segments, list) or not segments:
        raise ValueError("Aucun segment à prononcer.")
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Durée vidéo invalide.")

    cleaned: list[dict] = []
    previous_start = -1.0
    seen_segment_ids: set[str] = set()
    seen_source_ids: set[str] = set()
    for index, segment in enumerate(segments):
        if not isinstance(segment, dict):
            raise ValueError(f"Segment de traduction invalide à l'index {index}.")
        text = str(segment.get("text", "")).strip()
        if not text:
            raise ValueError(f"Segment de traduction vide à l'index {index}.")
        try:
            start = float(segment["start"])
            end = float(segment["end"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Horodatage invalide pour le segment {index + 1}.") from exc
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start or end > duration + 0.05:
            raise ValueError(f"Horodatage invalide pour le segment {index + 1}.")
        if start < previous_start:
            raise ValueError("Les segments traduits ne sont pas dans l'ordre chronologique.")

        segment_id = str(segment.get("segment_id", "")).strip()
        if not segment_id:
            raise ValueError(f"Identifiant unique absent pour le segment {index + 1}.")
        if segment_id in seen_segment_ids:
            raise ValueError(f"Identifiant vocal dupliqué : {segment_id}.")
        seen_segment_ids.add(segment_id)

        ids = segment.get("source_segment_ids")
        if not isinstance(ids, list) or not ids:
            raise ValueError(f"Identifiants source absents pour le segment {segment_id}.")
        normalized_ids = [str(value).strip() for value in ids]
        if any(not value for value in normalized_ids):
            raise ValueError(f"Identifiant source vide pour le segment {segment_id}.")
        for source_id in normalized_ids:
            if source_id in seen_source_ids:
                raise ValueError(f"Segment source dupliqué : {source_id}.")
            seen_source_ids.add(source_id)
        source_count = int(segment.get("source_segment_count", len(normalized_ids)))
        if source_count != len(normalized_ids):
            raise ValueError(f"Nombre d'identifiants source incohérent pour {segment_id}.")

        cleaned.append({
            **segment,
            "segment_id": segment_id,
            "source_segment_ids": normalized_ids,
            "source_segment_count": source_count,
            "text": text,
            "start": start,
            "end": end,
        })
        previous_start = start
    return cleaned


def _normalize_clip_level(wav, target_rms_dbfs: float = -24.0, max_gain_db: float = 6.0):
    """Gently align segment RMS while keeping headroom and relative prosody."""
    import torch

    if not math.isfinite(target_rms_dbfs) or max_gain_db < 0:
        raise ValueError("Paramètres de normalisation de segment invalides.")
    rms = torch.sqrt(torch.mean(wav ** 2)).item()
    peak = torch.max(torch.abs(wav)).item()
    if not math.isfinite(rms) or rms < MIN_CLIP_RMS or not math.isfinite(peak) or peak <= 0:
        raise RuntimeError("Segment TTS silencieux ou non fini.")
    target_rms = 10 ** (target_rms_dbfs / 20.0)
    desired_gain = target_rms / rms
    max_gain = 10 ** (max_gain_db / 20.0)
    gain = min(max_gain, max(0.1, desired_gain))
    gain = min(gain, 0.98 / peak)
    normalized = wav * gain
    return normalized, 20.0 * math.log10(max(gain, 1e-12)), rms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    args = parser.parse_args()
    data = json.loads(Path(args.input).read_text(encoding="utf-8"))

    duration = float(data["duration"])
    segments = _validate_segments(data["segments"], duration)
    reference_audio = Path(data["reference_audio"])
    if not reference_audio.is_file() or reference_audio.stat().st_size == 0:
        raise FileNotFoundError(f"Référence vocale absente ou vide : {reference_audio}")

    try:
        import torch
        import torchaudio
        import perth
    except ImportError as exc:
        raise RuntimeError(
            "L'environnement VOICE_PYTHON doit installer torch, torchaudio, "
            "resemble-perth et chatterbox-tts."
        ) from exc

    # Perth may expose None after a failed optional import; never bypass watermarking.
    if not callable(perth.PerthImplicitWatermarker):
        try:
            from perth.perth_net.perth_net_implicit.perth_watermarker import PerthImplicitWatermarker
        except Exception as exc:
            raise RuntimeError(
                "PerthImplicitWatermarker ne peut pas être importé. "
                "Vérifie resemble-perth et setuptools."
            ) from exc
        perth.PerthImplicitWatermarker = PerthImplicitWatermarker
    if not callable(perth.PerthImplicitWatermarker):
        raise RuntimeError("Perth watermarker invalide ou non appelable.")

    from chatterbox.mtl_tts import ChatterboxMultilingualTTS

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ChatterboxMultilingualTTS.from_pretrained(device=device, t3_model="v3")
    model.prepare_conditionals(str(reference_audio), exaggeration=0.5)
    sr = int(model.sr)
    if sr <= 0:
        raise RuntimeError("Fréquence d'échantillonnage TTS invalide.")

    total_samples = round(duration * sr)
    track = torch.zeros(1, total_samples, dtype=torch.float32)
    timings: list[dict[str, Any]] = []
    cursor_sample = 0
    max_speedup = float(data.get("max_speedup", MAX_SPEEDUP))
    if not 1.0 <= max_speedup <= 1.5:
        raise ValueError("max_speedup doit être compris entre 1.0 et 1.5.")
    target_rms_dbfs = float(data.get("target_segment_rms_dbfs", -24.0))
    max_segment_gain_db = float(data.get("max_segment_gain_db", 6.0))

    segment_dir = Path(data.get("segments_output_dir") or (Path(data["output"]).parent / "tts_segments"))
    segment_dir.mkdir(parents=True, exist_ok=True)

    for index, segment in enumerate(segments):
        print(f"Segment {index + 1}/{len(segments)} [{segment['segment_id']}]")
        wav = model.generate(
            segment["text"], language_id=data["language"],
            exaggeration=0.5, cfg_weight=0.3,
        ).detach().cpu().float()
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)
        if wav.ndim != 2 or wav.shape[1] == 0:
            raise RuntimeError(f"Le TTS a produit un audio vide au segment {segment['segment_id']}.")
        # Chatterbox usually returns mono. If it emits more channels, downmix
        # its speech to a centered voice stem; the stereo accompaniment is kept
        # independently and restored by the final mixer.
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        if not torch.isfinite(wav).all():
            raise RuntimeError(f"Le TTS a produit des valeurs non finies au segment {segment['segment_id']}.")

        wav, gain_db, original_rms = _normalize_clip_level(
            wav, target_rms_dbfs=target_rms_dbfs, max_gain_db=max_segment_gain_db,
        )
        peak = torch.max(torch.abs(wav)).item()
        if peak > 0.98:
            wav = wav * (0.98 / peak)
        rms_after_normalization = torch.sqrt(torch.mean(wav ** 2)).item()
        peak_after_normalization = torch.max(torch.abs(wav)).item()

        requested_start = float(segment["start"])
        start_sample = round(requested_start * sr)
        next_start = float(segments[index + 1]["start"]) if index + 1 < len(segments) else duration
        slot_end_sample = round(next_start * sr)
        if start_sample < cursor_sample:
            raise RuntimeError(
                f"Chevauchement temporel avant le segment {segment['segment_id']} : "
                "les mots du segment précédent ne seront pas déplacés ni supprimés."
            )
        if slot_end_sample <= start_sample:
            raise RuntimeError(f"Fenêtre temporelle vide pour le segment {segment['segment_id']}.")

        clip_duration = wav.shape[1] / sr
        slot_samples = slot_end_sample - start_sample
        slot_duration = slot_samples / sr
        measured_speedup = 1.0
        if wav.shape[1] > slot_samples:
            try:
                wav, measured_speedup = fit_clip_to_slot(
                    wav, sr, slot_samples=slot_samples, max_speedup=max_speedup,
                )
            except RuntimeError as exc:
                raise RuntimeError(f"{segment['segment_id']} : {exc}") from exc
            clip_duration = wav.shape[1] / sr
        if wav.shape[1] > slot_samples:
            raise RuntimeError(
                f"{segment['segment_id']} : durée finale {clip_duration:.4f}s "
                f"supérieure au créneau {slot_duration:.4f}s; aucune troncature autorisée."
            )

        fade_samples = min(round(0.008 * sr), max(0, wav.shape[1] // 4))
        if fade_samples > 0:
            ramp = torch.linspace(0.0, 1.0, fade_samples, dtype=wav.dtype).unsqueeze(0)
            wav[:, :fade_samples] *= ramp
            wav[:, -fade_samples:] *= torch.flip(ramp, dims=[1])

        end_sample = start_sample + wav.shape[1]
        if end_sample > total_samples:
            raise RuntimeError(f"Le segment {segment['segment_id']} dépasse la durée vidéo : troncature interdite.")
        if end_sample > slot_end_sample:
            raise RuntimeError(f"Le segment {segment['segment_id']} recouvrirait le suivant : chevauchement refusé.")
        if start_sample < cursor_sample:
            raise RuntimeError(f"Chevauchement détecté au segment {segment['segment_id']}.")

        track[:, start_sample:end_sample] = wav
        clip_path = segment_dir / f"segment-{index + 1:06d}.wav"
        _write_tensor_wav(clip_path, wav.contiguous(), sr, codec="pcm_s24le")
        if not clip_path.is_file() or clip_path.stat().st_size == 0:
            raise RuntimeError(f"Le fichier TTS individuel n'a pas été créé : {segment['segment_id']}.")

        actual_start = start_sample / sr
        actual_end = end_sample / sr
        timings.append({
            "segment_id": segment["segment_id"],
            "requested_start": requested_start,
            "requested_end": float(segment["end"]),
            "start": actual_start,
            "end": actual_end,
            "slot_end": slot_end_sample / sr,
            "text": segment["text"],
            "source_segment_ids": segment["source_segment_ids"],
            "source_segment_count": segment["source_segment_count"],
            "source_words": segment.get("source_words", []),
            "word_alignment_status": (
                "source_whisper_only" if segment.get("word_alignment_available") else "segment_level_only"
            ),
            "target_word_alignment": None,
            "audio_file": str(clip_path),
            "sample_rate": sr,
            "sample_count": int(wav.shape[1]),
            "measured_speedup_factor": measured_speedup,
            "segment_gain_db": gain_db,
            "rms_before_normalization": original_rms,
            "rms_after_normalization": rms_after_normalization,
            "sample_peak_after_normalization": peak_after_normalization,
        })
        cursor_sample = end_sample

    if len(timings) != len(segments):
        raise RuntimeError(f"Couverture TTS incomplète : {len(timings)}/{len(segments)} segments.")
    expected_source_ids = [source_id for seg in segments for source_id in seg["source_segment_ids"]]
    generated_source_ids = [source_id for item in timings for source_id in item["source_segment_ids"]]
    if generated_source_ids != expected_source_ids or len(set(generated_source_ids)) != len(generated_source_ids):
        raise RuntimeError("Couverture Whisper → traduction → TTS incomplète ou dupliquée.")

    output = Path(data["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_tensor_wav(output, track.contiguous(), sr, codec="pcm_s24le")
    if not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError("Le fichier vocal final est vide.")

    # Verify the rendered timeline itself, not just the JSON manifest.
    output_info = torchaudio.info(str(output))
    if output_info.num_frames != total_samples or output_info.sample_rate != sr:
        raise RuntimeError("La durée ou la fréquence du WAV TTS final ne correspond pas au cahier des charges.")

    timings_path = Path(data["timings"])
    timings_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_manifest = timings_path.with_suffix(timings_path.suffix + ".tmp")
    temporary_manifest.write_text(json.dumps(timings, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary_manifest.replace(timings_path)

    if len(timings) != len(segments):
        raise RuntimeError("Le nombre de segments vocaux générés est incomplet.")


if __name__ == "__main__":
    main()
