from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np


class VoiceQualityAnalyzer:
    """Compare measurable acoustic descriptors of a reference and dubbed voice.

    This is an acoustic diagnostic (F0, spectral centroid, RMS and voicing),
    not a speaker-identity verification model. It deliberately does not emit
    a similarity score or claim that two voices are the same person.
    """

    SAMPLE_RATE = 16000
    MIN_F0 = 70.0
    MAX_F0 = 400.0

    @classmethod
    def _load_mono(cls, path: str | Path) -> np.ndarray:
        source = Path(path)
        if not source.is_file() or source.stat().st_size == 0:
            raise FileNotFoundError(f"Audio vocal absent ou vide : {source}")
        command = [
            "ffmpeg", "-v", "error", "-i", str(source), "-map", "0:a:0",
            "-ac", "1", "-ar", str(cls.SAMPLE_RATE), "-f", "f32le",
            "-acodec", "pcm_f32le", "pipe:1",
        ]
        try:
            result = subprocess.run(command, capture_output=True, check=True)
        except FileNotFoundError as exc:
            raise RuntimeError("FFmpeg est nécessaire pour analyser les caractéristiques vocales.") from exc
        except subprocess.CalledProcessError as exc:
            detail = exc.stderr.decode("utf-8", errors="replace")[-1500:]
            raise RuntimeError(f"Décodage de la voix impossible : {detail}") from exc
        samples = np.frombuffer(result.stdout, dtype="<f4").astype(np.float32, copy=False)
        if samples.size == 0 or not np.isfinite(samples).all():
            raise RuntimeError(f"Signal vocal vide ou non fini : {source}")
        return samples

    @classmethod
    def analyze(cls, path: str | Path) -> dict[str, Any]:
        samples = cls._load_mono(path)
        sr = cls.SAMPLE_RATE
        frame_length = int(0.030 * sr)
        hop = int(0.010 * sr)
        min_lag = int(sr / cls.MAX_F0)
        max_lag = int(sr / cls.MIN_F0)
        fft_size = 1 << (2 * frame_length - 1).bit_length()
        window = np.hanning(frame_length).astype(np.float32)
        f0_values: list[float] = []
        centroid_values: list[float] = []
        rms_values: list[float] = []
        for start in range(0, max(0, samples.size - frame_length + 1), hop):
            frame = samples[start:start + frame_length].astype(np.float32, copy=True)
            frame -= float(np.mean(frame))
            rms = float(np.sqrt(np.mean(frame * frame)))
            if rms < 0.003:
                continue
            rms_values.append(rms)
            weighted = frame * window
            spectrum = np.abs(np.fft.rfft(weighted, n=fft_size))
            frequencies = np.fft.rfftfreq(fft_size, 1.0 / sr)
            spectrum_sum = float(np.sum(spectrum))
            if spectrum_sum > 0:
                centroid_values.append(float(np.sum(frequencies * spectrum) / spectrum_sum))

            autocorr = np.fft.irfft(
                np.fft.rfft(weighted, n=fft_size) *
                np.conj(np.fft.rfft(weighted, n=fft_size)),
                n=fft_size,
            )[:frame_length]
            if autocorr[0] <= 0:
                continue
            normalized = autocorr / autocorr[0]
            candidates = normalized[min_lag:max_lag + 1]
            if candidates.size == 0:
                continue
            offset = int(np.argmax(candidates))
            confidence = float(candidates[offset])
            if confidence < 0.35:
                continue
            lag = min_lag + offset
            # Three-point parabolic interpolation reduces integer-lag bias.
            if 1 <= lag < len(normalized) - 1:
                y0, y1, y2 = normalized[lag - 1:lag + 2]
                denominator = y0 - 2 * y1 + y2
                shift = 0.5 * (y0 - y2) / denominator if abs(denominator) > 1e-12 else 0.0
            else:
                shift = 0.0
            estimated_lag = lag + float(shift)
            if estimated_lag > 0:
                f0_values.append(sr / estimated_lag)

        f0 = np.asarray(f0_values, dtype=np.float64)
        centroid = np.asarray(centroid_values, dtype=np.float64)
        rms_arr = np.asarray(rms_values, dtype=np.float64)
        if f0.size == 0 or rms_arr.size == 0:
            raise RuntimeError(f"Aucune trame vocale voisée détectée dans {path}.")
        return {
            "duration_seconds": samples.size / sr,
            "sample_rate": sr,
            "median_f0_hz": float(np.median(f0)),
            "f0_p10_hz": float(np.percentile(f0, 10)),
            "f0_p90_hz": float(np.percentile(f0, 90)),
            "f0_std_hz": float(np.std(f0)),
            "median_spectral_centroid_hz": float(np.median(centroid)) if centroid.size else None,
            "median_rms_dbfs": float(20 * np.log10(max(np.median(rms_arr), 1e-12))),
            "voiced_frame_ratio": float(f0.size / max(1, rms_arr.size)),
            "voiced_frames": int(f0.size),
            "analyzed_frames": int(rms_arr.size),
        }

    @classmethod
    def compare(cls, reference_path: str | Path, dubbed_path: str | Path) -> dict[str, Any]:
        reference = cls.analyze(reference_path)
        dubbed = cls.analyze(dubbed_path)
        f0_delta = dubbed["median_f0_hz"] - reference["median_f0_hz"]
        centroid_delta = None
        centroid_ratio = None
        if reference["median_spectral_centroid_hz"] and dubbed["median_spectral_centroid_hz"]:
            centroid_delta = dubbed["median_spectral_centroid_hz"] - reference["median_spectral_centroid_hz"]
            centroid_ratio = dubbed["median_spectral_centroid_hz"] / reference["median_spectral_centroid_hz"]
        return {
            "reference": reference,
            "dubbed": dubbed,
            "median_f0_delta_hz": f0_delta,
            "median_f0_delta_percent": 100.0 * f0_delta / reference["median_f0_hz"],
            "spectral_centroid_delta_hz": centroid_delta,
            "spectral_centroid_ratio": centroid_ratio,
            "f0_spread_delta_hz": (dubbed["f0_p90_hz"] - dubbed["f0_p10_hz"])
            - (reference["f0_p90_hz"] - reference["f0_p10_hz"]),
            "identity_similarity_score": None,
            "identity_claim_supported": False,
        }


def speaking_rate_wpm(texts: list[str], speech_duration_seconds: float) -> float | None:
    import re

    if speech_duration_seconds <= 0:
        return None
    word_count = sum(len(re.findall(r"\b[\w’'-]+\b", str(text), flags=re.UNICODE)) for text in texts)
    return word_count * 60.0 / speech_duration_seconds if word_count else 0.0
