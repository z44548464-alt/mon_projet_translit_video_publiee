from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np


class AudioQualityAnalyzer:
    """Measure EBU R128 loudness and decoded-sample statistics with FFmpeg.

    Integrated loudness and true peak come from FFmpeg's BS.1770 loudnorm
    analysis. RMS, sample peak, clipping count and stereo correlation are
    calculated from decoded floating-point samples, not container metadata.
    """

    def __init__(
        self,
        target_lufs: float = -16.0,
        true_peak_limit_dbtp: float = -1.5,
        loudness_range_lu: float = 11.0,
        loudness_tolerance_lu: float = 1.0,
        true_peak_tolerance_db: float = 0.2,
    ):
        if not -30.0 <= target_lufs <= -5.0:
            raise ValueError("target_lufs doit être compris entre -30 et -5 LUFS.")
        if not -9.0 <= true_peak_limit_dbtp <= 0.0:
            raise ValueError("true_peak_limit_dbtp doit être compris entre -9 et 0 dBTP.")
        if not 1.0 <= loudness_range_lu <= 20.0:
            raise ValueError("loudness_range_lu doit être compris entre 1 et 20 LU.")
        if loudness_tolerance_lu < 0 or true_peak_tolerance_db < 0:
            raise ValueError("Les tolérances audio ne peuvent pas être négatives.")
        self.target_lufs = float(target_lufs)
        self.true_peak_limit_dbtp = float(true_peak_limit_dbtp)
        self.loudness_range_lu = float(loudness_range_lu)
        self.loudness_tolerance_lu = float(loudness_tolerance_lu)
        self.true_peak_tolerance_db = float(true_peak_tolerance_db)

    @staticmethod
    def _run(command: list[str]) -> subprocess.CompletedProcess[str]:
        try:
            return subprocess.run(command, capture_output=True, text=True, check=True)
        except FileNotFoundError as exc:
            raise RuntimeError("FFmpeg/FFprobe est introuvable. Installe FFmpeg.") from exc
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or exc.stdout or str(exc)).strip()
            raise RuntimeError(f"Analyse audio FFmpeg échouée : {detail[-2000:]}") from exc

    @classmethod
    def probe(cls, path: str | Path) -> dict[str, Any]:
        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(source)
        result = cls._run([
            "ffprobe", "-v", "error", "-select_streams", "a:0",
            "-show_entries", "stream=codec_name,sample_rate,channels,channel_layout",
            "-show_entries", "format=duration", "-of", "json", str(source),
        ])
        data = json.loads(result.stdout)
        streams = data.get("streams", [])
        if not streams:
            raise ValueError(f"Aucune piste audio dans {source}.")
        stream = streams[0]
        sample_rate = int(stream.get("sample_rate") or 0)
        channels = int(stream.get("channels") or 0)
        duration = float(data.get("format", {}).get("duration") or 0)
        if sample_rate <= 0 or channels <= 0 or duration <= 0:
            raise ValueError(f"Métadonnées audio invalides dans {source}.")
        return {
            "codec": stream.get("codec_name"),
            "sample_rate": sample_rate,
            "channels": channels,
            "channel_layout": stream.get("channel_layout"),
            "duration_seconds": duration,
        }

    def measure_loudnorm(self, path: str | Path) -> dict[str, float]:
        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(source)
        filter_spec = (
            f"loudnorm=I={self.target_lufs}:TP={self.true_peak_limit_dbtp}:"
            f"LRA={self.loudness_range_lu}:print_format=json"
        )
        result = self._run([
            "ffmpeg", "-hide_banner", "-nostats", "-i", str(source),
            "-af", filter_spec, "-f", "null", "-",
        ])
        match = re.search(r"\{\s*\"input_i\".*?\}", result.stderr, flags=re.DOTALL)
        if not match:
            raise RuntimeError(f"FFmpeg n'a pas retourné les mesures EBU R128 pour {source}.")
        try:
            raw = json.loads(match.group(0))
            metrics = {
                "integrated_lufs": float(raw["input_i"]),
                "true_peak_dbtp": float(raw["input_tp"]),
                "loudness_range_lu": float(raw["input_lra"]),
                "threshold_lufs": float(raw["input_thresh"]),
                "target_offset_lu": float(raw["target_offset"]),
            }
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Mesures EBU R128 invalides pour {source}.") from exc
        if not math.isfinite(metrics["integrated_lufs"]) or not math.isfinite(metrics["true_peak_dbtp"]):
            raise RuntimeError(f"Le signal audio est silencieux ou non mesurable : {source}.")
        return metrics

    def build_two_pass_filter(self, path: str | Path) -> tuple[str, dict[str, float]]:
        """Return a measured two-pass loudnorm filter and its first-pass stats."""
        measured = self.measure_loudnorm(path)
        # A small normalization margin accounts for codec overshoot in AAC.
        normalization_tp = self.true_peak_limit_dbtp - 0.3
        filter_spec = (
            f"loudnorm=I={self.target_lufs:.2f}:TP={normalization_tp:.2f}:"
            f"LRA={self.loudness_range_lu:.2f}:"
            f"measured_I={measured['integrated_lufs']:.4f}:"
            f"measured_TP={measured['true_peak_dbtp']:.4f}:"
            f"measured_LRA={measured['loudness_range_lu']:.4f}:"
            f"measured_thresh={measured['threshold_lufs']:.4f}:"
            f"offset={measured['target_offset_lu']:.4f}:"
            "linear=true:print_format=summary"
        )
        return filter_spec, measured

    @staticmethod
    def _decoded_sample_stats(path: Path, sample_rate: int, channels: int) -> dict[str, Any]:
        command = [
            "ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0",
            "-ac", str(channels), "-ar", str(sample_rate),
            "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1",
        ]
        try:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except FileNotFoundError as exc:
            raise RuntimeError("FFmpeg est introuvable.") from exc

        frame_bytes = channels * 4
        pending = b""
        count = 0
        clipped = 0
        sample_peak = 0.0
        channel_sum = np.zeros(channels, dtype=np.float64)
        channel_sq = np.zeros(channels, dtype=np.float64)
        stereo_cross = 0.0
        stereo_left = stereo_right = 0.0
        stereo_left_sq = stereo_right_sq = 0.0
        finite = True
        window_frames = max(1, sample_rate * 3)
        current_window_square_sum = 0.0
        current_window_samples = 0
        window_rms_dbfs: list[float] = []

        assert process.stdout is not None
        while True:
            chunk = process.stdout.read(1024 * 1024)
            if not chunk:
                break
            chunk = pending + chunk
            usable = len(chunk) - (len(chunk) % frame_bytes)
            pending = chunk[usable:]
            if usable == 0:
                continue
            samples = np.frombuffer(chunk[:usable], dtype="<f4").reshape(-1, channels)
            if not np.isfinite(samples).all():
                finite = False
            absolute = np.abs(samples)
            if absolute.size:
                sample_peak = max(sample_peak, float(np.max(absolute)))
                clipped += int(np.count_nonzero(absolute >= 0.999999))
            channel_sum += samples.sum(axis=0, dtype=np.float64)
            squares = np.square(samples, dtype=np.float64)
            channel_sq += squares.sum(axis=0)
            # Track three-second RMS windows to expose large level swings
            # hidden by a single integrated loudness number.
            offset = 0
            while offset < samples.shape[0]:
                take = min(window_frames - current_window_samples, samples.shape[0] - offset)
                current_window_square_sum += float(squares[offset:offset + take].sum())
                current_window_samples += take
                offset += take
                if current_window_samples >= window_frames:
                    win_rms = math.sqrt(current_window_square_sum / (window_frames * channels))
                    window_rms_dbfs.append(20.0 * math.log10(max(win_rms, 1e-12)))
                    current_window_square_sum = 0.0
                    current_window_samples = 0
            if channels >= 2:
                left = samples[:, 0].astype(np.float64, copy=False)
                right = samples[:, 1].astype(np.float64, copy=False)
                stereo_cross += float(np.dot(left, right))
                stereo_left += float(left.sum())
                stereo_right += float(right.sum())
                stereo_left_sq += float(np.dot(left, left))
                stereo_right_sq += float(np.dot(right, right))
            count += int(samples.shape[0])

        stderr = process.stderr.read().decode("utf-8", errors="replace") if process.stderr else ""
        return_code = process.wait()
        if return_code != 0:
            raise RuntimeError(f"Décodage audio impossible ({path}) : {stderr[-2000:]}")
        if current_window_samples:
            win_rms = math.sqrt(current_window_square_sum / (current_window_samples * channels))
            window_rms_dbfs.append(20.0 * math.log10(max(win_rms, 1e-12)))
        if pending or count == 0 or not finite:
            raise RuntimeError(f"Échantillons audio vides, incomplets ou non finis : {path}.")

        mean_square = float(channel_sq.sum() / (count * channels))
        rms = math.sqrt(max(0.0, mean_square))
        rms_dbfs = 20.0 * math.log10(rms) if rms > 0 else -math.inf
        peak_dbfs = 20.0 * math.log10(sample_peak) if sample_peak > 0 else -math.inf

        correlation = None
        if channels >= 2:
            covariance = stereo_cross - (stereo_left * stereo_right / count)
            variance_left = stereo_left_sq - (stereo_left * stereo_left / count)
            variance_right = stereo_right_sq - (stereo_right * stereo_right / count)
            denominator = math.sqrt(max(0.0, variance_left) * max(0.0, variance_right))
            correlation = covariance / denominator if denominator > 0 else 1.0
            correlation = float(max(-1.0, min(1.0, correlation)))

        return {
            "rms_dbfs": rms_dbfs,
            "sample_peak_dbfs": peak_dbfs,
            "clipped_samples": clipped,
            "sample_count_per_channel": count,
            "stereo_correlation": correlation,
            "window_rms_dbfs": window_rms_dbfs,
            "window_rms_p10_dbfs": float(np.percentile(window_rms_dbfs, 10)),
            "window_rms_p90_dbfs": float(np.percentile(window_rms_dbfs, 90)),
            "window_rms_spread_db": float(
                np.percentile(window_rms_dbfs, 90) - np.percentile(window_rms_dbfs, 10)
            ),
        }

    def analyze(self, path: str | Path) -> dict[str, Any]:
        source = Path(path)
        metadata = self.probe(source)
        loudness = self.measure_loudnorm(source)
        decoded = self._decoded_sample_stats(source, metadata["sample_rate"], metadata["channels"])
        return {**metadata, **loudness, **decoded}

    def validate(self, metrics: dict[str, Any]) -> list[str]:
        errors: list[str] = []
        integrated = metrics.get("integrated_lufs")
        true_peak = metrics.get("true_peak_dbtp")
        if integrated is None or not math.isfinite(float(integrated)):
            errors.append("Loudness intégrée LUFS non mesurable.")
        elif abs(float(integrated) - self.target_lufs) > self.loudness_tolerance_lu:
            errors.append(
                f"Loudness hors cible : {float(integrated):.2f} LUFS, "
                f"cible {self.target_lufs:.2f} ± {self.loudness_tolerance_lu:.2f} LU."
            )
        if true_peak is None or not math.isfinite(float(true_peak)):
            errors.append("True Peak non mesurable.")
        elif float(true_peak) > self.true_peak_limit_dbtp + self.true_peak_tolerance_db:
            errors.append(
                f"True Peak excessif : {float(true_peak):.2f} dBTP, "
                f"limite {self.true_peak_limit_dbtp:.2f} dBTP."
            )
        if int(metrics.get("clipped_samples", 0)) != 0:
            errors.append(f"Écrêtage détecté : {metrics['clipped_samples']} échantillons saturés.")
        if int(metrics.get("channels", 0)) == 2 and metrics.get("stereo_correlation") is None:
            errors.append("Corrélation stéréo non mesurable.")
        return errors
