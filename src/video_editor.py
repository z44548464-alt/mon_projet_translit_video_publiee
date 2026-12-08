from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from src.audio_quality import AudioQualityAnalyzer
from src.video_analyzer import VideoAnalyzer


class VideoEditor:
    """Replace speech, retain the source backing track and video geometry.

    The original video stream is copied whenever the MP4 muxer permits it.
    Audio is mixed to a lossless temporary WAV, measured, then normalized
    with FFmpeg's two-pass EBU R128 loudnorm filter before AAC encoding.
    """

    def __init__(
        self,
        width: int | None = None,
        height: int | None = None,
        fps: int | None = None,
        target_lufs: float = -16.0,
        true_peak_limit_dbtp: float = -1.5,
        loudness_range_lu: float = 11.0,
        loudness_tolerance_lu: float = 1.0,
        true_peak_tolerance_db: float = 0.2,
    ):
        # Legacy arguments remain accepted and deliberately do not alter video.
        self.width = width
        self.height = height
        self.fps = fps
        self.analyzer = VideoAnalyzer()
        self.audio_analyzer = AudioQualityAnalyzer(
            target_lufs=target_lufs,
            true_peak_limit_dbtp=true_peak_limit_dbtp,
            loudness_range_lu=loudness_range_lu,
            loudness_tolerance_lu=loudness_tolerance_lu,
            true_peak_tolerance_db=true_peak_tolerance_db,
        )

    @staticmethod
    def _run(command: list[str]) -> None:
        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
        except FileNotFoundError as exc:
            raise RuntimeError("FFmpeg est introuvable. Installe FFmpeg.") from exc
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or exc.stdout or str(exc)).strip()
            raise RuntimeError(f"Échec FFmpeg : {detail[-2500:]}") from exc

    def _build_mix(
        self,
        voice: Path,
        music: Path | None,
        mixed_audio: Path,
        duration: float,
        sample_rate: int,
        channels: int,
        music_volume: float,
    ) -> None:
        command = ["ffmpeg", "-y", "-v", "error", "-i", str(voice)]
        if music is not None:
            command.extend(["-stream_loop", "-1", "-i", str(music)])
            filter_graph = (
                f"[0:a]aresample={sample_rate}:async=0:first_pts=0[voice];"
                f"[1:a]aresample={sample_rate}:async=0:first_pts=0,"
                f"volume={music_volume:.6f}[music];"
                "[voice][music]amix=inputs=2:duration=longest:"
                "dropout_transition=0:normalize=0,"
                f"apad=pad_dur=1,atrim=duration={duration:.6f}[mix]"
            )
        else:
            filter_graph = (
                f"[0:a]aresample={sample_rate}:async=0:first_pts=0,"
                f"apad=pad_dur=1,atrim=duration={duration:.6f}[mix]"
            )
        command.extend([
            "-filter_complex", filter_graph,
            "-map", "[mix]", "-t", f"{duration:.6f}",
            "-ar", str(sample_rate), "-ac", str(channels),
            # Float PCM keeps peaks above 0 dBFS intact until loudnorm can
            # reduce them; integer PCM here would irreversibly clip pre-normalization.
            "-c:a", "pcm_f32le", str(mixed_audio),
        ])
        self._run(command)
        if not mixed_audio.is_file() or mixed_audio.stat().st_size == 0:
            raise RuntimeError("La piste audio mixée est vide.")
        mix_metadata = self.audio_analyzer.probe(mixed_audio)
        if mix_metadata["channels"] != channels or mix_metadata["sample_rate"] != sample_rate:
            raise RuntimeError(
                "Le mix audio n'a pas conservé le format source : "
                f"attendu {channels} canaux/{sample_rate} Hz, obtenu "
                f"{mix_metadata['channels']} canaux/{mix_metadata['sample_rate']} Hz."
            )

    def render(
        self,
        video_path: str | Path,
        voice_path: str | Path,
        output_path: str | Path,
        subtitle_path: str | Path | None = None,
        music_path: str | Path | None = None,
        music_volume: float = 0.25,
    ) -> Path:
        video = Path(video_path).resolve()
        voice = Path(voice_path).resolve()
        output = Path(output_path).resolve()

        if not video.is_file():
            raise FileNotFoundError(video)
        if not voice.is_file():
            raise FileNotFoundError(voice)
        if subtitle_path is not None:
            raise ValueError(
                "Les sous-titres incrustés sont désactivés : "
                "subtitle_path ne doit pas être fourni."
            )
        if not 0 <= music_volume <= 1:
            raise ValueError("music_volume doit être entre 0 et 1.")

        music = Path(music_path).resolve() if music_path is not None else None
        if music is not None and not music.is_file():
            raise FileNotFoundError(music)

        metadata = self.analyzer.analyze(video)
        duration = float(metadata["duration_seconds"])
        if duration <= 0:
            raise ValueError("Durée vidéo invalide.")

        sample_rate = int(metadata.get("audio_sample_rate") or 48000)
        channels = int(metadata.get("audio_channels") or 2)
        if channels > 2:
            raise ValueError(
                "Le pipeline de séparation actuel ne garantit pas le placement "
                "spatial d'un mix multicanal supérieur au Stereo. Cette source "
                "est refusée plutôt que rabattue silencieusement en Dual Mono."
            )

        voice_metadata = self.audio_analyzer.probe(voice)
        if abs(float(voice_metadata["duration_seconds"]) - duration) > 0.10:
            raise ValueError(
                f"Durée de la voix ({voice_metadata['duration_seconds']:.3f}s) incompatible "
                f"avec la vidéo ({duration:.3f}s). Le montage est arrêté pour éviter "
                "toute troncature."
            )

        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".dub_mix_", dir=str(output.parent)) as tmp:
            mixed_audio = Path(tmp) / "mixed_audio.wav"
            self._build_mix(
                voice=voice,
                music=music,
                mixed_audio=mixed_audio,
                duration=duration,
                sample_rate=sample_rate,
                channels=channels,
                music_volume=music_volume,
            )
            loudnorm_filter, _ = self.audio_analyzer.build_two_pass_filter(mixed_audio)

            command_prefix = [
                "ffmpeg", "-y", "-v", "error",
                "-i", str(video), "-i", str(mixed_audio),
                "-map", "0:v:0", "-map", "1:a:0",
                "-map_metadata", "0", "-map_chapters", "0",
                "-af", loudnorm_filter,
            ]
            audio_output_args = [
                "-c:a", "aac", "-b:a", "192k",
                "-ar", str(sample_rate), "-ac", str(channels),
            ]
            output_args = [
                "-t", f"{duration:.6f}", "-movflags", "+faststart", str(output),
            ]

            # Primary: copy the original video packets without picture filters.
            copy_command = [
                *command_prefix, "-c:v", "copy", *audio_output_args, *output_args,
            ]
            try:
                self._run(copy_command)
            except RuntimeError:
                output.unlink(missing_ok=True)
                # Compatibility fallback re-encodes without crop/scale/FPS filters.
                fallback_command = [
                    *command_prefix,
                    "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                    "-fps_mode", "passthrough", *audio_output_args, *output_args,
                ]
                self._run(fallback_command)

        if not output.is_file() or output.stat().st_size == 0:
            raise RuntimeError("Le montage final a échoué.")
        return output
