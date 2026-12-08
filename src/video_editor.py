from __future__ import annotations

import subprocess
from pathlib import Path

from src.video_analyzer import VideoAnalyzer


class VideoEditor:
    """Replace the audio while preserving the original video stream.

    No subtitle filter, crop, scale, zoom, frame-rate conversion or reframing
    is permitted in this editor. The first attempt copies the video stream
    bit-for-bit. A codec/container compatibility fallback may re-encode the
    video, but still applies no geometric or frame-rate filters.
    """

    def __init__(
        self,
        width: int | None = None,
        height: int | None = None,
        fps: int | None = None,
    ):
        # Kept for backwards compatibility; deliberately unused.
        self.width = width
        self.height = height
        self.fps = fps
        self.analyzer = VideoAnalyzer()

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

        metadata = self.analyzer.analyze(video)
        duration = float(metadata["duration_seconds"])
        if duration <= 0:
            raise ValueError("Durée vidéo invalide.")

        sample_rate = metadata.get("audio_sample_rate") or 48000
        channels = metadata.get("audio_channels") or 2

        voice_probe = subprocess.run(
            [
                "ffprobe", "-v", "error", "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1", str(voice),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        voice_duration = float(voice_probe.stdout.strip())
        if abs(voice_duration - duration) > 0.10:
            raise ValueError(
                f"Durée de la voix ({voice_duration:.3f}s) incompatible avec "
                f"la durée vidéo ({duration:.3f}s). Le montage est arrêté "
                "pour éviter de couper la fin du discours."
            )

        output.parent.mkdir(parents=True, exist_ok=True)

        inputs = ["-i", str(video), "-i", str(voice)]
        has_music = music_path is not None
        if has_music:
            music = Path(music_path).resolve()
            if not music.is_file():
                raise FileNotFoundError(music)
            inputs.extend(["-stream_loop", "-1", "-i", str(music)])

        if has_music:
            audio_filter = (
                f"[1:a]aresample={sample_rate},volume=1.0[voice];"
                f"[2:a]aresample={sample_rate},volume={music_volume}[music];"
                "[voice][music]amix=inputs=2:duration=longest:"
                "dropout_transition=2,"
                f"apad=whole_dur={duration:.6f},"
                f"atrim=duration={duration:.6f}[aout]"
            )
        else:
            audio_filter = (
                f"[1:a]aresample={sample_rate},"
                f"apad=whole_dur={duration:.6f},"
                f"atrim=duration={duration:.6f}[aout]"
            )

        command_prefix = [
            "ffmpeg", "-y", "-v", "error",
            *inputs,
            "-filter_complex", audio_filter,
            "-map", "0:v:0",
            "-map", "[aout]",
            "-map_metadata", "0",
            "-map_chapters", "0",
        ]
        audio_output_args = [
            "-c:a", "aac",
            "-b:a", "192k",
            "-ar", str(sample_rate),
            "-ac", str(channels),
        ]
        output_args = [
            "-t", f"{duration:.6f}",
            "-movflags", "+faststart",
            str(output),
        ]

        # Primary path: keep the video stream exactly as it was encoded.
        copy_command = [
            *command_prefix,
            "-c:v", "copy",
            *audio_output_args,
            *output_args,
        ]

        # Ensure no partial output is left behind if the stream-copy mux fails.
        try:
            subprocess.run(copy_command, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError:
            output.unlink(missing_ok=True)
            # Compatibility fallback: re-encode without any picture filters.
            fallback_command = [
                *command_prefix,
                "-c:v", "libx264",
                "-preset", "medium",
                "-crf", "18",
                "-pix_fmt", "yuv420p",
                "-fps_mode", "passthrough",
                *audio_output_args,
                *output_args,
            ]
            subprocess.run(
                fallback_command,
                check=True,
                capture_output=True,
                text=True,
            )

        if not output.is_file() or output.stat().st_size == 0:
            raise RuntimeError("Le montage final a échoué.")
        return output
