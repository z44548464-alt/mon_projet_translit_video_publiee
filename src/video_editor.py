from __future__ import annotations

import subprocess
from pathlib import Path


class VideoEditor:

    def __init__(
        self,
        width: int = 1080,
        height: int = 1920,
        fps: int = 30
    ):
        self.width = width
        self.height = height
        self.fps = fps

    @staticmethod
    def _escape_filter_path(path: Path) -> str:
        value = str(path.resolve())
        value = value.replace("\\", "\\\\")
        value = value.replace(":", "\\:")
        value = value.replace("'", "\\'")
        value = value.replace(",", "\\,")
        value = value.replace("[", "\\[")
        value = value.replace("]", "\\]")
        return value

    def render(
        self,
        video_path: str | Path,
        voice_path: str | Path,
        output_path: str | Path,
        subtitle_path: str | Path | None = None,
        music_path: str | Path | None = None,
        music_volume: float = 0.15
    ) -> Path:

        video = Path(video_path).resolve()
        voice = Path(voice_path).resolve()
        output = Path(output_path).resolve()

        if not video.is_file():
            raise FileNotFoundError(video)

        if not voice.is_file():
            raise FileNotFoundError(voice)

        if not 0 <= music_volume <= 1:
            raise ValueError("music_volume doit être entre 0 et 1.")

        output.parent.mkdir(parents=True, exist_ok=True)

        inputs = [
            "-i", str(video),
            "-i", str(voice)
        ]

        has_music = music_path is not None

        if has_music:
            music = Path(music_path).resolve()

            if not music.is_file():
                raise FileNotFoundError(music)

            inputs.extend(["-stream_loop", "-1", "-i", str(music)])

        video_filter = (
            f"scale={self.width}:{self.height}:"
            "force_original_aspect_ratio=increase,"
            f"crop={self.width}:{self.height},"
            f"fps={self.fps},"
            "setsar=1"
        )

        if subtitle_path is not None:
            subtitles = Path(subtitle_path).resolve()

            if not subtitles.is_file():
                raise FileNotFoundError(subtitles)

            subtitle_filter = self._escape_filter_path(subtitles)

            video_filter += (
                f",subtitles=filename='{subtitle_filter}':"
                "force_style='FontName=DejaVu Sans,"
                "FontSize=18,"
                "PrimaryColour=&H00FFFFFF,"
                "OutlineColour=&H00000000,"
                "BorderStyle=1,"
                "Outline=2,"
                "Shadow=1,"
                "Alignment=2,"
                "MarginV=100'"
            )

        if has_music:
            audio_filter = (
                "[1:a]volume=1.0[voice];"
                f"[2:a]volume={music_volume}[music];"
                "[voice][music]amix=inputs=2:"
                "duration=first:dropout_transition=2[aout]"
            )
        else:
            audio_filter = "[1:a]anull[aout]"

        command = [
            "ffmpeg",
            "-y",
            *inputs,
            "-filter_complex",
            f"[0:v]{video_filter}[vout];{audio_filter}",
            "-map", "[vout]",
            "-map", "[aout]",
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "192k",
            "-ar", "44100",
            "-shortest",
            "-movflags", "+faststart",
            str(output)
        ]

        subprocess.run(command, check=True)

        if not output.is_file() or output.stat().st_size == 0:
            raise RuntimeError("Le montage final a échoué.")

        return output
