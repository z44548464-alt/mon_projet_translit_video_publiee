from __future__ import annotations

from pathlib import Path
from typing import Any


class SubtitleGenerator:

    def __init__(
        self,
        max_chars: int = 65,
        minimum_duration: float = 1.0
    ):
        self.max_chars = max_chars
        self.minimum_duration = minimum_duration

    @staticmethod
    def _timestamp(seconds: float) -> str:
        milliseconds = round(max(0, seconds) * 1000)

        hours = milliseconds // 3_600_000
        milliseconds %= 3_600_000

        minutes = milliseconds // 60_000
        milliseconds %= 60_000

        seconds = milliseconds // 1000
        milliseconds %= 1000

        return (
            f"{hours:02}:"
            f"{minutes:02}:"
            f"{seconds:02},"
            f"{milliseconds:03}"
        )

    def _split_text(self, text: str) -> list[str]:
        words = text.split()
        lines = []
        current = ""

        for word in words:
            candidate = f"{current} {word}".strip()

            if len(candidate) > self.max_chars and current:
                lines.append(current)
                current = word
            else:
                current = candidate

        if current:
            lines.append(current)

        return lines

    def generate(
        self,
        transcription: dict[str, Any],
        output_path: str | Path
    ) -> Path:

        segments = transcription.get("segments", [])
        entries = []

        for segment in segments:
            text = str(segment.get("text", "")).strip()

            if not text:
                continue

            start = float(segment["start"])
            end = float(segment["end"])

            if end <= start:
                raise ValueError("Timestamp de sous-titre invalide.")

            lines = self._split_text(text)

            # Répartit les timestamps entre les lignes.
            duration = max(
                end - start,
                self.minimum_duration
            )

            for index, line in enumerate(lines):
                line_start = start + duration * index / len(lines)
                line_end = start + duration * (index + 1) / len(lines)

                entries.append({
                    "start": line_start,
                    "end": line_end,
                    "text": line
                })

        output = []

        for index, entry in enumerate(entries, start=1):
            output.extend([
                str(index),
                (
                    f"{self._timestamp(entry['start'])} --> "
                    f"{self._timestamp(entry['end'])}"
                ),
                entry["text"],
                ""
            ])

        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)

        destination.write_text(
            "\n".join(output),
            encoding="utf-8-sig"
        )

        return destination
