from __future__ import annotations

import json
import os
import subprocess
import tempfile

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent


class VoiceGenerator:

    def __init__(
        self,
        language: str,
        python_executable: str | None = None
    ):
        if language not in {"en", "fr", "es", "ar"}:
            raise ValueError("Langue non supportée.")

        self.language = language

        default_python = ROOT_DIR / ".venv-voice" / "bin" / "python"

        self.python = Path(
            python_executable
            or os.getenv("VOICE_PYTHON", str(default_python))
        )

        self.worker = ROOT_DIR / "src" / "voice_worker.py"

        if not self.python.is_file():
            raise FileNotFoundError(
                f"Python vocal introuvable : {self.python}"
            )

        if not self.worker.is_file():
            raise FileNotFoundError(self.worker)

    def generate(
        self,
        text: str,
        reference_audio: str | Path,
        output_path: str | Path
    ) -> Path:

        reference = Path(reference_audio).resolve()
        output = Path(output_path).resolve()

        if not text.strip():
            raise ValueError("Le texte est vide.")

        if not reference.is_file():
            raise FileNotFoundError(reference)

        output.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "text": text,
            "language": self.language,
            "reference_audio": str(reference),
            "output": str(output)
        }

        with tempfile.TemporaryDirectory(
            prefix="voice_job_"
        ) as temporary_directory:

            job_file = Path(temporary_directory) / "job.json"

            job_file.write_text(
                json.dumps(payload, ensure_ascii=False),
                encoding="utf-8"
            )

            subprocess.run(
                [
                    str(self.python),
                    str(self.worker),
                    "--input",
                    str(job_file)
                ],
                check=True
            )

        if not output.is_file() or output.stat().st_size == 0:
            raise RuntimeError("Échec de génération vocale.")

        return output
