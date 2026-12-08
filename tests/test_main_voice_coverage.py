import json
import math
import os
import struct
import sys
import wave
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys

import pytest

# Cloudinary is required for production uploads but this test targets only the
# local TTS manifest validator; provide import-only stubs when the SDK is absent.
if "cloudinary" not in sys.modules:
    cloudinary = ModuleType("cloudinary")
    cloudinary.config = lambda **kwargs: None
    cloudinary_api = ModuleType("cloudinary.api")
    cloudinary_uploader = ModuleType("cloudinary.uploader")
    cloudinary.api = cloudinary_api
    cloudinary.uploader = cloudinary_uploader
    sys.modules["cloudinary"] = cloudinary
    sys.modules["cloudinary.api"] = cloudinary_api
    sys.modules["cloudinary.uploader"] = cloudinary_uploader

import src.main as main_module


def _write_tone(path: Path, duration: float, sample_rate: int = 24000):
    count = round(duration * sample_rate)
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate)
        frames = bytearray()
        for index in range(count):
            sample = int(7000 * math.sin(2 * math.pi * 220 * index / sample_rate))
            frames.extend(struct.pack("<h", sample))
        writer.writeframes(frames)


def _install_fake_worker(monkeypatch, mode="ok"):
    def fake_run(command, check=True):
        request_path = Path(command[-1])
        request = json.loads(request_path.read_text(encoding="utf-8"))
        output_path = Path(request["output"])
        timings_path = Path(request["timings"])
        segment_dir = Path(request["segments_output_dir"])
        output_path.parent.mkdir(parents=True, exist_ok=True)
        segment_dir.mkdir(parents=True, exist_ok=True)
        _write_tone(output_path, float(request["duration"]))
        rows = []
        for index, segment in enumerate(request["segments"], start=1):
            clip_path = segment_dir / f"segment-{index:06d}.wav"
            _write_tone(clip_path, 0.8)
            ids = list(segment["source_segment_ids"])
            if mode == "wrong_source" and index == 2:
                ids = ["whisper-unexpected"]
            rows.append({
                "segment_id": segment["segment_id"],
                "start": 0.0 if index == 1 else 2.0,
                "end": 0.8 if index == 1 else 2.8,
                "slot_end": 2.0 if index == 1 else 4.0,
                "text": segment["text"],
                "source_segment_ids": ids,
                "source_segment_count": len(ids),
                "audio_file": str(clip_path),
            })
            if mode == "missing_clip" and index == 2:
                clip_path.unlink()
        timings_path.write_text(json.dumps(rows), encoding="utf-8")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(main_module, "subprocess", SimpleNamespace(run=fake_run))


def _translated():
    return {
        "segments": [
            {
                "segment_id": "translation-000001", "start": 0.0, "end": 1.0,
                "text": "Première phrase.", "source_segment_ids": ["whisper-000001"],
            },
            {
                "segment_id": "translation-000002", "start": 2.0, "end": 3.0,
                "text": "Deuxième phrase.", "source_segment_ids": ["whisper-000002"],
            },
        ]
    }


def test_main_voice_generation_checks_every_clip_and_source_id(monkeypatch, tmp_path):
    monkeypatch.setenv("VOICE_PYTHON", sys.executable)
    _install_fake_worker(monkeypatch)
    reference = tmp_path / "reference.wav"
    _write_tone(reference, 1.0)

    timings = main_module.generate_synchronized_voice(
        tmp_path, _translated(), 4.0, reference, tmp_path / "timeline.wav"
    )
    assert len(timings) == 2
    assert all(Path(item["audio_file"]).is_file() for item in timings)
    assert [source for item in timings for source in item["source_segment_ids"]] == [
        "whisper-000001", "whisper-000002"
    ]


@pytest.mark.parametrize("mode,match", [
    ("missing_clip", "Fichier audio individuel manquant"),
    ("wrong_source", "Traçabilité Whisper perdue"),
])
def test_main_stops_on_missing_clip_or_lost_whisper_mapping(monkeypatch, tmp_path, mode, match):
    monkeypatch.setenv("VOICE_PYTHON", sys.executable)
    _install_fake_worker(monkeypatch, mode)
    reference = tmp_path / "reference.wav"
    _write_tone(reference, 1.0)

    with pytest.raises(RuntimeError, match=match):
        main_module.generate_synchronized_voice(
            tmp_path, _translated(), 4.0, reference, tmp_path / "timeline.wav"
        )
