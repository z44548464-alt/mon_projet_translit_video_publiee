import json

from src.history import VideoHistory


def test_new_history(tmp_path):
    history = VideoHistory(tmp_path / "history.json")

    history.add({
        "video_id": "abc123",
        "title": "Test video",
    })

    assert history.contains("abc123")
    assert len(history.processed_ids()) == 1


def test_existing_history_is_preserved(tmp_path):
    path = tmp_path / "history.json"

    original = [
        {"video_id": "old123", "title": "Ancienne vidéo"}
    ]

    path.write_text(
        json.dumps(original, ensure_ascii=False),
        encoding="utf-8",
    )

    history = VideoHistory(path)
    history.add({
        "video_id": "new123",
        "title": "Nouvelle vidéo",
    })

    data = json.loads(path.read_text(encoding="utf-8"))

    assert len(data) == 2
    assert data[0]["video_id"] == "old123"
    assert data[1]["video_id"] == "new123"


def test_duplicate_is_not_added(tmp_path):
    history = VideoHistory(tmp_path / "history.json")

    record = {"video_id": "abc123", "title": "Test"}

    history.add(record)
    history.add(record)

    assert len(history.processed_ids()) == 1


def test_dictionary_history_is_preserved(tmp_path):
    path = tmp_path / "history.json"

    original = {
        "metadata": {"version": 1},
        "videos": [{"video_id": "old123"}],
    }

    path.write_text(json.dumps(original), encoding="utf-8")

    history = VideoHistory(path)
    history.add({"video_id": "new123"})

    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["metadata"]["version"] == 1
    assert len(data["videos"]) == 2
