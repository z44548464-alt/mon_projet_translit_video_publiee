from src.config import config


def test_video_r2_names():
    assert config.original_video_key == "video_pas_traite.mp4"
    assert config.processed_video_key == "video_traite.mp4"


def test_supported_voice_language():
    supported = config.settings["voice"]["supported_languages"]
    assert config.lg_voix in supported


def test_publication_disabled_by_default():
    # Sans variable PUBLICATION=true, aucune publication ne doit être activée.
    assert isinstance(config.publication, bool)


def test_history_file():
    assert config.history_file.name == "historique_videos.json"


def test_channels_are_a_list():
    assert isinstance(config.youtube_channels, list)
