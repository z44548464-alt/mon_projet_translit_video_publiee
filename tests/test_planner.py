from datetime import datetime
from zoneinfo import ZoneInfo

from src.planner import is_allowed_now


def test_inside_schedule():
    now = datetime(
        2026, 12, 7, 12, 0,
        tzinfo=ZoneInfo("Africa/Casablanca"),
    )

    assert is_allowed_now(now) is True


def test_outside_schedule():
    now = datetime(
        2026, 12, 7, 23, 30,
        tzinfo=ZoneInfo("Africa/Casablanca"),
    )

    assert is_allowed_now(now) is False
