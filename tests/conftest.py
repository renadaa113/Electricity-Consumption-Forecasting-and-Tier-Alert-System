import pytest


@pytest.fixture(autouse=True)
def never_touch_the_real_database(monkeypatch):
    """Tests always use their own temporary SQLite file, even if DATABASE_URL is set in the terminal."""
    monkeypatch.delenv("DATABASE_URL", raising=False)
