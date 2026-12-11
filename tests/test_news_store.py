"""Unit tesztek: a szimuláció hiányzó hírcache esetén egyértelmű hibával áll
le, és NEM hív hálózatot (news/store.py).
"""

from __future__ import annotations

import json
import socket
from datetime import date

import pytest

from news.store import MissingNewsCacheError, load_week_articles
from news.types import NewsArticle


def test_missing_cache_raises_clear_error_without_network(tmp_path, monkeypatch) -> None:
    """Hiányzó hét esetén `MissingNewsCacheError` dobódik, a hibaüzenet
    tartalmazza a pontos `prepare_news.py` parancsot, és a hívás alatt
    SEMMILYEN hálózati kapcsolat nem próbálódik (könyvtártól függetlenül,
    a socket-szintű `connect()` blokkolásával ellenőrizve)."""

    def _forbidden_connect(*_args, **_kwargs):
        raise AssertionError(
            "load_week_articles() hálózati kapcsolatot próbált nyitni – ez tilos."
        )

    monkeypatch.setattr(socket.socket, "connect", _forbidden_connect)

    articles_dir = tmp_path / "articles"
    articles_dir.mkdir()

    window_start = date(2024, 5, 1)
    window_end = date(2024, 5, 8)

    with pytest.raises(MissingNewsCacheError) as exc_info:
        load_week_articles(window_start, window_end, articles_dir)

    message = str(exc_info.value)
    assert "prepare_news.py" in message
    assert window_start.isoformat() in message
    assert window_end.isoformat() in message
    # A cache-könyvtárban semmi nem keletkezett (nincs "hamis" üres eredmény).
    assert list(articles_dir.iterdir()) == []


def test_existing_cache_loads_without_missing_error(tmp_path, monkeypatch) -> None:
    """Ha a hét cache-fájlja létezik, a betöltés hálózat nélkül sikeres."""

    def _forbidden_connect(*_args, **_kwargs):
        raise AssertionError("A meglévő cache betöltése nem igényelhet hálózatot.")

    monkeypatch.setattr(socket.socket, "connect", _forbidden_connect)

    window_start = date(2024, 5, 1)
    iso_year, iso_week, _ = window_start.isocalendar()
    week_key = f"{iso_year}-W{iso_week:02d}"

    articles_dir = tmp_path / "articles"
    articles_dir.mkdir()
    path = articles_dir / f"{week_key}.jsonl"

    article = NewsArticle(
        rank=1,
        url="https://example.com/a",
        title="Teszt cikk",
        domain="example.com",
        published_date=window_start,
        volume=1.0,
        text_source="live",
        snapshot_timestamp=None,
        full_text="szöveg",
        word_count=1,
    )
    path.write_text(json.dumps(article.to_json_dict(), ensure_ascii=False) + "\n", encoding="utf-8")

    loaded = load_week_articles(window_start, window_start, articles_dir)
    assert len(loaded) == 1
    assert loaded[0].url == "https://example.com/a"


def test_corrupt_line_is_skipped_not_fatal(tmp_path) -> None:
    """Egy sérült JSONL-sor kihagyódik, de a többi cikk betöltődik."""
    window_start = date(2024, 5, 1)
    iso_year, iso_week, _ = window_start.isocalendar()
    week_key = f"{iso_year}-W{iso_week:02d}"

    articles_dir = tmp_path / "articles"
    articles_dir.mkdir()
    path = articles_dir / f"{week_key}.jsonl"

    good_article = NewsArticle(
        rank=1,
        url="https://example.com/good",
        title="Jó cikk",
        domain="example.com",
        published_date=window_start,
        volume=1.0,
        text_source="live",
        snapshot_timestamp=None,
        full_text="szöveg",
        word_count=1,
    )
    with path.open("w", encoding="utf-8") as f:
        f.write("{ez nem érvényes json\n")
        f.write(json.dumps(good_article.to_json_dict(), ensure_ascii=False) + "\n")

    loaded = load_week_articles(window_start, window_start, articles_dir)
    assert len(loaded) == 1
    assert loaded[0].url == "https://example.com/good"
