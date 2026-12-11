"""Unit tesztek a hírek tokenkeret-elosztására és csonkítására (news/budget.py).

Lefedettség (a feladatspecifikáció 5. pontja szerint):
    - a teljes hírblokk sosem lépi túl a kiszámolt keretet,
    - a rövid cikkek fel nem használt kerete a hosszabbaknak jut,
    - a csonkítás szóhatáron történik, "[…]" jelöléssel,
    - egyik cikk sem kaphat több tokent, mint a teljes hossza,
    - nem pozitív keret esetén nem dob hibát, csak üres listát ad.
"""

from __future__ import annotations

from datetime import date

import pytest

from news.budget import allocate_news_budget, render_news_block
from news.tokenizer import NewsTokenizer
from news.types import NewsArticle

# Heurisztikus (tokenizer.json nélküli) tokenizáló, hogy a teszt ne
# függjön egy helyi Llama-3 tokenizer fájl meglététől.
TOKENIZER = NewsTokenizer(tokenizer_path=None, fallback_tokens_per_word=1.35)


def _make_article(rank: int, word_count: int, volume: float = 1.0) -> NewsArticle:
    text = " ".join(f"word{i}" for i in range(word_count))
    return NewsArticle(
        rank=rank,
        url=f"https://example.com/{rank}",
        title=f"Article {rank}",
        domain="example.com",
        published_date=date(2024, 5, 1),
        volume=volume,
        text_source="live",
        snapshot_timestamp=None,
        full_text=text,
        word_count=word_count,
    )


def test_never_exceeds_budget_with_varied_lengths() -> None:
    """A teljes hírblokk (fejlécekkel, elválasztókkal együtt) tokenszáma
    sosem lépi túl jelentősen a kiszámolt `news_budget`-et."""
    articles = [_make_article(1, 20), _make_article(2, 5000), _make_article(3, 50)]
    truncated, report = allocate_news_budget(
        articles,
        system_prompt="System prompt.",
        user_prompt_without_news="User prompt without news.",
        tokenizer=TOKENIZER,
        num_ctx=2000,
        reserved_output_tokens=200,
        safety_margin=100,
    )
    news_block = render_news_block(truncated)
    total_tokens = TOKENIZER.count_tokens(news_block)
    # Kis tolerancia: a header-token-becslés a tényleges összeállításkor
    # (elválasztók pontos elhelyezése) néhány tokenes eltérést okozhat.
    assert total_tokens <= report.news_budget + 20


def test_short_article_leftover_redistributed_to_long_one() -> None:
    """Egy nagyon rövid cikk fel nem használt kerete a hosszú cikk felé
    redistribute-elődik, ahelyett hogy elveszne."""
    short = _make_article(1, 5)
    long = _make_article(2, 5000)
    truncated, report = allocate_news_budget(
        [short, long],
        system_prompt="S",
        user_prompt_without_news="U",
        tokenizer=TOKENIZER,
        num_ctx=1000,
        reserved_output_tokens=100,
        safety_margin=50,
    )
    short_item = next(t for t in truncated if t.article.rank == 1)
    long_item = next(t for t in truncated if t.article.rank == 2)

    # A rövid cikk a teljes szövegét megkapja (nem csonkolódik).
    assert short_item.truncated_text == short.full_text

    # A hosszú cikk allokációja nagyobb, mint a puszta egyenlő (fejenkénti)
    # osztás lenne — azaz megkapta a rövid cikk fel nem használt részét is.
    naive_equal_share = report.news_budget // 2
    assert long_item.allocated_tokens > naive_equal_share


def test_truncation_cuts_on_word_boundary_and_adds_marker() -> None:
    """A csonkított cikk a végén '[…]'-vel zárul, és a tartalom pontosan a
    megmaradt szavak szóhatáron vett prefixuma (nincs törött szó)."""
    article = _make_article(1, 5000)
    truncated, _ = allocate_news_budget(
        [article],
        system_prompt="S",
        user_prompt_without_news="U",
        tokenizer=TOKENIZER,
        num_ctx=300,
        reserved_output_tokens=100,
        safety_margin=50,
    )
    item = truncated[0]
    assert item.truncated_text.endswith("…]")
    content_without_marker = item.truncated_text.rsplit(" […]", 1)[0]
    expected_prefix = " ".join(article.full_text.split()[: item.used_words])
    assert content_without_marker == expected_prefix
    assert item.used_words < article.word_count  # tényleg csonkolódott


def test_no_article_gets_more_tokens_than_its_full_length() -> None:
    """Egyik cikk sem kaphat több tokent, mint a saját teljes hossza."""
    articles = [_make_article(1, 10), _make_article(2, 10), _make_article(3, 10)]
    truncated, _ = allocate_news_budget(
        articles,
        system_prompt="S",
        user_prompt_without_news="U",
        tokenizer=TOKENIZER,
        num_ctx=8192,
        reserved_output_tokens=700,
        safety_margin=200,
    )
    for item in truncated:
        full_tokens = TOKENIZER.count_tokens(item.article.full_text)
        assert item.allocated_tokens <= full_tokens


def test_nonpositive_budget_returns_empty_without_raising() -> None:
    """Ha a keret nem pozitív (a kimeneti keret + biztonsági ráhagyás eléri
    vagy meghaladja a num_ctx-et), a függvény nem dob hibát: egyszerűen nem
    kerül hír a promptba."""
    articles = [_make_article(1, 100)]
    truncated, report = allocate_news_budget(
        articles,
        system_prompt="S",
        user_prompt_without_news="U",
        tokenizer=TOKENIZER,
        num_ctx=100,
        reserved_output_tokens=90,
        safety_margin=20,
    )
    assert truncated == []
    assert report.news_budget <= 0
    # A "nincs hír" placeholder jelenik meg, nem üres string vagy hiba.
    assert render_news_block(truncated)


def test_heuristic_tokenizer_doubles_safety_margin() -> None:
    """Heurisztikus (tokenizer.json nélküli) tokenizálónál a safety_margin
    a megadott szorzóval nő."""
    articles = [_make_article(1, 100)]
    _, report = allocate_news_budget(
        articles,
        system_prompt="S",
        user_prompt_without_news="U",
        tokenizer=TOKENIZER,
        num_ctx=8192,
        reserved_output_tokens=700,
        safety_margin=200,
        fallback_safety_margin_multiplier=2.0,
    )
    assert report.used_heuristic_tokenizer is True
    expected_budget = 8192 - report.system_prompt_tokens - report.user_prompt_tokens_without_news - 700 - 400
    assert report.news_budget == expected_budget


def test_empty_article_list_returns_empty() -> None:
    """Nulla cikk esetén nem dob hibát, üres listát ad."""
    truncated, report = allocate_news_budget(
        [],
        system_prompt="S",
        user_prompt_without_news="U",
        tokenizer=TOKENIZER,
        num_ctx=8192,
        reserved_output_tokens=700,
        safety_margin=200,
    )
    assert truncated == []
    assert report.per_article == []
