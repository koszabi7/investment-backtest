"""Integrációs teszt: egyetlen hét végigfuttatása a BigQuery-lekérdezésen,
a letöltésen és a prompt (hírkeret) összeállításán.

Ez a teszt VALÓS BigQuery-hitelesítést igényel (`GCP_PROJECT_ID` a `.env`-ben
+ `gcloud auth application-default login`); ha ez nincs beállítva, a teszt
automatikusan kihagyásra kerül (nem hibázik). Futtatás:

    python -m pytest tests/test_integration_single_week.py -v

vagy közvetlenül a `scripts/prepare_news.py`-vel:

    python scripts/prepare_news.py --start 2024-05-06 --end 2024-05-12
"""

from __future__ import annotations

import os
from datetime import date

import pytest
from dotenv import load_dotenv

load_dotenv()

pytestmark = pytest.mark.skipif(
    not os.getenv("GCP_PROJECT_ID"),
    reason=(
        "GCP_PROJECT_ID nincs beállítva (.env) – a BigQuery-integrációs teszt "
        "kihagyva. Ld. README.md a Google Cloud projekt beállításához."
    ),
)


def test_single_week_bigquery_download_and_prompt_assembly() -> None:
    """Egy valós hét: BigQuery jelöltkiválasztás -> letöltés -> hírkeret-
    elosztás -> promptba illeszthető szöveg, mind sikeres lépésben."""
    import requests
    from google.cloud import bigquery

    from news.bigquery import fetch_candidates_for_week
    from news.budget import allocate_news_budget, render_news_block
    from news.config import load_news_config
    from news.download import _RateLimiter, download_article
    from news.tokenizer import NewsTokenizer

    news_cfg = load_news_config()
    client = bigquery.Client(project=os.getenv("GCP_PROJECT_ID"))

    window_start = date(2024, 5, 6)
    window_end = date(2024, 5, 12)

    candidates = fetch_candidates_for_week(client, news_cfg, window_start, window_end)
    assert isinstance(candidates, list)
    if not candidates:
        pytest.skip(
            "A BigQuery-lekérdezés lefutott, de nem adott jelöltet ebben az "
            "ablakban (pl. üres/szűk témalista); ez önmagában nem hiba."
        )

    session = requests.Session()
    rate_limiter = _RateLimiter()
    articles = []
    for candidate in candidates[: news_cfg.articles_per_week]:
        outcome = download_article(candidate, news_cfg, window_end, session, rate_limiter)
        if outcome.article is not None:
            articles.append(outcome.article)
        if len(articles) >= 3:
            # A teszt futásidejének korlátozása: nem várjuk meg a teljes
            # articles_per_week-et, 3 sikeres cikk elég a lépés igazolásához.
            break

    if not articles:
        pytest.skip(
            "Egyik jelölt letöltése sem sikerült ebben a futásban (site-"
            "specifikus blokkolás/paywall); a BigQuery + letöltési mechanika "
            "önmagában lefutott hiba nélkül."
        )

    tokenizer = NewsTokenizer(
        tokenizer_path=news_cfg.tokenizer_path,
        fallback_tokens_per_word=news_cfg.fallback_tokens_per_word,
    )
    truncated, report = allocate_news_budget(
        articles,
        system_prompt="Teszt system prompt.",
        user_prompt_without_news="Teszt user prompt hír nélkül.",
        tokenizer=tokenizer,
        num_ctx=8192,
        reserved_output_tokens=news_cfg.reserved_output_tokens,
        safety_margin=news_cfg.safety_margin,
    )
    news_block = render_news_block(truncated)

    assert isinstance(news_block, str) and news_block
    assert report.news_budget > 0
    assert len(truncated) <= len(articles)
