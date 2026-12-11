"""Cikkszöveg-letöltés Wayback Machine-pillanatképből vagy élő oldalról.

A Wayback-pillanatkép elsőbbsége (a `text_source_order` alapértelmezése)
azért fontos, mert az a döntési időpontnál nem későbbi, ahhoz legközelebbi
mentést adja: így a cikk pontosan az akkori (a döntés pillanatában
elérhető) változatában kerül a promptba, nem egy utólag módosított/frissített
verzióban. Ez a look-ahead bias elleni védelem egyik eleme (ld.
`project_context.md`).

A modul szekvenciális/alacsony párhuzamosságú, szolgáltatónkénti minimális
szünettel és 429/5xx esetén exponenciális visszalépéssel (a `Retry-After`
fejléc figyelembevételével) dolgozik, hogy elkerülje az archive.org és a
hírportálok rate limitjét.
"""

from __future__ import annotations

import logging
import random
import threading
import time
from dataclasses import dataclass
from datetime import date, datetime
from urllib.parse import urlparse

import requests
import trafilatura

from news.config import NewsConfig
from news.types import NewsArticle, NewsCandidate

logger = logging.getLogger(__name__)

_WAYBACK_CDX_URL: str = "http://web.archive.org/cdx/search/cdx"
_WAYBACK_SNAPSHOT_URL_TEMPLATE: str = "https://web.archive.org/web/{timestamp}/{url}"

# Szövegek, amelyek jelenléte fizetős fal / cookie-oldal / hibaoldal gyanúját
# jelzi. Heurisztika, nem tökéletes, de a nyilvánvaló eseteket kiszűri.
_BLOCKED_PAGE_MARKERS: tuple[str, ...] = (
    "enable javascript",
    "subscribe to continue reading",
    "subscribe to read",
    "you have reached your article limit",
    "please verify you are a human",
    "checking your browser",
    "just a moment",
    "cookie consent",
    "access denied",
    "403 forbidden",
    "404 not found",
    "page not found",
)


class _RateLimiter:
    """Szálbiztos, kulcsonkénti (domain/szolgáltatás) minimális várakozás."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._last_request_at: dict[str, float] = {}

    def wait(self, key: str, min_interval_s: float) -> None:
        with self._lock:
            last = self._last_request_at.get(key, 0.0)
            now = time.monotonic()
            remaining = min_interval_s - (now - last)
            if remaining > 0.0:
                time.sleep(remaining)
            self._last_request_at[key] = time.monotonic()


@dataclass(slots=True)
class DownloadOutcome:
    """Egy letöltési kísérlet eredménye (napló/összefoglaló célra).

    Attributes:
        candidate: A megkísérelt jelölt.
        article: A sikeresen letöltött és kinyert cikk, vagy `None`.
        failure_reason: A sikertelenség rövid oka (`None`, ha sikeres).
    """

    candidate: NewsCandidate
    article: NewsArticle | None
    failure_reason: str | None


def _domain_of(url: str) -> str:
    return urlparse(url).netloc.removeprefix("www.")


def _looks_blocked_or_error(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in _BLOCKED_PAGE_MARKERS)


def _fetch_with_retry(
    session: requests.Session,
    url: str,
    *,
    timeout_s: float,
    max_retries: int,
    user_agent: str,
) -> requests.Response | None:
    """HTTP GET, 429/5xx esetén exponenciális visszalépéssel (véletlen eltolással).

    A `Retry-After` fejlécet figyelembe veszi, ha jelen van.

    Returns:
        A válasz, vagy `None`, ha minden próbálkozás sikertelen volt.
    """
    headers = {"User-Agent": user_agent}
    for attempt in range(max_retries + 1):
        try:
            response = session.get(url, timeout=timeout_s, headers=headers)
        except requests.RequestException as exc:
            logger.warning(
                "Letöltési hiba (%d/%d. próbálkozás, %s): %s",
                attempt + 1,
                max_retries + 1,
                url,
                exc,
            )
            response = None

        if response is not None:
            if response.status_code < 400:
                return response
            if response.status_code not in (429, 500, 502, 503, 504):
                logger.warning("Végleges hiba (%s, %d), nincs újrapróbálkozás.", url, response.status_code)
                return response

        if attempt >= max_retries:
            break

        retry_after = None
        if response is not None:
            retry_after = response.headers.get("Retry-After")
        if retry_after is not None:
            try:
                backoff = float(retry_after)
            except ValueError:
                backoff = 2.0**attempt
        else:
            backoff = 2.0**attempt
        backoff += random.uniform(0.0, 1.0)  # véletlen eltolás (jitter)

        status = response.status_code if response is not None else "kapcsolati hiba"
        logger.warning(
            "Újrapróbálkozás %.1f mp múlva (%d/%d, státusz: %s, %s).",
            backoff,
            attempt + 1,
            max_retries + 1,
            status,
            url,
        )
        time.sleep(backoff)

    return None


def find_wayback_snapshot(
    session: requests.Session,
    url: str,
    not_later_than: date,
    *,
    timeout_s: float,
    max_retries: int,
    user_agent: str,
) -> tuple[str, str] | None:
    """Megkeresi a `not_later_than` dátumnál nem későbbi, ahhoz legközelebbi
    Wayback-pillanatképet a CDX Server API-n keresztül.

    A CDX `to=` paramétere biztosítja, hogy a visszaadott pillanatképek
    dátuma sosem későbbi a megadottnál (ez a look-ahead bias elleni védelem
    lényege); a `limit=-1` a legutolsó (azaz a hozzá legközelebbi) ilyen
    pillanatképet adja.

    Args:
        session: `requests.Session`.
        url: A keresett cikk URL-je.
        not_later_than: A döntési nap (a snapshot ennél nem lehet későbbi).
        timeout_s: Kérésenkénti időtúllépés.
        max_retries: Maximális újrapróbálkozás.
        user_agent: A kérésekhez használt User-Agent.

    Returns:
        A (pillanatkép URL-je, időbélyeg "YYYYMMDDhhmmss") páros, vagy
        `None`, ha nincs megfelelő pillanatkép.
    """
    params = {
        "url": url,
        "output": "json",
        "to": not_later_than.strftime("%Y%m%d"),
        "filter": "statuscode:200",
        "limit": "-1",
    }
    query_url = _WAYBACK_CDX_URL + "?" + "&".join(f"{k}={v}" for k, v in params.items())
    response = _fetch_with_retry(
        session, query_url, timeout_s=timeout_s, max_retries=max_retries, user_agent=user_agent
    )
    if response is None or response.status_code >= 400:
        return None

    try:
        rows = response.json()
    except ValueError:
        return None
    if len(rows) < 2:  # az első sor a fejléc (oszlopnevek)
        return None

    header = rows[0]
    timestamp_idx = header.index("timestamp")
    last_row = rows[-1]
    timestamp = last_row[timestamp_idx]
    snapshot_url = _WAYBACK_SNAPSHOT_URL_TEMPLATE.format(timestamp=timestamp, url=url)
    return snapshot_url, timestamp


def _extract_text(html: str) -> str | None:
    """Trafilaturával kinyeri a fő szöveget; `None`, ha nem sikerült."""
    return trafilatura.extract(
        html,
        include_comments=False,
        include_tables=False,
        favor_precision=True,
    )


def download_article(
    candidate: NewsCandidate,
    news_config: NewsConfig,
    decision_date: date,
    session: requests.Session,
    rate_limiter: _RateLimiter,
) -> DownloadOutcome:
    """Megkísérli letölteni és kinyerni egy jelölt cikk szövegét.

    A `news_config.text_source_order` sorrendjében próbálkozik (alapesetben
    Wayback, majd élő oldal); a `wayback_min_interval_s`/`domain_min_interval_s`
    szerint korlátozza a kérések gyakoriságát.

    Args:
        candidate: A letöltendő jelölt.
        news_config: A hírbeszerzési konfiguráció.
        decision_date: A döntési nap (a Wayback-pillanatkép ennél nem
            lehet későbbi).
        session: `requests.Session` (kapcsolat-újrahasználáshoz).
        rate_limiter: A hívások közötti szüneteket kezelő, szálbiztos objektum.

    Returns:
        A letöltés kimenete (`DownloadOutcome`); `article` csak sikeres
        letöltés/kinyerés esetén nem `None`.
    """
    domain = _domain_of(candidate.url)

    for source in news_config.text_source_order:
        if source == "wayback":
            rate_limiter.wait("wayback", news_config.wayback_min_interval_s)
            snapshot = find_wayback_snapshot(
                session,
                candidate.url,
                decision_date,
                timeout_s=news_config.request_timeout_s,
                max_retries=news_config.max_retries,
                user_agent=news_config.user_agent,
            )
            if snapshot is None:
                logger.debug("Nincs Wayback-pillanatkép: %s", candidate.url)
                continue
            snapshot_url, timestamp = snapshot

            rate_limiter.wait("wayback", news_config.wayback_min_interval_s)
            response = _fetch_with_retry(
                session,
                snapshot_url,
                timeout_s=news_config.request_timeout_s,
                max_retries=news_config.max_retries,
                user_agent=news_config.user_agent,
            )
            if response is None or response.status_code >= 400:
                continue

            text = _extract_text(response.text)
            if text is None or _looks_blocked_or_error(text):
                continue
            word_count = len(text.split())
            if word_count < news_config.min_article_words:
                continue

            return DownloadOutcome(
                candidate=candidate,
                article=NewsArticle(
                    rank=candidate.rank,
                    url=candidate.url,
                    title=candidate.title,
                    domain=candidate.domain,
                    published_date=candidate.published_date,
                    volume=candidate.volume,
                    text_source="wayback",
                    snapshot_timestamp=timestamp,
                    full_text=text,
                    word_count=word_count,
                ),
                failure_reason=None,
            )

        elif source == "live":
            rate_limiter.wait(domain, news_config.domain_min_interval_s)
            response = _fetch_with_retry(
                session,
                candidate.url,
                timeout_s=news_config.request_timeout_s,
                max_retries=news_config.max_retries,
                user_agent=news_config.user_agent,
            )
            if response is None or response.status_code >= 400:
                continue

            text = _extract_text(response.text)
            if text is None or _looks_blocked_or_error(text):
                continue
            word_count = len(text.split())
            if word_count < news_config.min_article_words:
                continue

            return DownloadOutcome(
                candidate=candidate,
                article=NewsArticle(
                    rank=candidate.rank,
                    url=candidate.url,
                    title=candidate.title,
                    domain=candidate.domain,
                    published_date=candidate.published_date,
                    volume=candidate.volume,
                    text_source="live",
                    snapshot_timestamp=None,
                    full_text=text,
                    word_count=word_count,
                ),
                failure_reason=None,
            )

    return DownloadOutcome(
        candidate=candidate,
        article=None,
        failure_reason="Nem sikerült elérhető, elég hosszú szöveget kinyerni semelyik forrásból.",
    )


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO)
    cfg = NewsConfig()
    test_candidate = NewsCandidate(
        rank=1,
        url="https://www.bbc.com/news",
        title="BBC News teszt",
        domain="bbc.com",
        published_date=date.today(),
        volume=1.0,
    )
    with requests.Session() as test_session:
        outcome = download_article(test_candidate, cfg, date.today(), test_session, _RateLimiter())
    if outcome.article is not None:
        print(f"OK: {outcome.article.word_count} szó, forrás={outcome.article.text_source}")
    else:
        print(f"Sikertelen: {outcome.failure_reason}")
        sys.exit(1)
