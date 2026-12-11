#!/usr/bin/env python3
"""Hírbeszerzési előkészítő script: BigQuery jelöltkiválasztás + letöltés.

Ez egy KÜLÖN, előre lefuttatandó adat-előkészítő lépés. A szimuláció
(`main.py`) futása közben SEMMILYEN külső hírforrást nem hív, csak ennek a
scriptnek a kimenetét (a lokális `data/news/` cache-t) olvassa (ld.
`news/store.py`). Ha egy hét hiányzik a cache-ből, a szimuláció egyértelmű
hibaüzenettel áll le, amely megmondja, ezzel a scripttel melyik hetet kell
előbb lefuttatni.

Használat:
    python scripts/prepare_news.py --start 2024-05-06 --end 2024-05-12
    python scripts/prepare_news.py --start 2024-05-01 --end 2026-09-01 --yes
    python scripts/prepare_news.py --start 2024-05-06 --end 2024-05-12 --force

Előfeltétel: Google Cloud projekt + BigQuery API engedélyezve, Application
Default Credentials beállítva (`gcloud auth application-default login`), és
a `GCP_PROJECT_ID` környezeti változó a `.env`-ben. Ld. README.md.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import requests
from dotenv import load_dotenv

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from news.bigquery import (  # noqa: E402
    QueryTooExpensiveError,
    build_candidate_query,
    estimate_query_bytes,
    fetch_candidates_for_week,
)
from news.config import NewsConfig, load_news_config  # noqa: E402
from news.download import _RateLimiter, download_article  # noqa: E402
from news.types import NewsArticle, NewsCandidate  # noqa: E402

logger = logging.getLogger(__name__)


def iso_weeks_between(start: date, end: date) -> list[tuple[date, date, str]]:
    """A [start, end] tartományt lefedő ISO-hetek (hétfő, vasárnap, kulcs) listája.

    A kulcs ugyanazzal a logikával készül, mint amit a szimuláció futása
    közben a `news_store.iso_week_for_window` használ (a hét hétfőjéből),
    hogy az írás és az olvasás mindig egyezzen.
    """
    current = start - timedelta(days=start.weekday())  # a start hetének hétfője
    weeks: list[tuple[date, date, str]] = []
    while current <= end:
        week_end = current + timedelta(days=6)
        iso_year, iso_week, _ = current.isocalendar()
        key = f"{iso_year}-W{iso_week:02d}"
        weeks.append((current, week_end, key))
        current += timedelta(days=7)
    return weeks


@dataclass
class WeekSummary:
    """Egy hét feldolgozásának összefoglalója (a végső riporthoz)."""

    key: str
    candidates_found: int = 0
    articles_downloaded: int = 0
    wayback_count: int = 0
    live_count: int = 0
    failures: dict[str, int] = field(default_factory=dict)
    incomplete: bool = False


def _get_bigquery_client(news_config: NewsConfig):
    """Létrehozza a BigQuery klienst Application Default Credentials-szel."""
    from google.cloud import bigquery

    project_id = os.getenv("GCP_PROJECT_ID")
    if not project_id:
        raise RuntimeError(
            "A GCP_PROJECT_ID környezeti változó nincs beállítva (.env). "
            "Ld. README.md a Google Cloud projekt beállításához."
        )
    return bigquery.Client(project=project_id, location=news_config.bigquery_location)


def _load_existing_candidates(path: Path) -> list[NewsCandidate] | None:
    """Beolvassa a korábban mentett jelölt-parquetet, ha létezik."""
    if not path.exists():
        return None
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    rows = table.to_pylist()
    return [
        NewsCandidate(
            rank=row["rank"],
            url=row["url"],
            title=row["title"],
            domain=row["domain"],
            published_date=date.fromisoformat(row["published_date"]),
            volume=row["volume"],
            # A régebbi (a market_theme_prefixes bevezetése előtti) parquet-
            # fájlokban ez az oszlop hiányozhat; ilyenkor False az alapértelmezés.
            is_market_related=bool(row.get("is_market_related", False)),
        )
        for row in rows
    ]


def _save_candidates(path: Path, candidates: list[NewsCandidate]) -> None:
    """Elmenti a jelölteket parquet formátumban."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "rank": [c.rank for c in candidates],
            "url": [c.url for c in candidates],
            "title": [c.title for c in candidates],
            "domain": [c.domain for c in candidates],
            "published_date": [c.published_date.isoformat() for c in candidates],
            "volume": [c.volume for c in candidates],
            "is_market_related": [c.is_market_related for c in candidates],
        }
    )
    pq.write_table(table, path)


def _load_existing_articles(path: Path) -> dict[str, NewsArticle]:
    """URL -> `NewsArticle` a már sikeresen letöltöttekhez (folytatáshoz)."""
    articles: dict[str, NewsArticle] = {}
    if not path.exists():
        return articles
    with path.open("r", encoding="utf-8") as articles_file:
        for line in articles_file:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            if data.get("_failed"):
                continue
            articles[data["url"]] = NewsArticle.from_json_dict(data)
    return articles


def _load_failed_urls(path: Path) -> set[str]:
    """A korábban véglegesen sikertelennek jelölt URL-ek (nem próbáljuk újra)."""
    failed: set[str] = set()
    if not path.exists():
        return failed
    with path.open("r", encoding="utf-8") as articles_file:
        for line in articles_file:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            if data.get("_failed"):
                failed.add(data["url"])
    return failed


def _append_jsonl(path: Path, record: dict) -> None:
    """Egy rekordot azonnal a JSONL fájl végéhez fűz (folytathatóság)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as articles_file:
        articles_file.write(json.dumps(record, ensure_ascii=False) + "\n")


def process_week(
    week_start: date,
    week_end: date,
    week_key: str,
    news_config: NewsConfig,
    bq_client: object,
    session: requests.Session,
    rate_limiter: _RateLimiter,
    force: bool,
) -> WeekSummary:
    """Feldolgoz egy ISO-hetet: jelöltkiválasztás (BigQuery) + letöltés.

    Folytatható: ha a cikk-JSONL már létezik, a benne lévő sikeres/hibás
    URL-eket kihagyja, és csak a hiányzókat próbálja (kivéve `--force`).

    Args:
        week_start: A hét hétfője.
        week_end: A hét vasárnapja.
        week_key: Az ISO-hét kulcsa (pl. "2024-W19").
        news_config: A hírbeszerzési konfiguráció.
        bq_client: `google.cloud.bigquery.Client`.
        session: `requests.Session` a letöltésekhez.
        rate_limiter: Szálbiztos, szolgáltatónkénti rátakorlátozó.
        force: Ha igaz, a meglévő cache-t felülírja/újralekérdezi.

    Returns:
        A hét feldolgozásának összefoglalója.
    """
    summary = WeekSummary(key=week_key)
    candidates_path = news_config.candidates_dir / f"{week_key}.parquet"
    articles_path = news_config.articles_dir / f"{week_key}.jsonl"

    if articles_path.exists() and not force:
        logger.info("[%s] A cikk-cache már létezik, kihagyva (--force híján).", week_key)
        existing = _load_existing_articles(articles_path)
        summary.articles_downloaded = len(existing)
        summary.wayback_count = sum(1 for a in existing.values() if a.text_source == "wayback")
        summary.live_count = sum(1 for a in existing.values() if a.text_source == "live")
        summary.incomplete = summary.articles_downloaded < news_config.articles_per_week
        return summary

    # 1) Jelöltek: meglévő cache-ből, vagy BigQuery-ből.
    candidates = None if force else _load_existing_candidates(candidates_path)
    if candidates is None:
        candidates = fetch_candidates_for_week(bq_client, news_config, week_start, week_end)
        _save_candidates(candidates_path, candidates)
        logger.info("[%s] %d jelölt lekérve és mentve.", week_key, len(candidates))
    else:
        logger.info("[%s] %d jelölt betöltve a cache-ből.", week_key, len(candidates))
    summary.candidates_found = len(candidates)

    # 2) Letöltés a rangsor sorrendjében, amíg articles_per_week sikeres nem lesz.
    successes = _load_existing_articles(articles_path)
    already_failed = _load_failed_urls(articles_path)

    for candidate in candidates:
        if len(successes) >= news_config.articles_per_week:
            break
        if candidate.url in successes or candidate.url in already_failed:
            continue

        outcome = download_article(candidate, news_config, week_end, session, rate_limiter)
        if outcome.article is not None:
            successes[candidate.url] = outcome.article
            _append_jsonl(articles_path, outcome.article.to_json_dict())
            if outcome.article.text_source == "wayback":
                summary.wayback_count += 1
            else:
                summary.live_count += 1
            logger.info(
                "[%s] [%d/%d] OK (%s, %d szó): %s",
                week_key,
                len(successes),
                news_config.articles_per_week,
                outcome.article.text_source,
                outcome.article.word_count,
                candidate.url,
            )
        else:
            reason = outcome.failure_reason or "ismeretlen hiba"
            summary.failures[reason] = summary.failures.get(reason, 0) + 1
            _append_jsonl(articles_path, {"url": candidate.url, "_failed": True, "reason": reason})
            logger.debug("[%s] Sikertelen (%s): %s", week_key, reason, candidate.url)

    # A cache-fájl létezése jelzi, hogy a hetet feldolgoztuk – akkor is, ha
    # nulla cikk volt (pl. a GDELT-ben hiányzó időszak). Üres fájl esetén a
    # szimuláció "nincs hír" hétként kezeli (ld. main.py).
    articles_path.touch(exist_ok=True)

    summary.articles_downloaded = len(successes)
    if summary.articles_downloaded < news_config.articles_per_week:
        summary.incomplete = True
        logger.warning(
            "[%s] Csak %d/%d cikk sikerült (a jelöltlista kimerült); a hét a "
            "meglévő cikkekkel kerül mentésre.",
            week_key,
            summary.articles_downloaded,
            news_config.articles_per_week,
        )

    return summary


def _confirm(prompt: str) -> bool:
    """Egyszerű y/n megerősítés a konzolon."""
    response = input(f"{prompt} [y/N] ").strip().lower()
    return response in ("y", "yes", "igen", "i")


def _print_summary(summaries: list[WeekSummary], news_config: NewsConfig) -> None:
    """Kiírja a hetenkénti sikeres cikkszámot, a forrásarányt és a hibatípusokat."""
    print("\n=== Összefoglaló ===")
    for week_summary in summaries:
        flag = " (HIÁNYOS)" if week_summary.incomplete else ""
        print(
            f"  {week_summary.key}: {week_summary.articles_downloaded}/"
            f"{news_config.articles_per_week} cikk{flag}"
        )

    total_articles = sum(s.articles_downloaded for s in summaries)
    total_wayback = sum(s.wayback_count for s in summaries)
    total_live = sum(s.live_count for s in summaries)
    incomplete_weeks = [s.key for s in summaries if s.incomplete]

    print(f"\nÖsszesen: {total_articles} cikk, {len(summaries)} hét.")
    if total_wayback + total_live > 0:
        total_sourced = total_wayback + total_live
        print(
            f"Forrás szerint: wayback={total_wayback} ({total_wayback / total_sourced:.0%}), "
            f"live={total_live} ({total_live / total_sourced:.0%})"
        )
    if incomplete_weeks:
        print(f"Hiányos hetek (< {news_config.articles_per_week} cikk): {', '.join(incomplete_weeks)}")

    all_failures: dict[str, int] = {}
    for week_summary in summaries:
        for reason, count in week_summary.failures.items():
            all_failures[reason] = all_failures.get(reason, 0) + count
    if all_failures:
        print("\nHibatípusok:")
        for reason, count in sorted(all_failures.items(), key=lambda item: -item[1]):
            print(f"  {count}x {reason}")


def main(argv: list[str] | None = None) -> int:
    """A script belépési pontja."""
    parser = argparse.ArgumentParser(
        description="GDELT BigQuery jelöltkiválasztás + Wayback/élő letöltés hírbeszerzési előkészítő."
    )
    parser.add_argument("--start", required=True, help="Kezdő dátum (YYYY-MM-DD).")
    parser.add_argument("--end", required=True, help="Végdátum (YYYY-MM-DD).")
    parser.add_argument("--config", default=None, help="A config.yaml elérési útja (alapértelmezett: repo gyökér).")
    parser.add_argument(
        "--yes", action="store_true", help="A becsült BigQuery-költség megerősítésének átugrása."
    )
    parser.add_argument(
        "--force", action="store_true", help="A meglévő jelölt-/cikk-cache felülírása/újralekérdezése."
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )
    load_dotenv()

    start_date = date.fromisoformat(args.start)
    end_date = date.fromisoformat(args.end)
    if start_date > end_date:
        parser.error("--start nem lehet későbbi, mint --end.")

    news_config = load_news_config(args.config) if args.config else load_news_config()
    weeks = iso_weeks_between(start_date, end_date)
    print(f"{len(weeks)} ISO-hét kerül feldolgozásra ({start_date.isoformat()} – {end_date.isoformat()}).")

    bq_client = _get_bigquery_client(news_config)

    # --- Költségbecslés a TELJES időszakra, a valós (fizető) lekérdezések előtt ---
    total_estimated_bytes = 0
    weeks_to_query: list[tuple[date, date, str]] = []
    for week_start, week_end, week_key in weeks:
        candidates_path = news_config.candidates_dir / f"{week_key}.parquet"
        articles_path = news_config.articles_dir / f"{week_key}.jsonl"
        if articles_path.exists() and not args.force:
            continue
        if candidates_path.exists() and not args.force:
            continue
        sql, params = build_candidate_query(news_config, week_start, week_end)
        estimated = estimate_query_bytes(bq_client, sql, params)
        total_estimated_bytes += estimated
        weeks_to_query.append((week_start, week_end, week_key))

    print(
        f"Becsült teljes beolvasott adatmennyiség ({len(weeks_to_query)} lekérdezés): "
        f"{total_estimated_bytes / 1_000_000:.2f} MB"
    )
    if weeks_to_query and not args.yes:
        if not _confirm("Folytatod a BigQuery-lekérdezésekkel?"):
            print("Megszakítva.")
            return 1

    # --- Feldolgozás hetente ---
    session = requests.Session()
    rate_limiter = _RateLimiter()
    summaries: list[WeekSummary] = []
    for week_start, week_end, week_key in weeks:
        try:
            summary = process_week(
                week_start,
                week_end,
                week_key,
                news_config,
                bq_client,
                session,
                rate_limiter,
                args.force,
            )
        except QueryTooExpensiveError as exc:
            logger.error("[%s] %s", week_key, exc)
            return 1
        summaries.append(summary)

    _print_summary(summaries, news_config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
