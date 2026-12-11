"""Hírjelölt-kiválasztás a GDELT 2.0 publikus BigQuery-adatbázisából.

Ez a modul KIZÁRÓLAG az előkészítő scriptből (`scripts/prepare_news.py`)
használatos, sosem a szimuláció futása közben. Kliens: `google-cloud-
bigquery`, Application Default Credentials-szel (`gcloud auth application-
default login`); a projekt-ID a `.env` `GCP_PROJECT_ID` változójából jön.

A lenti SQL a GDELT 2.0 BigQuery-adatbázis (`gdelt-bq.gdeltv2`) publikusan
dokumentált oszlopneveire épül (`gkg_partitioned.DATE`/`V2Themes`/
`DocumentIdentifier`/`Extras`, `events_partitioned.SQLDATE`/`SOURCEURL`/
`NumArticles`/`NumMentions`, `eventmentions_partitioned.MentionTimeDate`/
`MentionIdentifier`); ezeket éles BigQuery-hitelesítéssel (dry run + valós
lekérdezés) leellenőriztük, léteznek és a várt típusúak. A GKG és az
Events/Mentions táblák között nincs hivatalos idegenkulcs; a szokásos
(közösségi) gyakorlat szerint a `SOURCEURL` / `DocumentIdentifier`
URL-egyezés adja az összekötést – ez lekérdezhető eredményt ad, de a
találatok tartalmi minősége (pl. mennyire "gazdasági" a cikk) a GDELT
téma-cimkézésének pontosságától függ, ezt érdemes a `domain_blocklist`/
`econ_theme_prefixes` finomhangolásával ellenőrizni saját futáson.

Mindhárom tábla ingestion-time particionált (`_PARTITIONTIME` pszeudo-
oszlop); a lekérdezések erre is szűrnek a `DATE`/`SQLDATE`/`MentionTimeDate`
mezőn végzett pontos szűrés MELLETT, hogy a BigQuery ne a teljes táblát
(2015-től) pásztázza végig minden egyes heti lekérdezésnél.

Minden lekérdezés előtt dry run fut (`QueryJobConfig(dry_run=True)`), amely
a tényleges hálózati/lekérdezési költség nélkül adja meg a becsült beolvasott
bájtszámot; ha ez meghaladja a `max_bytes_per_query` limitet, a lekérdezés
NEM indul el, és a hívó hibaüzenetet kap.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime, time, timezone
from urllib.parse import urlparse

from news.config import NewsConfig
from news.types import NewsCandidate

logger = logging.getLogger(__name__)

_GDELT_PROJECT: str = "gdelt-bq"
_GDELT_DATASET: str = "gdeltv2"


class QueryTooExpensiveError(RuntimeError):
    """Akkor dobódik, ha egy lekérdezés becsült költsége túllépi a limitet."""

    def __init__(self, estimated_bytes: int, max_bytes: int, sql: str) -> None:
        self.estimated_bytes = estimated_bytes
        self.max_bytes = max_bytes
        self.sql = sql
        super().__init__(
            f"A lekérdezés becsült mérete ({estimated_bytes:,} bájt) meghaladja a "
            f"max_bytes_per_query limitet ({max_bytes:,} bájt). Növeld a limitet a "
            f"config.yaml-ban, vagy szűkítsd az időszakot/témalistát."
        )


@dataclass(frozen=True, slots=True)
class _RawCandidateRow:
    url: str
    title: str
    published_at: datetime
    volume: float


def _window_to_utc_bounds(window_start: date, window_end: date) -> tuple[datetime, datetime]:
    """A (kezdet, vég) dátumpárt UTC nap-eleji/nap-végi időbélyegekre alakítja."""
    start_dt = datetime.combine(window_start, time.min, tzinfo=timezone.utc)
    end_dt = datetime.combine(window_end, time.max, tzinfo=timezone.utc)
    return start_dt, end_dt


def _theme_filter_sql(prefixes: list[str], param_prefix: str) -> tuple[str, list]:
    """SQL-feltétel (és paraméterek) a GKG `V2Themes` téma-előtag-szűréshez."""
    from google.cloud import bigquery

    conditions = []
    params = []
    for i, prefix in enumerate(prefixes):
        param_name = f"{param_prefix}_{i}"
        conditions.append(f"V2Themes LIKE @{param_name}")
        params.append(bigquery.ScalarQueryParameter(param_name, "STRING", f"%{prefix}%"))
    sql = "(" + " OR ".join(conditions) + ")" if conditions else "TRUE"
    return sql, params


def build_candidate_query(
    news_config: NewsConfig,
    window_start: date,
    window_end: date,
    *,
    row_limit: int | None = None,
) -> tuple[str, list]:
    """Összeállítja a hírjelölt-kiválasztó SQL-t és a hozzá tartozó paramétereket.

    A logika:
        1. `gkg_partitioned`: angol nyelvű, a `news_config.econ_theme_prefixes`
           (HARD szűrő – csak ezek valamelyikét tartalmazó dokumentum kerül
           be) valamelyikével megjelölt dokumentumok URL-je, címe (az
           `Extras` `<PAGE_TITLE>` részéből), dátuma, és egy `is_market`
           jelző (a `news_config.market_theme_prefixes` valamelyikével is
           megjelölt-e), a hét ablakára szűrve.
        2. Volumen a `news_config.volume_metric` szerint:
            - "mentions_table": az `eventmentions_partitioned` táblából,
              a `MentionIdentifier` (== a GKG dokumentum URL-je) szerinti
              csoportosított említésszám a héten.
            - "events_num_articles" / "events_num_mentions": az
              `events_partitioned` táblából, a `SOURCEURL` (== a GKG
              dokumentum URL-je) szerinti `NumArticles`/`NumMentions`.
        3. A két forrás URL szerint összekötve; rangsor ELSŐDLEGESEN
           `is_market` szerint (a részvénypiaci témák elsőbbséget kapnak),
           MÁSODLAGOSAN a volumen szerint, csökkenő sorrendben; `LIMIT
           row_limit` (alapértelmezetten `candidates_per_week`).

    Args:
        news_config: A hírbeszerzési konfiguráció.
        window_start: A hírablak kezdete.
        window_end: A hírablak vége.
        row_limit: A SQL `LIMIT` értéke. FONTOS: ez a SQL-oldali (dedup
            ELŐTTI) sornyi, nem a végleges jelöltszám – a legmagasabb
            volumenű dokumentumok jellemzően épp a legszélesebben
            szindikált (sok forrásban azonos/hasonló című) hírek, amelyek
            a Python-oldali cím-dedup után kevés EGYEDI történetre esnek
            össze. `fetch_candidates_for_week` ezért ennél jóval nagyobb
            értékkel hívja, hogy a dedup után is elég egyedi jelölt
            maradjon (ld. `NewsConfig.candidate_overfetch_multiplier`).

    Returns:
        A (SQL, query paraméterek) páros.
    """
    from google.cloud import bigquery

    row_limit = row_limit if row_limit is not None else news_config.candidates_per_week
    start_dt, end_dt = _window_to_utc_bounds(window_start, window_end)
    theme_sql, theme_params = _theme_filter_sql(news_config.econ_theme_prefixes, "theme")
    market_sql, market_params = _theme_filter_sql(news_config.market_theme_prefixes, "market")

    base_params = [
        bigquery.ScalarQueryParameter("window_start", "TIMESTAMP", start_dt),
        bigquery.ScalarQueryParameter("window_end", "TIMESTAMP", end_dt),
        # A `gkg_partitioned`/`eventmentions_partitioned`/`events_partitioned`
        # táblák ingestion-time particionáltak (`_PARTITIONTIME` pszeudooszlop,
        # élesben ellenőrizve). A DATE-szűrés ezen a particiós oszlopon NÉLKÜLE
        # a teljes táblát pásztázná végig minden lekérdezésnél; ezzel a
        # BigQuery csak a releváns napok particióit olvassa be.
        bigquery.ScalarQueryParameter("window_start_date", "DATE", window_start),
        bigquery.ScalarQueryParameter("window_end_date", "DATE", window_end),
        bigquery.ScalarQueryParameter("candidates_limit", "INT64", row_limit),
        bigquery.ScalarQueryParameter(
            "max_theme_count", "INT64", news_config.max_document_theme_count
        ),
    ]

    gkg_cte = f"""
    gkg_docs AS (
        SELECT
            DocumentIdentifier AS url,
            REGEXP_EXTRACT(Extras, r'<PAGE_TITLE>(.*?)</PAGE_TITLE>') AS title,
            PARSE_TIMESTAMP('%Y%m%d%H%M%S', CAST(DATE AS STRING)) AS published_at,
            {market_sql} AS is_market
        FROM `{_GDELT_PROJECT}.{_GDELT_DATASET}.gkg_partitioned`
        WHERE
            DATE(_PARTITIONTIME) BETWEEN @window_start_date AND @window_end_date
            AND PARSE_TIMESTAMP('%Y%m%d%H%M%S', CAST(DATE AS STRING)) BETWEEN @window_start AND @window_end
            AND SourceCollectionIdentifier = 1  -- 1 = hagyományos hírmédia
            -- Kizárja a mindenre kiterjedő, "kitchen sink" dokumentumokat
            -- (pl. napi geopolitikai helyzetjelentések), amelyek a témáik
            -- között véletlenszerűen egy gazdasági/piaci témát is
            -- tartalmazhatnak anélkül, hogy valójában arról szólnának.
            AND ARRAY_LENGTH(SPLIT(V2Themes, ';')) <= @max_theme_count
            AND {theme_sql}
    )
    """

    if news_config.volume_metric == "mentions_table":
        volume_cte = f"""
        volume AS (
            SELECT
                MentionIdentifier AS url,
                COUNT(*) AS volume
            FROM `{_GDELT_PROJECT}.{_GDELT_DATASET}.eventmentions_partitioned`
            WHERE
                DATE(_PARTITIONTIME) BETWEEN @window_start_date AND @window_end_date
                AND PARSE_TIMESTAMP('%Y%m%d%H%M%S', CAST(MentionTimeDate AS STRING))
                    BETWEEN @window_start AND @window_end
            GROUP BY MentionIdentifier
        )
        """
    else:
        events_field = "NumArticles" if news_config.volume_metric == "events_num_articles" else "NumMentions"
        volume_cte = f"""
        volume AS (
            SELECT
                SOURCEURL AS url,
                SUM({events_field}) AS volume
            FROM `{_GDELT_PROJECT}.{_GDELT_DATASET}.events_partitioned`
            WHERE
                DATE(_PARTITIONTIME) BETWEEN @window_start_date AND @window_end_date
                AND PARSE_TIMESTAMP('%Y%m%d', CAST(SQLDATE AS STRING))
                    BETWEEN @window_start AND @window_end
            GROUP BY SOURCEURL
        )
        """

    sql = f"""
    WITH
    {gkg_cte},
    {volume_cte}
    SELECT
        gkg_docs.url AS url,
        ANY_VALUE(gkg_docs.title) AS title,
        ANY_VALUE(gkg_docs.published_at) AS published_at,
        LOGICAL_OR(gkg_docs.is_market) AS is_market,
        SUM(volume.volume) AS volume
    FROM gkg_docs
    JOIN volume ON volume.url = gkg_docs.url
    GROUP BY gkg_docs.url
    ORDER BY is_market DESC, volume DESC
    LIMIT @candidates_limit
    """
    return sql, base_params + theme_params + market_params


def estimate_query_bytes(client, sql: str, params: list) -> int:
    """Dry-run-nal megbecsüli a lekérdezés által beolvasott bájtok számát.

    Args:
        client: `google.cloud.bigquery.Client` példány.
        sql: A lekérdezés SQL-je.
        params: A lekérdezés paraméterei.

    Returns:
        A becsült beolvasott bájtok száma.
    """
    from google.cloud import bigquery

    job_config = bigquery.QueryJobConfig(
        query_parameters=params, dry_run=True, use_query_cache=False
    )
    query_job = client.query(sql, job_config=job_config)
    return int(query_job.total_bytes_processed or 0)


def fetch_candidates_for_week(
    client,
    news_config: NewsConfig,
    window_start: date,
    window_end: date,
) -> list[NewsCandidate]:
    """Lekéri, dedupolja és rangsorolja egy hét hírjelöltjeit a BigQuery-ből.

    A lekérdezés előtt dry run fut; ha a becsült méret meghaladja a
    `max_bytes_per_query` limitet, a hívás `QueryTooExpensiveError`-t dob,
    ÉS a valós (fizető) lekérdezés nem indul el.

    Args:
        client: `google.cloud.bigquery.Client` példány.
        news_config: A hírbeszerzési konfiguráció.
        window_start: A hírablak kezdete.
        window_end: A hírablak vége.

    Returns:
        A jelöltek listája, volumen szerint csökkenő sorrendben, rangsorral,
        a domain-tiltólistával szűrve és cím/URL szerint dedupolva.

    Raises:
        QueryTooExpensiveError: Ha a becsült költség túllépi a limitet.
    """
    # A SQL-oldali lekérdezés a dedup ELŐTT jóval több sort kér le, mint a
    # végleges cél (`candidates_per_week`), mert a legmagasabb volumenű
    # dokumentumok jellemzően a legszélesebben szindikált hírek, amelyek a
    # cím/URL szerinti dedup után kevés egyedi történetre esnek össze.
    row_limit = news_config.candidates_per_week * news_config.candidate_overfetch_multiplier
    sql, params = build_candidate_query(news_config, window_start, window_end, row_limit=row_limit)
    logger.debug("BigQuery jelölt-lekérdezés (%s–%s):\n%s", window_start, window_end, sql)

    estimated_bytes = estimate_query_bytes(client, sql, params)
    logger.info(
        "Becsült beolvasott adatmennyiség (%s–%s): %.2f MB",
        window_start,
        window_end,
        estimated_bytes / 1_000_000,
    )
    if estimated_bytes > news_config.max_bytes_per_query:
        raise QueryTooExpensiveError(estimated_bytes, news_config.max_bytes_per_query, sql)

    from google.cloud import bigquery

    job_config = bigquery.QueryJobConfig(
        query_parameters=params,
        maximum_bytes_billed=news_config.max_bytes_per_query,
    )
    rows = list(
        client.query(sql, job_config=job_config, location=news_config.bigquery_location).result()
    )

    deduped = _dedupe_and_rank(rows, news_config)
    return deduped[: news_config.candidates_per_week]


def _normalize_title(title: str) -> str:
    """A cím kisbetűs, csak alfanumerikus formája (dedupláláshoz)."""
    import re

    return re.sub(r"[^a-z0-9]+", " ", (title or "").lower()).strip()


def _dedupe_and_rank(rows, news_config: NewsConfig) -> list[NewsCandidate]:
    """URL és normalizált cím szerint dedupol, domain-tiltólistával szűr, rangsorol."""
    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    candidates: list[NewsCandidate] = []

    for row in rows:
        url = row["url"]
        title = row["title"] or ""
        domain = urlparse(url).netloc.removeprefix("www.")

        if domain in news_config.domain_blocklist:
            continue
        if url in seen_urls:
            continue
        normalized_title = _normalize_title(title)
        if normalized_title and normalized_title in seen_titles:
            continue

        seen_urls.add(url)
        if normalized_title:
            seen_titles.add(normalized_title)

        published_at = row["published_at"]
        candidates.append(
            NewsCandidate(
                rank=len(candidates) + 1,
                url=url,
                title=title or "(cím nélkül)",
                domain=domain,
                published_date=published_at.date() if published_at else date.today(),
                volume=float(row["volume"] or 0.0),
                is_market_related=bool(row["is_market"]),
            )
        )

    return candidates
