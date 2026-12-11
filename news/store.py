"""A hírcache olvasása a szimuláció futása közben.

FONTOS: ez a modul SOSEM hív hálózatot. A hírbeszerzés egy külön, előre
lefuttatandó adat-előkészítő lépés (`scripts/prepare_news.py`), amely
feltölti a lokális cache-t (`<cache_dir>/articles/<ISO-hét>.jsonl`). Ha egy
hét hiányzik a cache-ből, a szimulációnak egyértelmű hibaüzenettel kell
leállnia, megmondva, melyik hétre kell lefuttatni az előkészítést – NEM
szabad hálózatot hívnia, és NEM szabad csendben "nincs hír" eredménnyel
folytatnia (ez utóbbi egy korábbi, GDELT DOC API-ra épülő verzióban
probléma volt: egy átmeneti kimaradás tartósan hamis "nincs hír" adatot
égetett a cache-be).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from news.types import NewsArticle

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _IsoWeek:
    """Egy ISO-hét azonosítója (év + héthét), a cache-fájlnevekhez."""

    year: int
    week: int

    @property
    def key(self) -> str:
        return f"{self.year}-W{self.week:02d}"


def iso_week_for_window(window_start: date) -> _IsoWeek:
    """A hírablak KEZDETÉHEZ tartozó ISO-hét azonosítója.

    A szimuláció heti ciklusai (yfinance heti gyertyák) hétfőre esnek, és a
    hírablak a döntés napja előtti 7 nap (`window_start` = `window_end` - 7
    nap), ami maga is hétfő. Az ISO-hetet (hétfő–vasárnap) szándékosan a
    `window_start`-ból, NEM a `window_end`-ből számoljuk: ez utóbbi már a
    KÖVETKEZŐ ISO-hét kezdete lenne, és rossz cache-fájlhoz vezetne. A
    `scripts/prepare_news.py` ugyanígy, a hét hétfőjéből számolja a kulcsot,
    hogy az írás és az olvasás mindig egyezzen.

    Args:
        window_start: A hírablak kezdete.

    Returns:
        Az ISO-hét azonosítója.
    """
    iso_year, iso_week, _ = window_start.isocalendar()
    return _IsoWeek(year=iso_year, week=iso_week)


class MissingNewsCacheError(RuntimeError):
    """Akkor dobódik, ha egy hét cikkei nincsenek a lokális cache-ben.

    A hibaüzenet tartalmazza a pontos parancsot, amivel az előkészítést a
    hiányzó hétre le kell futtatni.
    """

    def __init__(self, window_start: date, window_end: date, articles_path: Path) -> None:
        self.window_start = window_start
        self.window_end = window_end
        self.articles_path = articles_path
        message = (
            f"Hiányzó hírcache: {window_start.isoformat()} – {window_end.isoformat()} "
            f"({articles_path} nem létezik). A szimuláció futás közben nem hív külső "
            f"hírforrást; futtasd le előbb az előkészítést erre a hétre:\n"
            f"    python scripts/prepare_news.py "
            f"--start {window_start.isoformat()} --end {window_end.isoformat()}"
        )
        super().__init__(message)


def articles_cache_path(window_start: date, articles_dir: Path) -> Path:
    """A `window_start`-hoz tartozó ISO-hét cikk-JSONL-jének elérési útja."""
    week = iso_week_for_window(window_start)
    return articles_dir / f"{week.key}.jsonl"


def load_week_articles(
    window_start: date,
    window_end: date,
    articles_dir: Path,
) -> list[NewsArticle]:
    """Beolvassa egy hét cikkeit a lokális cache-ből.

    Args:
        window_start: A hírablak kezdete (csak a hibaüzenethez/naplózáshoz).
        window_end: A hírablak vége (a döntés napja); ebből számolódik az
            ISO-hét, amihez a cache-fájl tartozik.
        articles_dir: A cikk-JSONL-eket tartalmazó könyvtár (`news_config.
            NewsConfig.articles_dir`).

    Returns:
        A hét cikkei, a mentéskori (BigQuery-rangsor szerinti) sorrendben.

    Raises:
        MissingNewsCacheError: Ha a hét cache-fájlja nem létezik.
    """
    path = articles_cache_path(window_start, articles_dir)
    if not path.exists():
        raise MissingNewsCacheError(window_start, window_end, path)

    articles: list[NewsArticle] = []
    with path.open("r", encoding="utf-8") as articles_file:
        for line_number, line in enumerate(articles_file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                articles.append(NewsArticle.from_json_dict(data))
            except (json.JSONDecodeError, KeyError, ValueError) as exc:
                logger.warning(
                    "Sérült sor a hírcache-ben (%s:%d): %s", path, line_number, exc
                )

    articles.sort(key=lambda article: article.rank)
    return articles


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO)
    demo_end = date.today()
    demo_start = demo_end - timedelta(days=7)
    try:
        demo_articles = load_week_articles(demo_start, demo_end, Path("data/news/articles"))
        print(f"{len(demo_articles)} cikk betöltve.")
    except MissingNewsCacheError as exc:
        print(exc)
        sys.exit(1)
