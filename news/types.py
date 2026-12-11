"""Adatstruktúrák a hírbeszerzési pipeline-hoz (jelöltek és letöltött cikkek).

Ez a modul kizárólag adatot hordoz, hálózati vagy fájl-I/O logikát nem: a
`NewsCandidate` a BigQuery-jelöltkiválasztás (`news/bigquery.py`) kimenete,
letöltés előtt; a `NewsArticle` a sikeresen letöltött, trafilaturával
kinyert cikk (`news/download.py`), ez kerül a lokális cache-be
(`news/store.py`); a `TruncatedArticle` a tokenkeret-elosztás
(`news/budget.py`) kimenete, ez kerül végül a promptba.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True, slots=True)
class NewsCandidate:
    """Egy BigQuery-ből származó hírjelölt, letöltés előtt.

    Attributes:
        rank: A héten belüli rangsor (1 = legmagasabb volumen).
        url: A forrásdokumentum URL-je.
        title: A cím (a GKG `Extras` mezőjének `<PAGE_TITLE>` részéből, ha
            ismert; egyébként üres string).
        domain: A URL domainje.
        published_date: A cikk/esemény dátuma.
        volume: A rangsoroláshoz használt volumenszám (a
            `news_config.NewsConfig.volume_metric` szerint).
        is_market_related: Igaz, ha a dokumentum a `news_config.NewsConfig.
            market_theme_prefixes` valamelyikével is megjelölt (a
            rangsorolásban ez elsőbbséget kap a puszta volumen előtt).
    """

    rank: int
    url: str
    title: str
    domain: str
    published_date: date
    volume: float
    is_market_related: bool = False


@dataclass(slots=True)
class NewsArticle:
    """Egy sikeresen letöltött és kinyert cikk teljes tartalma.

    Ez a lokális cache-ben (`<cache_dir>/articles/<ISO-hét>.jsonl`) tárolt
    forma; a `news/store.py` ebből olvas vissza a szimuláció futása közben,
    hálózati hívás nélkül.

    Attributes:
        rank: A héten belüli eredeti (BigQuery-jelölt) rangsor.
        url: A forrásdokumentum URL-je.
        title: A cím.
        domain: A URL domainje.
        published_date: A cikk/esemény dátuma.
        volume: A rangsoroláshoz használt volumenszám.
        text_source: `"wayback"` vagy `"live"` – honnan származik a szöveg.
        snapshot_timestamp: A Wayback-pillanatkép időbélyege (`YYYYMMDDhhmmss`),
            vagy `None`, ha `text_source == "live"`.
        full_text: A trafilaturával kinyert teljes szöveg.
        word_count: A `full_text` szószáma.
    """

    rank: int
    url: str
    title: str
    domain: str
    published_date: date
    volume: float
    text_source: str
    snapshot_timestamp: str | None
    full_text: str
    word_count: int

    def to_json_dict(self) -> dict[str, object]:
        """JSON-szerializálható szótárrá alakítja (JSONL-mentéshez)."""
        return {
            "rank": self.rank,
            "url": self.url,
            "title": self.title,
            "domain": self.domain,
            "published_date": self.published_date.isoformat(),
            "volume": self.volume,
            "text_source": self.text_source,
            "snapshot_timestamp": self.snapshot_timestamp,
            "full_text": self.full_text,
            "word_count": self.word_count,
        }

    @staticmethod
    def from_json_dict(data: dict[str, object]) -> "NewsArticle":
        """Visszaállítja a `NewsArticle`-t egy `to_json_dict()`-tel mentett szótárból."""
        return NewsArticle(
            rank=int(data["rank"]),  # type: ignore[arg-type]
            url=str(data["url"]),
            title=str(data["title"]),
            domain=str(data["domain"]),
            published_date=date.fromisoformat(str(data["published_date"])),
            volume=float(data["volume"]),  # type: ignore[arg-type]
            text_source=str(data["text_source"]),
            snapshot_timestamp=(
                str(data["snapshot_timestamp"]) if data.get("snapshot_timestamp") else None
            ),
            full_text=str(data["full_text"]),
            word_count=int(data["word_count"]),  # type: ignore[arg-type]
        )


@dataclass(frozen=True, slots=True)
class TruncatedArticle:
    """Egy cikk a promptba illesztett, tokenkeretre csonkított szövegével.

    Attributes:
        article: Az eredeti `NewsArticle`.
        truncated_text: A csonkított (vagy – ha belefért – a teljes)
            szöveg; csonkítás esetén a végén `" […]"` jelöléssel.
        allocated_tokens: A cikk tartalmára kiosztott (végül felhasznált)
            tokenkeret.
        used_words: A `truncated_text`-ben megmaradt szavak száma.
    """

    article: NewsArticle
    truncated_text: str
    allocated_tokens: int
    used_words: int


@dataclass(frozen=True, slots=True)
class ArticleAllocationReport:
    """Egy cikk tokenkeret-elosztásának naplózható összefoglalója.

    Attributes:
        rank: A cikk rangsora.
        title: A cikk címe.
        full_tokens: A cikk teljes szövegének tokenszáma.
        allocated_tokens: A cikkre végül kiosztott (felhasznált) tokenszám.
        used_words: A megmaradt szavak száma.
        total_words: A cikk teljes szószáma.
    """

    rank: int
    title: str
    full_tokens: int
    allocated_tokens: int
    used_words: int
    total_words: int


@dataclass(frozen=True, slots=True)
class NewsBudgetReport:
    """A hírkeret-elosztás egy híváshoz tartozó, naplózható összefoglalója.

    Attributes:
        news_budget: A hírekre jutó teljes tokenkeret (a system/user prompt
            híreken kívüli része, a kimeneti keret és a biztonsági ráhagyás
            levonása után).
        system_prompt_tokens: A system prompt tokenszáma.
        user_prompt_tokens_without_news: A user prompt tokenszáma a hírblokk
            nélkül.
        per_article: Cikkenkénti allokációs riport, rangsor szerint.
        used_heuristic_tokenizer: Igaz, ha a valós tokenizáló nem volt
            elérhető, és szóalapú becslés történt (duplázott biztonsági
            ráhagyással).
    """

    news_budget: int
    system_prompt_tokens: int
    user_prompt_tokens_without_news: int
    per_article: list[ArticleAllocationReport]
    used_heuristic_tokenizer: bool
