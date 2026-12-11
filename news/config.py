"""A hírbeszerzési pipeline konfigurációja (`config.yaml`, `news` szekció).

Ez a konfiguráció szándékosan külön él a `config.py`-tól: a hírbeszerzés egy
önálló, előre lefuttatandó adat-előkészítő lépés (ld. `scripts/prepare_news.py`),
amely más függőségeket igényel (google-cloud-bigquery, trafilatura,
tokenizers), mint a szimuláció fő futása. A `config.py` a `NewsConfig`
`reserved_output_tokens`/`safety_margin`/`tokenizer_path` értékeit a
`llm/client.py`-n keresztül a hírkeret-elosztáshoz (`news/budget.py`)
használja fel.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

VolumeMetric = Literal["mentions_table", "events_num_articles", "events_num_mentions"]
TextSource = Literal["wayback", "live"]

DEFAULT_CONFIG_PATH: Path = Path(__file__).resolve().parent.parent / "config.yaml"

# A GDELT GKG egy dokumentumot sok, egymástól független témával címkéz meg
# (pl. egy geopolitikai hír is kaphat "ECON_"-előtagú címkét, ha csak
# mellékesen említ szankciókat/olajárat) – a puszta "ECON_" előtag ezért
# túl sok, valójában nem gazdasági hírt is beengedett. Az alábbi lista
# valós GDELT GKG témakódokból lett összeállítva (élő BigQuery-
# lekérdezéssel ellenőrizve), és kifejezetten pénzügyi/gazdasági
# újságírásra jellemző témákra szűkíti a jelöltkört.
_DEFAULT_ECON_THEMES: tuple[str, ...] = (
    "ECON_STOCKMARKET",
    "ECON_EARNINGSREPORT",
    "ECON_IPO",
    "ECON_INTEREST_RATES",
    "ECON_CURRENCY_EXCHANGE_RATE",
    "ECON_CENTRALBANK",
    "ECON_INFLATION",
    "ECON_DEFLATION",
    "ECON_BANKRUPTCY",
    "ECON_MONOPOLY",
    "ECON_TRADE_DISPUTE",
    "ECON_SOVEREIGN_DEBT",
    "ECON_DEBT",
    "ECON_BUDGET_DEFICIT",
    "ECON_FREETRADE",
    "ECON_EMERGINGECON",
    "ECON_FOREIGNINVEST",
    "ECON_HOUSING_PRICES",
    "ECON_OILPRICE",
    "ECON_GOLDPRICE",
)

# A fenti gazdasági halmazon BELÜL kifejezetten a részvénypiacot érintő
# témák: ezek nem szűrőként, hanem RANGSOROLÁSI ELSŐBBSÉGKÉNT működnek
# (`news_bigquery.build_candidate_query`: `ORDER BY is_market DESC, volume
# DESC`) – tehát "gazdasági hír, azon belül lehetőleg részvénypiaci".
_DEFAULT_MARKET_THEMES: tuple[str, ...] = (
    "ECON_STOCKMARKET",
    "ECON_EARNINGSREPORT",
    "ECON_IPO",
)


class NewsConfig(BaseModel):
    """A hírbeszerzési pipeline összes konfigurálható paramétere.

    Ismeretlen (elgépelt) kulcs esetén a validáció hibát dob (`extra="forbid"`).
    """

    model_config = ConfigDict(extra="forbid")

    # --- BigQuery jelöltkiválasztás ---
    candidates_per_week: int = Field(30, gt=0)
    # A legmagasabb volumenű (leggyakrabban említett) dokumentumok jellemzően
    # épp a legszélesebben szindikált hírek, amelyek a cím/URL szerinti
    # dedup UTÁN kevés egyedi történetre esnek össze (élő teszten: 30
    # SQL-sor -> 3 egyedi jelölt). Ezért a SQL-oldali lekérdezés
    # `candidates_per_week * candidate_overfetch_multiplier` sort kér le
    # (dedup ELŐTT), és csak az eredmény kerül `candidates_per_week`-re
    # csonkítva – így a dedup után is elég egyedi jelölt marad.
    candidate_overfetch_multiplier: int = Field(15, gt=0)
    econ_theme_prefixes: list[str] = Field(default_factory=lambda: list(_DEFAULT_ECON_THEMES))
    market_theme_prefixes: list[str] = Field(default_factory=lambda: list(_DEFAULT_MARKET_THEMES))
    # A GDELT GKG hosszú, mindenre kiterjedő dokumentumokat (pl. napi
    # geopolitikai helyzetjelentéseket) akár 1000+ témával is megjelöl,
    # ezért a puszta téma-jelenlét nem elég jelzés a relevanciára: egy
    # ilyen dokumentum a témái között VÉLETLENSZERŰEN egy ECON_/piaci
    # témát is tartalmazhat, anélkül hogy valójában gazdasági/piaci
    # hírről lenne szó. Ez a küszöb kizárja a `max_document_theme_count`
    # témánál többel megjelölt dokumentumokat (valós, fókuszált piaci
    # hírek jellemzően 2-90 témával rendelkeznek, élő BigQuery-mintán
    # ellenőrizve).
    max_document_theme_count: int = Field(90, gt=0)
    domain_blocklist: list[str] = Field(default_factory=list)
    volume_metric: VolumeMetric = "mentions_table"
    max_bytes_per_query: int = Field(5_000_000_000, gt=0)
    bigquery_location: str = "US"

    # --- Szövegletöltés ---
    articles_per_week: int = Field(10, gt=0)
    min_article_words: int = Field(150, ge=0)
    text_source_order: list[TextSource] = Field(default_factory=lambda: ["wayback", "live"])
    max_concurrency: int = Field(2, gt=0)
    wayback_min_interval_s: float = Field(1.5, ge=0.0)
    domain_min_interval_s: float = Field(2.0, ge=0.0)
    max_retries: int = Field(5, ge=0)
    request_timeout_s: float = Field(20.0, gt=0.0)
    user_agent: str = "TDK-Investment-Sim-NewsBot/1.0"

    # --- Heti ablak ---
    window_days: int = Field(7, gt=0)

    # --- Tokenkeret ---
    reserved_output_tokens: int = Field(700, ge=0)
    safety_margin: int = Field(200, ge=0)
    tokenizer_path: str | None = None
    fallback_tokens_per_word: float = Field(1.35, gt=0.0)
    fallback_safety_margin_multiplier: float = Field(2.0, ge=1.0)

    # --- Tárolás ---
    cache_dir: str = "data/news"

    @property
    def candidates_dir(self) -> Path:
        """A jelölt-parquetek könyvtára (`<cache_dir>/candidates`)."""
        return Path(self.cache_dir) / "candidates"

    @property
    def articles_dir(self) -> Path:
        """A letöltött cikkek JSONL-könyvtára (`<cache_dir>/articles`)."""
        return Path(self.cache_dir) / "articles"


def load_news_config(path: str | Path = DEFAULT_CONFIG_PATH) -> NewsConfig:
    """Beolvassa és validálja a hírbeszerzési konfigurációt a YAML fájlból.

    Args:
        path: A `config.yaml` elérési útja.

    Returns:
        A validált `NewsConfig`.

    Raises:
        FileNotFoundError: Ha a fájl nem létezik.
        ValueError: Ha a fájlban nincs `news` kulcs.
    """
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(
            f"A hírbeszerzési konfiguráció ({config_path}) nem található."
        )
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    news_section = raw.get("news")
    if news_section is None:
        raise ValueError(f"A {config_path} fájlban nincs 'news' szekció.")
    return NewsConfig(**news_section)


if __name__ == "__main__":
    news_config = load_news_config()
    print(news_config.model_dump_json(indent=2))
    print("candidates_dir:", news_config.candidates_dir)
    print("articles_dir:", news_config.articles_dir)
