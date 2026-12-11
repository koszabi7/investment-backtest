"""Egyetlen ETF történelmi árfolyamainak kezelése (yfinance).

FÓKUSZVÁLTÁS: a szimuláció egyetlen eszközzel (ETF) dolgozik, a döntési
ciklus heti. A többeszközös árfolyam-letöltés megszűnt.

A hírbeszerzés NEM ennek a modulnak a feladata: a korábbi, GDELT DOC 2.0
API-ra épülő, rate limitelt és csak az utolsó ~3 hónapot megbízhatóan lefedő
megoldás megszűnt. A hírek beszerzése egy önálló, előre lefuttatandó
adat-előkészítő lépés (`scripts/prepare_news.py`, a GDELT BigQuery
publikus adatbázisára és Wayback Machine-pillanatképekre épülve); a
szimuláció futása közben a `news/store.py` olvassa vissza az így elkészült
lokális cache-t, hálózati hívás nélkül.
"""

from __future__ import annotations

import logging

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

# A tisztított árfolyam-DataFrame garantált oszlopai ebben a sorrendben.
PRICE_COLUMNS: tuple[str, ...] = ("Date", "Open", "High", "Low", "Close", "Volume")


def get_historical_prices(
    ticker: str,
    start_date: str,
    end_date: str,
    interval: str = "1wk",
) -> pd.DataFrame:
    """Egy ticker történelmi árfolyamait tölti le a megadott bontásban.

    Args:
        ticker: A kereskedési szimbólum (pl. "VWCE.DE").
        start_date: Az időszak kezdete "YYYY-MM-DD" formátumban.
        end_date: Az időszak vége "YYYY-MM-DD" formátumban.
        interval: A yfinance bontása (alapértelmezés heti: "1wk").

    Returns:
        Egy tisztított DataFrame a `PRICE_COLUMNS` oszlopokkal, dátum szerint
        növekvő sorrendben. Hiba vagy ismeretlen ticker esetén üres DataFrame.
    """
    try:
        data = yf.download(
            tickers=ticker,
            start=start_date,
            end=end_date,
            interval=interval,
            auto_adjust=True,
            progress=False,
        )
    except Exception as exc:  # noqa: BLE001 - az API hibái széles skálán mozognak
        logger.error(
            "Árfolyam letöltési hiba (%s, %s–%s, %s): %s",
            ticker,
            start_date,
            end_date,
            interval,
            exc,
        )
        return pd.DataFrame(columns=list(PRICE_COLUMNS))

    if data is None or data.empty:
        logger.error(
            "Nem érkezett árfolyam adat a(z) '%s' tickerhez (%s–%s, %s).",
            ticker,
            start_date,
            end_date,
            interval,
        )
        return pd.DataFrame(columns=list(PRICE_COLUMNS))

    return _clean_price_data(data)


def _clean_price_data(data: pd.DataFrame) -> pd.DataFrame:
    """A nyers yfinance kimenetet egységes, elemzésre kész formára hozza."""
    cleaned = data.copy()

    if isinstance(cleaned.columns, pd.MultiIndex):
        cleaned.columns = cleaned.columns.get_level_values(0)

    cleaned = cleaned.reset_index()
    if "Date" not in cleaned.columns and len(cleaned.columns) > 0:
        cleaned = cleaned.rename(columns={cleaned.columns[0]: "Date"})

    for column in PRICE_COLUMNS:
        if column not in cleaned.columns:
            cleaned[column] = pd.NA
    cleaned = cleaned.loc[:, list(PRICE_COLUMNS)]

    cleaned["Date"] = pd.to_datetime(cleaned["Date"], errors="coerce")

    numeric_columns = [col for col in PRICE_COLUMNS if col != "Date"]
    for column in numeric_columns:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    price_columns = ["Open", "High", "Low", "Close"]
    cleaned[price_columns] = cleaned[price_columns].ffill().bfill()
    cleaned["Volume"] = cleaned["Volume"].fillna(0)

    cleaned = cleaned.dropna(subset=["Date", "Close"])

    return cleaned.sort_values("Date").reset_index(drop=True)


if __name__ == "__main__":
    import config

    logging.basicConfig(level=logging.INFO)
    sample = get_historical_prices(config.ETF_TICKER, "2024-05-01", "2024-08-01")
    print(sample.head())
    print(f"Sorok száma: {len(sample)}")
