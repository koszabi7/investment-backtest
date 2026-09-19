"""Történelmi árfolyamok és makrogazdasági hírek kezelése a szimulációhoz.

Ez a modul felelős az adatletöltésért (jelenleg árfolyamokra yfinance-en
keresztül) és a hírek biztosításáért. A hírek a fejlesztés ezen fázisában
mockoltak, hogy az időhurok hálózati költségek nélkül tesztelhető legyen.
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
) -> pd.DataFrame:
    """Egy ticker havi bontású történelmi árfolyamait tölti le.

    Args:
        ticker: A kereskedési szimbólum (pl. "VOO", "AAPL").
        start_date: Az időszak kezdete "YYYY-MM-DD" formátumban.
        end_date: Az időszak vége "YYYY-MM-DD" formátumban.

    Returns:
        Egy tisztított DataFrame a `PRICE_COLUMNS` oszlopokkal, dátum szerint
        növekvő sorrendben. Hiba vagy ismeretlen ticker esetén üres DataFrame.
    """
    try:
        data = yf.download(
            tickers=ticker,
            start=start_date,
            end=end_date,
            interval="1mo",
            auto_adjust=True,
            progress=False,
        )
    except Exception as exc:  # noqa: BLE001 - az API hibái széles skálán mozognak
        logger.error(
            "Árfolyam letöltési hiba (%s, %s–%s): %s",
            ticker,
            start_date,
            end_date,
            exc,
        )
        return pd.DataFrame(columns=list(PRICE_COLUMNS))

    if data is None or data.empty:
        logger.error(
            "Nem érkezett árfolyam adat a(z) '%s' tickerhez (%s–%s).",
            ticker,
            start_date,
            end_date,
        )
        return pd.DataFrame(columns=list(PRICE_COLUMNS))

    return _clean_price_data(data)


def _clean_price_data(data: pd.DataFrame) -> pd.DataFrame:
    """A nyers yfinance kimenetet egységes, elemzésre kész formára hozza.

    A `Date` oszlopot kiemeli az indexből, a `MultiIndex` oszlopstruktúrát
    (amit a yfinance egyes verziói generálnak) ellaposítja, az oszlopokat
    a `PRICE_COLUMNS`-ra szűkíti, majd a hiányzó értékeket kezeli.
    """
    cleaned = data.copy()

    # Többszörös ticker vagy újabb yfinance verzió esetén MultiIndex az oszlopok.
    if isinstance(cleaned.columns, pd.MultiIndex):
        cleaned.columns = cleaned.columns.get_level_values(0)

    # A dátumot indexből valódi oszloppá alakítjuk.
    cleaned = cleaned.reset_index()
    # A reset_index() az index nevét adja oszlopnévként; legyen mindig "Date".
    if "Date" not in cleaned.columns and len(cleaned.columns) > 0:
        cleaned = cleaned.rename(columns={cleaned.columns[0]: "Date"})

    # Csak a kívánt oszlopok maradjanak, a megadott sorrendben.
    for column in PRICE_COLUMNS:
        if column not in cleaned.columns:
            cleaned[column] = pd.NA
    cleaned = cleaned.loc[:, list(PRICE_COLUMNS)]

    # Dátum konverzió és időrendezés.
    cleaned["Date"] = pd.to_datetime(cleaned["Date"], errors="coerce")

    # Árfolyam- és volumen oszlopok numerikussá alakítása.
    numeric_columns = [col for col in PRICE_COLUMNS if col != "Date"]
    for column in numeric_columns:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    # Ár- és volumen hiányok kezelése: az áraknál előre, majd hátra töltés,
    # a forgalomnál a hiányzó érték 0.
    price_columns = ["Open", "High", "Low", "Close"]
    cleaned[price_columns] = cleaned[price_columns].ffill().bfill()
    cleaned["Volume"] = cleaned["Volume"].fillna(0)

    # Sorok, ahol a kritikus árfolyam adat hiányzik, eldobása.
    cleaned = cleaned.dropna(subset=["Date", "Close"])

    return cleaned.sort_values("Date").reset_index(drop=True)


def get_monthly_news(year: int, month: int) -> str:
    """Egy adott hónaphoz tartozó makrogazdasági hír összefoglalót ad vissza.

    Ez jelenleg egy mock implementáció: nem hív valós hír-API-t, csupán egy
    dinamikus, formázott stringgel tér vissza. Ez teszi lehetővé, hogy a
    szimulációs időhurok ingyenesen, hálózati hívás nélkül tesztelhető legyen.

    Args:
        year: Az évszám (pl. 2022).
        month: A hónap száma 1 és 12 között.

    Returns:
        A megadott hónapra vonatkozó mock makrogazdasági hírösszefoglaló.
    """
    return (
        f"Makrogazdasági hírek a {year}-{month:02d} időszakban: "
        f"A piaci hangulat semleges, a jegybanki kamatdöntések a "
        f"várakozásoknak megfelelően alakultak."
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(get_monthly_news(2022, 5))
    sample = get_historical_prices("VOO", "2021-09-01", "2026-05-01")
    print(sample.head())
    print(f"Sorok száma: {len(sample)}")
