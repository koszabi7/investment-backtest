"""A szimuláció pénzügyi motorja: portfólió-könyvelés és teljesítménymetrikák.

Ez a modul felelős a portfólió állapotának (készpénz, birtokolt egységek)
nyilvántartásáért, az allokációs döntések végrehajtásáért és a szimuláció
eredményeinek kiértékeléséért. A számítások tisztán `numpy`/`pandas`
alapúak, hálózati hívást nem tartalmaznak.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# A tranzakciós díj alapértelmezett értéke (10 bázispont = 0.1%).
DEFAULT_TRANSACTION_FEE_PCT: float = 0.001

# A Sharpe-rátához használt éves kockázatmentes hozam.
RISK_FREE_RATE_ANNUAL: float = 0.02

# Egy évben lévő hónapok száma (havi hozamok évesítéséhez).
MONTHS_PER_YEAR: int = 12

# Naptári napok átlagos száma egy évben (CAGR számításhoz).
DAYS_PER_YEAR: float = 365.25


@dataclass
class Portfolio:
    """Egyetlen szimulációs alany portfólió-állapotát reprezentálja.

    Attributes:
        cash: A szabad készpénz (dry powder) USD-ban.
        asset_units: A birtokolt eszköz (pl. ETF) darabszáma.
        total_value: A portfólió összértéke USD-ban
            (készpénz + eszköz értéke).
    """

    initial_capital: float
    cash: float = field(init=False)
    asset_units: float = field(init=False, default=0.0)
    total_value: float = field(init=False)

    def __init__(self, initial_capital: float) -> None:
        """Inicializálja a portfóliót a megadott induló tőkével.

        Args:
            initial_capital: Az induló tőke USD-ban. Nem lehet negatív.

        Raises:
            ValueError: Ha az induló tőke negatív.
        """
        if initial_capital < 0.0:
            raise ValueError(
                f"Az induló tőke nem lehet negatív, kapott: {initial_capital!r}."
            )
        self.initial_capital = float(initial_capital)
        self.cash = float(initial_capital)
        self.asset_units = 0.0
        # Induláskor nincs eszköz, így az összérték a készpénzzel egyezik.
        self.total_value = float(initial_capital)

    def update_prices_and_add_dca(
        self,
        current_price: float,
        monthly_dca_amount: float,
    ) -> float:
        """Hozzáadja a havi DCA-t a készpénzhez, és újraszámolja az összértéket.

        Args:
            current_price: Az eszköz aktuális egységára USD-ban.
            monthly_dca_amount: Az adott hónapban befizetett összeg USD-ban.

        Returns:
            A frissítés utáni portfólió-összérték USD-ban.

        Raises:
            ValueError: Ha az ár negatív, vagy a befizetés negatív.
        """
        if current_price < 0.0:
            raise ValueError(f"Az ár nem lehet negatív, kapott: {current_price!r}.")
        if monthly_dca_amount < 0.0:
            raise ValueError(
                f"A havi befizetés nem lehet negatív, kapott: {monthly_dca_amount!r}."
            )

        # A befizetés mindig készpénzbe kerül; befektetni külön lépésben lehet.
        self.cash += float(monthly_dca_amount)
        self.total_value = self.cash + (self.asset_units * float(current_price))
        return self.total_value

    def execute_allocation(
        self,
        target_invested_ratio: float,
        current_price: float,
        transaction_fee_pct: float = DEFAULT_TRANSACTION_FEE_PCT,
    ) -> float:
        """A portfóliót a megadott befektetési arány felé mozgatja.

        A cél a teljes portfólióérték `target_invested_ratio` hányadának
        eszközben tartása. A szükséges vételt vagy eladást a jelenlegi
        állapothoz képest számolja ki, és a tranzakciós díjat a mozgatott
        összegből vonja le.

        Args:
            target_invested_ratio: A befektetni kívánt hányad (0.0–1.0).
            current_price: Az eszköz aktuális egységára USD-ban.
            transaction_fee_pct: A tranzakciós díj aránya (pl. 0.001 = 0.1%).

        Returns:
            A végrehajtás utáni portfólió-összérték USD-ban.

        Raises:
            ValueError: Ha az ár nem pozitív, vagy a díj/döntés érvénytelen.
        """
        if current_price <= 0.0:
            raise ValueError(
                f"Az árnak pozitívnak kell lennie az allokációhoz, "
                f"kapott: {current_price!r}."
            )
        if transaction_fee_pct < 0.0 or transaction_fee_pct >= 1.0:
            raise ValueError(
                f"A tranzakciós díj 0 és 1 közé kell essen, "
                f"kapott: {transaction_fee_pct!r}."
            )

        # A célarányt érvényes tartományba szorítjuk.
        target_ratio = float(np.clip(target_invested_ratio, 0.0, 1.0))

        # Az összértéket az aktuális ár alapján újraszámoljuk, hogy konzisztens legyen.
        self.total_value = self.cash + (self.asset_units * current_price)

        target_asset_value = self.total_value * target_ratio
        current_asset_value = self.asset_units * current_price
        delta_value = target_asset_value - current_asset_value

        # Kis eltérések esetén nem érdemes tranzakciót indítani.
        if abs(delta_value) < 1e-9:
            self.total_value = self.cash + (self.asset_units * current_price)
            return self.total_value

        if delta_value > 0.0:
            # --- VÉTEL ---
            # A díjjal növelt készpénzfelhasználás ahhoz, hogy pontosan
            # `delta_value` értékű eszközt szerezzünk be.
            cash_needed = delta_value / (1.0 - transaction_fee_pct)
            # Nem költhetünk többet a rendelkezésre álló készpénznél.
            cash_spent = min(cash_needed, self.cash)
            if cash_spent <= 0.0:
                self.total_value = self.cash + (self.asset_units * current_price)
                return self.total_value

            fee = cash_spent * transaction_fee_pct
            asset_value_bought = cash_spent - fee
            self.cash -= cash_spent
            self.asset_units += asset_value_bought / current_price
        else:
            # --- ELADÁS ---
            # A cél eléréséhez szükséges eladandó eszközérték.
            asset_value_sold = min(-delta_value, current_asset_value)
            if asset_value_sold <= 0.0:
                self.total_value = self.cash + (self.asset_units * current_price)
                return self.total_value

            fee = asset_value_sold * transaction_fee_pct
            self.asset_units -= asset_value_sold / current_price
            self.cash += asset_value_sold - fee

        # Az esetleges lebegőpontos maradékok tisztítása.
        if abs(self.asset_units) < 1e-12:
            self.asset_units = 0.0
        if abs(self.cash) < 1e-12:
            self.cash = 0.0

        self.total_value = self.cash + (self.asset_units * current_price)
        return self.total_value

    def snapshot(self, current_price: float) -> dict[str, float]:
        """Pillanatkép a portfólió állapotáról (pl. history DataFrame építéséhez).

        Args:
            current_price: Az eszköz aktuális egységára USD-ban.

        Returns:
            A portfólió kulcsfontosságú értékeit tartalmazó szótár.
        """
        asset_value = self.asset_units * current_price
        return {
            "Cash": self.cash,
            "Asset_Value": asset_value,
            "Asset_Units": self.asset_units,
            "Total_Value": self.cash + asset_value,
        }


def calculate_performance_metrics(history_df: pd.DataFrame) -> dict[str, float]:
    """A szimuláció eredményeiből teljesítménymetrikákat számol.

    Args:
        history_df: DataFrame, amelynek tartalmaznia kell a `Date` és a
            `Total_Value` oszlopokat. A sorok időrendben követik egymást.

    Returns:
        Az alábbi kulcsokat tartalmazó szótár:
            - ``total_return_pct``: Teljes hozam százalékban. Ha a bemeneten
              elérhető a ``Contributed`` oszlop (halmozott befizetett tőke),
              akkor a hozam a befizetett tőkéhez mérve számolódik; egyébként
              az első megfigyelt portfólióértékhez képest.
            - ``cagr_pct``: Összetett éves növekedési ráta százalékban.
            - ``max_drawdown_pct``: Legnagyobb visszaesés százalékban
              (nem pozitív érték).
            - ``sharpe_ratio``: Évesített Sharpe-ráta.
        Ha a bemenet nem elegendő a számításhoz, minden érték 0.0.

    Raises:
        KeyError: Ha a kötelező oszlopok hiányoznak a DataFrame-ből.
    """
    empty_result: dict[str, float] = {
        "total_return_pct": 0.0,
        "cagr_pct": 0.0,
        "max_drawdown_pct": 0.0,
        "sharpe_ratio": 0.0,
    }

    required_columns = {"Date", "Total_Value"}
    missing = required_columns - set(history_df.columns)
    if missing:
        raise KeyError(
            f"A history_df hiányzó oszlopai: {sorted(missing)}. "
            f"Szükséges oszlopok: {sorted(required_columns)}."
        )

    if history_df.empty:
        return empty_result

    # Időrendbe tesszük és tisztítjuk a bemenetet.
    # A halmozott befizetés (Contributed) opcionális, ezért csak akkor vesszük be,
    # ha a bemeneti DataFrame tartalmazza.
    columns = ["Date", "Total_Value"]
    if "Contributed" in history_df.columns:
        columns.append("Contributed")
    df = history_df.loc[:, columns].copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Total_Value"] = pd.to_numeric(df["Total_Value"], errors="coerce")
    if "Contributed" in df.columns:
        df["Contributed"] = pd.to_numeric(df["Contributed"], errors="coerce")
        df["Contributed"] = df["Contributed"].ffill().bfill()
    df = df.dropna(subset=["Date", "Total_Value"]).sort_values("Date")

    if df.empty:
        return empty_result

    values = df["Total_Value"].to_numpy(dtype=float)
    if values.size < 2 or values[0] <= 0.0:
        return empty_result

    # --- Teljes hozam: a végérték és a befizetett tőke viszonya ---
    # Ha ismert a halmozott befizetés, a hozamot ahhoz mérjük; egyébként az
    # első megfigyelt portfólióértékhez képest számolunk.
    if "Contributed" in df.columns:
        total_contributed = float(df["Contributed"].iloc[-1])
        if total_contributed > 0.0:
            total_return = (values[-1] - total_contributed) / total_contributed
        else:
            total_return = 0.0
    else:
        total_return = (values[-1] / values[0]) - 1.0

    # --- CAGR: az eltelt időt a dátumokból becsüljük ---
    elapsed_days = (df["Date"].iloc[-1] - df["Date"].iloc[0]).days
    years = elapsed_days / DAYS_PER_YEAR
    if years > 0.0 and values[-1] > 0.0:
        cagr = (values[-1] / values[0]) ** (1.0 / years) - 1.0
    else:
        cagr = 0.0

    # --- Max Drawdown: a futó csúcstól mért legnagyobb visszaesés ---
    running_max = np.maximum.accumulate(values)
    # Ahol a csúcs nulla vagy negatív, ott nem értelmezett a visszaesés.
    with np.errstate(divide="ignore", invalid="ignore"):
        drawdowns = np.where(running_max > 0.0, (values - running_max) / running_max, 0.0)
    max_drawdown = float(np.min(drawdowns)) if drawdowns.size > 0 else 0.0

    # --- Sharpe-ráta: havi hozamokból évesítve ---
    monthly_returns = (df["Total_Value"] / df["Total_Value"].shift(1)) - 1.0
    monthly_returns = monthly_returns.dropna()
    if monthly_returns.size >= 2:
        std_monthly = float(monthly_returns.std(ddof=1))
        if std_monthly > 0.0:
            risk_free_monthly = RISK_FREE_RATE_ANNUAL / MONTHS_PER_YEAR
            excess_monthly = monthly_returns - risk_free_monthly
            sharpe = float(
                (excess_monthly.mean() / std_monthly) * np.sqrt(MONTHS_PER_YEAR)
            )
        else:
            sharpe = 0.0
    else:
        sharpe = 0.0

    return {
        "total_return_pct": total_return * 100.0,
        "cagr_pct": cagr * 100.0,
        "max_drawdown_pct": max_drawdown * 100.0,
        "sharpe_ratio": sharpe,
    }


if __name__ == "__main__":
    # Rövid füstteszt: egy egyszerű, emelkedő, majd visszaeső pálya.
    portfolio = Portfolio(initial_capital=0.0)
    neutral_price = 100.0
    rows: list[dict[str, float | pd.Timestamp]] = []
    for month in range(12):
        price = neutral_price + month * 5.0 - (20.0 if month == 8 else 0.0)
        portfolio.update_prices_and_add_dca(current_price=price, monthly_dca_amount=400.0)
        portfolio.execute_allocation(target_invested_ratio=0.8, current_price=price)
        rows.append({"Date": pd.Timestamp(2021, 9, 1) + pd.DateOffset(months=month), "Total_Value": portfolio.total_value})

    history = pd.DataFrame(rows)
    print(history.tail())
    metrics = calculate_performance_metrics(history)
    for key, value in metrics.items():
        print(f"{key}: {value:.2f}")
