"""A szimuláció pénzügyi motorja: portfólió-könyvelés és teljesítménymetrikák.

Ez a modul felelős a portfólió állapotának (készpénz, birtokolt egységek)
nyilvántartásáért, az allokációs döntések végrehajtásáért és a szimuláció
eredményeinek kiértékeléséért. A számítások tisztán `numpy`/`pandas`
alapúak, hálózati hívást nem tartalmaznak.

A kiértékelés heti ciklusokra épül (`config.CYCLES_PER_YEAR`), és
pénzáramlás-alapú (XIRR-szerű) évesített hozamot használ CAGR helyett, mert
a rendszeres heti befizetések mellett az egyszerű (végérték/kezdőérték)
arány torzítana. A Sharpe- és Sortino-ráta a befizetések hatásától
megtisztított, ciklusonkénti időhozamokra épül.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import config

# A tranzakciós díj alapértelmezett értéke (10 bázispont = 0.1%).
DEFAULT_TRANSACTION_FEE_PCT: float = config.DEFAULT_TRANSACTION_FEE_PCT

# Numerikus tolerancia.
_EPS: float = 1e-9

# Az XIRR-kereséshez használt rátatartomány és iterációszám.
_XIRR_LOW_RATE: float = -0.9999
_XIRR_HIGH_RATE: float = 10.0
_XIRR_MAX_ITERATIONS: int = 200
_XIRR_TOLERANCE: float = 1e-6


@dataclass
class Portfolio:
    """Egyetlen szimulációs alany (időzítési stratégia) portfólió-állapota.

    Attributes:
        cash: A szabad készpénz (dry powder).
        asset_units: A birtokolt eszköz (az egyetlen ETF) darabszáma.
        total_value: A portfólió összértéke (készpénz + eszköz értéke).
    """

    initial_capital: float
    cash: float = field(init=False)
    asset_units: float = field(init=False, default=0.0)
    total_value: float = field(init=False)

    def __init__(self, initial_capital: float) -> None:
        """Inicializálja a portfóliót a megadott induló tőkével.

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
        self.total_value = float(initial_capital)

    def update_prices_and_add_dca(
        self,
        current_price: float,
        cycle_contribution_amount: float,
    ) -> float:
        """Hozzáadja a ciklus befizetését a készpénzhez, frissíti az összértéket.

        Args:
            current_price: Az eszköz aktuális egységára.
            cycle_contribution_amount: Az adott ciklusban befizetett összeg.

        Returns:
            A frissítés utáni portfólió-összérték.

        Raises:
            ValueError: Ha az ár vagy a befizetés negatív.
        """
        if current_price < 0.0:
            raise ValueError(f"Az ár nem lehet negatív, kapott: {current_price!r}.")
        if cycle_contribution_amount < 0.0:
            raise ValueError(
                f"A befizetés nem lehet negatív, kapott: {cycle_contribution_amount!r}."
            )

        self.cash += float(cycle_contribution_amount)
        self.total_value = self.cash + (self.asset_units * float(current_price))
        return self.total_value

    def execute_allocation(
        self,
        target_invested_ratio: float,
        current_price: float,
        transaction_fee_pct: float = DEFAULT_TRANSACTION_FEE_PCT,
    ) -> float:
        """A portfóliót a megadott befektetési arány felé mozgatja.

        Args:
            target_invested_ratio: A befektetni kívánt hányad (0.0-1.0).
            current_price: Az eszköz aktuális egységára.
            transaction_fee_pct: A tranzakciós díj aránya.

        Returns:
            A végrehajtás utáni portfólió-összérték.

        Raises:
            ValueError: Ha az ár nem pozitív, vagy a díj érvénytelen.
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

        target_ratio = float(np.clip(target_invested_ratio, 0.0, 1.0))

        self.total_value = self.cash + (self.asset_units * current_price)

        target_asset_value = self.total_value * target_ratio
        current_asset_value = self.asset_units * current_price
        delta_value = target_asset_value - current_asset_value

        if abs(delta_value) < 1e-9:
            self.total_value = self.cash + (self.asset_units * current_price)
            return self.total_value

        if delta_value > 0.0:
            cash_needed = delta_value / (1.0 - transaction_fee_pct)
            cash_spent = min(cash_needed, self.cash)
            if cash_spent <= 0.0:
                self.total_value = self.cash + (self.asset_units * current_price)
                return self.total_value

            fee = cash_spent * transaction_fee_pct
            asset_value_bought = cash_spent - fee
            self.cash -= cash_spent
            self.asset_units += asset_value_bought / current_price
        else:
            asset_value_sold = min(-delta_value, current_asset_value)
            if asset_value_sold <= 0.0:
                self.total_value = self.cash + (self.asset_units * current_price)
                return self.total_value

            fee = asset_value_sold * transaction_fee_pct
            self.asset_units -= asset_value_sold / current_price
            self.cash += asset_value_sold - fee

        if abs(self.asset_units) < 1e-12:
            self.asset_units = 0.0
        if abs(self.cash) < 1e-12:
            self.cash = 0.0

        self.total_value = self.cash + (self.asset_units * current_price)
        return self.total_value

    def snapshot(self, current_price: float) -> dict[str, float]:
        """Pillanatkép a portfólió állapotáról.

        Args:
            current_price: Az eszköz aktuális egységára.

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


def _xirr(cashflows: list[tuple[pd.Timestamp, float]]) -> float:
    """Pénzáramlás-alapú (XIRR-szerű) évesített hozamot becsül bisekcióval.

    Args:
        cashflows: (dátum, összeg) páros lista; a kifizetések (befizetések)
            negatív, a bevételek (végérték) pozitív előjelűek.

    Returns:
        Az évesített ráta (pl. 0.08 == 8%), vagy 0.0, ha nem számolható
        (kevesebb mint 2 pénzáramlás, vagy a keresett tartományban nincs gyök).
    """
    if len(cashflows) < 2:
        return 0.0

    t0 = cashflows[0][0]

    def npv(rate: float) -> float:
        total = 0.0
        for dt, amount in cashflows:
            years = (dt - t0).days / config.DAYS_PER_YEAR
            total += amount / ((1.0 + rate) ** years)
        return total

    low, high = _XIRR_LOW_RATE, _XIRR_HIGH_RATE
    npv_low, npv_high = npv(low), npv(high)
    if npv_low * npv_high > 0.0:
        return 0.0

    mid = 0.0
    for _ in range(_XIRR_MAX_ITERATIONS):
        mid = (low + high) / 2.0
        npv_mid = npv(mid)
        if abs(npv_mid) < _XIRR_TOLERANCE:
            return mid
        if npv_low * npv_mid < 0.0:
            high = mid
        else:
            low = mid
            npv_low = npv_mid
    return mid


def calculate_performance_metrics(history_df: pd.DataFrame) -> dict[str, float]:
    """A szimuláció eredményeiből teljesítménymetrikákat számol.

    Args:
        history_df: DataFrame, amelynek tartalmaznia kell a `Date` és a
            `Total_Value` oszlopokat. Opcionálisan `Contributed`,
            `Weekly_Contribution` és `Cash` oszlopokat is felhasznál, ha
            elérhetők.

    Returns:
        Az alábbi kulcsokat tartalmazó szótár:
            - ``total_return_pct``: Teljes hozam a befizetett tőkéhez mérve
              (vagy az első megfigyelt értékhez, ha nincs ``Contributed``).
            - ``annualized_return_pct``: Pénzáramlás-alapú (XIRR-szerű)
              évesített hozam.
            - ``max_drawdown_pct``: Legnagyobb visszaesés (nem pozitív érték).
            - ``sharpe_ratio`` / ``sortino_ratio``: Évesített, a befizetések
              hatásától megtisztított ciklusonkénti hozamokból számolva.
            - ``calmar_ratio``: Évesített hozam / |max drawdown|.
            - ``avg_cash_ratio_pct`` / ``max_cash_ratio_pct``: A készpénz
              átlagos/maximális aránya az idő függvényében (ha van `Cash`).
        Ha a bemenet nem elegendő a számításhoz, minden érték 0.0.

    Raises:
        KeyError: Ha a kötelező oszlopok hiányoznak a DataFrame-ből.
    """
    empty_result: dict[str, float] = {
        "total_return_pct": 0.0,
        "annualized_return_pct": 0.0,
        "max_drawdown_pct": 0.0,
        "sharpe_ratio": 0.0,
        "sortino_ratio": 0.0,
        "calmar_ratio": 0.0,
        "avg_cash_ratio_pct": 0.0,
        "max_cash_ratio_pct": 0.0,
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

    optional_columns = ["Contributed", "Weekly_Contribution", "Cash"]
    columns = ["Date", "Total_Value"] + [c for c in optional_columns if c in history_df.columns]
    df = history_df.loc[:, columns].copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Total_Value"] = pd.to_numeric(df["Total_Value"], errors="coerce")
    for column in ("Contributed", "Weekly_Contribution", "Cash"):
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
    if "Contributed" in df.columns:
        df["Contributed"] = df["Contributed"].ffill().bfill()
    df = df.dropna(subset=["Date", "Total_Value"]).sort_values("Date").reset_index(drop=True)

    if df.empty:
        return empty_result

    values = df["Total_Value"].to_numpy(dtype=float)
    if values.size < 2 or values[0] < 0.0:
        return empty_result

    # --- A ciklusonkénti nettó befizetés meghatározása (Weekly_Contribution
    #     előnyben, egyébként a Contributed halmozott oszlop differenciája) ---
    if "Weekly_Contribution" in df.columns:
        contributions = df["Weekly_Contribution"].fillna(0.0)
    elif "Contributed" in df.columns:
        contributions = df["Contributed"].diff()
        contributions.iloc[0] = df["Contributed"].iloc[0]
        contributions = contributions.fillna(0.0)
    else:
        contributions = None

    # --- Teljes hozam: a végérték és a befizetett tőke viszonya ---
    if "Contributed" in df.columns:
        total_contributed = float(df["Contributed"].iloc[-1])
        total_return = (
            (values[-1] - total_contributed) / total_contributed
            if total_contributed > 0.0
            else 0.0
        )
    else:
        total_return = (values[-1] / values[0]) - 1.0 if values[0] > 0.0 else 0.0

    # --- Évesített hozam: pénzáramlás-alapú (XIRR-szerű) becslés ---
    if contributions is not None:
        cashflows = [
            (dt, -float(amount))
            for dt, amount in zip(df["Date"], contributions)
            if amount > _EPS
        ]
        cashflows.append((df["Date"].iloc[-1], float(values[-1])))
        annualized_return = _xirr(cashflows)
    else:
        elapsed_days = (df["Date"].iloc[-1] - df["Date"].iloc[0]).days
        years = elapsed_days / config.DAYS_PER_YEAR
        if years > 0.0 and values[-1] > 0.0 and values[0] > 0.0:
            annualized_return = (values[-1] / values[0]) ** (1.0 / years) - 1.0
        else:
            annualized_return = 0.0

    # --- Max Drawdown: a futó csúcstól mért legnagyobb visszaesés ---
    running_max = np.maximum.accumulate(values)
    with np.errstate(divide="ignore", invalid="ignore"):
        drawdowns = np.where(running_max > 0.0, (values - running_max) / running_max, 0.0)
    max_drawdown = float(np.min(drawdowns)) if drawdowns.size > 0 else 0.0

    # --- Ciklusonkénti, befizetéstől megtisztított időhozamok ---
    if contributions is not None:
        prev_values = df["Total_Value"].shift(1)
        periodic_returns = (df["Total_Value"] - contributions) / prev_values - 1.0
        periodic_returns = periodic_returns.replace([np.inf, -np.inf], np.nan).dropna()
    else:
        periodic_returns = df["Total_Value"].pct_change().dropna()

    cycles_per_year = config.CYCLES_PER_YEAR
    risk_free_periodic = config.RISK_FREE_RATE_ANNUAL / cycles_per_year

    if periodic_returns.size >= 2:
        std_periodic = float(periodic_returns.std(ddof=1))
        excess_periodic = periodic_returns - risk_free_periodic
        sharpe = (
            float((excess_periodic.mean() / std_periodic) * np.sqrt(cycles_per_year))
            if std_periodic > 0.0
            else 0.0
        )

        downside = excess_periodic[excess_periodic < 0.0]
        downside_std = float(downside.std(ddof=1)) if downside.size >= 2 else 0.0
        sortino = (
            float((excess_periodic.mean() / downside_std) * np.sqrt(cycles_per_year))
            if downside_std > 0.0
            else 0.0
        )
    else:
        sharpe = 0.0
        sortino = 0.0

    calmar = annualized_return / abs(max_drawdown) if abs(max_drawdown) > _EPS else 0.0

    if "Cash" in df.columns:
        cash_ratio = (df["Cash"] / df["Total_Value"].replace(0.0, np.nan)).fillna(0.0)
        avg_cash_ratio = float(cash_ratio.mean())
        max_cash_ratio = float(cash_ratio.max())
    else:
        avg_cash_ratio = 0.0
        max_cash_ratio = 0.0

    return {
        "total_return_pct": total_return * 100.0,
        "annualized_return_pct": annualized_return * 100.0,
        "max_drawdown_pct": max_drawdown * 100.0,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "calmar_ratio": calmar,
        "avg_cash_ratio_pct": avg_cash_ratio * 100.0,
        "max_cash_ratio_pct": max_cash_ratio * 100.0,
    }


def calculate_deferral_success_rate(history_df: pd.DataFrame) -> float | None:
    """A halasztott (diszkrecionális készpénzben tartott) ciklusok
    "sikerességi arányát" becsüli: azon halasztások hányada, amelyeknél a
    következő ciklus ára alacsonyabb volt, mint a halasztás pillanatában
    (azaz a várakozás kedvezőbb belépési pontot eredményezett).

    Ez egy egyszerű, egy ciklusra tekintő közelítés, nem veszi figyelembe a
    tényleges befektetés időpontját; kizárólag összehasonlító célra
    használandó a profilok között.

    Args:
        history_df: A `Discretionary_Cash_Held` és `Current_Price` oszlopokat
            tartalmazó előzmény-DataFrame.

    Returns:
        A sikerességi arány (0.0-1.0), vagy `None`, ha a szükséges oszlopok
        hiányoznak, vagy nincs kiértékelhető halasztás.
    """
    required = {"Discretionary_Cash_Held", "Current_Price"}
    if not required.issubset(history_df.columns):
        return None

    df = history_df.loc[:, ["Discretionary_Cash_Held", "Current_Price"]].copy()
    df["Discretionary_Cash_Held"] = pd.to_numeric(df["Discretionary_Cash_Held"], errors="coerce")
    df["Current_Price"] = pd.to_numeric(df["Current_Price"], errors="coerce")

    deferred = df["Discretionary_Cash_Held"] > _EPS
    next_price = df["Current_Price"].shift(-1)
    eligible = deferred & next_price.notna()
    if int(eligible.sum()) == 0:
        return None

    favorable = next_price < df["Current_Price"]
    return float((favorable & eligible).sum() / eligible.sum())


def estimate_cash_drag_pct(avg_cash_ratio_pct: float, benchmark_annualized_return_pct: float) -> float:
    """Durva közelítés a készpénztartásból eredő évesített hozamveszteségre.

    Feltételezi, hogy az átlagosan készpénzben tartott hányad a benchmark
    (passzív DCA) évesített hozamát "veszíti el". Ez egy egyszerűsítő
    becslés, nem tényleges, realizált veszteség.

    Args:
        avg_cash_ratio_pct: Az átlagos készpénzarány százalékban.
        benchmark_annualized_return_pct: A benchmark évesített hozama
            százalékban.

    Returns:
        A becsült cash drag százalékban.
    """
    return (avg_cash_ratio_pct / 100.0) * benchmark_annualized_return_pct


def calculate_timing_alpha_pct(
    profile_total_return_pct: float, benchmark_total_return_pct: float
) -> float:
    """A profil teljes hozamának a benchmarkhoz (passzív DCA) mért többlete.

    Args:
        profile_total_return_pct: A profil teljes hozama százalékban.
        benchmark_total_return_pct: A benchmark teljes hozama százalékban.

    Returns:
        A Timing Alpha (hozamtöbblet) százalékban.
    """
    return profile_total_return_pct - benchmark_total_return_pct


if __name__ == "__main__":
    # Rövid füstteszt: egy egyszerű, emelkedő, majd visszaeső pálya, heti ciklusokkal.
    portfolio = Portfolio(initial_capital=0.0)
    neutral_price = 100.0
    rows: list[dict[str, float | pd.Timestamp]] = []
    contributed = 0.0
    for cycle in range(52):
        price = neutral_price + cycle * 0.5 - (10.0 if cycle == 30 else 0.0)
        portfolio.update_prices_and_add_dca(current_price=price, cycle_contribution_amount=100.0)
        contributed += 100.0
        portfolio.execute_allocation(target_invested_ratio=0.8, current_price=price)
        rows.append(
            {
                "Date": pd.Timestamp(2024, 5, 1) + pd.DateOffset(weeks=cycle),
                "Total_Value": portfolio.total_value,
                "Contributed": contributed,
                "Weekly_Contribution": 100.0,
                "Cash": portfolio.cash,
            }
        )

    history = pd.DataFrame(rows)
    print(history.tail())
    metrics = calculate_performance_metrics(history)
    for key, value in metrics.items():
        print(f"{key}: {value:.2f}")
