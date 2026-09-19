"""A szimuláció belépési pontja: a 4 profit egy időhurokban futtatja.

Ez a modul köti össze az adatkezelést (`data_manager`), a pénzügyi motort
(`portfolio_math`), az AI döntéshozót (`llm_client`), a konfigurációt
(`config`), a profilokat (`profiles`) és az eredményrögzítést (`reporter`).

Fontos: a `Portfolio` osztály egyszerre egyetlen eszközt kezel, ezért az AI
`invested_ratio`-ját a profil *összesített* (ETF + aktív részvény) befektetési
sávjába szorítjuk. A piacra lépés időzítését (halasztás, a felhalmozott
készpénz befektetése) a `timing.TimingController` végzi.
"""

from __future__ import annotations

import logging
import re

from portfolio_math import Portfolio, calculate_performance_metrics
from profiles import InvestmentProfile
from reporter import SimulationReporter
from schemas import PortfolioDecision
from timing import TimingController

import config
import data_manager
import llm_client
import profiles

logger = logging.getLogger(__name__)

# A szimulált globális ETF ticker-je (Vanguard FTSE All-World, Xetra).
TICKER: str = "VWCE.DE"


def _resolve_invested_band(profile: InvestmentProfile) -> tuple[float, float]:
    """A profil befektetési arányának [minimum, maximum] sávját adja vissza.

    A sáv az "időzítés nélküli" állapotra vonatkozik:
        - a minimumot az eszköz-minimumok és a megengedett maximális
          készpénzarány együtt adják (legalább ennyit be kell fektetni);
        - a maximum az eszköz-maximumok összege (legfeljebb 100%).

    Args:
        profile: Az aktuális befektetői profil.

    Returns:
        A (min_invested, max_invested) páros, ahol 0.0 <= min <= max <= 1.0.
    """
    min_assets = profile.etf_min_arany + profile.reszveny_min_arany
    min_cash_implied = 1.0 - profile.megengedett_max_keszpenz_arany
    min_invested = max(min_assets, min_cash_implied)
    max_invested = min(profile.etf_max_arany + profile.reszveny_max_arany, 1.0)

    # Ha a korlátok ellentmondanának, a maximumot tekintjük irányadónak.
    if min_invested > max_invested:
        logger.warning(
            "A(z) '%s' profil allokációs korlátai ellentmondanak; "
            "a maximum arányt használjuk felső korlátként.",
            profile.nev,
        )
        min_invested = max_invested

    return min_invested, max_invested


def _resolve_requested_ratio(
    decision: PortfolioDecision,
    band: tuple[float, float],
) -> float:
    """Az AI által kért befektetési arányt a profil sávjába szorítja.

    Args:
        decision: Az AI által javasolt döntés.
        band: A profil (minimum, maximum) befektetési sávja.

    Returns:
        A sávba szorított befektetési arány.
    """
    min_ratio, max_ratio = band
    return max(min_ratio, min(decision.invested_ratio, max_ratio))


def _safe_filename(profile_name: str) -> str:
    """A profil nevéből fájlbarát CSV-fájlnevet készít.

    Args:
        profile_name: A profil emberi olvasásra szánt neve.

    Returns:
        Az ékezet- és szóközmentesített, "_results.csv" végződésű fájlnév.
    """
    # Betűk, számok és magyar ékezetes karakterek maradhatnak, a többi "_".
    cleaned = re.sub(r"[^0-9A-Za-záéíóöőúüűÁÉÍÓÖŐÚÜŰ]+", "_", profile_name)
    cleaned = cleaned.strip("_")
    return f"{cleaned}_results.csv"


def run_simulation() -> dict[str, dict[str, float]]:
    """Lefuttatja a teljes szimulációt minden profilra.

    Returns:
        Profilnévenként a `calculate_performance_metrics` eredményét tartalmazó
        szótár. Üres szótár, ha nem érkezett árfolyam adat.
    """
    start_date = config.SIMULATION_START_DATE.isoformat()
    end_date = config.SIMULATION_END_DATE.isoformat()

    logger.info("Árfolyamok letöltése: %s (%s – %s)", TICKER, start_date, end_date)
    prices = data_manager.get_historical_prices(TICKER, start_date, end_date)

    if prices.empty:
        logger.error(
            "Nem érkezett árfolyam adat a(z) '%s' tickerhez; a szimuláció leáll.",
            TICKER,
        )
        return {}

    all_metrics: dict[str, dict[str, float]] = {}

    for profile in profiles.ALL_PROFILES:
        logger.info("Profil futtatása: %s", profile.nev)

        portfolio = Portfolio(initial_capital=profile.kezdeti_toke)
        reporter = SimulationReporter()
        timing = TimingController(profile)
        invested_band = _resolve_invested_band(profile)
        # A teljes hozamhoz a halmozott befizetést nyilván kell tartani.
        total_contributed = profile.kezdeti_toke
        # Az időzítési jelzés kizárólag a már megfigyelt árakat látja.
        price_history: list[float] = []

        # --- Időhurok: hónapról hónapra ---
        for _, row in prices.iterrows():
            current_price = float(row["Close"])
            price_history.append(current_price)

            # A dátum stringként és komponensekre bontva is kell.
            date_str = row["Date"].strftime("%Y-%m-%d")
            year = int(row["Date"].year)
            month = int(row["Date"].month)

            # 1) Az adott hónap mock hírösszefoglalója.
            market_news = data_manager.get_monthly_news(year, month)

            # 2) Az AI döntés kérése a portfólió pillanatképével.
            portfolio_state = portfolio.snapshot(current_price)
            decision = llm_client.get_ai_decision(
                profile_name=profile.nev,
                current_date=date_str,
                market_news=market_news,
                current_portfolio_state=portfolio_state,
            )

            # 3) Havi DCA hozzáadása és az ár frissítése.
            portfolio.update_prices_and_add_dca(
                current_price=current_price,
                monthly_dca_amount=profile.havi_befizetes,
            )
            total_contributed += profile.havi_befizetes

            # 4) Időzítési döntés: befektetünk, halasztunk, vagy a felhalmozott
            #    készpénzt fektetjük be?
            requested_ratio = _resolve_requested_ratio(decision, invested_band)
            asset_value = portfolio.asset_units * current_price
            timing_decision = timing.decide(
                requested_ratio=requested_ratio,
                max_ratio=invested_band[1],
                total_value=portfolio.total_value,
                asset_value=asset_value,
                monthly_dca=profile.havi_befizetes,
                prices=price_history,
            )
            logger.info("[%s] %s – %s", profile.nev, date_str, timing_decision.reason)

            # 5) Az allokáció végrehajtása az időzítéssel meghatározott aránnyal.
            portfolio.execute_allocation(
                target_invested_ratio=timing_decision.target_invested_ratio,
                current_price=current_price,
            )

            # 6) Az állapot rögzítése.
            executed_asset_value = portfolio.asset_units * current_price
            executed_ratio = (
                executed_asset_value / portfolio.total_value
                if portfolio.total_value > 0.0
                else 0.0
            )
            reporter.record_step(
                date=date_str,
                profile_name=profile.nev,
                total_value=portfolio.total_value,
                cash=portfolio.cash,
                asset_units=portfolio.asset_units,
                invested_ratio=executed_ratio,
                ai_reasoning=decision.reasoning_for_user,
                timing_reason=timing_decision.reason,
                contributed=total_contributed,
                target_asset=decision.target_asset,
                current_price=current_price,
                months_deferred=timing_decision.months_deferred,
            )

        # --- Kiértékelés és mentés ---
        history_df = reporter.to_dataframe()
        metrics = calculate_performance_metrics(history_df)
        all_metrics[profile.nev] = metrics

        print(f"\n=== {profile.nev} ===")
        print(f"  Teljes hozam:        {metrics['total_return_pct']:>8.2f} %")
        print(f"  CAGR:                {metrics['cagr_pct']:>8.2f} %")
        print(f"  Max Drawdown:        {metrics['max_drawdown_pct']:>8.2f} %")
        print(f"  Sharpe Ratio:        {metrics['sharpe_ratio']:>8.2f}")

        output_file = _safe_filename(profile.nev)
        reporter.save_to_csv(output_file)
        logger.info("Eredmény mentve: %s", output_file)

    return all_metrics


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    run_simulation()
