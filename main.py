"""A szimuláció belépési pontja: a 4 profit egy időhurokban futtatja.

Ez a modul köti össze az adatkezelést (`data_manager`), a pénzügyi motort
(`portfolio_math`), az AI döntéshozót (`llm_client`), a konfigurációt
(`config`), a profilokat (`profiles`) és az eredményrögzítést (`reporter`).

Fontos: a `Portfolio` osztály egyszerre egyetlen eszközt kezel, ezért az AI
`invested_ratio`-ját a profil *összesített* (ETF + aktív részvény)
befektetési korlátai közé szorítjuk. A halasztás (`halasztas_engedelyezve_honap`)
üzleti logikája egy későbbi fázis feladata.
"""

from __future__ import annotations

import logging
import re

from portfolio_math import Portfolio, calculate_performance_metrics
from profiles import InvestmentProfile
from reporter import SimulationReporter
from schemas import PortfolioDecision

import config
import data_manager
import llm_client
import profiles

logger = logging.getLogger(__name__)

# A szimulált globális ETF ticker-je (Vanguard FTSE All-World, Xetra).
TICKER: str = "VWCE.DE"


def _resolve_target_invested_ratio(
    decision: PortfolioDecision,
    profile: InvestmentProfile,
) -> float:
    """Az AI döntését a profil allokációs korlátai közé szorítja.

    A `Portfolio` egyszerre egy eszközt kezel, ezért az összesített
    befektetési arányt a következő intervallumra vágjuk:

        [etf_min_arany + reszveny_min_arany,
         min(etf_max_arany + reszveny_max_arany,
             1.0 - megengedett_max_keszpenz_arany)]

    Args:
        decision: Az AI által javasolt döntés.
        profile: Az aktuális befektetői profil.

    Returns:
        A végrehajtandó, 0.0 és 1.0 közé eső befektetési arány.
    """
    min_invested = profile.etf_min_arany + profile.reszveny_min_arany
    max_invested_assets = min(profile.etf_max_arany + profile.reszveny_max_arany, 1.0)
    max_invested_cash = 1.0 - profile.megengedett_max_keszpenz_arany
    max_invested = min(max_invested_assets, max_invested_cash)

    # Ha a korlátok ellentmondanának, óvatosan a minimumot vesszük alapul.
    if min_invested > max_invested:
        logger.warning(
            "A(z) '%s' profil allokációs korlátai ellentmondanak; "
            "a minimum arányt használjuk.",
            profile.nev,
        )
        max_invested = min_invested

    return max(min_invested, min(decision.invested_ratio, max_invested))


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
        # A teljes hozamhoz a halmozott befizetést nyilván kell tartani.
        total_contributed = profile.kezdeti_toke

        # --- Időhurok: hónapról hónapra ---
        for _, row in prices.iterrows():
            current_price = float(row["Close"])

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

            # 4) Az AI által kért allokáció végrehajtása (profilkorlátok közé vágva).
            target_ratio = _resolve_target_invested_ratio(decision, profile)
            portfolio.execute_allocation(
                target_invested_ratio=target_ratio,
                current_price=current_price,
            )

            # 5) Az állapot rögzítése.
            reporter.record_step(
                date=date_str,
                profile_name=profile.nev,
                total_value=portfolio.total_value,
                cash=portfolio.cash,
                asset_units=portfolio.asset_units,
                ai_reasoning=decision.reasoning_for_user,
                contributed=total_contributed,
                target_asset=decision.target_asset,
                current_price=current_price,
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
