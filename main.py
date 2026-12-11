"""A szimuláció belépési pontja: a 3 időzítési stratégiát heti ciklusban futtatja.

Ez a modul köti össze az adatkezelést (`data_manager`), a pénzügyi motort
(`portfolio_math`), az időzítési logikát (`timing`), a kétügynökös AI
döntéshozót (`llm_client`), a konfigurációt (`config`), a stratégiákat
(`profiles`) és az eredményrögzítést (`reporter`).

FÓKUSZVÁLTÁS: a szimuláció egyetlen ETF-fel dolgozik; az AI (ahol releváns)
kizárólag a heti keret diszkrecionális részének időzítéséről dönt, nem
eszközről. A nem diszkrecionális rész minden ciklusban automatikusan
befektetésre kerül; a diszkrecionális rész sorsáról a `timing.CycleAllocator`
és a stratégia (szabályalapú vagy LLM) együtt dönt.

Minden futás naplózza a használt modellt, a profilokat és a teljes
konfigurációt egy `run_config_log.json` fájlba, a reprodukálhatóság
érdekében.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
from tqdm import tqdm

import config
from simulation import data_manager
from llm import client as llm_client
from news import store as news_store
from simulation import profiles
from reporting.html_report import build_html_report
from news.config import NewsConfig, load_news_config
from news.store import MissingNewsCacheError
from simulation.portfolio_math import (
    Portfolio,
    calculate_deferral_success_rate,
    calculate_performance_metrics,
    calculate_timing_alpha_pct,
    estimate_cash_drag_pct,
)
from simulation.profiles import InvestmentProfile
from reporting.report_records import CycleRecord, LLMCallLog
from reporting.reporter import SimulationReporter, generate_comparison_report
from simulation.timing import CycleAllocator, MovingAverageStrategy

logger = logging.getLogger(__name__)

_EPS: float = 1e-9

# Az összehasonlító táblázat, grafikon és a részletes heti HTML riport célfájljai.
RUNS_DIR: Path = Path("runs")
COMPARISON_TABLE_NAME: str = "Osszehasonlito_tablazat.csv"
COMPARISON_CHART_NAME: str = "Portfolioertek_alakulasa.png"
RUN_CONFIG_LOG_NAME: str = "run_config_log.json"
RUN_CONFIG_TXT_NAME: str = "config.txt"
HTML_REPORT_NAME: str = "Szimulacio_Reszletek.html"


def _safe_filename(profile_name: str) -> str:
    """A profil nevéből fájlbarát CSV-fájlnevet készít.

    Args:
        profile_name: A profil emberi olvasásra szánt neve.

    Returns:
        Az ékezet- és szóközmentesített, "_results.csv" végződésű fájlnév.
    """
    cleaned = re.sub(r"[^0-9A-Za-záéíóöőúüűÁÉÍÓÖŐÚÜŰ]+", "_", profile_name)
    cleaned = cleaned.strip("_")
    return f"{cleaned}_results.csv"


def _build_run_config() -> dict[str, object]:
    """Összeállítja a futás teljes konfigurációját a reprodukálhatósághoz."""
    model_profile = config.get_model_profile()
    news_cfg = load_news_config()
    return {
        "dev_mode": config.DEV_MODE,
        "model_profile": {
            "name": model_profile.name,
            "model_id": model_profile.model_id,
            "base_url": model_profile.base_url,
            "release_date": model_profile.release_date.isoformat(),
            "knowledge_cutoff": model_profile.knowledge_cutoff.isoformat(),
            "context_window_tokens": model_profile.context_window_tokens,
        },
        "llm_temperature": config.LLM_TEMPERATURE,
        "llm_seed": config.LLM_SEED,
        "llm_max_retries": config.LLM_MAX_RETRIES,
        "simulation_start_date": config.SIMULATION_START_DATE.isoformat(),
        "simulation_end_date": config.SIMULATION_END_DATE.isoformat(),
        "decision_frequency_days": config.DECISION_FREQUENCY_DAYS,
        "etf_ticker": config.ETF_TICKER,
        "price_lookback_cycles": config.PRICE_LOOKBACK_CYCLES,
        "dip_threshold": config.DIP_THRESHOLD,
        "moving_average_window_cycles": config.MOVING_AVERAGE_WINDOW_CYCLES,
        "default_max_cash_ratio": config.DEFAULT_MAX_CASH_RATIO,
        "default_max_deferral_cycles": config.DEFAULT_MAX_DEFERRAL_CYCLES,
        "default_allow_selling": config.DEFAULT_ALLOW_SELLING,
        "default_discretionary_ratio": config.DEFAULT_DISCRETIONARY_RATIO,
        "prior_decisions_context_n": config.PRIOR_DECISIONS_CONTEXT_N,
        "transaction_fee_pct": config.DEFAULT_TRANSACTION_FEE_PCT,
        "news_window_days": news_cfg.window_days,
        "news_candidates_per_week": news_cfg.candidates_per_week,
        "news_articles_per_week": news_cfg.articles_per_week,
        "news_reserved_output_tokens": news_cfg.reserved_output_tokens,
        "news_safety_margin": news_cfg.safety_margin,
        "profiles": [
            {
                "nev": profile.nev,
                "strategy_type": profile.strategy_type,
                "heti_befizetes": profile.heti_befizetes,
                "diszkrecionalis_arany": profile.diszkrecionalis_arany,
                "megengedett_max_keszpenz_arany": profile.megengedett_max_keszpenz_arany,
                "halasztas_engedelyezve_ciklus": profile.halasztas_engedelyezve_ciklus,
                "eladas_engedelyezve": profile.eladas_engedelyezve,
            }
            for profile in profiles.ALL_PROFILES
        ],
    }


def _create_run_dir() -> Path:
    """Létrehozza a futás saját, sorszámozott és dátumozott kimeneti mappáját.

    A mappa neve `run_<sorszám>_<ÉÉÉÉ-HH-NN_ÓÓPPMM>` (pl.
    `run_007_2026-10-03_143012`). A sorszám a `runs/` alatt meglévő
    mappák legnagyobb sorszámánál eggyel nagyobb, így mindig növekszik.

    Returns:
        Az újonnan létrehozott mappa elérési útja.
    """
    RUNS_DIR.mkdir(exist_ok=True)
    existing = [
        int(match.group(1))
        for path in RUNS_DIR.iterdir()
        if path.is_dir() and (match := re.match(r"run_(\d+)_", path.name))
    ]
    next_number = max(existing, default=0) + 1
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    run_dir = RUNS_DIR / f"run_{next_number:03d}_{stamp}"
    run_dir.mkdir()
    return run_dir


def _write_config_txt(run_dir: Path, run_config: dict[str, object]) -> None:
    """Ember által olvasható összefoglalót ír a futás beállításairól."""
    model = run_config["model_profile"]
    assert isinstance(model, dict)
    lines = [
        "SZIMULÁCIÓS FUTÁS KONFIGURÁCIÓJA",
        "=" * 34,
        f"Futás indítása:        {datetime.now().isoformat(timespec='seconds')}",
        f"Mappa:                 {run_dir.name}",
        "",
        "--- Modell ---",
        f"LLM profil:            {model['name']}",
        f"Modell:                {model['model_id']}",
        f"Végpont:               {model['base_url']}",
        f"Kiadás / tudás-cutoff: {model['release_date']} / {model['knowledge_cutoff']}",
        f"Kontextusablak:        {model['context_window_tokens']} token",
        f"Hőmérséklet / seed:    {run_config['llm_temperature']} / {run_config['llm_seed']}",
        f"DEV_MODE (mock LLM):   {run_config['dev_mode']}",
        "",
        "--- Időszak ---",
        f"Kezdet:                {run_config['simulation_start_date']}",
        f"Vég:                   {run_config['simulation_end_date']}",
        f"Döntési ciklus:        {run_config['decision_frequency_days']} nap",
        f"ETF:                   {run_config['etf_ticker']}",
        "",
        "--- Összes paraméter ---",
    ]
    for key, value in run_config.items():
        if key in ("model_profile", "profiles"):
            continue
        lines.append(f"{key}: {value}")
    lines.append("")
    lines.append("--- Profilok ---")
    profile_list = run_config["profiles"]
    assert isinstance(profile_list, list)
    for profile in profile_list:
        lines.append(json.dumps(profile, ensure_ascii=False))
    (run_dir / RUN_CONFIG_TXT_NAME).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _log_run_config(run_dir: Path) -> None:
    """Naplózza és a futás mappájába menti a futás konfigurációját."""
    run_config = _build_run_config()
    logger.info("Futási konfiguráció: %s", json.dumps(run_config, ensure_ascii=False))
    with open(run_dir / RUN_CONFIG_LOG_NAME, "w", encoding="utf-8") as config_file:
        json.dump(run_config, config_file, ensure_ascii=False, indent=2)
    _write_config_txt(run_dir, run_config)


def _run_profile(
    profile: InvestmentProfile,
    prices: pd.DataFrame,
    news_cfg: NewsConfig,
    profile_index: int = 1,
    profile_count: int = 1,
) -> tuple[pd.DataFrame, dict[str, float], list[CycleRecord]]:
    """Lefuttatja a teljes szimulációt egy időzítési stratégiára.

    A futás alatt egy élő (`tqdm`) folyamatjelzőt mutat a konzolon: melyik
    profil fut (hányadik a háromból), melyik heti ciklusnál áll, és – "llm"
    stratégiánál – hány LLM-hívás (Elemző + Döntéshozó) készült el a
    ciklusonként kettőre becsült összesből.

    Args:
        profile: A futtatandó stratégia.
        prices: Az ETF heti árfolyam-előzménye (`Date`, `Close` oszlopokkal).
        profile_index: A profil sorszáma a futtatási sorrendben (1-től).
        profile_count: A futtatandó profilok teljes száma.

    Returns:
        A (heti előzmény-DataFrame, teljesítménymetrikák, ciklusonkénti
        részletes `CycleRecord`-ok) hármas. Az utóbbi a `reporting/html_report.py`
        riportjához kell; a CSV-től függetlenül gyűlik.
    """
    logger.info("Profil futtatása: %s", profile.nev)
    model_profile = config.get_model_profile()

    portfolio = Portfolio(initial_capital=profile.kezdeti_toke)
    reporter = SimulationReporter()
    allocator = CycleAllocator(profile)
    rule_strategy = MovingAverageStrategy()

    price_history: list[float] = []
    prior_decisions: list[dict[str, object]] = []
    cycle_records: list[CycleRecord] = []
    total_contributed = profile.kezdeti_toke

    # Az "llm" stratégiánál pontosan 2 LLM-hívás (Elemző + Döntéshozó)
    # történik ciklusonként, ismétléstől függetlenül (a retry a hívás belső
    # ügye; egy ciklus mindig pontosan egy debug-bejegyzést ad ügynökenként).
    total_cycles = len(prices)
    expected_llm_calls = 2 * total_cycles if profile.strategy_type == "llm" else 0
    llm_calls_done = 0

    progress = tqdm(
        total=total_cycles,
        desc=f"[{profile_index}/{profile_count}] {profile.nev}",
        unit="hét",
    )

    # --- Időhurok: ciklusról ciklusra (heti) ---
    for _, row in prices.iterrows():
        current_price = float(row["Close"])
        price_history.append(current_price)

        cycle_date: pd.Timestamp = row["Date"]
        date_str = cycle_date.strftime("%Y-%m-%d")
        window_start = (cycle_date - pd.Timedelta(days=news_cfg.window_days)).date()
        window_end = cycle_date.date()

        # 1) A heti befizetés hozzáadása és az ár frissítése.
        portfolio.update_prices_and_add_dca(
            current_price=current_price,
            cycle_contribution_amount=profile.heti_befizetes,
        )
        total_contributed += profile.heti_befizetes

        asset_value_before = portfolio.asset_units * current_price
        total_value_before = portfolio.total_value
        invested_ratio_before = (
            asset_value_before / total_value_before if total_value_before > _EPS else 0.0
        )

        analyst_sentiment: float | None = None
        analyst_risk_level: str | None = None
        model_used = "n/a"
        divest_ratio = 0.0
        user_message = ""
        articles: list = []
        keep_accumulated_cash = False
        llm_calls: list[LLMCallLog] = []
        # A promptba bekerülő korábbi döntések pillanatképe (a riportban a
        # tényleges kontextust mutatja, nem a ciklus utáni, frissített listát).
        prior_decisions_snapshot: list[dict[str, object]] = []
        non_discretionary_budget = 0.0
        discretionary_budget = 0.0

        # 2) A diszkrecionális komponens időzítéséről a stratégia dönt.
        if profile.strategy_type == "passive":
            invest_ratio = 1.0
            reason = "Passzív DCA: teljes heti keret befektetése."
        elif profile.strategy_type == "rule_based":
            signal = rule_strategy.evaluate(price_history)
            invest_ratio = signal.invest_ratio
            reason = signal.reason
        elif profile.strategy_type == "llm":
            model_used = model_profile.model_id

            # Az Elemző ügynök csak a heti híreket látja. A hírek a
            # scripts/prepare_news.py által előre feltöltött lokális
            # cache-ből jönnek; a szimuláció futás közben SOSEM hív külső
            # hírforrást. Ha a hét hiányzik a cache-ből, ez hibát dob,
            # amit a run_simulation() hívója (a __main__ blokk) egyértelmű
            # üzenettel kezel.
            articles = news_store.load_week_articles(
                window_start, window_end, news_cfg.articles_dir
            )
            if not articles:
                # Hír nélküli hét (pl. GDELT-kiesés): nincs mire támaszkodni,
                # így LLM-hívás nélkül csak az adott heti összeget fektetjük
                # be; a korábban halasztott készpénz érintetlen marad.
                invest_ratio = 1.0
                keep_accumulated_cash = True
                reason = "Nincs elérhető hír erre a hétre: csak a heti összeg kerül befektetésre, a halasztott készpénz érintetlen (LLM-hívás nélkül)."
                model_used = "n/a (nincs hír)"
                logger.info("[%s] %s: nincs hír, csak a heti összeg kerül befektetésre.", profile.nev, date_str)
                expected_llm_calls -= 2
                assessment = None
            else:
                assessment = llm_client.get_analyst_assessment(
                    articles=articles,
                    window_start=window_start.isoformat(),
                    window_end=window_end.isoformat(),
                    debug_log=llm_calls,
                )
                analyst_sentiment = assessment.market_sentiment
                analyst_risk_level = assessment.risk_level

            discretionary_budget = (
                profile.heti_befizetes * profile.diszkrecionalis_arany
                + allocator.accumulated_discretionary_cash
            )
            non_discretionary_budget = profile.heti_befizetes * (
                1.0 - profile.diszkrecionalis_arany
            )
            prior_decisions_snapshot = list(
                prior_decisions[-config.PRIOR_DECISIONS_CONTEXT_N :]
            )

            if assessment is not None:
                # A Döntéshozó ügynök NEM látja a hírek szövegét, csak az
                # Elemző strukturált értékelését.
                decision = llm_client.get_timing_decision(
                    profile_name=profile.nev,
                    current_date=date_str,
                    current_price=current_price,
                    price_history=price_history,
                    lookback_cycles=config.PRICE_LOOKBACK_CYCLES,
                    portfolio_value=total_value_before,
                    invested_ratio=invested_ratio_before,
                    non_discretionary_budget=non_discretionary_budget,
                    discretionary_budget=discretionary_budget,
                    analyst_assessment=assessment,
                    prior_decisions=prior_decisions_snapshot,
                    selling_allowed=profile.eladas_engedelyezve,
                    debug_log=llm_calls,
                )
                invest_ratio = decision.invest_ratio
                divest_ratio = decision.divest_ratio
                reason = decision.reasoning
                user_message = decision.user_message
            prior_decisions.append(
                {"date": date_str, "invest_ratio": invest_ratio, "reasoning": reason}
            )
        else:
            raise ValueError(f"Ismeretlen strategy_type: {profile.strategy_type!r}")

        # 3) A nem diszkrecionális/diszkrecionális felosztás és a
        #    kényszerfeltételek (halasztási keret, készpénzlimit) alkalmazása.
        allocation = allocator.allocate(
            cycle_contribution=profile.heti_befizetes,
            invest_ratio=invest_ratio,
            total_value=portfolio.total_value,
            asset_value=asset_value_before,
            divest_ratio=divest_ratio,
            reason=reason,
            keep_accumulated_cash=keep_accumulated_cash,
        )
        logger.debug("[%s] %s – %s", profile.nev, date_str, allocation.reason)

        # 4) Az allokáció végrehajtása.
        target_asset_value = (
            asset_value_before
            + allocation.non_discretionary_invest
            + allocation.discretionary_invest
            - allocation.divest_amount
        )
        target_invested_ratio = (
            target_asset_value / portfolio.total_value if portfolio.total_value > _EPS else 0.0
        )
        portfolio.execute_allocation(
            target_invested_ratio=target_invested_ratio,
            current_price=current_price,
            transaction_fee_pct=config.DEFAULT_TRANSACTION_FEE_PCT,
        )

        # 5) Az állapot rögzítése.
        executed_asset_value = portfolio.asset_units * current_price
        executed_ratio = (
            executed_asset_value / portfolio.total_value
            if portfolio.total_value > _EPS
            else 0.0
        )
        reporter.record_step(
            date=date_str,
            profile_name=profile.nev,
            strategy_type=profile.strategy_type,
            total_value=portfolio.total_value,
            cash=portfolio.cash,
            asset_units=portfolio.asset_units,
            invested_ratio=executed_ratio,
            current_price=current_price,
            contributed=total_contributed,
            weekly_contribution=profile.heti_befizetes,
            non_discretionary_invested=allocation.non_discretionary_invest,
            discretionary_invested=allocation.discretionary_invest,
            discretionary_cash_held=allocation.discretionary_hold,
            divested_amount=allocation.divest_amount,
            cycles_deferred=allocation.cycles_deferred,
            decision_reasoning=allocation.reason,
            user_message=user_message,
            analyst_sentiment=analyst_sentiment,
            analyst_risk_level=analyst_risk_level,
            model_used=model_used,
        )

        # 6) A részletes (bemenet + kimenet + LLM-promptok/válaszok) rekord
        #    a reporting/html_report.py riporthoz; a CSV-től függetlenül gyűlik.
        cycle_records.append(
            CycleRecord(
                date=date_str,
                profile_name=profile.nev,
                strategy_type=profile.strategy_type,
                current_price=current_price,
                portfolio_value_before=total_value_before,
                invested_ratio_before=invested_ratio_before,
                weekly_contribution=profile.heti_befizetes,
                non_discretionary_budget=non_discretionary_budget,
                discretionary_budget_before=discretionary_budget,
                news_window=(
                    f"{window_start.isoformat()} – {window_end.isoformat()}"
                    if profile.strategy_type == "llm"
                    else None
                ),
                news_headlines=[
                    f"[{a.rank}] {a.title} — {a.domain} ({a.text_source}, {a.word_count} szó)"
                    for a in articles
                ],
                prior_decisions=prior_decisions_snapshot,
                invest_ratio=invest_ratio,
                divest_ratio=divest_ratio,
                reasoning=allocation.reason,
                user_message=user_message,
                non_discretionary_invested=allocation.non_discretionary_invest,
                discretionary_invested=allocation.discretionary_invest,
                discretionary_cash_held=allocation.discretionary_hold,
                divested_amount=allocation.divest_amount,
                cycles_deferred=allocation.cycles_deferred,
                total_value_after=portfolio.total_value,
                cash_after=portfolio.cash,
                invested_ratio_after=executed_ratio,
                llm_calls=llm_calls,
            )
        )

        # 7) Folyamatjelző frissítése: aktuális hét + eddigi LLM-hívások.
        llm_calls_done += len(llm_calls)
        postfix = {"hét": date_str}
        if profile.strategy_type == "llm":
            postfix["LLM hívások"] = f"{llm_calls_done}/{expected_llm_calls}"
        progress.set_postfix(postfix)
        progress.update(1)

    progress.close()

    history_df = reporter.to_dataframe()
    metrics = calculate_performance_metrics(history_df)

    deferral_success_rate = calculate_deferral_success_rate(history_df)
    metrics["deferral_success_rate_pct"] = (
        deferral_success_rate * 100.0 if deferral_success_rate is not None else float("nan")
    )

    return history_df, metrics, cycle_records


def run_simulation() -> dict[str, dict[str, float]]:
    """Lefuttatja a teljes szimulációt mindhárom időzítési stratégiára.

    Returns:
        Profilnévenként a teljesítménymetrikákat tartalmazó szótár. Üres
        szótár, ha nem érkezett árfolyam adat.
    """
    config.validate_simulation_window()
    run_dir = _create_run_dir()
    logger.info("Kimeneti mappa: %s", run_dir)
    _log_run_config(run_dir)

    start_date = config.SIMULATION_START_DATE.isoformat()
    end_date = config.SIMULATION_END_DATE.isoformat()

    logger.info(
        "Árfolyamok letöltése: %s (%s – %s, %d napos döntési ciklus)",
        config.ETF_TICKER,
        start_date,
        end_date,
        config.DECISION_FREQUENCY_DAYS,
    )
    prices = data_manager.get_historical_prices(config.ETF_TICKER, start_date, end_date)

    if prices.empty:
        logger.error(
            "Nem érkezett árfolyam adat a(z) '%s' tickerhez; a szimuláció leáll.",
            config.ETF_TICKER,
        )
        return {}

    news_cfg = load_news_config()

    histories: dict[str, pd.DataFrame] = {}
    all_metrics: dict[str, dict[str, float]] = {}
    all_cycle_records: list[CycleRecord] = []

    profile_count = len(profiles.ALL_PROFILES)
    for profile_index, profile in enumerate(profiles.ALL_PROFILES, start=1):
        history_df, metrics, cycle_records = _run_profile(
            profile, prices, news_cfg, profile_index=profile_index, profile_count=profile_count
        )
        histories[profile.nev] = history_df
        all_metrics[profile.nev] = metrics
        all_cycle_records.extend(cycle_records)

        print(f"\n=== {profile.nev} ===")
        print(f"  Teljes hozam:              {metrics['total_return_pct']:>8.2f} %")
        print(f"  Évesített hozam (XIRR):    {metrics['annualized_return_pct']:>8.2f} %")
        print(f"  Max Drawdown:              {metrics['max_drawdown_pct']:>8.2f} %")
        print(f"  Sharpe Ratio:              {metrics['sharpe_ratio']:>8.2f}")
        print(f"  Sortino Ratio:             {metrics['sortino_ratio']:>8.2f}")
        print(f"  Calmar Ratio:              {metrics['calmar_ratio']:>8.2f}")
        print(f"  Átlagos készpénzarány:     {metrics['avg_cash_ratio_pct']:>8.2f} %")
        print(f"  Maximális készpénzarány:   {metrics['max_cash_ratio_pct']:>8.2f} %")

        output_file = run_dir / _safe_filename(profile.nev)
        history_df.to_csv(output_file, index=False)
        logger.info("Eredmény mentve: %s", output_file)

    # --- Benchmarkhoz (passzív DCA) viszonyított mutatók ---
    baseline_metrics = all_metrics.get(profiles.BASELINE_PROFILE.nev)
    if baseline_metrics is not None:
        for metrics in all_metrics.values():
            metrics["timing_alpha_pct"] = calculate_timing_alpha_pct(
                metrics["total_return_pct"], baseline_metrics["total_return_pct"]
            )
            metrics["cash_drag_pct"] = estimate_cash_drag_pct(
                metrics["avg_cash_ratio_pct"], baseline_metrics["annualized_return_pct"]
            )

    generate_comparison_report(
        histories=histories,
        metrics=all_metrics,
        table_path=str(run_dir / COMPARISON_TABLE_NAME),
        chart_path=str(run_dir / COMPARISON_CHART_NAME),
    )
    logger.info(
        "Összehasonlító táblázat és grafikon elkészült: %s, %s",
        run_dir / COMPARISON_TABLE_NAME,
        run_dir / COMPARISON_CHART_NAME,
    )

    build_html_report(
        records=all_cycle_records,
        output_path=str(run_dir / HTML_REPORT_NAME),
        run_config=_build_run_config(),
    )
    logger.info("Részletes heti HTML riport elkészült: %s", run_dir / HTML_REPORT_NAME)

    return all_metrics


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    try:
        run_simulation()
    except MissingNewsCacheError as exc:
        # A szimuláció futás közben sosem hív külső hírforrást; ha egy hét
        # hiányzik a lokális cache-ből, itt egyértelmű üzenettel állunk le
        # (nem teljes traceback-kel), és megmondjuk, mit kell futtatni előbb.
        print(f"\n[HIBA] {exc}", file=sys.stderr)
        sys.exit(1)
