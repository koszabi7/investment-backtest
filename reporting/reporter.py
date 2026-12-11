"""A szimuláció eredményeinek gyűjtése, perzisztálása és összehasonlítása.

A `SimulationReporter` egyetlen stratégia egyetlen futásának heti állapotait
gyűjti memóriában, majd Pandas DataFrame-ként CSV-be menti. A modul emellett
a profilok közötti összehasonlító táblázatot és portfólióérték-grafikont is
elkészíti (ld. `generate_comparison_report`).
"""

from __future__ import annotations

import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

logger = logging.getLogger(__name__)


class SimulationReporter:
    """Egyetlen stratégia egyetlen futásának heti állapotait rögzíti.

    Attributes:
        history: A rögzített heti ciklusok listája; minden elem egy szótár,
            amely a portfólió pillanatképét, az allokációt és (LLM-profilnál)
            az Elemző/Döntéshozó kimenetét tartalmazza.
    """

    def __init__(self) -> None:
        """Inicializálja az üres előzménylistát."""
        self.history: list[dict[str, object]] = []

    def record_step(
        self,
        *,
        date: str,
        profile_name: str,
        strategy_type: str,
        total_value: float,
        cash: float,
        asset_units: float,
        invested_ratio: float,
        current_price: float,
        contributed: float,
        weekly_contribution: float,
        non_discretionary_invested: float,
        discretionary_invested: float,
        discretionary_cash_held: float,
        divested_amount: float,
        cycles_deferred: int,
        decision_reasoning: str,
        user_message: str,
        analyst_sentiment: float | None,
        analyst_risk_level: str | None,
        model_used: str,
    ) -> None:
        """Egy heti ciklus eredményét hozzáfűzi az előzményekhez.

        Args:
            date: A ciklus "YYYY-MM-DD" formátumú dátuma.
            profile_name: Az aktuális időzítési stratégia neve.
            strategy_type: A stratégia típusa ("passive"/"rule_based"/"llm").
            total_value: A portfólió összértéke.
            cash: A szabad készpénz.
            asset_units: A birtokolt eszköz darabszáma.
            invested_ratio: A ciklus végén kialakult tényleges befektetési
                arány (eszközérték / összérték).
            current_price: Az adott ciklusban érvényes egységár.
            contributed: A ciklusig halmozottan befizetett tőke.
            weekly_contribution: Az adott ciklus heti befizetése.
            non_discretionary_invested: Az automatikusan befektetett összeg.
            discretionary_invested: A diszkrecionális összegből MOST
                befektetett rész.
            discretionary_cash_held: A ciklus végén visszatartott
                diszkrecionális készpénz (a következő ciklusra halmozódik).
            divested_amount: Az eladott eszközérték (ha engedélyezett).
            cycles_deferred: Az egybefüggő halasztott ciklusok száma.
            decision_reasoning: A döntés (szabály vagy LLM) indoklása.
            user_message: A felhasználónak szóló pszichológiai üzenet
                (csak LLM-profilnál nem üres).
            analyst_sentiment: Az Elemző ügynök piaci hangulat-értékelése,
                vagy `None`, ha nem LLM-profil.
            analyst_risk_level: Az Elemző ügynök kockázatszint-értékelése,
                vagy `None`, ha nem LLM-profil.
            model_used: A döntéshez használt modell azonosítója (vagy
                "n/a" nem-LLM profilnál).
        """
        self.history.append(
            {
                "Date": date,
                "Profile": profile_name,
                "Strategy_Type": strategy_type,
                "Total_Value": total_value,
                "Cash": cash,
                "Asset_Units": asset_units,
                "Invested_Ratio": invested_ratio,
                "Current_Price": current_price,
                "Contributed": contributed,
                "Weekly_Contribution": weekly_contribution,
                "Non_Discretionary_Invested": non_discretionary_invested,
                "Discretionary_Invested": discretionary_invested,
                "Discretionary_Cash_Held": discretionary_cash_held,
                "Divested_Amount": divested_amount,
                "Cycles_Deferred": cycles_deferred,
                "Decision_Reasoning": decision_reasoning,
                "User_Message": user_message,
                "Analyst_Sentiment": analyst_sentiment,
                "Analyst_Risk_Level": analyst_risk_level,
                "Model_Used": model_used,
            }
        )

    def to_dataframe(self) -> pd.DataFrame:
        """A rögzített előzményeket Pandas DataFrame-ként adja vissza."""
        if not self.history:
            return pd.DataFrame()
        return pd.DataFrame(self.history)

    def save_to_csv(self, filename: str) -> None:
        """Az előzményeket CSV-fájlba menti."""
        dataframe = self.to_dataframe()
        dataframe.to_csv(filename, index=False)


def generate_comparison_report(
    histories: dict[str, pd.DataFrame],
    metrics: dict[str, dict[str, float]],
    table_path: str,
    chart_path: str,
) -> pd.DataFrame:
    """Elkészíti a profilok közötti összehasonlító táblázatot és grafikont.

    Args:
        histories: Profilnevenkénti heti előzmény-DataFrame (a `Date` és
            `Total_Value` oszlopokkal legalább).
        metrics: Profilnevenkénti teljesítménymetrika-szótár (ld.
            `portfolio_math.calculate_performance_metrics`, kiegészítve az
            opcionális `deferral_success_rate_pct`, `cash_drag_pct` és
            `timing_alpha_pct` kulcsokkal, ha elérhetők).
        table_path: A CSV összehasonlító táblázat célfájlja.
        chart_path: A PNG grafikon célfájlja.

    Returns:
        Az összehasonlító táblázat DataFrame-ként (profilonként egy sor).
    """
    table = pd.DataFrame.from_dict(metrics, orient="index")
    table.index.name = "Profile"
    table.to_csv(table_path)
    logger.info("Összehasonlító táblázat mentve: %s", table_path)

    figure, axis = plt.subplots(figsize=(10, 6))
    for profile_name, history_df in histories.items():
        if history_df.empty:
            continue
        plot_df = history_df.loc[:, ["Date", "Total_Value"]].copy()
        plot_df["Date"] = pd.to_datetime(plot_df["Date"], errors="coerce")
        axis.plot(plot_df["Date"], plot_df["Total_Value"], label=profile_name)

    axis.set_title("Portfólióérték alakulása profilonként")
    axis.set_xlabel("Dátum")
    axis.set_ylabel("Portfólióérték")
    axis.legend()
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(chart_path, dpi=150)
    plt.close(figure)
    logger.info("Összehasonlító grafikon mentve: %s", chart_path)

    return table


if __name__ == "__main__":
    reporter = SimulationReporter()
    reporter.record_step(
        date="2024-05-08",
        profile_name="Baseline (Passzív DCA)",
        strategy_type="passive",
        total_value=100.0,
        cash=0.0,
        asset_units=1.0,
        invested_ratio=1.0,
        current_price=100.0,
        contributed=100.0,
        weekly_contribution=100.0,
        non_discretionary_invested=100.0,
        discretionary_invested=0.0,
        discretionary_cash_held=0.0,
        divested_amount=0.0,
        cycles_deferred=0,
        decision_reasoning="Passzív DCA: teljes heti keret befektetése.",
        user_message="",
        analyst_sentiment=None,
        analyst_risk_level=None,
        model_used="n/a",
    )
    print(reporter.to_dataframe())
