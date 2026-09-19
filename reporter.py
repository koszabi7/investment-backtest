"""A szimuláció eredményeinek gyűjtése és perzisztálása.

A `SimulationReporter` egyetlen szimulációs futás havi állapotait gyűjti
memóriában, majd Pandas DataFrame-ként CSV-be menti.
"""

from __future__ import annotations

import pandas as pd


class SimulationReporter:
    """Egyetlen szimulációs futás időbeli állapotait rögzíti.

    Attributes:
        history: A rögzített havi lépések listája; minden elem egy szótár,
            amely a portfólió pillanatképét és az AI indoklását tartalmazza.
    """

    def __init__(self) -> None:
        """Inicializálja az üres előzménylistát."""
        self.history: list[dict[str, object]] = []

    def record_step(
        self,
        date: str,
        profile_name: str,
        total_value: float,
        cash: float,
        asset_units: float,
        ai_reasoning: str,
        contributed: float,
        target_asset: str,
        current_price: float,
    ) -> None:
        """Egy havi lépés eredményét hozzáfűzi az előzményekhez.

        Args:
            date: A szimulációs hónap "YYYY-MM-DD" formátumban.
            profile_name: Az aktuális befektetői profil neve.
            total_value: A portfólió összértéke USD-ban.
            cash: A szabad készpénz USD-ban.
            asset_units: A birtokolt eszköz darabszáma.
            ai_reasoning: Az AI döntéséhez tartozó indoklás szövege.
            contributed: Az adott hónapig halmozottan befizetett tőke USD-ban
                (induló tőke + összes eddigi DCA).
            target_asset: Az AI által az adott hónapban választott eszköz
                ticker-je (pl. "VWCE" vagy "CASH").
            current_price: Az adott hónapban érvényes egységár USD-ban.
        """
        self.history.append(
            {
                "Date": date,
                "Profile": profile_name,
                "Total_Value": total_value,
                "Cash": cash,
                "Asset_Units": asset_units,
                "AI_Reasoning": ai_reasoning,
                "Contributed": contributed,
                "Target_Asset": target_asset,
                "Current_Price": current_price,
            }
        )

    def to_dataframe(self) -> pd.DataFrame:
        """A rögzített előzményeket Pandas DataFrame-ként adja vissza.

        Returns:
            A havi lépéseket tartalmazó DataFrame, vagy üres DataFrame, ha
            még nem történt rögzítés.
        """
        if not self.history:
            return pd.DataFrame()
        return pd.DataFrame(self.history)

    def save_to_csv(self, filename: str) -> None:
        """Az előzményeket CSV-fájlba menti.

        Args:
            filename: A célfájl neve (és útvonala).
        """
        dataframe = self.to_dataframe()
        # Az index nem hordoz információt, ezért nem mentjük.
        dataframe.to_csv(filename, index=False)
