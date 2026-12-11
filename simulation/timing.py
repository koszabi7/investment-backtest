"""Piaci időzítési (market timing) logika a heti diszkrecionális keretre.

A heti befektetési keret két részre bomlik (ld. simulation/profiles.py):
    - Nem diszkrecionális (mechanikus DCA-) komponens: minden ciklusban
      automatikusan befektetésre kerül.
    - Diszkrecionális (taktikai) komponens: a stratégia (szabályalapú vagy
      LLM) dönt arról, hogy ebből (és a korábban felhalmozott készpénzből)
      mennyit fektet be MOST.

Ez a modul két, egymástól független részt tartalmaz:
    1. `MovingAverageStrategy`: a szabályalapú, LLM nélküli időzítési
       szabály (moduláris `TimingStrategy` Protocol, később bonyolultabb
       matematikai modellre cserélhető).
    2. `CycleAllocator`: a nem diszkrecionális/diszkrecionális felosztást,
       a felhalmozott készpénzt, az opcionális készpénzlimitet és az
       opcionális maximális halasztást kezeli. Ugyanezt az osztályt
       használja a szabályalapú ÉS az LLM-vezérelt profil is, így a két
       stratégia közvetlenül összehasonlítható.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import config
from simulation.profiles import InvestmentProfile

_EPS: float = 1e-9


@dataclass(frozen=True, slots=True)
class StrategySignal:
    """Egy szabályalapú stratégia egy ciklusra vonatkozó jelzése.

    Attributes:
        invest_ratio: A diszkrecionális összeg azon hányada, amelyet a
            stratégia MOST befektetne (0.0-1.0).
        reason: Emberi olvasásra szánt indoklás.
    """

    invest_ratio: float
    reason: str


class TimingStrategy(Protocol):
    """Egy szabályalapú időzítési stratégia interfésze."""

    def evaluate(self, price_history: Sequence[float]) -> StrategySignal:
        """Jelzést ad a diszkrecionális összeg időzítéséről az árelőzmény alapján."""
        ...


@dataclass(frozen=True, slots=True)
class MovingAverageStrategy:
    """Egyszerű mozgóátlag-alapú időzítési szabály.

    Ha az árfolyam a mozgóátlaga alatt vagy azon van, a diszkrecionális
    összeget (és a felhalmozott készpénzt) befektetjük; ha felette van,
    visszatartjuk. Az ablakhossz paraméter, hogy a szabály később
    bonyolultabb matematikai modellre legyen cserélhető.

    Attributes:
        window: A mozgóátlag ablakhossza ciklusokban.
    """

    window: int = config.MOVING_AVERAGE_WINDOW_CYCLES

    def evaluate(self, price_history: Sequence[float]) -> StrategySignal:
        """Az árfolyam és a mozgóátlag összevetése alapján dönt.

        Args:
            price_history: Az eddig megfigyelt árak, a jelenlegivel együtt
                (csak múltbeli adat, look-ahead bias nélkül).

        Returns:
            A ciklusra vonatkozó `StrategySignal`.
        """
        if len(price_history) < 2:
            return StrategySignal(1.0, "Nincs elég előzményár; teljes befektetés.")

        window_prices = price_history[-self.window :]
        moving_average = sum(window_prices) / len(window_prices)
        current_price = price_history[-1]

        if moving_average <= 0.0:
            return StrategySignal(1.0, "Érvénytelen mozgóátlag; teljes befektetés.")

        if current_price <= moving_average:
            return StrategySignal(
                1.0,
                f"Ár ({current_price:.2f}) a {len(window_prices)} ciklusos "
                f"mozgóátlag ({moving_average:.2f}) alatt/azon van: befektetés.",
            )
        return StrategySignal(
            0.0,
            f"Ár ({current_price:.2f}) a {len(window_prices)} ciklusos "
            f"mozgóátlag ({moving_average:.2f}) felett van: visszatartás.",
        )


@dataclass(slots=True)
class CycleAllocation:
    """Egy döntési ciklus végrehajtandó allokációjának eredménye.

    Attributes:
        non_discretionary_invest: Az automatikusan befektetett összeg.
        discretionary_invest: A diszkrecionális összegből MOST befektetett rész.
        discretionary_hold: A diszkrecionális összegből visszatartott rész
            (a következő ciklusra halmozódik).
        divest_amount: Az eladott eszközérték (csak ha a profil engedi).
        cycles_deferred: Az egybefüggő halasztott ciklusok száma e döntés után.
        reason: Emberi olvasásra szánt indoklás (a CSV-be is bekerül).
    """

    non_discretionary_invest: float
    discretionary_invest: float
    discretionary_hold: float
    divest_amount: float
    cycles_deferred: int
    reason: str


class CycleAllocator:
    """A nem diszkrecionális/diszkrecionális felosztást és a korlátokat kezeli.

    Egy-egy példány egyetlen profil egyetlen szimulációs futásának állapotát
    (felhalmozott készpénz, egybefüggő halasztott ciklusok száma) tartja
    nyilván.
    """

    def __init__(self, profile: InvestmentProfile) -> None:
        """Inicializálja az allokátort a profil beállításai alapján."""
        self.profile = profile
        self.accumulated_discretionary_cash: float = 0.0
        self.consecutive_deferrals: int = 0

    def allocate(
        self,
        *,
        cycle_contribution: float,
        invest_ratio: float,
        total_value: float,
        asset_value: float,
        divest_ratio: float = 0.0,
        reason: str = "",
        keep_accumulated_cash: bool = False,
    ) -> CycleAllocation:
        """Kiszámolja egy ciklus végrehajtandó allokációját.

        Args:
            cycle_contribution: Az adott ciklus heti befizetése.
            invest_ratio: A stratégia (szabályalapú vagy LLM) által kért,
                a diszkrecionális összegre vonatkozó befektetési arány.
            total_value: A portfólió összértéke a heti befizetés
                hozzáadása UTÁN, a jelen ciklus allokációja előtt.
            asset_value: Az eszközben tartott érték az aktuális áron, a
                jelen ciklus allokációja előtt.
            divest_ratio: A birtokolt eszközérték eladandó hányada (csak
                eladás-engedélyezett profilnál kerül figyelembevételre).
            reason: A stratégia indoklása; kényszerített döntés esetén
                felülíródik.
            keep_accumulated_cash: Ha igaz (pl. hír nélküli hét), csak az
                adott heti új diszkrecionális összeg kerül befektetésre; a
                korábban felhalmozott készpénz és a halasztási számláló
                érintetlen marad (a készpénzlimit továbbra is érvényes).

        Returns:
            A ciklusra vonatkozó `CycleAllocation`.
        """
        invest_ratio = max(0.0, min(1.0, invest_ratio))

        non_discretionary_invest = cycle_contribution * (
            1.0 - self.profile.diszkrecionalis_arany
        )
        discretionary_new = cycle_contribution * self.profile.diszkrecionalis_arany
        discretionary_pool = discretionary_new + self.accumulated_discretionary_cash

        forced_reason: str | None = None
        max_deferral = self.profile.halasztas_engedelyezve_ciklus
        if (
            not keep_accumulated_cash
            and max_deferral is not None
            and invest_ratio < 1.0 - _EPS
            and self.consecutive_deferrals >= max_deferral
        ):
            invest_ratio = 1.0
            forced_reason = (
                f"A {max_deferral} ciklusos halasztási keret elfogyott: a "
                f"felhalmozott diszkrecionális készpénz befektetése."
            )

        if keep_accumulated_cash:
            discretionary_invest = discretionary_new
            discretionary_hold = self.accumulated_discretionary_cash
        else:
            discretionary_invest = discretionary_pool * invest_ratio
            discretionary_hold = discretionary_pool - discretionary_invest

        max_cash_ratio = self.profile.megengedett_max_keszpenz_arany
        if max_cash_ratio is not None and total_value > _EPS:
            max_cash_allowed = total_value * max_cash_ratio
            if discretionary_hold > max_cash_allowed:
                overflow = max(0.0, discretionary_hold - max_cash_allowed)
                discretionary_invest += overflow
                discretionary_hold -= overflow
                if forced_reason is None:
                    forced_reason = (
                        f"A {max_cash_ratio:.0%}-os készpénzlimit miatt a "
                        f"visszatartott összeg egy része befektetésre kerül."
                    )

        divest_amount = 0.0
        if self.profile.eladas_engedelyezve and divest_ratio > _EPS:
            divest_amount = max(0.0, asset_value * min(divest_ratio, 1.0))

        self.accumulated_discretionary_cash = discretionary_hold
        if discretionary_hold <= _EPS:
            self.consecutive_deferrals = 0
        elif not keep_accumulated_cash:
            self.consecutive_deferrals += 1

        return CycleAllocation(
            non_discretionary_invest=non_discretionary_invest,
            discretionary_invest=discretionary_invest,
            discretionary_hold=discretionary_hold,
            divest_amount=divest_amount,
            cycles_deferred=self.consecutive_deferrals,
            reason=forced_reason or reason,
        )


if __name__ == "__main__":
    from simulation.profiles import LLM_PROFILE

    strategy = MovingAverageStrategy()
    allocator = CycleAllocator(LLM_PROFILE)
    sample_prices: list[float] = []
    for cycle_index in range(9):
        sample_prices.append(90.0 if cycle_index == 7 else 100.0)
        signal = strategy.evaluate(sample_prices)
        allocation = allocator.allocate(
            cycle_contribution=LLM_PROFILE.heti_befizetes,
            invest_ratio=signal.invest_ratio,
            total_value=1000.0,
            asset_value=500.0,
            reason=signal.reason,
        )
        print(f"{cycle_index}. ciklus: {signal} -> {allocation}")
