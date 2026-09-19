"""Időzítési (market timing) logika a szimulációhoz.

Ez a modul dönti el, hogy egy adott hónapban érdemes-e befektetni a friss
befizetést, vagy inkább készpénzben (dry powder) tartani. A döntéshez számon
tartja, hány egymást követő hónapban gyűlt csak a készpénz, és legfeljebb a
profilban engedélyezett ideig (`halasztas_engedelyezve_honap`) engedi a
halasztást.

A halasztási keret elfogyása után a portfóliónak legalább a friss havi
befizetést be kell fektetnie; a korábban felhalmozott készpénz azonban tovább
várhat egy kedvezőbb belépési pontra. A felhalmozott készpénzt akkor fektetjük
be, amikor a piaci jelzés vételi lehetőséget mutat (visszaesés a visszatekintő
csúcshoz képest), vagy amikor az AI a profil befektetési sávjának tetejét kéri.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from profiles import InvestmentProfile

# A vételi jelzéshez használt visszatekintési ablak hónapokban.
DEFAULT_LOOKBACK_MONTHS: int = 12

# Ekkora visszaesés a visszatekintő csúcstól már vételi jelzésnek számít.
DEFAULT_DIP_THRESHOLD: float = 0.05

# Ekkora eltérést tekintünk elhanyagolhatónak.
_EPS: float = 1e-9


@dataclass(frozen=True, slots=True)
class TimingDecision:
    """Egy hónap időzítési döntésének eredménye.

    Attributes:
        target_invested_ratio: A hónap végére elérni kívánt befektetési arány.
        deferred: Igaz, ha ebben a hónapban nem történt új befektetés, a
            befizetés készpénzben maradt.
        deploy_dry_powder: Igaz, ha a felhalmozott készpénz befektetése ebben
            a hónapban megtörténik.
        months_deferred: A döntés utáni, egybefüggő halasztott hónapok száma.
        reason: Emberi olvasásra szánt indoklás (a CSV-be is bekerül).
    """

    target_invested_ratio: float
    deferred: bool
    deploy_dry_powder: bool
    months_deferred: int
    reason: str


def evaluate_entry_signal(
    prices: Sequence[float],
    lookback_months: int = DEFAULT_LOOKBACK_MONTHS,
    dip_threshold: float = DEFAULT_DIP_THRESHOLD,
) -> tuple[bool, str]:
    """Megvizsgálja, hogy a jelenlegi ár vételi lehetőséget jelez-e.

    A jelzés akkor igaz, ha a jelenlegi ár legalább `dip_threshold` aránnyal a
    megelőző `lookback_months` hónap legmagasabb ára alatt van. A jelzés csak
    a már megfigyelt (múltbeli) árakat használja, tehát nem okoz look-ahead
    torzítást.

    Args:
        prices: Az eddig megfigyelt havi árak, a jelenlegivel együtt.
        lookback_months: A visszatekintési ablak hossza hónapokban.
        dip_threshold: A visszaesés küszöbértéke (pl. 0.05 = 5%).

    Returns:
        A (jelzés, indoklás) páros.
    """
    if len(prices) < 2:
        return False, "Nincs elég előzményár a jelzéshez."

    current_price = float(prices[-1])
    window = (
        [float(price) for price in prices[-lookback_months:]]
        if lookback_months > 0
        else [current_price]
    )
    recent_peak = max(window)
    if recent_peak <= 0.0:
        return False, "Érvénytelen előzményár."

    drawdown = (current_price - recent_peak) / recent_peak
    if drawdown <= -abs(dip_threshold):
        return True, (
            f"Vételi jelzés: az ár {abs(drawdown):.1%}-kal a megelőző "
            f"{len(window)} havi csúcs alatt van."
        )
    return False, (
        f"Az ár csak {abs(drawdown):.1%}-kal van a megelőző {len(window)} havi "
        f"csúcs alatt; várakozás kedvezőbb belépési pontra."
    )


class TimingController:
    """Egy profil időzítési állapotát és havi döntéseit kezeli.

    Attributes:
        profile: A kezelt befektetői profil.
        max_deferred_months: A maximálisan engedett, egybefüggő halasztott
            hónapok száma (0, ha az időzítés ki van kapcsolva).
        months_deferred: Az aktuálisan egybefüggő halasztott hónapok száma.
    """

    def __init__(
        self,
        profile: InvestmentProfile,
        lookback_months: int = DEFAULT_LOOKBACK_MONTHS,
        dip_threshold: float = DEFAULT_DIP_THRESHOLD,
    ) -> None:
        """Inicializálja az időzítés állapotát a profil beállításai alapján.

        Args:
            profile: A befektetői profil (az időzítés engedélyezése és a
                halasztási keret innen származik).
            lookback_months: A vételi jelzés visszatekintési ablaka.
            dip_threshold: A vételi jelzés visszaesési küszöbe.
        """
        self.profile = profile
        self.lookback_months = lookback_months
        self.dip_threshold = dip_threshold
        self.max_deferred_months = (
            max(0, profile.halasztas_engedelyezve_honap)
            if profile.idozites_engedelyezve
            else 0
        )
        self.months_deferred = 0

    def decide(
        self,
        *,
        requested_ratio: float,
        max_ratio: float,
        total_value: float,
        asset_value: float,
        monthly_dca: float,
        prices: Sequence[float],
    ) -> TimingDecision:
        """Meghozza az adott hónap időzítési döntését.

        Args:
            requested_ratio: Az AI által kért, a profil sávjába szorított
                befektetési arány.
            max_ratio: A profil befektetési sávjának felső vége (a teljes
                befektetéshez tartozó arány).
            total_value: A portfólió összértéke a havi befizetés hozzáadása után.
            asset_value: Az eszközben tartott érték az aktuális áron.
            monthly_dca: Az adott hónap friss befizetése USD-ban.
            prices: Az eddig megfigyelt havi árak, a jelenlegivel együtt.

        Returns:
            A hónapra érvényes `TimingDecision`.
        """
        if total_value <= _EPS:
            self.months_deferred = 0
            return TimingDecision(
                target_invested_ratio=requested_ratio,
                deferred=False,
                deploy_dry_powder=False,
                months_deferred=0,
                reason="Nincs befektethető portfólióérték.",
            )

        current_ratio = asset_value / total_value

        # Időzítés nélkül (vagy nulla halasztási kerettel) mindig a kért arányt
        # hajtjuk végre; a készpénzplafont a profil sávja biztosítja.
        if self.max_deferred_months <= 0:
            self.months_deferred = 0
            return TimingDecision(
                target_invested_ratio=requested_ratio,
                deferred=False,
                deploy_dry_powder=False,
                months_deferred=0,
                reason="Időzítés nincs engedélyezve; a kért allokáció végrehajtása.",
            )

        # Az első hónapban nincs összehasonlítható előzményár.
        if len(prices) < 2:
            self.months_deferred = 0
            return TimingDecision(
                target_invested_ratio=requested_ratio,
                deferred=False,
                deploy_dry_powder=False,
                months_deferred=0,
                reason="Nincs elég előzményár; a kért allokáció végrehajtása.",
            )

        signal_ok, signal_reason = evaluate_entry_signal(
            prices,
            self.lookback_months,
            self.dip_threshold,
        )
        # Ha az AI a sáv tetejét kéri, nem akar készpénzt tartani: nem halasztunk.
        ai_wants_full = requested_ratio >= max_ratio - _EPS

        if signal_ok or ai_wants_full:
            reason = (
                "Az AI teljes befektetést kér; a felhalmozott készpénz befektetése."
                if ai_wants_full and not signal_ok
                else signal_reason
            )
            self.months_deferred = 0
            return TimingDecision(
                target_invested_ratio=max_ratio,
                deferred=False,
                deploy_dry_powder=current_ratio < max_ratio - _EPS,
                months_deferred=0,
                reason=reason,
            )

        if self.months_deferred >= self.max_deferred_months:
            # A halasztási keret elfogyott: legalább a friss havi befizetést
            # befektetjük, a korábban felhalmozott készpénz tovább várhat.
            dca_ratio = (asset_value + monthly_dca) / total_value
            target_ratio = min(max(dca_ratio, current_ratio), max_ratio)
            return TimingDecision(
                target_invested_ratio=target_ratio,
                deferred=False,
                deploy_dry_powder=False,
                months_deferred=self.months_deferred,
                reason=(
                    f"A {self.max_deferred_months} hónapos halasztási keret "
                    f"elfogyott: legalább a friss havi befizetést befektetjük, a "
                    f"felhalmozott készpénz tovább vár."
                ),
            )

        # Halasztás: a friss befizetés is készpénzben marad.
        self.months_deferred += 1
        return TimingDecision(
            target_invested_ratio=current_ratio,
            deferred=True,
            deploy_dry_powder=False,
            months_deferred=self.months_deferred,
            reason=(
                f"Halasztás ({self.months_deferred}/{self.max_deferred_months}): "
                f"{signal_reason}"
            ),
        )


if __name__ == "__main__":
    from profiles import KISERLET_1_PROFILE

    controller = TimingController(KISERLET_1_PROFILE)
    sample_prices: list[float] = []
    for month_index in range(9):
        sample_prices.append(90.0 if month_index == 7 else 100.0)
        timing_decision = controller.decide(
            requested_ratio=0.8,
            max_ratio=1.0,
            total_value=4000.0,
            asset_value=1000.0,
            monthly_dca=400.0,
            prices=sample_prices,
        )
        print(f"{month_index}. hónap: {timing_decision}")
