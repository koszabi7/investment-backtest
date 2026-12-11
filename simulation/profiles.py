"""A szimuláció három időzítési stratégiáját leíró adatstruktúrák.

FONTOS TERMINOLÓGIA: a "core-satellite" elnevezés itt NEM eszközosztályokat
jelent (ETF vs. részvény – az eszközválasztás nem része a projektnek), hanem
azt, hogy a heti befektetési keret melyik részéről dönthet a stratégia:

    - Nem diszkrecionális (mechanikus DCA-) komponens: a heti keret rögzített
      hányada, amely minden ciklusban automatikusan befektetésre kerül. A
      stratégia (szabályalapú vagy LLM) ehhez nem nyúlhat.
    - Diszkrecionális (taktikai) komponens: a heti keret fennmaradó hányada
      és az ebből felhalmozott készpénz. Csak erről dönthet a stratégia:
      befekteti most, vagy visszatartja egy későbbi ciklusra.

Minden arány a teljes portfólió értékének vagy a heti keretnek 0.0 és 1.0
közötti hányadát jelenti (pl. 0.2 == 20%).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import config

# Numerikus tolerancia az arányok ellenőrzéséhez.
_EPS: float = 1e-9

StrategyType = Literal["passive", "rule_based", "llm"]


@dataclass(frozen=True, slots=True)
class InvestmentProfile:
    """Egy időzítési stratégia pénzügyi és viselkedési kereteit leíró struktúra.

    Attributes:
        nev: A profil emberi olvasásra szánt elnevezése.
        strategy_type: A diszkrecionális komponensről döntő mechanizmus:
            "passive" (nincs döntés, mindig teljes befektetés), "rule_based"
            (szabályalapú, LLM nélküli időzítés) vagy "llm" (a 6. pontban
            leírt kétügynökös LLM-rendszer).
        kezdeti_toke: A szimuláció induló tőkéje.
        heti_befizetes: A heti rendszeres befizetés (DCA-keret).
        diszkrecionalis_arany: A heti keret azon hányada, amelyről a
            stratégia dönthet (0.0 = tiszta DCA, 1.0 = a teljes keret
            diszkrecionális).
        megengedett_max_keszpenz_arany: A portfólió azon maximális hányada,
            amelyet készpénzben (dry powder) lehet tartani. `None` esetén
            nincs limit.
        halasztas_engedelyezve_ciklus: A megengedett halasztás hossza
            egymást követő ciklusokban. `None` esetén nincs korlát.
        eladas_engedelyezve: Engedélyezett-e a korábban megvett eszköz
            eladása (időzítés célból).
    """

    nev: str
    strategy_type: StrategyType
    kezdeti_toke: float
    heti_befizetes: float
    diszkrecionalis_arany: float
    megengedett_max_keszpenz_arany: float | None
    halasztas_engedelyezve_ciklus: int | None
    eladas_engedelyezve: bool

    def __post_init__(self) -> None:
        """A profil konzisztenciájának ellenőrzése létrehozás után."""
        self._validate()

    def _validate(self) -> None:
        """Hibát dob, ha a profil értékei önmagukban ellentmondásosak."""
        if not 0.0 <= self.diszkrecionalis_arany <= 1.0:
            raise ValueError(
                f"[{self.nev}] A diszkrecionalis_arany értéke 0.0 és 1.0 közé "
                f"kell essen, kapott: {self.diszkrecionalis_arany!r}."
            )
        if self.kezdeti_toke < 0.0:
            raise ValueError(f"[{self.nev}] A kezdeti_toke nem lehet negatív.")
        if self.heti_befizetes < 0.0:
            raise ValueError(f"[{self.nev}] A heti_befizetes nem lehet negatív.")

        if (
            self.megengedett_max_keszpenz_arany is not None
            and not 0.0 <= self.megengedett_max_keszpenz_arany <= 1.0
        ):
            raise ValueError(
                f"[{self.nev}] A megengedett_max_keszpenz_arany értéke 0.0 és "
                f"1.0 közé kell essen, kapott: "
                f"{self.megengedett_max_keszpenz_arany!r}."
            )
        if (
            self.halasztas_engedelyezve_ciklus is not None
            and self.halasztas_engedelyezve_ciklus < 0
        ):
            raise ValueError(
                f"[{self.nev}] A halasztas_engedelyezve_ciklus nem lehet negatív."
            )

        # A passzív stratégiának nincs diszkrecionális komponense: mindig a
        # teljes keretet befekteti, ezért nincs mit időzíteni vagy halasztani.
        if self.strategy_type == "passive":
            if self.diszkrecionalis_arany > _EPS:
                raise ValueError(
                    f"[{self.nev}] A 'passive' stratégiának nem lehet "
                    f"diszkrecionalis_arany-a."
                )
            if self.halasztas_engedelyezve_ciklus:
                raise ValueError(
                    f"[{self.nev}] A 'passive' stratégiánál nem engedélyezett "
                    f"halasztás."
                )


# ---------------------------------------------------------------------------
# A szimuláció 3 profilja (azonos kezdőtőkével és heti kerettel versenyeznek)
# ---------------------------------------------------------------------------

# 1) Baseline (passzív DCA): a teljes heti keret minden ciklusban befektetésre
#    kerül; nincs időzítés, nincs diszkrecionális komponens.
BASELINE_PROFILE: InvestmentProfile = InvestmentProfile(
    nev="Baseline (Passzív DCA)",
    strategy_type="passive",
    kezdeti_toke=0.0,
    heti_befizetes=100.0,
    diszkrecionalis_arany=0.0,
    megengedett_max_keszpenz_arany=None,
    halasztas_engedelyezve_ciklus=None,
    eladas_engedelyezve=False,
)

# 2) Szabályalapú időzítési stratégia: az LLM-profil közvetlen kontrollcsoportja.
#    Ugyanazt a diszkrecionális/nem diszkrecionális felosztást és
#    kényszerfeltételeket használja, mint az LLM-profil, így a két stratégia
#    közvetlenül összehasonlítható. A döntést egy tisztán matematikai,
#    mozgóátlag-alapú szabály hozza (ld. timing.MovingAverageStrategy).
RULE_BASED_PROFILE: InvestmentProfile = InvestmentProfile(
    nev="Szabályalapú időzítés (mozgóátlag)",
    strategy_type="rule_based",
    kezdeti_toke=0.0,
    heti_befizetes=100.0,
    diszkrecionalis_arany=config.DEFAULT_DISCRETIONARY_RATIO,
    megengedett_max_keszpenz_arany=config.DEFAULT_MAX_CASH_RATIO,
    halasztas_engedelyezve_ciklus=config.DEFAULT_MAX_DEFERRAL_CYCLES,
    eladas_engedelyezve=config.DEFAULT_ALLOW_SELLING,
)

# 3) LLM-vezérelt időzítési stratégia: a diszkrecionális komponens
#    időzítéséről a kétügynökös LLM-rendszer (Elemző + Döntéshozó) dönt. A
#    diszkrecionalis_arany állításával reprodukálható a korábbi "Kísérlet 2"
#    (alacsony/nulla diszkrecionális hányad) és "Kísérlet 3" (magas
#    diszkrecionális hányad) beállítás is.
LLM_PROFILE: InvestmentProfile = InvestmentProfile(
    nev="LLM-vezérelt időzítés",
    strategy_type="llm",
    kezdeti_toke=0.0,
    heti_befizetes=100.0,
    diszkrecionalis_arany=config.DEFAULT_DISCRETIONARY_RATIO,
    megengedett_max_keszpenz_arany=config.DEFAULT_MAX_CASH_RATIO,
    halasztas_engedelyezve_ciklus=config.DEFAULT_MAX_DEFERRAL_CYCLES,
    eladas_engedelyezve=config.DEFAULT_ALLOW_SELLING,
)

ALL_PROFILES: tuple[InvestmentProfile, ...] = (
    BASELINE_PROFILE,
    RULE_BASED_PROFILE,
    LLM_PROFILE,
)


if __name__ == "__main__":
    for profile in ALL_PROFILES:
        print(
            f"{profile.nev}: stratégia={profile.strategy_type}, "
            f"diszkrecionális arány={profile.diszkrecionalis_arany:.0%}, "
            f"max készpénz={profile.megengedett_max_keszpenz_arany}, "
            f"max halasztás={profile.halasztas_engedelyezve_ciklus} ciklus, "
            f"eladás={profile.eladas_engedelyezve}"
        )
