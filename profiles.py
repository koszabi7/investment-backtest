"""A szimuláció négy befektetői profilját (szimulációs alanyát) leíró adatstruktúrák.

Minden arány a teljes portfólió értékének 0.0 és 1.0 közötti hányadát jelenti
(pl. 0.2 == 20%).
"""

from __future__ import annotations

from dataclasses import dataclass

# Numerikus tolerancia az arányok összegének ellenőrzéséhez.
_EPS: float = 1e-9


@dataclass(frozen=True, slots=True)
class InvestmentProfile:
    """Egy befektetői profil pénzügyi és viselkedési kereteit leíró adatstruktúra.

    Attributes:
        nev: A profil emberi olvasásra szánt elnevezése.
        kezdeti_toke: A szimuláció induló tőkéje USD-ban.
        havi_befizetes: A havi rendszeres befizetés (DCA) USD-ban.
        megengedett_max_keszpenz_arany: A portfólió azon maximális hányada,
            amelyet készpénzben (dry powder) lehet tartani.
        idozites_engedelyezve: Engedélyezett-e a piacra lépés időzítése.
        halasztas_engedelyezve_honap: A megengedett halasztás hossza hónapban.
        etf_min_arany: Az ETF súlyának alsó korlátja.
        etf_max_arany: Az ETF súlyának felső korlátja.
        reszveny_min_arany: Az aktív részvény súlyának alsó korlátja.
        reszveny_max_arany: Az aktív részvény súlyának felső korlátja.
    """

    # --- Alap pénzügyi paraméterek ---
    nev: str
    kezdeti_toke: float
    havi_befizetes: float

    # --- Készpénz / időzítés (timing) ---
    megengedett_max_keszpenz_arany: float
    idozites_engedelyezve: bool
    halasztas_engedelyezve_honap: int

    # --- Eszközallokáció (ETF vs. aktív részvény) ---
    etf_min_arany: float
    etf_max_arany: float
    reszveny_min_arany: float
    reszveny_max_arany: float

    def __post_init__(self) -> None:
        """A profil konzisztenciájának ellenőrzése létrehozás után."""
        self._validate()

    def _validate(self) -> None:
        """Hibát dob, ha a profil értékei önmagukban ellentmondásosak."""
        ratio_fields: dict[str, float] = {
            "megengedett_max_keszpenz_arany": self.megengedett_max_keszpenz_arany,
            "etf_min_arany": self.etf_min_arany,
            "etf_max_arany": self.etf_max_arany,
            "reszveny_min_arany": self.reszveny_min_arany,
            "reszveny_max_arany": self.reszveny_max_arany,
        }
        for field_name, value in ratio_fields.items():
            if not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"[{self.nev}] A(z) '{field_name}' értéke 0.0 és 1.0 közé kell "
                    f"essen, kapott: {value!r}."
                )

        if self.kezdeti_toke < 0.0:
            raise ValueError(f"[{self.nev}] A kezdeti_toke nem lehet negatív.")
        if self.havi_befizetes < 0.0:
            raise ValueError(f"[{self.nev}] A havi_befizetes nem lehet negatív.")
        if self.halasztas_engedelyezve_honap < 0:
            raise ValueError(
                f"[{self.nev}] A halasztas_engedelyezve_honap nem lehet negatív."
            )

        if self.etf_min_arany > self.etf_max_arany:
            raise ValueError(
                f"[{self.nev}] Az etf_min_arany nem lehet nagyobb, mint az etf_max_arany."
            )
        if self.reszveny_min_arany > self.reszveny_max_arany:
            raise ValueError(
                f"[{self.nev}] A reszveny_min_arany nem lehet nagyobb, mint a "
                f"reszveny_max_arany."
            )

        # Feasibility: a minimum arányoknak el kell férniük a 100%-on belül...
        if self.etf_min_arany + self.reszveny_min_arany > 1.0 + _EPS:
            raise ValueError(
                f"[{self.nev}] A minimum arányok összege meghaladja a 100%-ot."
            )
        # ...a maximum arányokkal (készpénzzel együtt) pedig el kell érniük a 100%-ot.
        if (
            self.etf_max_arany
            + self.reszveny_max_arany
            + self.megengedett_max_keszpenz_arany
            < 1.0 - _EPS
        ):
            raise ValueError(
                f"[{self.nev}] A megadott maximum arányokkal nem lehet elérni a "
                f"100%-os allokációt."
            )

        # Időzítés nélkül nem tartható készpénz, és nincs halasztás sem.
        if not self.idozites_engedelyezve:
            if self.megengedett_max_keszpenz_arany > _EPS:
                raise ValueError(
                    f"[{self.nev}] Időzítés nélkül a megengedett készpénzarány "
                    f"csak 0% lehet."
                )
            if self.halasztas_engedelyezve_honap > 0:
                raise ValueError(
                    f"[{self.nev}] Időzítés nélkül nem engedélyezett halasztás."
                )


# ---------------------------------------------------------------------------
# A szimuláció 4 profilja (azonos kezdőtőkével és havi DCA-val versenyeznek)
# ---------------------------------------------------------------------------

# 1) Baseline (passzív): 100% Vanguard ETF, nincs időzítés, nincs készpénz.
BASELINE_PROFILE: InvestmentProfile = InvestmentProfile(
    nev="Baseline (Passzív)",
    kezdeti_toke=0.0,
    havi_befizetes=400.0,
    megengedett_max_keszpenz_arany=0.0,
    idozites_engedelyezve=False,
    halasztas_engedelyezve_honap=0,
    etf_min_arany=1.0,
    etf_max_arany=1.0,
    reszveny_min_arany=0.0,
    reszveny_max_arany=0.0,
)

# 2) Kísérlet 1 (Core-Satellite + teljes időzítés):
#    80% ETF / 20% aktív részvény; az ETF láb maximum 20% készpénzbe mozgatható,
#    legfeljebb 5 egymást követő hónapos halasztással.
KISERLET_1_PROFILE: InvestmentProfile = InvestmentProfile(
    nev="Kísérlet 1 (Core-Satellite + teljes időzítés)",
    kezdeti_toke=0.0,
    havi_befizetes=400.0,
    megengedett_max_keszpenz_arany=0.20,
    idozites_engedelyezve=True,
    halasztas_engedelyezve_honap=5,
    etf_min_arany=0.60,
    etf_max_arany=0.80,
    reszveny_min_arany=0.20,
    reszveny_max_arany=0.20,
)

# 3) Kísérlet 2 (Core-Satellite + nincs időzítés):
#    80% ETF / 20% aktív részvény; minden hónapban kötelező piacra lépni (0% készpénz).
KISERLET_2_PROFILE: InvestmentProfile = InvestmentProfile(
    nev="Kísérlet 2 (Core-Satellite + nincs időzítés)",
    kezdeti_toke=0.0,
    havi_befizetes=400.0,
    megengedett_max_keszpenz_arany=0.0,
    idozites_engedelyezve=False,
    halasztas_engedelyezve_honap=0,
    etf_min_arany=0.80,
    etf_max_arany=0.80,
    reszveny_min_arany=0.20,
    reszveny_max_arany=0.20,
)

# 4) Kísérlet 3 (teljes szabadság):
#    Nincs megkötve az ETF/részvény arány; időzítés max 20% készpénzzel,
#    legfeljebb 3 hónapos halasztással.
#    (A 100%-os összeg-korlátot a futásidejű allokátor érvényesíti majd.)
KISERLET_3_PROFILE: InvestmentProfile = InvestmentProfile(
    nev="Kísérlet 3 (Teljes szabadság)",
    kezdeti_toke=0.0,
    havi_befizetes=400.0,
    megengedett_max_keszpenz_arany=0.20,
    idozites_engedelyezve=True,
    halasztas_engedelyezve_honap=3,
    etf_min_arany=0.0,
    etf_max_arany=1.0,
    reszveny_min_arany=0.0,
    reszveny_max_arany=1.0,
)

ALL_PROFILES: tuple[InvestmentProfile, ...] = (
    BASELINE_PROFILE,
    KISERLET_1_PROFILE,
    KISERLET_2_PROFILE,
    KISERLET_3_PROFILE,
)


if __name__ == "__main__":
    for profile in ALL_PROFILES:
        print(
            f"{profile.nev}: "
            f"ETF [{profile.etf_min_arany:.2f}, {profile.etf_max_arany:.2f}], "
            f"részvény [{profile.reszveny_min_arany:.2f}, {profile.reszveny_max_arany:.2f}], "
            f"max készpénz {profile.megengedett_max_keszpenz_arany:.0%}, "
            f"időzítés={profile.idozites_engedelyezve}, "
            f"halasztás={profile.halasztas_engedelyezve_honap} hó"
        )
