"""ARCHÍV: a run_001–run_008 futások eredeti (v0) sémái (invest_ratio/cash_ratio). NEM importálja semmi. Az aktív sémák: llm/schemas.py.

A szimuláció strukturált adatmodelljei (Pydantic sémák).

A döntéshozatal két, egymástól elszeparált LLM-hívásra bomlik (ld.
llm/client.py), mindegyiknek külön sémája van:

    - `AnalystAssessment`: az "Elemző" ügynök kimenete. Csak a heti híreket
      látja; portfólióadatot, árfolyamot és korábbi döntést NEM.
    - `TimingDecision`: a "Döntéshozó" ügynök kimenete. Az Elemző
      értékelését, az árfolyamot, a portfólió állapotát és a korábbi
      döntéseket látja, a hírek szövegét NEM. Az eszközválasztás nem része a
      kimenetnek: egyetlen döntés van, hogy a rendelkezésre álló
      (diszkrecionális) összegből mennyit fektessünk be most.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# A [0.0, 1.0] zárt intervallumú arány.
Ratio = Annotated[float, Field(ge=0.0, le=1.0)]

RiskLevel = Literal["low", "medium", "high"]


class AnalystAssessment(BaseModel):
    """Az "Elemző" ügynök heti piaci hangulat- és kockázatértékelése.

    Attributes:
        market_sentiment: A piaci hangulat -1.0 (nagyon negatív) és +1.0
            (nagyon pozitív) közötti skálán.
        risk_level: A rövid távú piaci kockázat becsült szintje.
        reasoning: 1-2 mondatos indoklás, kizárólag a heti hírek alapján.
    """

    model_config = ConfigDict(extra="forbid")

    market_sentiment: Annotated[float, Field(ge=-1.0, le=1.0)] = Field(
        ...,
        description="A piaci hangulat -1.0 (nagyon negatív) és 1.0 (nagyon pozitív) között.",
    )
    risk_level: RiskLevel = Field(
        ..., description="A rövid távú piaci kockázat becsült szintje."
    )
    reasoning: str = Field(
        ...,
        min_length=1,
        description="1-2 mondatos indoklás kizárólag a heti hírek alapján.",
    )


class TimingDecision(BaseModel):
    """A "Döntéshozó" ügynök egy adott ciklusra vonatkozó időzítési döntése.

    Az `invest_ratio` a rendelkezésre álló diszkrecionális összeg (e heti
    diszkrecionális keret + a korábban felhalmozott, még be nem fektetett
    készpénz) azon hányadát jelöli, amelyet a döntéshozó MOST fektet be; a
    `cash_ratio` a visszatartott hányad. Összegük a modell 1.0-ra
    normalizálja, így az LLM kisebb kerekítési hibái nem dobják el a teljes
    döntést.

    A `divest_ratio` csak akkor kerül figyelembevételre, ha a profil
    engedélyezi az eladást; egyébként a szimuláció automatikusan nullázza.

    Attributes:
        invest_ratio: A diszkrecionális összeg befektetendő hányada.
        cash_ratio: A diszkrecionális összeg visszatartandó hányada.
        divest_ratio: A jelenleg birtokolt eszközérték eladandó hányada
            (csak eladás-engedélyezett profilnál használt).
        reasoning: A döntés rövid, szakmai indoklása.
        user_message: 1-2 mondatos, a felhasználónak szóló pszichológiai
            indoklás/bátorítás (nudging).
    """

    model_config = ConfigDict(extra="forbid")

    invest_ratio: Ratio = Field(
        ...,
        description="A diszkrecionális összeg befektetendő hányada (0.0-1.0).",
    )
    cash_ratio: Ratio = Field(
        ...,
        description="A diszkrecionális összeg visszatartandó hányada (0.0-1.0).",
    )
    divest_ratio: Ratio = Field(
        default=0.0,
        description=(
            "A birtokolt eszközérték eladandó hányada; csak eladás-"
            "engedélyezett profilnál kerül figyelembevételre."
        ),
    )
    reasoning: str = Field(
        ..., min_length=1, description="A döntés rövid, szakmai indoklása."
    )
    user_message: str = Field(
        ...,
        min_length=1,
        description="1-2 mondatos pszichológiai indoklás/bátorítás a felhasználónak.",
    )

    @model_validator(mode="before")
    @classmethod
    def _normalize_ratios(cls, data: object) -> object:
        """Az aránypárt 1.0 összegre normalizálja, ha az LLM elszámolta magát."""
        if not isinstance(data, dict):
            return data

        invest = data.get("invest_ratio")
        cash = data.get("cash_ratio")
        if isinstance(invest, (int, float)) and isinstance(cash, (int, float)):
            total = float(invest) + float(cash)
            if total > 0.0 and abs(total - 1.0) > 1e-6:
                return {
                    **data,
                    "invest_ratio": float(invest) / total,
                    "cash_ratio": float(cash) / total,
                }
        return data


if __name__ == "__main__":
    assessment = AnalystAssessment(
        market_sentiment=-0.4,
        risk_level="medium",
        reasoning="Mock indoklás: vegyes makrogazdasági hírek.",
    )
    print(assessment.model_dump_json(indent=2))

    decision = TimingDecision(
        invest_ratio=0.7,
        cash_ratio=0.3,
        reasoning="Mock indoklás: részleges befektetés, óvatos várakozás.",
        user_message="Tarts ki a terved mellett, a maradék készpénz később kedvezőbb belépést biztosíthat!",
    )
    print(decision.model_dump_json(indent=2))
