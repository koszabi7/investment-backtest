"""A szimuláció strukturált adatmodelljei (Pydantic sémák, v1).

A döntéshozatal két, egymástól elszeparált LLM-hívásra bomlik (ld.
llm/client.py), mindegyiknek külön sémája van:

    - `AnalystAssessment`: az "Elemző" ügynök kimenete. Csak a heti híreket
      látja; portfólióadatot, árfolyamot és korábbi döntést NEM.
    - `TimingDecision`: a "Döntéshozó" ügynök kimenete. Az Elemző
      értékelését, a relatív piaci adatokat, a portfólió állapotát és a
      korábbi döntések arányait látja, a hírek szövegét NEM.

v1 változások (az eredeti sémák: `schemas_v0.py`):
    - A mezők sorrendje: a `reasoning` az első, így a modell a döntés ELŐTT
      indokol (autoregresszív generálásnál csak így segíti az indoklás a
      döntést).
    - A Döntéshozó folytonos `invest_ratio`/`cash_ratio` párját diszkrét
      `action` váltja fel; az arányok az `action`-ből származnak
      (`invest_ratio`, `cash_ratio` tulajdonságok), így a hívó kód
      (main.py, riport) változatlanul használhatja őket.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    computed_field,
    model_validator,
)

# A [0.0, 1.0] zárt intervallumú arány.
Ratio = Annotated[float, Field(ge=0.0, le=1.0)]

RiskLevel = Literal["low", "medium", "high"]

DecisionAction = Literal["INVEST_ALL", "INVEST_75", "INVEST_50", "INVEST_25", "HOLD_ALL"]

# Az akciók által jelentett befektetési arány a diszkrecionális összegből.
ACTION_INVEST_RATIO: dict[str, float] = {
    "INVEST_ALL": 1.0,
    "INVEST_75": 0.75,
    "INVEST_50": 0.5,
    "INVEST_25": 0.25,
    "HOLD_ALL": 0.0,
}

# Elírás-tűrés: a modell néha "invest 75", "INVEST_75%" vagy "HOLD" alakot ad.
_ACTION_ALIASES: dict[str, str] = {
    "INVEST_100": "INVEST_ALL",
    "INVEST": "INVEST_ALL",
    "ALL": "INVEST_ALL",
    "INVEST_0": "HOLD_ALL",
    "HOLD": "HOLD_ALL",
}


class AnalystAssessment(BaseModel):
    """Az "Elemző" ügynök heti piaci hangulat- és kockázatértékelése.

    Attributes:
        reasoning: 1-2 mondatos indoklás, kizárólag a heti hírek alapján.
        market_sentiment: A piaci hangulat -1.0 (nagyon negatív) és +1.0
            (nagyon pozitív) közötti skálán.
        risk_level: A rövid távú piaci kockázat becsült szintje.
    """

    model_config = ConfigDict(extra="forbid")

    reasoning: str = Field(
        ...,
        min_length=1,
        description="1-2 sentence justification based only on this week's news.",
    )
    market_sentiment: Annotated[float, Field(ge=-1.0, le=1.0)] = Field(
        ...,
        description="Market sentiment between -1.0 (very negative) and 1.0 (very positive).",
    )
    risk_level: RiskLevel = Field(
        ..., description="Estimated short-term market risk level."
    )


class TimingDecision(BaseModel):
    """A "Döntéshozó" ügynök egy adott ciklusra vonatkozó időzítési döntése.

    Az `action` a rendelkezésre álló diszkrecionális összeg (e heti
    diszkrecionális keret + a korábban felhalmozott, még be nem fektetett
    készpénz) azon hányadát jelöli ki, amelyet a döntéshozó MOST fektet be
    (`invest_ratio`); a maradék (`cash_ratio`) készpénzben marad.

    A `divest_ratio` csak akkor kerül figyelembevételre, ha a profil
    engedélyezi az eladást; egyébként a szimuláció automatikusan nullázza.

    Attributes:
        reasoning: A döntés rövid, szakmai indoklása (a döntés előtt).
        action: A diszkrét befektetési akció.
        divest_ratio: A jelenleg birtokolt eszközérték eladandó hányada
            (csak eladás-engedélyezett profilnál használt).
        user_message: 1-2 mondatos, a felhasználónak szóló pszichológiai
            indoklás/bátorítás (nudging), angolul.
    """

    model_config = ConfigDict(extra="forbid")

    reasoning: str = Field(
        ..., min_length=1, description="Short professional justification, given before the action."
    )
    action: DecisionAction = Field(
        ...,
        description=(
            "How much of the discretionary pool to invest now: INVEST_ALL (100%), "
            "INVEST_75, INVEST_50, INVEST_25, HOLD_ALL (0%)."
        ),
    )
    divest_ratio: Ratio = Field(
        default=0.0,
        description="Share of holdings to sell; only used if selling is allowed.",
    )
    user_message: str = Field(
        ...,
        min_length=1,
        description="1-2 sentence supportive message to the investor, in English.",
    )

    @model_validator(mode="before")
    @classmethod
    def _normalize_action(cls, data: object) -> object:
        """Az `action` szövegét normalizálja (kis/nagybetű, szóköz, '%')."""
        if not isinstance(data, dict):
            return data
        raw = data.get("action")
        if isinstance(raw, str):
            key = raw.strip().upper().replace("%", "").replace("-", "_").replace(" ", "_")
            key = _ACTION_ALIASES.get(key, key)
            return {**data, "action": key}
        return data

    @computed_field  # type: ignore[prop-decorator]
    @property
    def invest_ratio(self) -> float:
        """A diszkrecionális összeg MOST befektetendő hányada."""
        return ACTION_INVEST_RATIO[self.action]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def cash_ratio(self) -> float:
        """A diszkrecionális összeg visszatartott hányada."""
        return 1.0 - ACTION_INVEST_RATIO[self.action]

    @classmethod
    def from_invest_ratio(
        cls, invest_ratio: float, reasoning: str, user_message: str
    ) -> "TimingDecision":
        """A legközelebbi diszkrét akciót választja egy folytonos arányhoz.

        Mock/fallback döntésekhez használjuk (nem LLM-kimenet).
        """
        action = min(ACTION_INVEST_RATIO, key=lambda a: abs(ACTION_INVEST_RATIO[a] - invest_ratio))
        return cls(action=action, reasoning=reasoning, user_message=user_message)


if __name__ == "__main__":
    assessment = AnalystAssessment(
        reasoning="Mock reasoning: mixed macroeconomic news.",
        market_sentiment=-0.4,
        risk_level="medium",
    )
    print(assessment.model_dump_json(indent=2))

    decision = TimingDecision(
        reasoning="Mock reasoning: price is near its moving average, no concrete reason to wait.",
        action="invest_75",
        user_message="Staying invested through a quiet week is the disciplined choice.",
    )
    print(decision.model_dump_json(indent=2))
