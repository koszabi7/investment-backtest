"""A szimuláció strukturált adatmodelljei (Pydantic sémák).

Az LLM kimenetét ezek a sémák kényszerítik géppel olvasható, validált
formára. A `PortfolioDecision` az AI egyetlen döntési ciklusának eredménye.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

# Szigorúan 0.0 és 1.0 közötti arány: a 0 és az 1 végpont kizárva.
# (Pydantic v2-ben a `confloat` deprecated, ezért `Annotated` + `Field`.)
Ratio = Annotated[float, Field(gt=0.0, lt=1.0)]


class PortfolioDecision(BaseModel):
    """Az AI egy adott hónapra vonatkozó allokációs döntése.

    A `invested_ratio` és a `cash_ratio` összegének 1.0-nak kell lennie, de
    ezt a konzisztenciát az üzleti logika (allokátor) érvényesíti, nem a séma.

    Attributes:
        invested_ratio: A portfólió befektetendő részének aránya.
        cash_ratio: A készpénzben (dry powder) tartandó arány.
        target_asset: A cél eszköz ticker-je (pl. "VWCE" vagy "CASH").
        reasoning_for_user: Rövid pszichológiai indoklás és bátorítás a
            felhasználónak az aktuális piaci helyzet (fear/greed) alapján.
    """

    # Ismeretlen (hallucinált) mezők esetén a validáció hibát dob.
    model_config = ConfigDict(extra="forbid")

    invested_ratio: Ratio = Field(
        ...,
        description=(
            "A portfólió befektetendő részének aránya (szigorúan 0.0 és 1.0 között)."
        ),
    )
    cash_ratio: Ratio = Field(
        ...,
        description=(
            "A készpénzben (dry powder) tartandó arány (szigorúan 0.0 és 1.0 között)."
        ),
    )
    target_asset: str = Field(
        ...,
        min_length=1,
        description='A cél eszköz ticker-je (pl. "VWCE" vagy "CASH").',
    )
    reasoning_for_user: str = Field(
        ...,
        min_length=1,
        description=(
            "1-2 mondatos pszichológiai indoklás és bátorítás a felhasználónak."
        ),
    )


if __name__ == "__main__":
    decision = PortfolioDecision(
        invested_ratio=0.8,
        cash_ratio=0.2,
        target_asset="VWCE",
        reasoning_for_user="Mock indoklás: Tarts ki a terved mellett!",
    )
    print(decision.model_dump_json(indent=2))
