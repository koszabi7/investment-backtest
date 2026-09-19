"""A szimuláció strukturált adatmodelljei (Pydantic sémák).

Az LLM kimenetét ezek a sémák kényszerítik géppel olvasható, validált
formára. A `PortfolioDecision` az AI egyetlen döntési ciklusának eredménye.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator

# A [0.0, 1.0] zárt intervallumú arány. A végpontok azért megengedettek, mert
# előfordulhat a teljesen készpénzes (0.0) vagy a teljesen befektetett (1.0)
# állapot (utóbbi pl. az API-hiba esetén használt alapértelmezés).
# (Pydantic v2-ben a `confloat` deprecated, ezért `Annotated` + `Field`.)
Ratio = Annotated[float, Field(ge=0.0, le=1.0)]


class PortfolioDecision(BaseModel):
    """Az AI egy adott hónapra vonatkozó allokációs döntése.

    A `invested_ratio` és a `cash_ratio` összegét a modell 1.0-ra normalizálja,
    így az LLM kisebb kerekítési hibái nem dobják el a teljes döntést.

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

    @model_validator(mode="before")
    @classmethod
    def _normalize_ratios(cls, data: object) -> object:
        """Az aránypárt 1.0 összegre normalizálja, ha az LLM elszámolta magát.

        Az LLM kimenete gyakran nem pontosan 1.0-ra kerekedik (pl. 0.85 és
        0.20). Ilyenkor arányosan újraosztjuk a két értéket, ahelyett hogy a
        teljes döntést eldobnánk.
        """
        if not isinstance(data, dict):
            return data

        invested = data.get("invested_ratio")
        cash = data.get("cash_ratio")
        if isinstance(invested, (int, float)) and isinstance(cash, (int, float)):
            total = float(invested) + float(cash)
            if total > 0.0 and abs(total - 1.0) > 1e-6:
                return {
                    **data,
                    "invested_ratio": float(invested) / total,
                    "cash_ratio": float(cash) / total,
                }
        return data


if __name__ == "__main__":
    decision = PortfolioDecision(
        invested_ratio=0.8,
        cash_ratio=0.2,
        target_asset="VWCE",
        reasoning_for_user="Mock indoklás: Tarts ki a terved mellett!",
    )
    print(decision.model_dump_json(indent=2))
