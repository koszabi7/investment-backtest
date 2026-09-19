"""Az AI (LLM) döntéshozó réteg.

Fejlesztési módban (`config.DEV_MODE = True`) hálózati hívás nélkül, statikus
mock döntést ad vissza, így a szimulációs időhurok ingyen tesztelhető. Az éles
OpenAI-integráció egy későbbi fázisban kerül kidolgozásra.
"""

from __future__ import annotations

import config
from schemas import PortfolioDecision

# A DEV módban visszaadott mock döntés fix értékei.
_MOCK_INVESTED_RATIO: float = 0.8
_MOCK_CASH_RATIO: float = 0.2
_MOCK_TARGET_ASSET: str = "VWCE"
_MOCK_REASONING: str = "Mock indoklás: Tarts ki a terved mellett!"


def get_ai_decision(
    profile_name: str,
    current_date: str,
    market_news: str,
    current_portfolio_state: dict[str, float],
) -> PortfolioDecision:
    """Lekéri az AI allokációs döntését egy adott szimulációs hónapra.

    Args:
        profile_name: Az aktuális befektetői profil neve.
        current_date: A szimulációs hónap "YYYY-MM-DD" formátumban.
        market_news: Az adott hónapra vonatkozó piaci hírösszefoglaló.
        current_portfolio_state: A portfólió aktuális állapota (pl. a
            `Portfolio.snapshot()` kimenete).

    Returns:
        A validált `PortfolioDecision` objektum.

    Raises:
        NotImplementedError: Ha a `config.DEV_MODE` értéke `False`, mivel az
            éles LLM hívás még nincs implementálva.
    """
    if config.DEV_MODE:
        # Fejlesztési módban nem hívunk API-t: azonnali, statikus válasz.
        print("[MOCK AI] Döntés generálva")
        return PortfolioDecision(
            invested_ratio=_MOCK_INVESTED_RATIO,
            cash_ratio=_MOCK_CASH_RATIO,
            target_asset=_MOCK_TARGET_ASSET,
            reasoning_for_user=_MOCK_REASONING,
        )

    raise NotImplementedError("Az éles LLM hívás később kerül kidolgozásra")


if __name__ == "__main__":
    decision = get_ai_decision(
        profile_name="Baseline (Passzív)",
        current_date="2021-09-01",
        market_news="Makrogazdasági hírek a 2021-09 időszakban: ...",
        current_portfolio_state={"Cash": 0.0, "Total_Value": 0.0},
    )
    print(decision.model_dump_json(indent=2))
