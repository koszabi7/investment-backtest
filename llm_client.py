"""Az AI (LLM) döntéshozó réteg.

Fejlesztési módban (`config.DEV_MODE = True`) hálózati hívás nélkül, statikus
mock döntést ad vissza, így a szimulációs időhurok ingyen tesztelhető.

Éles módban a Groq API-t hívja az OpenAI SDK-n keresztül (a Groq
OpenAI-kompatibilis végpontot biztosít), és a választ a `PortfolioDecision`
sémán validálja. Bármilyen hiba esetén biztonságos, passzív alapértelmezésre
esik vissza, hogy egy-egy hibás API-válasz ne szakítsa meg a szimulációt.
"""

from __future__ import annotations

import json
import logging
import os

import openai
from dotenv import load_dotenv

import config
import profiles
from prompts import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE
from schemas import PortfolioDecision

logger = logging.getLogger(__name__)

# A DEV módban visszaadott mock döntés fix értékei.
_MOCK_INVESTED_RATIO: float = 0.8
_MOCK_CASH_RATIO: float = 0.2
_MOCK_TARGET_ASSET: str = "VWCE"
_MOCK_REASONING: str = "Mock indoklás: Tarts ki a terved mellett!"

# --- Groq konfiguráció ---
GROQ_BASE_URL: str = "https://api.groq.com/openai/v1"
GROQ_MODEL: str = "openai/gpt-oss-120b"
GROQ_API_KEY_ENV: str = "GROQ_API_KEY"

# Alacsony hőmérséklet a kiszámítható, konzisztens döntésekért.
LLM_TEMPERATURE: float = 0.2

# A klienst lustán, csak az első éles híváskor hozzuk létre, hogy DEV módban
# akkor se szálljon el a program importkor, ha nincs beállítva API-kulcs.
_client: openai.OpenAI | None = None


def _get_client() -> openai.OpenAI:
    """Visszaadja a Groq végpontra konfigurált OpenAI klienst (lusta init).

    Raises:
        RuntimeError: Ha a `GROQ_API_KEY` környezeti változó nem érhető el.
    """
    global _client
    if _client is None:
        # A .env fájlt csak akkor olvassuk, amikor tényleg szükség van rá.
        load_dotenv()
        api_key = os.getenv(GROQ_API_KEY_ENV)
        if not api_key:
            raise RuntimeError(
                f"A(z) {GROQ_API_KEY_ENV} környezeti változó nincs beállítva. "
                f"Vedd fel a projekt gyökerében lévő .env fájlba, pl.: "
                f"{GROQ_API_KEY_ENV}=gsk_..."
            )
        _client = openai.OpenAI(api_key=api_key, base_url=GROQ_BASE_URL)
    return _client


def _lookup_profile(profile_name: str) -> profiles.InvestmentProfile | None:
    """Név alapján megkeresi a regisztrált befektetői profilt.

    Args:
        profile_name: A profil neve, ahogy a `profiles.ALL_PROFILES`-ban szerepel.

    Returns:
        A megtalált profil, vagy `None`, ha nincs ilyen nevű profil.
    """
    for profile in profiles.ALL_PROFILES:
        if profile.nev == profile_name:
            return profile
    return None


def _fallback_decision() -> PortfolioDecision:
    """Biztonságos, passzív alapértelmezett döntés API-hiba esetére."""
    return PortfolioDecision(
        invested_ratio=1.0,
        cash_ratio=0.0,
        target_asset="VWCE",
        reasoning_for_user=(
            "API hiba, alapértelmezett passzív stratégia folytatása."
        ),
    )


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

    # Éles mód: a profil korlátait a promptba is beírjuk, hogy az LLM
    # "lássa" a megengedett kereteket.
    profile = _lookup_profile(profile_name)
    max_cash_ratio = (
        f"{profile.megengedett_max_keszpenz_arany:.0%}" if profile else "n/a"
    )
    if profile is not None and profile.idozites_engedelyezve:
        timing_allowed = "engedélyezett"
    else:
        timing_allowed = "nem engedélyezett"

    portfolio_value = float(current_portfolio_state.get("Total_Value", 0.0))
    user_prompt = USER_PROMPT_TEMPLATE.format(
        profile_name=profile_name,
        max_cash_ratio=max_cash_ratio,
        timing_allowed=timing_allowed,
        current_date=current_date,
        portfolio_value=f"{portfolio_value:,.2f} USD",
        monthly_news=market_news,
    )

    try:
        client = _get_client()
        logger.debug("Groq hívás (%s) – %s", GROQ_MODEL, current_date)
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
            temperature=LLM_TEMPERATURE,
        )

        content = response.choices[0].message.content
        if not content:
            raise ValueError("Az LLM üres választ adott.")

        parsed_json = json.loads(content)
        return PortfolioDecision(**parsed_json)
    except Exception as exc:  # noqa: BLE001 - a döntés sosem szakíthatja meg a szimulációt
        print(f"[LLM HIBA] {type(exc).__name__}: {exc}")
        logger.error(
            "LLM hívás sikertelen (%s, %s): %s",
            profile_name,
            current_date,
            exc,
        )
        return _fallback_decision()


if __name__ == "__main__":
    decision = get_ai_decision(
        profile_name="Baseline (Passzív)",
        current_date="2021-09-01",
        market_news="Makrogazdasági hírek a 2021-09 időszakban: ...",
        current_portfolio_state={"Cash": 0.0, "Total_Value": 0.0},
    )
    print(decision.model_dump_json(indent=2))
