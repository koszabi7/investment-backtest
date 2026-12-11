"""Adatstruktúrák a részletes, hetenkénti szimulációs HTML-riporthoz.

Ez a modul kizárólag adatot hordoz, logikát nem: a `CycleRecord` egy adott
döntési ciklus (hét) egy profilra vonatkozó teljes bemenetét és kimenetét
rögzíti, az `LLMCallLog` pedig egy-egy konkrét LLM-hívás (Elemző vagy
Döntéshozó ügynök) tényleges promptjait és nyers válaszát.

A `llm/client.py` tölti fel az `LLMCallLog`-okat (a hívás pillanatában), a
`main.py` állítja össze belőlük és a ciklus többi adatából a
`CycleRecord`-okat, a `reporting/html_report.py` pedig ezekből épít egy önálló,
offline megnyitható HTML fájlt. A CSV-kimenetek (ld. `reporting/reporter.py`) ettől
függetlenül, csak a kvantitatív adatokra szorítkozva készülnek.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class LLMCallLog:
    """Egy LLM-hívás (Elemző vagy Döntéshozó ügynök) teljes bemenete/kimenete.

    Attributes:
        agent: Az ügynök neve ("Elemző" vagy "Döntéshozó").
        model: A híváshoz használt modell azonosítója, vagy "mock (<modell>)"
            ha DEV_MODE-ban, hálózati hívás nélkül készült.
        system_prompt: A ténylegesen elküldött (vagy DEV_MODE-ban csak
            összeállított, de el nem küldött) system prompt.
        user_prompt: A ténylegesen elküldött (vagy DEV_MODE-ban csak
            összeállított, de el nem küldött) user prompt.
        raw_response: Az LLM nyers, validálás előtti JSON-válasza. `None`,
            ha DEV_MODE mock volt, vagy a hívás hibával végződött.
        parsed: A validált válasz mezői szótárként. `None` hiba esetén.
        error: A hiba szövege, ha a hívás sikertelen volt; egyébként `None`.
    """

    agent: str
    model: str
    system_prompt: str
    user_prompt: str
    raw_response: str | None
    parsed: dict[str, object] | None
    error: str | None = None


@dataclass(slots=True)
class CycleRecord:
    """Egy döntési ciklus (hét) egy profilra vonatkozó teljes bemenete/kimenete.

    Attributes:
        date: A ciklus "YYYY-MM-DD" formátumú dátuma.
        profile_name: Az időzítési stratégia neve.
        strategy_type: A stratégia típusa ("passive"/"rule_based"/"llm").
        current_price: Az ETF egységára a ciklusban.
        portfolio_value_before: A portfólió összértéke a heti befizetés
            hozzáadása után, a jelen ciklus allokációja előtt.
        invested_ratio_before: A befektetett hányad a jelen ciklus
            allokációja előtt.
        weekly_contribution: A ciklus heti befizetése.
        non_discretionary_budget: Az e ciklusban automatikusan befektetett
            (nem diszkrecionális) összeg.
        discretionary_budget_before: A ciklusban rendelkezésre álló
            diszkrecionális összeg (e ciklus kerete + felhalmozott készpénz).
        news_window: A hírablak "kezdet – vég" szövege (csak LLM-profilnál).
        news_headlines: Az Elemzőnek átadott hírcímek (csak LLM-profilnál).
        prior_decisions: A Döntéshozó promptjába bekerült korábbi döntések
            (csak LLM-profilnál).
        invest_ratio: A stratégia (szabályalapú vagy LLM) által kért,
            végül alkalmazott befektetési arány.
        divest_ratio: A kért eladási arány (csak eladás-engedélyezett
            profilnál nem nulla).
        reasoning: A döntés (allokátor által esetleg felülírt) indoklása.
        user_message: A felhasználónak szóló pszichológiai üzenet (csak
            LLM-profilnál nem üres).
        non_discretionary_invested: Az automatikusan befektetett összeg.
        discretionary_invested: A diszkrecionális összegből MOST befektetett
            rész.
        discretionary_cash_held: A ciklus végén visszatartott diszkrecionális
            készpénz.
        divested_amount: Az eladott eszközérték.
        cycles_deferred: Az egybefüggő halasztott ciklusok száma.
        total_value_after: A portfólió összértéke a ciklus végén.
        cash_after: A szabad készpénz a ciklus végén.
        invested_ratio_after: A tényleges befektetett hányad a ciklus végén.
        llm_calls: Az e ciklushoz tartozó LLM-hívások (csak "llm"
            stratégiánál nem üres; sorrendben: Elemző, majd Döntéshozó).
    """

    date: str
    profile_name: str
    strategy_type: str

    # --- Bemenet ---
    current_price: float
    portfolio_value_before: float
    invested_ratio_before: float
    weekly_contribution: float
    non_discretionary_budget: float
    discretionary_budget_before: float
    news_window: str | None = None
    news_headlines: list[str] = field(default_factory=list)
    prior_decisions: list[dict[str, object]] = field(default_factory=list)

    # --- Kimenet ---
    invest_ratio: float = 0.0
    divest_ratio: float = 0.0
    reasoning: str = ""
    user_message: str = ""
    non_discretionary_invested: float = 0.0
    discretionary_invested: float = 0.0
    discretionary_cash_held: float = 0.0
    divested_amount: float = 0.0
    cycles_deferred: int = 0
    total_value_after: float = 0.0
    cash_after: float = 0.0
    invested_ratio_after: float = 0.0

    # --- LLM-hívások ---
    llm_calls: list[LLMCallLog] = field(default_factory=list)
