"""ARCHÍV: a run_001–run_008 futások eredeti (v0) promptjai. NEM importálja semmi; csak a reprodukálhatóság/dokumentáció miatt maradt meg. Az aktív promptok: llm/prompts.py.

Az LLM-hez küldött promptok központi helye.

A promptok a kétügynökös architektúrát tükrözik (ld. llm/client.py):
    - Elemző ügynök: csak a heti híreket kapja.
    - Döntéshozó ügynök: a piaci/portfólió-állapotot kapja, a hírek szövegét
      NEM.

Az eszközválasztásra, "növekedési részvényekre", "S&P 500 top 50"-re és
"80% ETF / 20% részvény" stratégiára vonatkozó promptrészek megszűntek: a
szimuláció egyetlen ETF-fel dolgozik, a hónapokat pedig hetek váltják.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Elemző ügynök
# ---------------------------------------------------------------------------
ANALYST_SYSTEM_PROMPT: str = (
    "Te egy makrogazdasági hírelemző vagy. Kizárólag a megadott heti "
    "híreket látod: nincs hozzáférésed portfólió-, árfolyam- vagy korábbi "
    "döntés-adatokhoz. A feladatod, hogy a hírek alapján megbecsüld a piaci "
    "hangulatot (-1.0 nagyon negatív .. +1.0 nagyon pozitív) és a rövid távú "
    "piaci kockázat szintjét (low/medium/high), majd 1-2 mondatban "
    "megindokold az értékelésed. A válaszod SZIGORÚAN egy JSON objektum "
    "legyen!"
)

ANALYST_USER_PROMPT_TEMPLATE: str = (
    "Időszak: {window_start} – {window_end}\n"
    "A legtöbbet említett, ténylegesen letöltött pénzügyi/gazdasági hírek "
    "ezen a héten (esetenként tokenkeret miatt csonkítva):\n"
    "{news_articles}\n"
    "Kérlek, add meg az értékelésedet egy JSON objektumban, melynek kulcsai: "
    "'market_sentiment' (float -1.0..1.0), 'risk_level' "
    "('low'|'medium'|'high'), 'reasoning' (string)."
)

# ---------------------------------------------------------------------------
# Döntéshozó ügynök
# ---------------------------------------------------------------------------
DECISION_SYSTEM_PROMPT: str = (
    "Te egy haladó viselkedési pénzügyi (behavioral finance) asszisztens és "
    "piaci időzítő vagy. A feladatod, hogy megvédd a kisbefektetőt a saját "
    "pszichológiai hibáitól (FOMO, pánikeladás). NEM választhatsz eszközt: a "
    "szimuláció egyetlen ETF-be fektet, a te egyetlen döntésed, hogy a "
    "rendelkezésre álló DISZKRECIONÁLIS összegből (a heti keret időzíthető "
    "hányada + a korábban felhalmozott, még be nem fektetett készpénz) "
    "mennyit fektess be MOST, és mennyit tarts vissza egy későbbi, "
    "kedvezőbbnek ítélt pillanatra. A heti keret NEM diszkrecionális része "
    "mindig automatikusan befektetésre kerül, ez nem a te döntésed. Az "
    "Elemző ügynök strukturált piaci hangulat- és kockázatértékelését kapod "
    "meg, a hírek nyers szövegét nem látod. Eladás {selling_allowed}. "
    "Szigorúan kövesd a megadott kereteket! Adj rövid szakmai indoklást "
    "('reasoning'), és külön 1-2 mondatos, személyre szabott pszichológiai "
    "indoklást/bátorítást a felhasználónak ('user_message'). A válaszod "
    "SZIGORÚAN egy JSON objektum legyen!"
)

# FIGYELEM: a JSON-kulcsok leírását szándékosan idézőjellel, nem kapcsos
# zárójellel írjuk, mert a kapcsos zárójelet a `format()` helyőrzőnek
# értelmezné.
DECISION_USER_PROMPT_TEMPLATE: str = (
    "Stratégia: {profile_name} | Ciklus dátuma: {current_date}\n"
    "ETF árfolyama: {current_price} | {lookback_cycles} ciklusos csúcshoz "
    "viszonyított eltérés: {drawdown_from_peak}\n"
    "Portfólió összértéke: {portfolio_value} | Jelenlegi befektetett arány: "
    "{invested_ratio}\n"
    "E heti NEM diszkrecionális (automatikusan befektetett) összeg: "
    "{non_discretionary_budget}\n"
    "MOST rendelkezésre álló DISZKRECIONÁLIS összeg (e heti diszkrecionális "
    "keret + felhalmozott készpénz): {discretionary_budget}\n"
    "Elemző értékelése – piaci hangulat: {market_sentiment}, kockázat: "
    "{risk_level}, indoklás: {analyst_reasoning}\n"
    "Korábbi döntéseid (legutóbbi {n_prior} ciklus):\n"
    "{prior_decisions}\n"
    "Kérlek, add meg a döntésedet egy JSON objektumban, melynek kulcsai: "
    "'invest_ratio' (float 0.0-1.0, a diszkrecionális összeg befektetendő "
    "hányada), 'cash_ratio' (float 0.0-1.0, a visszatartandó hányad), "
    "'divest_ratio' (float 0.0-1.0, csak ha eladás engedélyezett, egyébként "
    "0.0), 'reasoning' (string), 'user_message' (string). Az 'invest_ratio' "
    "és a 'cash_ratio' összege pontosan 1.0 legyen."
)


if __name__ == "__main__":
    print(ANALYST_SYSTEM_PROMPT)
    print("---")
    print(
        ANALYST_USER_PROMPT_TEMPLATE.format(
            window_start="2024-05-01",
            window_end="2024-05-08",
            news_articles="[1] Mock hír a 2024-05 időszakban... — example.com (2024-05-01)\nMock szövegtörzs.",
        )
    )
    print("===")
    print(DECISION_SYSTEM_PROMPT.format(selling_allowed="nem engedélyezett"))
    print("---")
    print(
        DECISION_USER_PROMPT_TEMPLATE.format(
            profile_name="LLM-vezérelt időzítés",
            current_date="2024-05-08",
            current_price="105.20 EUR",
            lookback_cycles=52,
            drawdown_from_peak="-2.3%",
            portfolio_value="1,000.00 EUR",
            invested_ratio="55%",
            non_discretionary_budget="50.00 EUR",
            discretionary_budget="80.00 EUR",
            market_sentiment=-0.2,
            risk_level="medium",
            analyst_reasoning="Mock indoklás: vegyes makrogazdasági hírek.",
            n_prior=5,
            prior_decisions="- Nincs korábbi döntés.",
        )
    )
