"""Az LLM-hez küldött promptok központi helye.

A promptok külön modulban élnek, hogy a szövegük verziókövethető és egyszerűen
hangolható legyen anélkül, hogy az `llm_client` logikájához hozzányúlnánk.
"""

from __future__ import annotations

# A rendszerprompt rögzíti az asszisztens szerepét és a kimenet formátumát.
SYSTEM_PROMPT: str = (
    "Te egy haladó viselkedési pénzügyi (behavioral finance) asszisztens és "
    "portfólió-allokátor vagy. A feladatod, hogy megvédd a kisbefektetőt a saját "
    "pszichológiai hibáitól (FOMO, pánikeladás), miközben dinamikusan allokálod a "
    "tőkéjét a részvény (VWCE) és a készpénz (CASH) között a havi makrogazdasági "
    "hírek alapján. Szigorúan kövesd a befektetői profil korlátait! Adj 1-2 "
    "mondatos, személyre szabott pszichológiai indoklást a döntésed mellé. "
    "A válaszod SZIGORÚAN egy JSON objektum legyen!"
)

# A felhasználói prompt sablonja; a `str.format()`-tal töltjük ki.
# FIGYELEM: a JSON-kulcsok leírását szándékosan idézőjellel, nem kapcsos zárójellel
# írjuk, mert a kapcsos zárójelet a `format()` helyőrzőnek értelmezné.
USER_PROMPT_TEMPLATE: str = (
    "Profil: {profile_name} (Max készpénz: {max_cash_ratio}, Időzítés: {timing_allowed}).\n"
    "Dátum: {current_date} | Portfólió érték: {portfolio_value}\n"
    "E havi hírek: {monthly_news}\n"
    "Kérlek, add meg a döntésedet egy JSON objektumban, melynek kulcsai: "
    "'invested_ratio' (float 0.0-1.0), 'cash_ratio' (float 0.0-1.0), "
    "'target_asset' (string), 'reasoning_for_user' (string). "
    "Az 'invested_ratio' és a 'cash_ratio' összege pontosan 1.0 legyen."
)


if __name__ == "__main__":
    print(SYSTEM_PROMPT)
    print("---")
    print(
        USER_PROMPT_TEMPLATE.format(
            profile_name="Kísérlet 1 (Core-Satellite + teljes időzítés)",
            max_cash_ratio="20%",
            timing_allowed="engedélyezett",
            current_date="2022-05-01",
            portfolio_value="4,000.00 USD",
            monthly_news="Makrogazdasági hírek a 2022-05 időszakban: ...",
        )
    )
