"""A TDK Investment Simulation globális konfigurációja.

FÓKUSZVÁLTÁS: a kutatás és a szimuláció KIZÁRÓLAG a piaci időzítésre (market
timing) irányul. Az eszközválasztás (asset selection) és a több eszköz közötti
allokáció nem része a projektnek: egyetlen ETF-fel dolgozunk, és az egyetlen
döntés az, hogy a rendelkezésre álló összegből mennyit fektetünk be azonnal,
és mennyit tartunk készpénzben egy későbbi, kedvezőbbnek ítélt pillanatra.

Minden számszerű paraméter (időtartamok, limitek, arányok, darabszámok)
konfigurálható; az itt megadott értékek csak alapértelmezések.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from datetime import date

from dotenv import load_dotenv

# A .env fájlt itt, a modul betöltésekor olvassuk be, hogy minden lentebbi
# os.getenv() már a benne szereplő értékeket lássa.
load_dotenv()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Fejlesztési mód (Mock First elv)
# ---------------------------------------------------------------------------
# True esetén az llm/client.py mindkét ügynöke (Elemző, Döntéshozó) hálózati
# hívás nélkül, egy egyszerű, determinisztikus mock eredménnyel tér vissza.
# FONTOS: a hírbeszerzésre ez NEM vonatkozik – a hírek mindig a lokális
# cache-ből jönnek (ld. news/store.py), a szimuláció sosem hív GDELT/Wayback
# API-t futás közben, DEV_MODE-tól függetlenül (ld. scripts/prepare_news.py).
DEV_MODE: bool = False

# ---------------------------------------------------------------------------
# Modellprofilok
# ---------------------------------------------------------------------------
# A modellszekvencia (gpt-4-0613 → gpt-4o → …) megszűnt: a szimuláció egyetlen,
# rögzített, nyílt súlyú Llama-3-modellel fut. Két elnevezett profil van:
#   - "test": Meta-Llama-3-8B-Instruct, lokálisan hosztolva (Ollama).
#   - "simulation": Meta-Llama-3-70B-Instruct, felhőben hosztolva.
# Indoklás a 70B-re: a nagy nyílt súlyú Llama-modellek közül ennek a
# legkorábbi a kiadása (2024.04.18), tudásbázisa 2023 decemberében zárul –
# ez adja a leghosszabb, jövőbelátási torzítástól (look-ahead bias) mentes
# szimulációs ablakot. A 3.1/3.3 70B ugyanezzel a tudásbázis-lezárással, de
# később kiadva, ezért azoknál később kellene kezdeni a szimulációt.
# A tesztmodell ugyanabból a családból való (azonos tokenizáló és
# chat-sablon), így a promptok módosítás nélkül átvihetők a végleges futásra.
#
# A tényleges kliens-beállítás (melyik szerver, melyik modell, milyen kulcs)
# NEM profilonként külön elnevezésű env-változókból jön, hanem egy közös,
# generikus készletből, amit a .env-ben a profil váltásakor egyszerűen
# átírunk:
#   - LLM_PROFILE : melyik elnevezett profil aktív ("test" vagy "simulation").
#   - LLM_BASE_URL: az OpenAI-kompatibilis végpont URL-je.
#   - LLM_API_KEY : az adott végponthoz tartozó API-kulcs.
#   - LLM_MODEL   : a modell neve, ahogy az API-hívásban szerepel.
# Ha egy env-változó nincs beállítva, az aktív profilnévhez tartozó
# alapértelmezés érvényesül (`_DEFAULT_LLM_SETTINGS`). Így a "test" (lokális
# Ollama) és a "simulation" (felhős) profil ugyanazt a klienskódot használja
# (ld. llm/client.py); a .env-ben csak a LLM_PROFILE/LLM_BASE_URL/LLM_MODEL
# értékeket kell átírni a válltáskor.
_DEFAULT_LLM_SETTINGS: dict[str, dict[str, str]] = {
    "test": {
        # Lokális Ollama, egy dedikált "llama3-8b-sim" llm/Modelfile-lal, amely a
        # determinizmust szerver oldalon is rögzíti (num_ctx=8192,
        # temperature=0, seed=42 a llm/Modelfile-ban).
        "model_id": "llama3-8b-sim",
        "base_url": "http://localhost:11434/v1",
        "api_key": "ollama",
        "release_date": "2024-04-18",  # Llama 3 8B
    },
    "simulation": {
        # Felhős, OpenAI-kompatibilis Llama-3-70B-Instruct végpont: a
        # Hugging Face Inference Providers routere, a Featherless AI
        # szolgáltatóra rögzítve (a ":featherless-ai" utótag kötelező, hogy
        # a kérés ne irányítódhasson máshová). FP8 kvantálás, 8192 token
        # kontextus. A tokent a .env `HF_TOKEN` változója adja (ld.
        # get_model_profile), sosem kerül a kódba vagy a naplóba.
        "model_id": "meta-llama/Meta-Llama-3-70B-Instruct:featherless-ai",
        "base_url": "https://router.huggingface.co/v1",
        "api_key": "",
        "release_date": "2024-04-18",  # Llama 3 70B
    },
    "hf_8b": {
        # Llama-3.1-8B-Instruct a Hugging Face routeren, a DeepInfra
        # szolgáltatóra rögzítve (a ":deepinfra" utótag kötelező, hogy a
        # kérés ne irányítódhasson máshová). Kiadás: 2024-07-23, ezért a
        # szimuláció kezdése ennél nem lehet korábbi. Tudásbázis: 2023-12.
        "model_id": "meta-llama/Llama-3.1-8B-Instruct:deepinfra",
        "base_url": "https://router.huggingface.co/v1",
        "api_key": "",
        "release_date": "2024-07-23",  # Llama 3.1 8B
    },
}

# Melyik elnevezett profilt használja a szimuláció ("test" vagy "simulation").
LLM_PROFILE: str = os.getenv("LLM_PROFILE", "test")


@dataclass(frozen=True, slots=True)
class ModelProfile:
    """Egy LLM-végpont és a hozzá tartozó modell leírása.

    Attributes:
        name: A profil azonosítója ("test" vagy "simulation").
        model_id: A modell neve, ahogy az API-hívásban szerepel.
        base_url: Az OpenAI-kompatibilis végpont URL-je.
        api_key: Az adott végponthoz tartozó API-kulcs (Ollama-nál tetszőleges
            nem üres string, mert az SDK megköveteli, de a szerver nem
            ellenőrzi). Sosem kerül naplózásra vagy `repr()`-be.
        release_date: A modell nyilvános kiadási dátuma.
        knowledge_cutoff: A modell tudásbázisának lezárási dátuma.
        context_window_tokens: A modell kontextusablakának mérete tokenben.
    """

    name: str
    model_id: str
    base_url: str
    api_key: str = field(repr=False)
    release_date: date
    knowledge_cutoff: date
    context_window_tokens: int = 8192


def get_model_profile() -> ModelProfile:
    """Összeállítja az aktív (`LLM_PROFILE` által kijelölt) modellprofilt.

    A `model_id`/`base_url`/`api_key` elsődlegesen a generikus
    `LLM_MODEL`/`LLM_BASE_URL`/`LLM_API_KEY` környezeti változókból jön; ha
    ezek nincsenek beállítva, az `LLM_PROFILE` névhez tartozó alapértelmezés
    (`_DEFAULT_LLM_SETTINGS`) érvényesül.
    """
    defaults = _DEFAULT_LLM_SETTINGS.get(LLM_PROFILE, {})
    return ModelProfile(
        name=LLM_PROFILE,
        model_id=os.getenv("LLM_MODEL", defaults.get("model_id", "")),
        base_url=os.getenv("LLM_BASE_URL", defaults.get("base_url", "")),
        # A "simulation" profilnál a HF_TOKEN a tartalék kulcs, ha az
        # LLM_API_KEY nincs megadva.
        api_key=(
            os.getenv("LLM_API_KEY")
            or (os.getenv("HF_TOKEN") if LLM_PROFILE in ("simulation", "hf_8b") else None)
            or defaults.get("api_key", "")
        ),
        # A kiadási dátum modellfüggő (Llama 3 8B és 70B: 2024-04-18); a tudásbázis-lezárás mindkettőnél 2023-12.
        release_date=date.fromisoformat(
            os.getenv("LLM_RELEASE_DATE", defaults.get("release_date", "2024-04-18"))
        ),
        knowledge_cutoff=date(2023, 12, 1),
        context_window_tokens=int(os.getenv("LLM_CONTEXT_WINDOW", "8192")),
    )


# ---------------------------------------------------------------------------
# LLM-hívás determinizmusa és megbízhatósága
# ---------------------------------------------------------------------------
# A generálás a lehető legdeterminisztikusabb legyen: alacsony/nulla
# hőmérséklet és fix seed (ha a szolgáltató támogatja).
LLM_TEMPERATURE: float = 0.0
LLM_SEED: int | None = 42

# Hibás/hiányos JSON válasz esetén ennyi újrapróbálkozás történik, mielőtt a
# biztonságos, passzív alapértelmezésre esünk vissza. A hibák naplózásra
# kerülnek (ld. llm/client.py).
LLM_MAX_RETRIES: int = 2

# A strukturált kimenet kikényszerítésének módja:
#   "schema": szerveroldali sémakényszerítés (`response_format`, pl. Ollama).
#   "prompt": a modell a promptból adja a JSON-t, kliensoldali validációval
#             (a HF/Featherless végponton a "schema" mód nem működik).
# Alapértelmezés: "schema" a test, "prompt" a felhős profilnál.
LLM_STRUCTURED_MODE: str = os.getenv(
    "LLM_STRUCTURED_MODE", "schema" if LLM_PROFILE == "test" else "prompt"
)
# Kimeneti tokenplafon "prompt" módban (a szerver nem korlátozza másképp).
LLM_MAX_OUTPUT_TOKENS: int = int(os.getenv("LLM_MAX_OUTPUT_TOKENS", "1024"))

# ---------------------------------------------------------------------------
# Szimulációs időtáv
# ---------------------------------------------------------------------------
# A kezdés a választott modell kiadása utáni első döntési ciklus legyen (nem
# csak a tudásbázis-lezáráshoz igazodik, mert a finomhangolás/RLHF a kiadásig
# tarthatott, így az addigi információk bekerülhettek a modellbe). A
# Llama-3-70B-hez ez 2024-05-01. A vég alapértelmezetten a jelen.
# Opcionálisan felülírható a SIM_START_DATE / SIM_END_DATE környezeti változóval
# (ISO formátum, pl. SIM_START_DATE=2026-03-02), a fájl módosítása nélkül.
SIMULATION_START_DATE: date = date.fromisoformat(os.getenv("SIM_START_DATE", "2024-05-01"))
SIMULATION_END_DATE: date = (
    date.fromisoformat(os.environ["SIM_END_DATE"])
    if os.getenv("SIM_END_DATE")
    else date.today()
)


def validate_simulation_window(
    start_date: date = SIMULATION_START_DATE,
    model_profile: ModelProfile | None = None,
) -> None:
    """Figyelmeztet, ha a szimuláció korábban kezdődik, mint a modell kiadása.

    Ez nem dob hibát (a felhasználó szándékosan is választhat korábbi
    kezdést, pl. érzékenységvizsgálathoz), csak naplóz egy figyelmeztetést,
    mivel ez look-ahead bias-t okozhat.

    Args:
        start_date: A vizsgálni kívánt szimulációs kezdő dátum.
        model_profile: A vizsgálni kívánt modellprofil (alapértelmezetten az
            aktív profil).
    """
    profile = model_profile or get_model_profile()
    if start_date < profile.release_date:
        logger.warning(
            "A szimuláció kezdete (%s) korábbi, mint a(z) '%s' modell "
            "kiadási dátuma (%s). Ez look-ahead bias-t okozhat.",
            start_date.isoformat(),
            profile.name,
            profile.release_date.isoformat(),
        )


# ---------------------------------------------------------------------------
# Döntési frekvencia
# ---------------------------------------------------------------------------
# A havi ciklus helyett heti ciklus; a frekvencia (napokban) paraméter.
DECISION_FREQUENCY_DAYS: int = 7

# ---------------------------------------------------------------------------
# Egyetlen eszköz (ETF) és árfolyam-előzmény
# ---------------------------------------------------------------------------
# Egyedi részvények, "top 50 ETF" lista és több eszközös allokáció megszűnt.
ETF_TICKER: str = os.getenv("ETF_TICKER", "VWCE.DE")

# Az árfolyam-visszatekintési ablak (ciklusokban, itt: hetekben) a vételi
# jelzéshez (visszaesés a visszatekintő csúcshoz képest).
PRICE_LOOKBACK_CYCLES: int = 52
DIP_THRESHOLD: float = 0.05

# A szabályalapú (mozgóátlag) időzítési stratégia ablakhossza ciklusokban.
MOVING_AVERAGE_WINDOW_CYCLES: int = 20

# ---------------------------------------------------------------------------
# Kényszerfeltételek (opcionális, konfigurálható korlátok)
# ---------------------------------------------------------------------------
# NINCS beégetett készpénzlimit alapértelmezésben: a korábbi "max 20%
# készpénz" szabály megszűnt, mert az első ciklusokban kényszervásárlást
# okozna akkor is, ha a stratégia kedvezőtlennek ítéli a piacot.
DEFAULT_MAX_CASH_RATIO: float | None = None

# A halasztás maximális hossza ciklusokban (None = nincs korlát).
DEFAULT_MAX_DEFERRAL_CYCLES: int | None = 12

# Eladás alapértelmezésben nem engedélyezett: a stratégia csak a vásárlás
# időzítéséről dönt, a korábban megvett eszközt nem adja el.
DEFAULT_ALLOW_SELLING: bool = False

# ---------------------------------------------------------------------------
# Nem diszkrecionális / diszkrecionális felosztás
# ---------------------------------------------------------------------------
# A heti keret ekkora hányada diszkrecionális (időzíthető); a maradék minden
# ciklusban automatikusan befektetésre kerül (mechanikus DCA-komponens).
DEFAULT_DISCRETIONARY_RATIO: float = 0.5

# ---------------------------------------------------------------------------
# Kontextus a döntéshozó ügynöknek
# ---------------------------------------------------------------------------
# Az előző N ciklus döntése és indoklása kerül a promptba.
PRIOR_DECISIONS_CONTEXT_N: int = 3

# ---------------------------------------------------------------------------
# Tranzakciós költség
# ---------------------------------------------------------------------------
DEFAULT_TRANSACTION_FEE_PCT: float = 0.001

# ---------------------------------------------------------------------------
# Hírbeszerzés
# ---------------------------------------------------------------------------
# A hírbeszerzés (GDELT BigQuery jelöltkiválasztás + Wayback/élő letöltés +
# tokenkeret-alapú csonkítás) paraméterei a config.yaml `news` szekciójában
# élnek (ld. news/config.py), NEM itt: az előkészítés (`scripts/
# prepare_news.py`) és a szimuláció olvasása (`news/store.py`) más
# függőségeket igényel, mint ez a modul, ezért szándékosan külön konfiguráció.

# ---------------------------------------------------------------------------
# Kiértékelés
# ---------------------------------------------------------------------------
RISK_FREE_RATE_ANNUAL: float = 0.02
CYCLES_PER_YEAR: float = 365.25 / DECISION_FREQUENCY_DAYS
DAYS_PER_YEAR: float = 365.25


if __name__ == "__main__":
    active_profile = get_model_profile()
    print(f"DEV_MODE: {DEV_MODE}")
    print(f"Aktív modellprofil: {active_profile}")
    print(
        f"Szimulációs időtáv: {SIMULATION_START_DATE.isoformat()} – "
        f"{SIMULATION_END_DATE.isoformat()}"
    )
    validate_simulation_window()
    print(f"Döntési frekvencia: {DECISION_FREQUENCY_DAYS} nap")
    print(f"ETF ticker: {ETF_TICKER}")
    print(
        f"Diszkrecionális arány: {DEFAULT_DISCRETIONARY_RATIO:.0%}, "
        f"max készpénz: {DEFAULT_MAX_CASH_RATIO}, "
        f"max halasztás: {DEFAULT_MAX_DEFERRAL_CYCLES} ciklus, "
        f"eladás engedélyezve: {DEFAULT_ALLOW_SELLING}"
    )
