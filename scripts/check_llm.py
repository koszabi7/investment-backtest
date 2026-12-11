#!/usr/bin/env python3
"""Smoke teszt az aktív LLM-végponthoz.

Ellenőrzi, hogy:
    1. az aktív modellprofil (`config.get_model_profile()`, a `.env`
       `LLM_PROFILE`/`LLM_BASE_URL`/`LLM_API_KEY`/`LLM_MODEL` változói által
       meghatározott) szervere elérhető-e, és
    2. egy valódi (nem mock) mintahívásra az Elemző ügynök érvényes
       `AnalystAssessment` sémának megfelelő választ ad-e vissza.

A teszt a `config.DEV_MODE`-ot a hívás idejére kikapcsolja, és
`raise_on_error=True`-val hívja az `llm_client`-et, hogy egy valódi hiba ne
a biztonságos mock/fallback mögé rejtve, hanem explicit hibaüzenetként
jelenjen meg.

Használat:
    python scripts/check_llm.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# A projekt gyökere (a szülő könyvtár) elérése, mivel a modulok nem csomagként,
# hanem egymást közvetlenül importáló, gyökérszintű fájlokként vannak írva.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from datetime import date  # noqa: E402

import config  # noqa: E402
from llm import client as llm_client  # noqa: E402
from news.types import NewsArticle  # noqa: E402
from llm.schemas import AnalystAssessment  # noqa: E402

_SAMPLE_ARTICLES: list[NewsArticle] = [
    NewsArticle(
        rank=1,
        url="https://example.com/sample-1",
        title="A jegybank tartotta az alapkamatot",
        domain="example.com",
        published_date=date(2024, 5, 1),
        volume=1.0,
        text_source="live",
        snapshot_timestamp=None,
        full_text="A jegybank tartotta az alapkamatot, a piac a várakozásoknak megfelelően reagált.",
        word_count=11,
    ),
    NewsArticle(
        rank=2,
        url="https://example.com/sample-2",
        title="Vegyes negyedéves gyorsjelentések",
        domain="example.com",
        published_date=date(2024, 5, 1),
        volume=1.0,
        text_source="live",
        snapshot_timestamp=None,
        full_text="Vegyes negyedéves gyorsjelentések érkeztek a nagy technológiai vállalatoktól.",
        word_count=9,
    ),
]


def main() -> int:
    profile = config.get_model_profile()
    print(
        f"Aktív profil: '{profile.name}' | modell: {profile.model_id} | "
        f"base_url: {profile.base_url} | kontextusablak: "
        f"{profile.context_window_tokens} token"
    )

    print("\n[1/2] Szerver elérhetőségének ellenőrzése...")
    if not llm_client.ping_server():
        print(
            "[HIBA] A szerver nem érhető el. Ellenőrizd, hogy fut-e (pl. "
            "`ollama serve`, vagy a felhős végpont és az API-kulcs helyes-e)."
        )
        return 1
    print("[OK] A szerver válaszolt.")

    print("\n[2/2] Mintahívás az Elemző ügynökhöz...")
    was_dev_mode = config.DEV_MODE
    config.DEV_MODE = False  # a smoke teszt valódi hívást akar indítani
    try:
        assessment = llm_client.get_analyst_assessment(
            articles=_SAMPLE_ARTICLES,
            window_start="2024-05-01",
            window_end="2024-05-08",
            raise_on_error=True,
        )
    except Exception as exc:  # noqa: BLE001 - a smoke teszt célja pont a hiba felszínre hozása
        print(f"[HIBA] Az Elemző ügynök hívása sikertelen volt: {type(exc).__name__}: {exc}")
        return 1
    finally:
        config.DEV_MODE = was_dev_mode

    if not isinstance(assessment, AnalystAssessment):
        print("[HIBA] A válasz nem AnalystAssessment típusú.")
        return 1

    print("[OK] Érvényes AnalystAssessment érkezett:")
    print(assessment.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
