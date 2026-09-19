"""A TDK Investment Simulation globális konfigurációja.

Ez a modul tartalmazza a fejlesztési mód kapcsolóját, a szimuláció időtávját és
a look-ahead bias elkerülését szolgáló, az idővonalhoz igazított
modellszekvenciát.
"""

from __future__ import annotations

from datetime import date

# ---------------------------------------------------------------------------
# Fejlesztési mód
# ---------------------------------------------------------------------------
# True esetén az llm_client.py NEM küld ki hálózati kérést: a schemas.py-nak
# megfelelő, szimulált Pydantic objektumot ad vissza (Mock First elv).
DEV_MODE: bool = True

# ---------------------------------------------------------------------------
# Szimulációs időtáv
# ---------------------------------------------------------------------------
SIMULATION_START_DATE: date = date(2021, 9, 1)
SIMULATION_END_DATE: date = date(2026, 5, 1)

# ---------------------------------------------------------------------------
# Modellszekvencia (look-ahead bias elkerülése)
# ---------------------------------------------------------------------------
# Kulcs: a modell bevezetésének dátuma; érték: az adott pillanattól használandó,
# fagyasztott tudásbázisú modell neve. Egy szimulációs hónaphoz mindig a
# legutolsó, a dátumnál nem későbbi modellt kell használni.
MODEL_SEQUENCE: dict[date, str] = {
    date(2021, 9, 1): "gpt-4-0613",
    date(2023, 5, 1): "gpt-4-1106-preview",
    date(2024, 5, 1): "gpt-4o-2024-05-13",
    date(2025, 4, 1): "gpt-4.1-2025-04-14",
}


def get_active_model(simulation_date: date) -> str:
    """A megadott szimulációs dátumhoz tartozó modell nevét adja vissza.

    A MODEL_SEQUENCE-ből a legutolsó, a dátumnál nem későbbi bejegyzést
    választja, így garantált, hogy a szimuláció nem "lát előre".
    """
    valid_starts = [start for start in MODEL_SEQUENCE if start <= simulation_date]
    if not valid_starts:
        raise ValueError(
            f"Nincs érvényes modell a(z) {simulation_date.isoformat()} dátumhoz. "
            f"A modellszekvencia legkorábbi bejegyzése: "
            f"{min(MODEL_SEQUENCE).isoformat()}."
        )
    return MODEL_SEQUENCE[max(valid_starts)]


if __name__ == "__main__":
    print(f"DEV_MODE: {DEV_MODE}")
    print(
        f"Szimulációs időtáv: {SIMULATION_START_DATE.isoformat()} – "
        f"{SIMULATION_END_DATE.isoformat()}"
    )
    print("Modellszekvencia:")
    for start in sorted(MODEL_SEQUENCE):
        print(f"  {start.isoformat()} -> {MODEL_SEQUENCE[start]}")
