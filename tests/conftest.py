"""Pytest konfiguráció: a projekt gyökere elérhető legyen importra.

A modulok nem csomagként (nincs `__init__.py`/telepítés), hanem egymást
közvetlenül importáló, gyökérszintű fájlokként vannak írva; ez a `conftest.py`
biztosítja, hogy a `tests/` alól futtatott pytest is megtalálja őket.
"""

from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
