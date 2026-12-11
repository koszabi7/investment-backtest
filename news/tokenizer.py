"""Tokenizáló wrapper a hírek tokenkeret-alapú csonkításához.

Elsődlegesen a modell saját (Llama-3) tokenizálóját használja, a
`tokenizers` csomagon keresztül egy helyi `tokenizer.json` fájlból betöltve
(a `news_config.NewsConfig.tokenizer_path` mutat rá). Ha a fájl nincs
megadva, nem létezik, vagy nem tölthető be, egy szóalapú heurisztikus
becslésre esünk vissza (`fallback_tokens_per_word` szorzóval); ilyenkor a
hívónak a biztonsági ráhagyást a `fallback_safety_margin_multiplier`
értékével kell megnöveznie (ld. `news/budget.py`), mert a becslés kevésbé
pontos, mint a valós tokenizálás.

A `tokenizer.json` beszerzéséről (Llama-3 licenc, Hugging Face) ld. a
README.md "Hírbeszerzés" szakaszát.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Protocol

logger = logging.getLogger(__name__)


class _EncodedSequence(Protocol):
    """A `tokenizers.Tokenizer.encode()` visszatérési értékének releváns része."""

    ids: list[int]


class NewsTokenizer:
    """Tokenszámláló: valós Llama-3 tokenizálóval, vagy heurisztikus becsléssel.

    Attributes:
        is_heuristic: Igaz, ha nincs betöltött valós tokenizáló, és a
            szóalapú becslés van használatban.
    """

    def __init__(
        self,
        tokenizer_path: str | Path | None,
        fallback_tokens_per_word: float,
    ) -> None:
        """Betölti a tokenizálót, vagy előkészíti a heurisztikus becslést.

        Args:
            tokenizer_path: A helyi `tokenizer.json` elérési útja, vagy
                `None`, ha nincs (ekkor mindig heurisztikus becslés történik).
            fallback_tokens_per_word: A heurisztikus becslés szorzója
                (token/szó).
        """
        self._fallback_tokens_per_word = fallback_tokens_per_word
        self._tokenizer = None
        self.is_heuristic = True

        if tokenizer_path:
            self._tokenizer = self._try_load(Path(tokenizer_path))
            self.is_heuristic = self._tokenizer is None

    @staticmethod
    def _try_load(path: Path) -> object | None:
        """Betölti a `tokenizers` Tokenizer objektumot, hibát nem dob (`None`-t ad vissza)."""
        if not path.exists():
            logger.warning(
                "A megadott tokenizer_path (%s) nem létezik; szóalapú "
                "becslésre esünk vissza (duplázott biztonsági ráhagyással).",
                path,
            )
            return None
        try:
            from tokenizers import Tokenizer

            return Tokenizer.from_file(str(path))
        except Exception as exc:  # noqa: BLE001 - a tokenizáló hiánya nem lehet végzetes
            logger.warning(
                "A tokenizáló betöltése sikertelen (%s): %s: %s; szóalapú "
                "becslésre esünk vissza (duplázott biztonsági ráhagyással).",
                path,
                type(exc).__name__,
                exc,
            )
            return None

    def count_tokens(self, text: str) -> int:
        """Megszámolja (vagy szóalapon becsli) a szöveg tokenjeinek számát.

        Args:
            text: A vizsgált szöveg.

        Returns:
            A tokenek (becsült) száma. Üres szövegre 0.
        """
        if not text:
            return 0
        if self._tokenizer is not None:
            encoded: _EncodedSequence = self._tokenizer.encode(text)
            return len(encoded.ids)
        word_count = len(text.split())
        # +1: a kerekítési hiba miatt inkább túlbecsüljünk, mint alulbecsüljünk.
        return int(word_count * self._fallback_tokens_per_word) + 1


if __name__ == "__main__":
    tokenizer = NewsTokenizer(tokenizer_path=None, fallback_tokens_per_word=1.35)
    sample = "Ez egy rövid teszt mondat a tokenizáló ellenőrzésére."
    print(f"is_heuristic={tokenizer.is_heuristic}")
    print(f"'{sample}' -> {tokenizer.count_tokens(sample)} token (becsült)")
