"""A kétügynökös AI (LLM) döntéshozó réteg.

A döntéshozatal két, egymástól elszeparált hívásra bomlik:
    - `get_analyst_assessment`: az "Elemző" ügynök csak a heti híreket látja,
      és strukturált piaci hangulat-/kockázatértékelést ad.
    - `get_timing_decision`: a "Döntéshozó" ügynök az Elemző értékelését, az
      árfolyamot, a portfólió állapotát és a korábbi döntéseket kapja, a
      hírek szövegét NEM. Kizárólag a diszkrecionális összeg időzítéséről
      dönt; eszközválasztás nincs.

Mindkét ügynök ugyanazt a rögzített modellt használja (ld. config.py
modellprofiljai), de külön kontextusban, külön Pydantic sémával validálva. A
strukturált kimenetet az OpenAI SDK `beta.chat.completions.parse` hívása
kényszeríti ki: a `response_format` maga a Pydantic-séma, így a válasz már
validáltan érkezik vissza, kézi JSON-dekódolás nélkül.

Fejlesztési módban (`config.DEV_MODE = True`) hálózati hívás nélkül, egy
egyszerű, determinisztikus mock eredményt adnak vissza (Mock First elv).

Hibás/hiányos válasz esetén a hívás `config.LLM_MAX_RETRIES` alkalommal
megismétlődik; minden hiba naplózásra kerül. Végső hiba esetén biztonságos,
passzív alapértelmezésre esünk vissza, hogy egy-egy hibás API-válasz ne
szakítsa meg a szimulációt (kivéve, ha a hívó `raise_on_error=True`-t adott
át, pl. a `scripts/check_llm.py` smoke teszt esetén).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from typing import TypeVar

import openai
from pydantic import BaseModel

import config
from news.budget import allocate_news_budget, render_news_block
from news.config import NewsConfig, load_news_config
from news.tokenizer import NewsTokenizer
from news.types import NewsArticle
from llm.prompts import (
    ANALYST_SYSTEM_PROMPT,
    ANALYST_USER_PROMPT_TEMPLATE,
    DECISION_SYSTEM_PROMPT,
    DECISION_USER_PROMPT_TEMPLATE,
)
from reporting.report_records import LLMCallLog
from llm.schemas import AnalystAssessment, TimingDecision

logger = logging.getLogger(__name__)

_SchemaT = TypeVar("_SchemaT", bound=BaseModel)

# Durva, karakterszám-alapú token-becslés (kb. 4 karakter/token), mivel a
# Llama-3 tokenizálóhoz nincs beépített, függőségmentes megoldás. Csak
# figyelmeztetéshez használjuk, nem pontos elszámoláshoz.
_CHARS_PER_TOKEN_ESTIMATE: float = 4.0
_CONTEXT_SAFETY_MARGIN: float = 0.9

# A DEV módban visszaadott mock döntések.
# A hírkeret szűkítésének legfeljebb ennyi újraszámolási köre (túllógás esetén).
_MAX_NEWS_TRIM_ITERATIONS: int = 5

_MOCK_ANALYST_SENTIMENT: float = 0.0
_MOCK_ANALYST_RISK: str = "medium"
_MOCK_ANALYST_REASONING: str = "Mock reasoning: DEV_MODE, no real news analysis."

_MOCK_MOVING_AVERAGE_WINDOW: int = 20
_MOCK_PARTIAL_INVEST_RATIO: float = 0.3

# A klienseket profilonként lustán, csak az első éles híváskor hozzuk létre.
_clients: dict[str, openai.OpenAI] = {}

# A hírbeszerzési konfigurációt és a tokenizálót lustán, egyszer töltjük be.
_news_config: NewsConfig | None = None
_news_tokenizer: NewsTokenizer | None = None


def _get_news_config() -> NewsConfig:
    """Lustán betölti (és gyorsítótárazza) a `config.yaml` `news` szekcióját."""
    global _news_config
    if _news_config is None:
        _news_config = load_news_config()
    return _news_config


def _get_news_tokenizer() -> NewsTokenizer:
    """Lustán betölti (és gyorsítótárazza) a hírkeret-elosztáshoz használt tokenizálót."""
    global _news_tokenizer
    if _news_tokenizer is None:
        news_cfg = _get_news_config()
        _news_tokenizer = NewsTokenizer(
            tokenizer_path=news_cfg.tokenizer_path,
            fallback_tokens_per_word=news_cfg.fallback_tokens_per_word,
        )
    return _news_tokenizer


def _get_client() -> openai.OpenAI:
    """Visszaadja az aktív modellprofilhoz tartozó OpenAI-kompatibilis klienst.

    Az API-kulcsot, a base_url-t és a modell nevét a `config.get_model_profile()`
    adja (a `.env` `LLM_PROFILE`/`LLM_BASE_URL`/`LLM_API_KEY`/`LLM_MODEL`
    változóiból, ld. config.py).

    Raises:
        RuntimeError: Ha az aktív profilhoz nincs API-kulcs, és a végpont
            nem lokális (localhost) — ilyenkor feltehetően hiányzik a
            `LLM_API_KEY` beállítása a `.env`-ben.
    """
    profile = config.get_model_profile()
    if profile.name not in _clients:
        if not profile.api_key and "localhost" not in profile.base_url:
            raise RuntimeError(
                f"Nincs API-kulcs a(z) '{profile.name}' modellprofilhoz "
                f"({profile.base_url}). Állítsd be a LLM_API_KEY környezeti "
                f"változót a .env fájlban."
            )
        _clients[profile.name] = openai.OpenAI(
            api_key=profile.api_key or "not-needed",
            base_url=profile.base_url,
        )
    return _clients[profile.name]


def _estimate_tokens(text: str) -> int:
    """Durva token-becslés karakterszám alapján."""
    return int(len(text) / _CHARS_PER_TOKEN_ESTIMATE)


def _check_context_budget(system_prompt: str, user_prompt: str) -> None:
    """Figyelmeztet, ha a becsült promptméret közelíti a kontextusablakot.

    Ez egy durva, karakterszám-alapú ellenőrzés, elsősorban a Döntéshozó
    promptjához (a `PRIOR_DECISIONS_CONTEXT_N` felelős a méretének
    korlátozásáért); az Elemző promptjának hírrésze már pontos, tokenizáló-
    alapú keretezést kap (ld. `news/budget.py`). Csak naplóz, nem vágja le
    automatikusan a promptot.
    """
    profile = config.get_model_profile()
    estimated = _estimate_tokens(system_prompt) + _estimate_tokens(user_prompt)
    budget = int(profile.context_window_tokens * _CONTEXT_SAFETY_MARGIN)
    if estimated > budget:
        logger.warning(
            "A becsült promptméret (~%d token) meghaladja a(z) '%s' modell "
            "kontextusablakának biztonságos részét (~%d token, "
            "kontextusablak: %d). Fontold meg a PRIOR_DECISIONS_CONTEXT_N "
            "csökkentését.",
            estimated,
            profile.name,
            budget,
            profile.context_window_tokens,
        )


def _parse_json_response(text: str, schema_cls: type[BaseModel]) -> BaseModel:
    """Az első JSON objektumot kinyeri a nyers válaszból és validálja.

    Raises:
        ValueError: Ha nincs JSON objektum, vagy az nem felel meg a sémának.
    """
    start = text.find("{")
    if start < 0:
        raise ValueError(f"A válasz nem tartalmaz JSON objektumot: {text[:200]!r}")
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError as exc:
        raise ValueError(f"A válasz JSON-ja hibás: {exc}") from exc
    return schema_cls.model_validate(obj)



def _call_llm_structured(
    system_prompt: str,
    user_prompt: str,
    schema_cls: type[_SchemaT],
) -> tuple[_SchemaT, str | None, int | None]:
    """Meghívja az aktív LLM-et, és a `schema_cls` sémának megfelelő,
    validált Pydantic objektumot adja vissza a nyers válaszszöveggel és a
    tényleges (a szolgáltató által mért) prompttokenszámmal együtt.

    A strukturált kimenetet az OpenAI SDK `beta.chat.completions.parse`
    hívása kényszeríti ki (`response_format=schema_cls`); a válasz `.parsed`
    mezője már egy validált `schema_cls` példány, a `.content` pedig a
    modell által visszaadott nyers JSON-szöveg (kézi dekódolás nélkül is
    megmarad, hogy a riportban az eredeti válasz is megjelenhessen).

    Hibás/hiányos válasz (elutasítás, sémasértés, hálózati hiba) esetén
    `config.LLM_MAX_RETRIES` alkalommal megismétli a hívást, minden hibát
    naplózva.

    Returns:
        A (validált objektum, nyers válaszszöveg, tényleges prompttokenek
        [`usage.prompt_tokens`, vagy `None`, ha a szolgáltató nem adja meg])
        hármas.

    Raises:
        ValueError: Ha minden próbálkozás után sem érkezik a sémának
            megfelelő válasz.
    """
    _check_context_budget(system_prompt, user_prompt)
    client = _get_client()
    profile = config.get_model_profile()

    last_error: Exception | None = None
    for attempt in range(config.LLM_MAX_RETRIES + 1):
        try:
            kwargs: dict[str, object] = {
                "model": profile.model_id,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": config.LLM_TEMPERATURE,
            }
            if config.LLM_SEED is not None:
                kwargs["seed"] = config.LLM_SEED

            if config.LLM_STRUCTURED_MODE == "schema":
                # Szerveroldali sémakényszerítés (pl. lokális Ollama).
                kwargs["response_format"] = schema_cls
                completion = client.beta.chat.completions.parse(**kwargs)
                message = completion.choices[0].message
                if getattr(message, "refusal", None):
                    raise ValueError(f"Az LLM elutasította a választ: {message.refusal}")
                parsed = message.parsed
            else:
                # "prompt" mód: nincs szerveroldali kényszerítés (a HF/
                # Featherless végponton a response_format értelmetlen,
                # végtelen kimenetet adott); a promptból kapott JSON-t
                # kliensoldalon nyerjük ki és Pydantic-kal validáljuk.
                kwargs["max_tokens"] = config.LLM_MAX_OUTPUT_TOKENS
                completion = client.chat.completions.create(**kwargs)
                message = completion.choices[0].message
                parsed = _parse_json_response(message.content or "", schema_cls)
            if parsed is None:
                raise ValueError(
                    "Az LLM nem adott a sémának megfelelő, elemezhető választ."
                )
            usage = getattr(completion, "usage", None)
            prompt_tokens = getattr(usage, "prompt_tokens", None) if usage is not None else None
            return parsed, message.content, prompt_tokens
        except Exception as exc:  # noqa: BLE001 - a hívás sosem szakíthatja meg a szimulációt
            last_error = exc
            logger.error(
                "LLM hívás sikertelen (%d/%d. próbálkozás, séma: %s): %s: %s",
                attempt + 1,
                config.LLM_MAX_RETRIES + 1,
                schema_cls.__name__,
                type(exc).__name__,
                exc,
            )

    raise ValueError(
        f"Az LLM {config.LLM_MAX_RETRIES + 1} próbálkozás után sem adott "
        f"érvényes, {schema_cls.__name__} sémának megfelelő választ: {last_error}"
    )


def ping_server() -> bool:
    """Ellenőrzi, hogy az aktív modellprofil szervere elérhető-e.

    A `client.models.list()` hívást használja: ez a legtöbb OpenAI-
    kompatibilis szerveren (Ollama, Groq stb.) egyszerű, olcsó "ping".

    Returns:
        `True`, ha a szerver válaszolt (a modell nem feltétlenül létezik
        rajta), `False` egyébként.
    """
    try:
        client = _get_client()
        client.models.list()
        return True
    except Exception as exc:  # noqa: BLE001 - ez maga a diagnosztikai lekérdezés
        logger.error("A szerver nem érhető el: %s: %s", type(exc).__name__, exc)
        return False


def _fallback_analyst_assessment() -> AnalystAssessment:
    """Biztonságos, neutrális Elemző-értékelés API-hiba esetére."""
    return AnalystAssessment(
        reasoning="LLM error, neutral default assessment.",
        market_sentiment=0.0,
        risk_level="medium",
    )


def _fallback_timing_decision() -> TimingDecision:
    """Biztonságos, passzív alapértelmezett döntés API-hiba esetére."""
    return TimingDecision(
        reasoning="LLM error, default full investment.",
        action="INVEST_ALL",
        divest_ratio=0.0,
        user_message="A technical error occurred; the system continues with "
        "the safe, planned investment.",
    )


def _mock_analyst_assessment() -> AnalystAssessment:
    """DEV_MODE: statikus, neutrális Elemző-értékelés hálózati hívás nélkül."""
    return AnalystAssessment(
        market_sentiment=_MOCK_ANALYST_SENTIMENT,
        risk_level=_MOCK_ANALYST_RISK,
        reasoning=_MOCK_ANALYST_REASONING,
    )


def _mock_timing_decision(price_history: Sequence[float]) -> TimingDecision:
    """DEV_MODE: mozgóátlaghoz viszonyított, egyszerű mock döntés.

    Ez csak a fejlesztési időhurok tesztelésére szolgáló heurisztika, nem a
    `timing.MovingAverageStrategy`-t hívja meg (a mock és a valós szabályalapú
    stratégia szándékosan függetlenek egymástól).
    """
    if len(price_history) < 2:
        invest_ratio = 1.0
    else:
        window = price_history[-_MOCK_MOVING_AVERAGE_WINDOW:]
        moving_average = sum(window) / len(window)
        invest_ratio = 1.0 if price_history[-1] <= moving_average else _MOCK_PARTIAL_INVEST_RATIO

    return TimingDecision.from_invest_ratio(
        invest_ratio,
        reasoning="Mock decision: DEV_MODE, moving-average heuristic.",
        user_message="Mock message: stick to your plan!",
    )


def get_analyst_assessment(
    articles: Sequence[NewsArticle],
    window_start: str,
    window_end: str,
    *,
    debug_log: list[LLMCallLog] | None = None,
    raise_on_error: bool = False,
) -> AnalystAssessment:
    """Lekéri az Elemző ügynök piaci hangulat-/kockázatértékelését.

    A híreket a tokenkeret szerint dinamikusan osztja el és csonkolja
    (ld. `news/budget.py`): a keretet a system prompt, a hírek nélküli user
    prompt, a kimeneti keret (`news_config.reserved_output_tokens`) és a
    biztonsági ráhagyás (`news_config.safety_margin`) levonása után számolja
    a modell aktív `num_ctx`-éből (`config.get_model_profile().
    context_window_tokens`).

    Args:
        articles: A hét letöltött cikkei (ld. `news_store.load_week_articles`),
            a BigQuery-rangsor (volumen szerinti) sorrendjében.
        window_start: A hírablak kezdete "YYYY-MM-DD" formátumban.
        window_end: A hírablak vége "YYYY-MM-DD" formátumban.
        debug_log: Ha megadott, a hívó ide gyűjti a tényleges promptot és a
            nyers választ (`LLMCallLog`), pl. a `reporting/html_report.py` riporthoz.
            DEV_MODE-ban is feltöltődik (a promptot akkor is összeállítjuk,
            csak nem küldjük el), hogy a riport mock futásnál is
            informatív legyen.
        raise_on_error: Ha `True`, hiba esetén a kivétel továbbdobódik a
            biztonságos alapértelmezés visszaadása helyett (pl.
            `scripts/check_llm.py`-hoz, hogy a hiba ne rejtőzzön el). Ez
            vonatkozik arra az esetre is, ha a tényleges prompttokenek
            meghaladják a `num_ctx - reserved_output_tokens` limitet.

    Returns:
        A validált `AnalystAssessment` objektum.
    """
    news_cfg = _get_news_config()
    tokenizer = _get_news_tokenizer()
    num_ctx = config.get_model_profile().context_window_tokens
    max_prompt_tokens = num_ctx - news_cfg.reserved_output_tokens

    # A "híreken kívüli" user prompt tokenköltsége (a hírblokk helyén üres
    # string-gel kitöltve) – ez pontosan a news/budget.py formulájának
    # `user_prompt_tokens_without_news` tagja.
    user_prompt_without_news = ANALYST_USER_PROMPT_TEMPLATE.format(
        window_start=window_start,
        window_end=window_end,
        news_articles="",
    )

    # A hírkeretet a tokenizáló számolja, de a tényleges prompt mérete ettől
    # kissé eltérhet (heurisztikus tokenizáló, sablonszövegek). Ezért a kész
    # promptot a `_check_context_budget` konzervatív, karakteralapú
    # becslésével is ellenőrizzük, és ha túllógna, a HÍREKBŐL veszünk el
    # (a keretet a túllógás mértékével szűkítve, újraelosztva), nem a többi
    # részből.
    prompt_limit = min(
        max_prompt_tokens, int(num_ctx * _CONTEXT_SAFETY_MARGIN)
    )
    extra_margin = 0
    for _ in range(_MAX_NEWS_TRIM_ITERATIONS + 1):
        truncated_articles, budget_report = allocate_news_budget(
            articles,
            system_prompt=ANALYST_SYSTEM_PROMPT,
            user_prompt_without_news=user_prompt_without_news,
            tokenizer=tokenizer,
            num_ctx=num_ctx,
            reserved_output_tokens=news_cfg.reserved_output_tokens,
            safety_margin=news_cfg.safety_margin + extra_margin,
            fallback_safety_margin_multiplier=news_cfg.fallback_safety_margin_multiplier,
        )
        news_block = render_news_block(truncated_articles)
        user_prompt = ANALYST_USER_PROMPT_TEMPLATE.format(
            window_start=window_start,
            window_end=window_end,
            news_articles=news_block,
        )
        estimated = _estimate_tokens(ANALYST_SYSTEM_PROMPT) + _estimate_tokens(user_prompt)
        overshoot = estimated - prompt_limit
        if overshoot <= 0 or not truncated_articles:
            break
        logger.info(
            "Az Elemző promptja túllógna (becsült ~%d > limit %d token); "
            "a hírkeretet %d tokennel szűkítjük.",
            estimated,
            prompt_limit,
            overshoot,
        )
        # A heurisztikus tokenizálónál a margó többszörösen számít bele
        # (ld. fallback_safety_margin_multiplier), ezért arra osztunk.
        multiplier = (
            news_cfg.fallback_safety_margin_multiplier if tokenizer.is_heuristic else 1.0
        )
        extra_margin += int(overshoot / multiplier) + 1
    else:
        logger.warning(
            "Az Elemző promptja a hírek szűkítése után is a becsült limit fölött "
            "maradt (~%d > %d token).",
            estimated,
            prompt_limit,
        )

    logger.info(
        "Hírkeret (%s–%s): news_budget=%d token, %d/%d cikk fért be, "
        "heurisztikus tokenizáló=%s",
        window_start,
        window_end,
        budget_report.news_budget,
        len(truncated_articles),
        len(articles),
        budget_report.used_heuristic_tokenizer,
    )
    for item in budget_report.per_article:
        logger.debug(
            "  [%d] %s: %d/%d token, %d/%d szó",
            item.rank,
            item.title,
            item.allocated_tokens,
            item.full_tokens,
            item.used_words,
            item.total_words,
        )

    if config.DEV_MODE:
        logger.debug("[MOCK ELEMZŐ] Értékelés generálva")
        assessment = _mock_analyst_assessment()
        if debug_log is not None:
            debug_log.append(
                LLMCallLog(
                    agent="Elemző",
                    model=f"mock ({config.get_model_profile().model_id})",
                    system_prompt=ANALYST_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    raw_response=None,
                    parsed=assessment.model_dump(),
                )
            )
        return assessment

    try:
        assessment, raw_response, prompt_tokens = _call_llm_structured(
            ANALYST_SYSTEM_PROMPT, user_prompt, AnalystAssessment
        )
    except Exception as exc:  # noqa: BLE001
        logger.error("Elemző ügynök hívása sikertelen: %s", exc)
        if debug_log is not None:
            debug_log.append(
                LLMCallLog(
                    agent="Elemző",
                    model=config.get_model_profile().model_id,
                    system_prompt=ANALYST_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    raw_response=None,
                    parsed=None,
                    error=str(exc),
                )
            )
        if raise_on_error:
            raise
        return _fallback_analyst_assessment()

    if prompt_tokens is not None:
        logger.info(
            "Tényleges prompttokenek (Elemző, usage.prompt_tokens): %d (limit: %d)",
            prompt_tokens,
            max_prompt_tokens,
        )
        if prompt_tokens > max_prompt_tokens:
            overflow_message = (
                f"A tényleges prompttokenek ({prompt_tokens}) meghaladják a "
                f"num_ctx - reserved_output_tokens limitet ({max_prompt_tokens}); "
                f"a hívás hibának minősül."
            )
            logger.error(overflow_message)
            if raise_on_error:
                raise ValueError(overflow_message)

    if debug_log is not None:
        debug_log.append(
            LLMCallLog(
                agent="Elemző",
                model=config.get_model_profile().model_id,
                system_prompt=ANALYST_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                raw_response=raw_response,
                parsed=assessment.model_dump(),
            )
        )
    return assessment


def get_timing_decision(
    *,
    profile_name: str,
    current_date: str,
    current_price: float,
    price_history: Sequence[float],
    lookback_cycles: int,
    portfolio_value: float,
    invested_ratio: float,
    non_discretionary_budget: float,
    discretionary_budget: float,
    analyst_assessment: AnalystAssessment,
    prior_decisions: Sequence[dict[str, object]],
    selling_allowed: bool,
    debug_log: list[LLMCallLog] | None = None,
    raise_on_error: bool = False,
) -> TimingDecision:
    """Lekéri a Döntéshozó ügynök időzítési döntését egy adott ciklusra.

    Args:
        profile_name: Az aktuális időzítési stratégia neve.
        current_date: A ciklus "YYYY-MM-DD" formátumú dátuma.
        current_price: Az ETF aktuális egységára.
        price_history: Az eddig megfigyelt árak, a jelenlegivel együtt.
        lookback_cycles: A visszatekintési ablak hossza ciklusokban.
        portfolio_value: A portfólió teljes értéke.
        invested_ratio: A portfólió jelenlegi befektetett hányada.
        non_discretionary_budget: Az e ciklusban automatikusan befektetett
            (nem diszkrecionális) összeg.
        discretionary_budget: A most rendelkezésre álló diszkrecionális
            összeg (e ciklus diszkrecionális kerete + felhalmozott készpénz).
        analyst_assessment: Az Elemző ügynök strukturált értékelése.
        prior_decisions: A korábbi ciklusok döntései (legfeljebb
            `config.PRIOR_DECISIONS_CONTEXT_N` elem).
        selling_allowed: Engedélyezett-e az eladás a jelen profilnál.
        debug_log: Ha megadott, a hívó ide gyűjti a tényleges promptot és a
            nyers választ (`LLMCallLog`), pl. a `reporting/html_report.py` riporthoz.
            DEV_MODE-ban is feltöltődik.
        raise_on_error: Ha `True`, hiba esetén a kivétel továbbdobódik a
            biztonságos alapértelmezés visszaadása helyett.

    Returns:
        A validált `TimingDecision` objektum.
    """
    # Csak relatív adatok kerülnek a promptba (nincs dátum, nincs abszolút
    # árfolyam): a modell ne tudja azonosítani az időszakot (look-ahead).
    if len(price_history) >= 2:
        window = list(price_history[-lookback_cycles:]) if lookback_cycles > 0 else [current_price]
        recent_peak = max(window)
        drawdown = (current_price - recent_peak) / recent_peak if recent_peak > 0.0 else 0.0
        drawdown_text = f"{drawdown:.1%}"
    else:
        drawdown_text = "n/a (not enough price history)"

    ma_window = config.MOVING_AVERAGE_WINDOW_CYCLES
    if len(price_history) >= ma_window and ma_window > 0:
        ma_value = sum(price_history[-ma_window:]) / ma_window
        ma_gap_text = f"{(current_price / ma_value - 1.0):+.1%}" if ma_value > 0.0 else "n/a"
    else:
        ma_gap_text = "n/a (not enough price history)"

    def _past_return(weeks: int) -> str:
        if len(price_history) > weeks and price_history[-1 - weeks] > 0.0:
            return f"{(current_price / price_history[-1 - weeks] - 1.0):+.1%}"
        return "n/a (not enough price history)"

    if prior_decisions:
        # A korábbi indoklások szándékosan nem kerülnek a promptba (horgonyzás
        # ellen); csak a hetek és a befektetett arány.
        n = len(prior_decisions)
        prior_text = "\n".join(
            f"- {n - i} week{'s' if n - i != 1 else ''} ago: invested "
            f"{float(entry.get('invest_ratio', 0.0)):.0%} of the pool"
            for i, entry in enumerate(prior_decisions)
        )
    else:
        prior_text = "- No previous decisions."

    system_prompt = DECISION_SYSTEM_PROMPT.format(
        selling_allowed="allowed" if selling_allowed else "not allowed"
    )
    user_prompt = DECISION_USER_PROMPT_TEMPLATE.format(
        profile_name=profile_name,
        ma_window=ma_window,
        ma_gap=ma_gap_text,
        ret_4w=_past_return(4),
        ret_13w=_past_return(13),
        lookback_cycles=lookback_cycles,
        drawdown_from_peak=drawdown_text,
        invested_ratio=f"{invested_ratio:.1%}",
        non_discretionary_budget=f"{non_discretionary_budget:,.2f} EUR",
        discretionary_budget=f"{discretionary_budget:,.2f} EUR",
        market_sentiment=f"{analyst_assessment.market_sentiment:.2f}",
        risk_level=analyst_assessment.risk_level,
        analyst_reasoning=analyst_assessment.reasoning,
        prior_decisions=prior_text,
    )

    if config.DEV_MODE:
        logger.debug("[MOCK DÖNTÉSHOZÓ] Döntés generálva")
        decision = _mock_timing_decision(price_history)
        if debug_log is not None:
            debug_log.append(
                LLMCallLog(
                    agent="Döntéshozó",
                    model=f"mock ({config.get_model_profile().model_id})",
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    raw_response=None,
                    parsed=decision.model_dump(),
                )
            )
        return decision

    try:
        decision, raw_response, prompt_tokens = _call_llm_structured(
            system_prompt, user_prompt, TimingDecision
        )
        if prompt_tokens is not None:
            logger.debug("Tényleges prompttokenek (Döntéshozó): %d", prompt_tokens)
    except Exception as exc:  # noqa: BLE001
        logger.error("Döntéshozó ügynök hívása sikertelen: %s", exc)
        if debug_log is not None:
            debug_log.append(
                LLMCallLog(
                    agent="Döntéshozó",
                    model=config.get_model_profile().model_id,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    raw_response=None,
                    parsed=None,
                    error=str(exc),
                )
            )
        if raise_on_error:
            raise
        return _fallback_timing_decision()

    if not selling_allowed and decision.divest_ratio > 0.0:
        # Biztonsági korlát: ha a profil nem engedi az eladást, a modell
        # esetleges javaslata ellenére nem hajtunk végre eladást.
        decision = decision.model_copy(update={"divest_ratio": 0.0})

    if debug_log is not None:
        debug_log.append(
            LLMCallLog(
                agent="Döntéshozó",
                model=config.get_model_profile().model_id,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                raw_response=raw_response,
                parsed=decision.model_dump(),
            )
        )
    return decision


if __name__ == "__main__":
    from datetime import date as _date

    _demo_article = NewsArticle(
        rank=1,
        url="https://example.com/demo",
        title="Mock hír: a piaci hangulat semleges",
        domain="example.com",
        published_date=_date(2024, 5, 1),
        volume=1.0,
        text_source="live",
        snapshot_timestamp=None,
        full_text="A piaci hangulat semleges, a jegybanki kamatdöntések a várakozásoknak megfelelően alakultak.",
        word_count=13,
    )
    assessment = get_analyst_assessment(
        articles=[_demo_article],
        window_start="2024-05-01",
        window_end="2024-05-08",
    )
    print(assessment.model_dump_json(indent=2))

    decision = get_timing_decision(
        profile_name="LLM-vezérelt időzítés",
        current_date="2024-05-08",
        current_price=100.0,
        price_history=[95.0, 97.0, 100.0],
        lookback_cycles=52,
        portfolio_value=1000.0,
        invested_ratio=0.5,
        non_discretionary_budget=50.0,
        discretionary_budget=80.0,
        analyst_assessment=assessment,
        prior_decisions=[],
        selling_allowed=False,
    )
    print(decision.model_dump_json(indent=2))
