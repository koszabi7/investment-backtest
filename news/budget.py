"""Tokenkeret-elosztás és csonkítás a hírekhez (az Elemző promptjához).

A hírekre jutó keretet minden híváskor dinamikusan számoljuk:

    news_budget = num_ctx - system_prompt_tokens - user_prompt_tokens_without_news
                  - reserved_output_tokens - safety_margin

A keret egyenletesen oszlik el a heti cikkek között (fejenkénti fejléc-
tokenek levonása után), majd egy "water-filling" (vízszint-feltöltési)
lépés újraosztja a rövidebb cikkek fel nem használt keretét a még
csonkítást igénylő cikkek között, amíg minden cikk vagy a teljes szövegét
megkapja, vagy pontosan a rá jutó (egyenlő) szintet. Egyik cikk sem kaphat
több tokent, mint a teljes hossza.

A csonkítás szóhatáron történik: minden cikkből a legtöbb olyan szó kerül
be, amelynek tokenszáma (a "[…]" jelöléssel együtt) befér a rá jutó
keretbe.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from news.tokenizer import NewsTokenizer
from news.types import ArticleAllocationReport, NewsArticle, NewsBudgetReport, TruncatedArticle

logger = logging.getLogger(__name__)

# A csonkított cikk végére kerülő jelölés.
TRUNCATION_MARKER: str = " […]"

# A cikkek közötti elválasztó (a fejléc tokenköltségébe számít).
ARTICLE_SEPARATOR: str = "\n---\n"


def _format_article_header(article: NewsArticle) -> str:
    """A cikk fejléce (cím, forrás) – ez kerül a szöveg elé a promptban.

    A megjelenési dátum szándékosan nincs benne (v1: dátummentes promptok, hogy
    a modell ne tudja azonosítani az időszakot).
    """
    return f"[{article.rank}] {article.title} — {article.domain}"


def _water_fill(needs: Sequence[int], total_pool: int) -> list[int]:
    """Egyenletes vízszint-feltöltés: mindenki legfeljebb a saját igényét kapja,
    a fel nem használt rész a még rászoruló cikkek között egyenletesen
    újraosztódik, amíg a keret elfogy vagy minden igény kielégül.

    Zárt alakú (nem iteratív) megoldás: az igények szerint növekvő
    sorrendben haladva, minden cikk megkapja a teljes igényét, amíg az
    "egyenletes szint" (a maradék keret / a hátralévő cikkek száma) el nem
    éri az adott cikk igényét; onnantól minden hátralévő cikk ugyanazt az
    (egész) szintet kapja, a kerekítési maradékot az első ennyi cikk kapja.

    Args:
        needs: Cikkenkénti tényleges tokenigény (a teljes szöveg tokenszáma).
        total_pool: A cikkek tartalmára összesen elosztható tokenkeret (a
            fejléc-tokenek levonása után).

    Returns:
        A cikkeknek (az eredeti sorrendben) kiosztott tokenkeretek listája.
    """
    n = len(needs)
    if n == 0:
        return []
    if total_pool <= 0:
        return [0] * n

    order = sorted(range(n), key=lambda i: needs[i])
    allocation = [0] * n
    remaining_pool = total_pool
    remaining_count = n

    for position, i in enumerate(order):
        need = needs[i]
        if remaining_count == 0:
            break
        level = remaining_pool / remaining_count
        if need <= level:
            # Ez a cikk a teljes igényét megkapja; a maradék a hátralévők között marad.
            allocation[i] = need
            remaining_pool -= need
            remaining_count -= 1
        else:
            # Innentől minden hátralévő cikk (need > level) egyenlő, egész
            # szintet kap; a kerekítési maradékot az első `extra` cikk kapja.
            base_level = remaining_pool // remaining_count
            extra = remaining_pool - base_level * remaining_count
            for offset, j in enumerate(order[position:]):
                allocation[j] = base_level + (1 if offset < extra else 0)
            remaining_pool = 0
            remaining_count = 0
            break

    return allocation


def _truncate_to_token_budget(
    text: str,
    budget_tokens: int,
    tokenizer: NewsTokenizer,
) -> tuple[str, int]:
    """A szöveget a legtöbb olyan szóra vágja, amelynek (a jelöléssel
    együtt vett) tokenszáma befér a megadott keretbe.

    Feltételezi, hogy egy tokenizáló esetén egy szöveg-prefixum tokenszáma
    (gyakorlatilag) monoton nő a szóhatáron vett prefixum hosszával – ez a
    BPE-alapú tokenizálókra (Llama-3 is ilyen) a gyakorlatban mindig igaz,
    ezért bináris kereséssel gyorsítható.

    Args:
        text: A teljes cikkszöveg.
        budget_tokens: A cikk tartalmára kiosztott tokenkeret.
        tokenizer: A tokenszámláláshoz használt `NewsTokenizer`.

    Returns:
        A (csonkított szöveg, megmaradt szószám) páros. Ha a keret nem
        elegendő egyetlen szóra sem, `("", 0)`.
    """
    words = text.split()
    if budget_tokens <= 0 or not words:
        return "", 0

    marker_tokens = tokenizer.count_tokens(TRUNCATION_MARKER)
    content_budget = max(0, budget_tokens - marker_tokens)
    if content_budget <= 0:
        return "", 0

    low, high = 0, len(words)
    best = 0
    while low <= high:
        mid = (low + high) // 2
        candidate = " ".join(words[:mid])
        if tokenizer.count_tokens(candidate) <= content_budget:
            best = mid
            low = mid + 1
        else:
            high = mid - 1

    if best >= len(words):
        return text, len(words)
    if best == 0:
        return "", 0
    return " ".join(words[:best]) + TRUNCATION_MARKER, best


def allocate_news_budget(
    articles: Sequence[NewsArticle],
    *,
    system_prompt: str,
    user_prompt_without_news: str,
    tokenizer: NewsTokenizer,
    num_ctx: int,
    reserved_output_tokens: int,
    safety_margin: int,
    fallback_safety_margin_multiplier: float = 2.0,
) -> tuple[list[TruncatedArticle], NewsBudgetReport]:
    """Kiszámolja és végrehajtja a hírek tokenkeret szerinti elosztását/csonkítását.

    Args:
        articles: A hét cikkei, a BigQuery-rangsor (volumen szerinti)
            sorrendjében.
        system_prompt: Az Elemző ügynök system promptja.
        user_prompt_without_news: Az Elemző user promptja a hírblokk
            helyén üres string-gel kitöltve (a "híreken kívüli" rész
            tokenköltségének méréséhez).
        tokenizer: A tokenszámláláshoz használt `NewsTokenizer`.
        num_ctx: A modell kontextusablaka tokenben.
        reserved_output_tokens: A válasznak fenntartott tokenkeret.
        safety_margin: Alap biztonsági ráhagyás tokenben.
        fallback_safety_margin_multiplier: Ha a tokenizáló heurisztikus, a
            `safety_margin` ennyiszeresére nő.

    Returns:
        A (csonkított cikkek listája a rangsor sorrendjében, naplózható
        `NewsBudgetReport`) páros. Ha a keret nem elegendő semmilyen
        hírre, a lista üres, és a riport `news_budget`-je 0 vagy negatív.
    """
    effective_safety_margin = safety_margin
    if tokenizer.is_heuristic:
        effective_safety_margin = int(safety_margin * fallback_safety_margin_multiplier)

    system_tokens = tokenizer.count_tokens(system_prompt)
    user_tokens_without_news = tokenizer.count_tokens(user_prompt_without_news)

    news_budget = (
        num_ctx
        - system_tokens
        - user_tokens_without_news
        - reserved_output_tokens
        - effective_safety_margin
    )

    empty_report = NewsBudgetReport(
        news_budget=news_budget,
        system_prompt_tokens=system_tokens,
        user_prompt_tokens_without_news=user_tokens_without_news,
        per_article=[],
        used_heuristic_tokenizer=tokenizer.is_heuristic,
    )

    if news_budget <= 0 or not articles:
        if news_budget <= 0:
            logger.warning(
                "A hírekre jutó tokenkeret nem pozitív (%d); ebben a "
                "ciklusban nem kerül hír a promptba.",
                news_budget,
            )
        return [], empty_report

    n = len(articles)
    per_article_gross = news_budget // n

    headers = [_format_article_header(article) for article in articles]
    header_texts = [f"{ARTICLE_SEPARATOR}{header}\n" for header in headers]
    header_tokens = [tokenizer.count_tokens(text) for text in header_texts]

    # A cikkre jutó TARTALOM-keret a fejléc levonása után (nem lehet negatív).
    content_pools = [max(0, per_article_gross - ht) for ht in header_tokens]
    total_content_pool = sum(content_pools)

    full_token_counts = [tokenizer.count_tokens(article.full_text) for article in articles]

    allocated_content = _water_fill(full_token_counts, total_content_pool)

    truncated_articles: list[TruncatedArticle] = []
    per_article_reports: list[ArticleAllocationReport] = []
    for article, full_tokens, budget in zip(articles, full_token_counts, allocated_content):
        if full_tokens <= budget:
            text = article.full_text
            used_words = article.word_count
            allocated = full_tokens
        else:
            text, used_words = _truncate_to_token_budget(article.full_text, budget, tokenizer)
            allocated = tokenizer.count_tokens(text)

        truncated_articles.append(
            TruncatedArticle(
                article=article,
                truncated_text=text,
                allocated_tokens=allocated,
                used_words=used_words,
            )
        )
        per_article_reports.append(
            ArticleAllocationReport(
                rank=article.rank,
                title=article.title,
                full_tokens=full_tokens,
                allocated_tokens=allocated,
                used_words=used_words,
                total_words=article.word_count,
            )
        )

    report = NewsBudgetReport(
        news_budget=news_budget,
        system_prompt_tokens=system_tokens,
        user_prompt_tokens_without_news=user_tokens_without_news,
        per_article=per_article_reports,
        used_heuristic_tokenizer=tokenizer.is_heuristic,
    )
    return truncated_articles, report


def render_news_block(truncated_articles: Sequence[TruncatedArticle]) -> str:
    """Összeállítja a promptba illesztendő hírblokk szövegét.

    Args:
        truncated_articles: A `allocate_news_budget` kimenete, rangsor
            sorrendjében.

    Returns:
        A cikkek fejléccel és (csonkított) szöveggel összefűzött blokkja,
        vagy egy "nincs hír" placeholder, ha a lista üres.
    """
    if not truncated_articles:
        return "(No news articles were received, or the token budget did not allow including them.)"

    blocks = []
    for item in truncated_articles:
        header = _format_article_header(item.article)
        blocks.append(f"{header}\n{item.truncated_text}")
    return ARTICLE_SEPARATOR.join(blocks)


if __name__ == "__main__":
    from datetime import date

    sample_tokenizer = NewsTokenizer(tokenizer_path=None, fallback_tokens_per_word=1.35)
    sample_articles = [
        NewsArticle(
            rank=1,
            url="https://example.com/a",
            title="Rövid hír",
            domain="example.com",
            published_date=date(2024, 5, 1),
            volume=42.0,
            text_source="live",
            snapshot_timestamp=None,
            full_text=" ".join(f"szo{i}" for i in range(20)),
            word_count=20,
        ),
        NewsArticle(
            rank=2,
            url="https://example.com/b",
            title="Hosszú hír",
            domain="example.com",
            published_date=date(2024, 5, 1),
            volume=10.0,
            text_source="live",
            snapshot_timestamp=None,
            full_text=" ".join(f"word{i}" for i in range(5000)),
            word_count=5000,
        ),
    ]

    allocated, budget_report = allocate_news_budget(
        sample_articles,
        system_prompt="Rendszerprompt.",
        user_prompt_without_news="Felhasználói prompt hír nélkül.",
        tokenizer=sample_tokenizer,
        num_ctx=8192,
        reserved_output_tokens=700,
        safety_margin=200,
    )
    print(f"news_budget={budget_report.news_budget}")
    for report_item in budget_report.per_article:
        print(report_item)
    print("---")
    print(render_news_block(allocated))
