"""Önálló, offline megnyitható HTML riport a szimuláció heti részleteiről.

A CSV-kimenetek (ld. `reporting/reporter.py`) csak a kvantitatív eredményeket
tartalmazzák; ez a modul egy külön HTML fájlt épít, amelyben minden döntési
ciklus (hét) egy lenyitható (`<details>`) elem, benne minden profil teljes
bemeneti és kimeneti adatával — az "llm" stratégiánál a Döntéshozónak és az
Elemzőnek ténylegesen elküldött promptokkal és a nyers válaszukkal együtt.

A fájl tisztán statikus HTML+CSS, egy apró, függőségmentes JS-sel a
kibontás/összecsukás és a szabadszavas szűrés kényelméért; `file://`-ként
megnyitva, internetkapcsolat nélkül is működik.
"""

from __future__ import annotations

import html as html_lib
import json
import logging
from collections import defaultdict
from datetime import datetime

from reporting.report_records import CycleRecord, LLMCallLog

logger = logging.getLogger(__name__)


def _esc(value: object) -> str:
    """HTML-biztos szövegre alakít (None -> üres string)."""
    if value is None:
        return ""
    return html_lib.escape(str(value))


def _money(value: float) -> str:
    return f"{value:,.2f}"


def _render_llm_call(call: LLMCallLog) -> str:
    """Egy LLM-hívás (prompt + nyers válasz + feldolgozott válasz) blokkja."""
    error_html = f'<p class="error">Hiba: {_esc(call.error)}</p>' if call.error else ""

    if call.parsed is not None:
        parsed_html = f"<pre>{_esc(json.dumps(call.parsed, ensure_ascii=False, indent=2))}</pre>"
    else:
        parsed_html = "<p><em>Nincs (a hívás sikertelen volt).</em></p>"

    if call.raw_response is not None:
        raw_html = f"<pre>{_esc(call.raw_response)}</pre>"
    else:
        raw_html = "<p><em>Nincs nyers válasz (DEV_MODE mock, vagy sikertelen hívás).</em></p>"

    return f"""<details class="llm-call">
  <summary>{_esc(call.agent)} ügynök – modell: {_esc(call.model)}</summary>
  <div class="llm-call-body">
    <h4>System prompt</h4>
    <pre>{_esc(call.system_prompt)}</pre>
    <h4>User prompt</h4>
    <pre>{_esc(call.user_prompt)}</pre>
    <h4>Nyers válasz</h4>
    {raw_html}
    <h4>Feldolgozott (validált) válasz</h4>
    {parsed_html}
    {error_html}
  </div>
</details>"""


def _render_news_section(record: CycleRecord) -> str:
    if not record.news_headlines:
        return ""
    items = "".join(f"<li>{_esc(headline)}</li>" for headline in record.news_headlines)
    return f"""<h4>Heti hírek ({_esc(record.news_window)})</h4>
<ul class="news-list">{items}</ul>"""


def _render_prior_decisions_section(record: CycleRecord) -> str:
    if not record.prior_decisions:
        return ""
    rows: list[str] = []
    for entry in record.prior_decisions:
        ratio_text = f"{float(entry.get('invest_ratio', 0.0)):.2f}"
        rows.append(
            f"<tr><td>{_esc(entry.get('date'))}</td><td>{_esc(ratio_text)}</td>"
            f"<td>{_esc(entry.get('reasoning'))}</td></tr>"
        )
    return f"""<h4>Korábbi döntések (a promptba csak a hetek és a befektetett arány kerül; az indoklás nem)</h4>
<table class="data-table">
  <thead><tr><th>Dátum</th><th>invest_ratio</th><th>Indoklás (nem része a promptnak)</th></tr></thead>
  <tbody>{"".join(rows)}</tbody>
</table>"""


def _render_profile_block(record: CycleRecord) -> str:
    news_html = _render_news_section(record)
    prior_html = _render_prior_decisions_section(record)
    llm_calls_html = "\n".join(_render_llm_call(call) for call in record.llm_calls)

    user_message_html = ""
    if record.user_message:
        user_message_html = (
            f"<h4>Felhasználónak szóló üzenet</h4>"
            f'<p class="user-message">{_esc(record.user_message)}</p>'
        )

    return f"""<div class="profile-block">
  <h3>{_esc(record.profile_name)} <span class="tag">{_esc(record.strategy_type)}</span></h3>
  <div class="grid">
    <div>
      <h4>Bemenet</h4>
      <table class="data-table">
        <tr><th>Árfolyam</th><td>{_money(record.current_price)}</td></tr>
        <tr><th>Portfólióérték (befizetés után)</th><td>{_money(record.portfolio_value_before)}</td></tr>
        <tr><th>Befektetett arány (ciklus elején)</th><td>{record.invested_ratio_before:.1%}</td></tr>
        <tr><th>Heti befizetés</th><td>{_money(record.weekly_contribution)}</td></tr>
        <tr><th>Nem diszkrecionális keret</th><td>{_money(record.non_discretionary_budget)}</td></tr>
        <tr><th>Diszkrecionális összeg (keret + felhalmozott)</th><td>{_money(record.discretionary_budget_before)}</td></tr>
      </table>
      {news_html}
      {prior_html}
    </div>
    <div>
      <h4>Kimenet (döntés és allokáció)</h4>
      <table class="data-table">
        <tr><th>invest_ratio</th><td>{record.invest_ratio:.2f}</td></tr>
        <tr><th>divest_ratio</th><td>{record.divest_ratio:.2f}</td></tr>
        <tr><th>Automatikusan befektetett</th><td>{_money(record.non_discretionary_invested)}</td></tr>
        <tr><th>Diszkrecionálisan befektetett</th><td>{_money(record.discretionary_invested)}</td></tr>
        <tr><th>Visszatartott (diszkrecionális) készpénz</th><td>{_money(record.discretionary_cash_held)}</td></tr>
        <tr><th>Eladott eszközérték</th><td>{_money(record.divested_amount)}</td></tr>
        <tr><th>Egybefüggő halasztott ciklusok</th><td>{record.cycles_deferred}</td></tr>
        <tr><th>Portfólióérték (ciklus végén)</th><td>{_money(record.total_value_after)}</td></tr>
        <tr><th>Készpénz (ciklus végén)</th><td>{_money(record.cash_after)}</td></tr>
        <tr><th>Befektetett arány (ciklus végén)</th><td>{record.invested_ratio_after:.1%}</td></tr>
      </table>
      <h4>Indoklás</h4>
      <p>{_esc(record.reasoning)}</p>
      {user_message_html}
    </div>
  </div>
  {llm_calls_html}
</div>"""


def build_html_report(
    records: list[CycleRecord],
    output_path: str,
    run_config: dict[str, object] | None = None,
) -> None:
    """Felépíti és fájlba menti a heti bontású, részletes HTML riportot.

    Args:
        records: Az összes profil összes ciklusának `CycleRecord`-jai
            (bármilyen sorrendben; a függvény dátum szerint csoportosít, a
            csoportokat pedig időrendben rendezi).
        output_path: A célfájl elérési útja.
        run_config: Opcionális futási konfiguráció (ld.
            `main._build_run_config`), amely a riport elején, egy külön
            lenyitható blokkban jelenik meg.
    """
    by_date: dict[str, list[CycleRecord]] = defaultdict(list)
    for record in records:
        by_date[record.date].append(record)

    config_html = ""
    if run_config:
        config_json = json.dumps(run_config, ensure_ascii=False, indent=2)
        config_html = f"""<details class="run-config">
  <summary>Futási konfiguráció (reprodukálhatóság)</summary>
  <pre>{_esc(config_json)}</pre>
</details>"""

    week_blocks: list[str] = []
    for date in sorted(by_date):
        cycle_records = by_date[date]
        profile_blocks = "\n".join(_render_profile_block(r) for r in cycle_records)
        summary_bits = " | ".join(
            f"{_esc(r.profile_name)}: {_money(r.total_value_after)}" for r in cycle_records
        )
        week_blocks.append(f"""<details class="week">
  <summary>{_esc(date)} — {summary_bits}</summary>
  <div class="week-body">
    {profile_blocks}
  </div>
</details>""")

    weeks_html = "\n".join(week_blocks)
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    document = f"""<!doctype html>
<html lang="hu">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TDK Szimuláció – heti részletek</title>
<style>
{_CSS}
</style>
</head>
<body>
<h1>TDK Investment Simulation – heti részletek</h1>
<p class="meta">Generálva: {_esc(generated_at)} | Ciklusok száma: {len(by_date)} | Rekordok száma: {len(records)}</p>

<div class="toolbar">
  <input type="text" id="filter-input" placeholder="Szűrés dátumra, indoklásra, promptra, hírre...">
  <button type="button" id="expand-all">Összes kibontása</button>
  <button type="button" id="collapse-all">Összes összecsukása</button>
</div>

{config_html}

<div id="weeks">
{weeks_html}
</div>

<script>
{_SCRIPT}
</script>
</body>
</html>
"""

    with open(output_path, "w", encoding="utf-8") as report_file:
        report_file.write(document)
    logger.info("Részletes HTML riport mentve: %s", output_path)


_CSS: str = """
:root {
  color-scheme: light dark;
  --bg: #f7f7f8;
  --fg: #1a1a1a;
  --card-bg: #ffffff;
  --border: #d8d8dc;
  --accent: #2f6fed;
  --muted: #6b7280;
  --code-bg: #0f172a;
  --code-fg: #e2e8f0;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #14151a;
    --fg: #e7e7ea;
    --card-bg: #1d1e24;
    --border: #33343c;
    --accent: #6ea1ff;
    --muted: #9aa0ab;
    --code-bg: #0b0c10;
    --code-fg: #d7dbe0;
  }
}
* { box-sizing: border-box; }
body {
  margin: 0;
  padding: 1.5rem clamp(1rem, 4vw, 3rem) 3rem;
  background: var(--bg);
  color: var(--fg);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  line-height: 1.45;
}
h1 { margin-bottom: 0.25rem; }
.meta { color: var(--muted); margin-top: 0; margin-bottom: 1rem; font-size: 0.9rem; }
.toolbar {
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem;
  margin-bottom: 1rem;
  position: sticky;
  top: 0;
  background: var(--bg);
  padding: 0.5rem 0;
  z-index: 10;
}
#filter-input {
  flex: 1 1 16rem;
  padding: 0.5rem 0.75rem;
  border: 1px solid var(--border);
  border-radius: 0.4rem;
  background: var(--card-bg);
  color: var(--fg);
  font-size: 0.95rem;
}
button {
  padding: 0.5rem 0.9rem;
  border: 1px solid var(--border);
  border-radius: 0.4rem;
  background: var(--card-bg);
  color: var(--fg);
  cursor: pointer;
  font-size: 0.9rem;
}
button:hover { border-color: var(--accent); color: var(--accent); }
details.run-config, details.week {
  background: var(--card-bg);
  border: 1px solid var(--border);
  border-radius: 0.5rem;
  margin-bottom: 0.6rem;
  padding: 0.6rem 0.9rem;
}
details.week > summary {
  cursor: pointer;
  font-weight: 600;
  list-style: none;
}
details.week > summary::-webkit-details-marker { display: none; }
details.week > summary::before {
  content: "▶";
  display: inline-block;
  margin-right: 0.5rem;
  transition: transform 0.15s ease;
  color: var(--accent);
}
details.week[open] > summary::before { transform: rotate(90deg); }
.week-body { margin-top: 0.75rem; display: flex; flex-direction: column; gap: 0.75rem; }
.profile-block {
  border: 1px solid var(--border);
  border-radius: 0.4rem;
  padding: 0.6rem 0.8rem;
}
.profile-block h3 { margin: 0 0 0.5rem; font-size: 1rem; }
.tag {
  font-size: 0.7rem;
  font-weight: 500;
  color: var(--muted);
  border: 1px solid var(--border);
  border-radius: 0.3rem;
  padding: 0.05rem 0.4rem;
  margin-left: 0.4rem;
  vertical-align: middle;
}
.grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1rem; }
@media (max-width: 720px) { .grid { grid-template-columns: 1fr; } }
.data-table { width: 100%; border-collapse: collapse; font-size: 0.85rem; margin-bottom: 0.5rem; }
.data-table th, .data-table td {
  text-align: left;
  padding: 0.2rem 0.4rem;
  border-bottom: 1px solid var(--border);
}
.data-table th { color: var(--muted); font-weight: 500; white-space: nowrap; }
.news-list { font-size: 0.85rem; padding-left: 1.1rem; margin: 0.2rem 0 0.6rem; }
.user-message { font-style: italic; color: var(--accent); }
.error { color: #e0533d; font-weight: 600; }
details.llm-call {
  margin-top: 0.5rem;
  border: 1px dashed var(--border);
  border-radius: 0.4rem;
  padding: 0.4rem 0.7rem;
}
details.llm-call > summary { cursor: pointer; font-size: 0.85rem; color: var(--muted); }
.llm-call-body h4 { margin: 0.6rem 0 0.2rem; font-size: 0.8rem; color: var(--muted); }
pre {
  background: var(--code-bg);
  color: var(--code-fg);
  padding: 0.6rem 0.8rem;
  border-radius: 0.4rem;
  overflow-x: auto;
  font-size: 0.8rem;
  white-space: pre-wrap;
  word-break: break-word;
  margin: 0.2rem 0 0.6rem;
}
"""

_SCRIPT: str = """
(function () {
  var weeks = Array.prototype.slice.call(document.querySelectorAll('details.week'));
  var filterInput = document.getElementById('filter-input');

  document.getElementById('expand-all').addEventListener('click', function () {
    weeks.forEach(function (week) { week.open = true; });
  });
  document.getElementById('collapse-all').addEventListener('click', function () {
    weeks.forEach(function (week) { week.open = false; });
  });

  filterInput.addEventListener('input', function () {
    var query = filterInput.value.trim().toLowerCase();
    weeks.forEach(function (week) {
      if (!query) {
        week.style.display = '';
        return;
      }
      var matches = week.textContent.toLowerCase().indexOf(query) !== -1;
      week.style.display = matches ? '' : 'none';
      if (matches) { week.open = true; }
    });
  });
})();
"""
