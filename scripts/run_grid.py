"""Paraméter-rács (grid) futtatása: sok szimuláció egymás után.

Használat (a projekt gyökeréből; ajánlott a `scripts/run_grid.sh` burkoló):

    python scripts/run_grid.py --grid grid.yaml

Működés:
    - A `grid.yaml` paraméterlistáinak minden kombinációjára lefuttatja a
      teljes szimulációt (Baseline + Szabályalapú + LLM profil), a kombináció
      paramétereivel felülírt szabályalapú és LLM profillal.
    - Az eredmény a `runs/grid_<rács-neve>_<backend>/` mappába kerül:
        combos/<kombináció-id>/   a kombináció teljes kimenete (CSV, PNG, HTML)
        results/<kombináció-id>.json   a kombináció mutatói
        summary.csv               egy sor kombinációnként (futás közben bővül)
        ranking.csv               a `objective` szerint rangsorolt összegzés
        analyst_cache/            az Elemző-értékelések gyorsítótára
    - FOLYTATHATÓ: a már kész kombinációkat (results/<id>.json) kihagyja, így
      megszakítás/összeomlás után ugyanazzal a paranccsal folytatódik.
    - Az Elemző ügynök kimenete csak a heti hírektől függ (nem a rács
      paramétereitől; temperature=0, fix seed), ezért kombinációk között
      gyorsítótárazva újrahasznosul: az LLM-hívások ~fele megspórolható.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import itertools
import json
import logging
import os
import pickle
import shutil
import sys
import time
import traceback
from dataclasses import replace
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--grid", default="grid.yaml", help="a rácsfájl (YAML)")
    parser.add_argument(
        "--out",
        default=None,
        help="kimeneti mappa (alapértelmezés: runs/grid_<rács>_<backend>)",
    )
    parser.add_argument("--backend", choices=["local", "cloud", "hf8b"], default=None)
    parser.add_argument("--start", default=None, help="szimuláció kezdete (YYYY-MM-DD)")
    parser.add_argument("--end", default=None, help="szimuláció vége (YYYY-MM-DD)")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="mock LLM (DEV_MODE): a rács gépezetének gyors, ingyenes tesztje",
    )
    parser.add_argument("--list", action="store_true", help="csak kilistázza a kombinációkat")
    return parser.parse_args()


def _combo_id(cash: float | None, ratio: float, deferral: int | None) -> str:
    c = "none" if cash is None else f"{int(round(cash * 100)):02d}"
    d = "none" if deferral is None else f"{deferral:02d}"
    return f"cash{c}_llm{int(round(ratio * 100)):03d}_def{d}"


def _build_combos(grid: dict) -> list[dict]:
    combos = []
    for cash, ratio, deferral in itertools.product(
        grid["max_cash_ratio"], grid["llm_ratio"], grid["max_deferral_cycles"]
    ):
        combos.append(
            {
                "id": _combo_id(cash, ratio, deferral),
                "max_cash_ratio": cash,
                "llm_ratio": ratio,
                "max_deferral_cycles": deferral,
            }
        )
    return combos


def _fmt_secs(seconds: float) -> str:
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h}ó {m:02d}p {s:02d}mp"


def main() -> int:
    args = _parse_args()
    with open(args.grid, encoding="utf-8") as fh:
        spec = yaml.safe_load(fh)
    backend = args.backend or spec.get("backend", "local")
    # A rácsfájl opcionálisan rögzítheti az időszakot (a CLI felülírja).
    args.start = args.start or spec.get("start_date")
    args.end = args.end or spec.get("end_date")
    objective = spec.get("objective", "sharpe_ratio")
    combos = _build_combos(spec["grid"])

    if args.list:
        print(f"{len(combos)} kombináció:")
        for c in combos:
            print(" ", c)
        return 0

    # A backend-et még a `config` importja ELŐTT kell beállítani (a modul
    # import-időben olvassa a környezeti változókat; a .env nem írja felül
    # a már beállított változókat).
    if backend == "local":
        os.environ["LLM_PROFILE"] = "test"
        os.environ["LLM_BASE_URL"] = "http://localhost:11434/v1"
        os.environ["LLM_MODEL"] = "llama3-8b-sim"
        os.environ["LLM_API_KEY"] = "ollama"
        os.environ["LLM_STRUCTURED_MODE"] = "schema"
    elif backend == "hf8b":
        # Llama-3.1-8B-Instruct a HF routeren (DeepInfra); a kulcs a .env
        # HF_TOKEN változójából jön. A .env LLM_* értékeit felülírjuk.
        os.environ["LLM_PROFILE"] = "hf_8b"
        os.environ["LLM_BASE_URL"] = "https://router.huggingface.co/v1"
        os.environ["LLM_MODEL"] = "meta-llama/Llama-3.1-8B-Instruct:deepinfra"
        os.environ.pop("LLM_API_KEY", None)
        os.environ["LLM_STRUCTURED_MODE"] = "prompt"
    if args.start:
        os.environ["SIM_START_DATE"] = args.start
    if args.end:
        os.environ["SIM_END_DATE"] = args.end

    import config  # noqa: E402
    import main as sim_main  # noqa: E402
    from llm import client as llm_client  # noqa: E402
    from llm import prompts as llm_prompts  # noqa: E402
    from simulation import data_manager, profiles  # noqa: E402

    if args.mock:
        config.DEV_MODE = True

    stem = Path(args.grid).stem
    grid_dir = Path(args.out) if args.out else Path("runs") / f"grid_{stem}_{backend}{'_mock' if args.mock else ''}"
    (grid_dir / "combos").mkdir(parents=True, exist_ok=True)
    (grid_dir / "results").mkdir(exist_ok=True)
    (grid_dir / "analyst_cache").mkdir(exist_ok=True)
    tmp_dir = grid_dir / "_tmp"
    shutil.copy(args.grid, grid_dir / "grid_used.yaml")

    # A részletes kimenet (tqdm, mutatók, figyelmeztetések, hibák) a
    # details.log fájlba megy; a konzol/napló csak az előrehaladást kapja.
    details = open(grid_dir / "details.log", "a", encoding="utf-8", buffering=1)
    logging.basicConfig(
        level=logging.WARNING,
        stream=details,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    total = len(combos)

    def done_count() -> int:
        return sum(1 for c in combos if (grid_dir / "results" / f"{c['id']}.json").exists())

    def progress(extra: str = "") -> None:
        done = done_count()
        print(f"Kész: {done}/{total} | hátra: {total - done}{extra}", flush=True)

    model = config.get_model_profile()
    progress(" (indítás)")

    # --- Árfolyam-letöltés memoizálása (minden kombináció ugyanazt kéri) ---
    _price_cache: dict = {}
    _orig_prices = data_manager.get_historical_prices

    def _cached_prices(*a, **kw):
        key = (a, tuple(sorted(kw.items())))
        if key not in _price_cache:
            _price_cache[key] = _orig_prices(*a, **kw)
        return _price_cache[key].copy()

    data_manager.get_historical_prices = _cached_prices

    # --- Az Elemző-értékelések lemezes gyorsítótára ---
    _orig_analyst = llm_client.get_analyst_assessment

    def _cached_analyst(articles, window_start, window_end, *, debug_log=None, raise_on_error=False):
        raw = json.dumps(
            [model.model_id, window_start, window_end, config.LLM_TEMPERATURE,
             config.LLM_SEED, [repr(a) for a in articles],
             # a promptváltozás érvénytelenítse a régi értékeléseket
             llm_prompts.PROMPT_VERSION,
             hashlib.sha1((llm_prompts.ANALYST_SYSTEM_PROMPT
                           + llm_prompts.ANALYST_USER_PROMPT_TEMPLATE).encode()).hexdigest()],
            ensure_ascii=False,
        )
        path = grid_dir / "analyst_cache" / (hashlib.sha1(raw.encode()).hexdigest() + ".pkl")
        if path.exists():
            assessment, logs = pickle.loads(path.read_bytes())
            if debug_log is not None:
                debug_log.extend(logs)
            return assessment
        logs: list = []
        assessment = _orig_analyst(
            articles, window_start, window_end, debug_log=logs, raise_on_error=raise_on_error
        )
        # Csak a sikeres hívást gyorsítótárazzuk (a biztonsági fallback-et nem).
        if logs and all(entry.error is None and entry.parsed is not None for entry in logs):
            path.write_bytes(pickle.dumps((assessment, logs)))
        if debug_log is not None:
            debug_log.extend(logs)
        return assessment

    llm_client.get_analyst_assessment = _cached_analyst

    summary_path = grid_dir / "summary.csv"
    times: list[float] = []
    run_started = time.time()
    failed: list[str] = []

    for index, combo in enumerate(combos, start=1):
        result_path = grid_dir / "results" / f"{combo['id']}.json"
        if result_path.exists():
            continue

        # Ennek a kombinációnak a profiljai.
        rule = replace(
            profiles.RULE_BASED_PROFILE,
            diszkrecionalis_arany=combo["llm_ratio"],
            megengedett_max_keszpenz_arany=combo["max_cash_ratio"],
            halasztas_engedelyezve_ciklus=combo["max_deferral_cycles"],
        )
        llm = replace(
            profiles.LLM_PROFILE,
            diszkrecionalis_arany=combo["llm_ratio"],
            megengedett_max_keszpenz_arany=combo["max_cash_ratio"],
            halasztas_engedelyezve_ciklus=combo["max_deferral_cycles"],
        )
        profiles.ALL_PROFILES = (profiles.BASELINE_PROFILE, rule, llm)

        shutil.rmtree(tmp_dir, ignore_errors=True)
        sim_main.RUNS_DIR = tmp_dir
        t0 = time.time()
        print(f"--- {combo['id']} ({datetime.now():%H:%M:%S}) ---", file=details)
        try:
            with contextlib.redirect_stdout(details), contextlib.redirect_stderr(details):
                metrics = sim_main.run_simulation()
            if not metrics:
                raise RuntimeError("Üres eredmény (nincs árfolyam-adat?)")
        except Exception:  # noqa: BLE001 – egy rossz kombináció ne állítsa le a rácsot
            traceback.print_exc(file=details)
            failed.append(combo["id"])
            progress(f" | SIKERTELEN: {combo['id']} (részletek: details.log)")
            continue
        elapsed = time.time() - t0
        times.append(elapsed)

        run_dirs = [p for p in tmp_dir.iterdir() if p.is_dir()]
        final_dir = grid_dir / "combos" / combo["id"]
        shutil.rmtree(final_dir, ignore_errors=True)
        shutil.move(str(run_dirs[0]), final_dir)

        row = {
            **combo,
            "elapsed_s": round(elapsed),
            "backend": backend,
            "model": model.model_id,
        }
        for label, profile in (("base", profiles.BASELINE_PROFILE), ("rule", rule), ("llm", llm)):
            for key, value in metrics[profile.nev].items():
                row[f"{label}_{key}"] = value
        for key in ("annualized_return_pct", "sharpe_ratio", "sortino_ratio", "calmar_ratio"):
            row[f"llm_minus_base_{key}"] = row[f"llm_{key}"] - row[f"base_{key}"]
            row[f"llm_minus_rule_{key}"] = row[f"llm_{key}"] - row[f"rule_{key}"]

        # Az LLM-profil hiányzó (fallback) Elemző-értékeléseinek száma.
        llm_csv = next(final_dir.glob("LLM_*_results.csv"), None)
        if llm_csv is not None:
            import pandas as pd

            df = pd.read_csv(llm_csv)
            row["analyst_missing_weeks"] = int(df["Analyst_Sentiment"].isna().sum())

        result_path.write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
        write_header = not summary_path.exists()
        with open(summary_path, "a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(row.keys()), extrasaction="ignore")
            if write_header:
                writer.writeheader()
            writer.writerow(row)
        left = total - done_count()
        eta = f" | becsült hátralévő idő: ~{_fmt_secs(sum(times) / len(times) * left)}" if left else ""
        progress(eta)
        _write_ranking(grid_dir, objective)

    shutil.rmtree(tmp_dir, ignore_errors=True)
    _write_ranking(grid_dir, objective)
    if failed:
        progress(f" | sikertelen: {', '.join(failed)} – futtasd újra ugyanazt a parancsot")
        return 1
    progress(f" | A RÁCS LEFUTOTT ({_fmt_secs(time.time() - run_started)}). Rangsor: {grid_dir / 'ranking.csv'}")
    return 0


def _write_ranking(grid_dir: Path, objective: str) -> None:
    import pandas as pd

    results = [json.loads(p.read_text(encoding="utf-8")) for p in (grid_dir / "results").glob("*.json")]
    if not results:
        return
    df = pd.DataFrame(results)
    col = f"llm_{objective}"
    if col in df.columns:
        df = df.sort_values(col, ascending=False)
    df.to_csv(grid_dir / "ranking.csv", index=False)


if __name__ == "__main__":
    sys.exit(main())
