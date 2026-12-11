"""Bootstrap konfidenciaintervallumok, MDE, oracle-plafon és viselkedési statisztikák
az összes (LLM-eredményt tartalmazó) futásra.

Futtatás (a projekt gyökeréből):
    .venv/bin/python scripts/bootstrap_analysis.py

Kimenet: `runs/bootstrap_results/` (CSV-k + `tables.md`), a konzolra összegzés.

Módszer röviden (részletes magyarázat: Dolgozat írás/6_Kiertekeles.md):
- Heti, befizetéstől megtisztított időhozamok: r_t = (V_t - w_t) / V_{t-1} - 1
  (ugyanaz a definíció, mint a `portfolio_math.calculate_performance_metrics`-ben).
- PÁROS (paired) stacionárius blokk-bootstrap (Politis-Romano, átlagos
  blokkhossz L=4): a hét-indexeket közösen húzzuk a két stratégiára, így
  megmarad a közös piaci mozgás és a heti autokorreláció.
- Statisztikák: évesített időhozam-különbség (pp) és Sharpe-különbség.
- MDE = (z_{1-a/2} + z_{power}) * SE_bootstrap  (a=5%, power=80% -> 2.80 * SE).
- Oracle-plafon: a valódi `CycleAllocator`/`Portfolio` motorral lefuttatott,
  tökéletes előrelátású (look-ahead) időzítő, amely megmutatja, mekkora
  többlet lett volna egyáltalán elérhető az adott korlátok mellett.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from simulation.portfolio_math import Portfolio, calculate_performance_metrics  # noqa: E402
from simulation.profiles import InvestmentProfile  # noqa: E402
from simulation.timing import CycleAllocator, MovingAverageStrategy  # noqa: E402

RUNS = ROOT / "runs"
OUT = RUNS / "bootstrap_results"
OUT.mkdir(exist_ok=True)

BASE_CSV = "Baseline_Passzív_DCA_results.csv"
RULE_CSV = "Szabályalapú_időzítés_mozgóátlag_results.csv"
LLM_CSV = "LLM_vezérelt_időzítés_results.csv"

CPY = config.CYCLES_PER_YEAR
RF_WEEK = config.RISK_FREE_RATE_ANNUAL / CPY
B = 10_000
BLOCK = 4
SEED = 20261016
Z_MDE = 1.959964 + 0.841621  # alpha=5% kétoldali, power=80%
EPS = 1e-9


# ---------------------------------------------------------------------------
# Segédfüggvények
# ---------------------------------------------------------------------------
def weekly_returns(df: pd.DataFrame) -> np.ndarray:
    v = df["Total_Value"].to_numpy(float)
    w = df["Weekly_Contribution"].fillna(0.0).to_numpy(float)
    return (v[1:] - w[1:]) / v[:-1] - 1.0


def ann_twr(r: np.ndarray) -> np.ndarray:
    """Évesített időhozam (geometriai); r: (..., n) -> (...)."""
    n = r.shape[-1]
    return np.expm1(np.log1p(r).sum(axis=-1) * CPY / n)


def sharpe(r: np.ndarray) -> np.ndarray:
    ex = r - RF_WEEK
    sd = r.std(axis=-1, ddof=1)
    return np.where(sd > 0, ex.mean(axis=-1) / np.where(sd > 0, sd, 1.0) * np.sqrt(CPY), 0.0)


def stationary_indices(n: int, rng: np.random.Generator, block: int, reps: int = B) -> np.ndarray:
    """Stacionárius bootstrap indexei: (reps, n)."""
    idx = np.empty((reps, n), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, reps)
    new_block = rng.random((reps, n)) < (1.0 / block)
    fresh = rng.integers(0, n, (reps, n))
    for t in range(1, n):
        idx[:, t] = np.where(new_block[:, t], fresh[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def ci(x: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def rebuild_final(r: np.ndarray, v0: float, contrib: float = 100.0) -> np.ndarray:
    """A heti időhozamokból (r: (B, n)) visszaépíti a végértéket: V_t = V_{t-1}(1+r_t)+w."""
    v = np.full(r.shape[0], v0, dtype=float)
    for t in range(r.shape[1]):
        v = v * (1.0 + r[:, t]) + contrib
    return v


def xirr_weekly(v_final: np.ndarray, n_weeks: int, contrib: float = 100.0) -> np.ndarray:
    """Pénzáramlás-alapú (XIRR) éves hozam heti befizetésekre (vektorizált bisekció).

    Pénzáramlások: -contrib a 0..n_weeks hetekben (n_weeks+1 befizetés),
    +v_final az utolsó héten - ugyanaz a konvenció, mint a
    `portfolio_math.calculate_performance_metrics`-ben.
    """
    t = np.arange(n_weeks + 1) / CPY  # években
    lo = np.full_like(v_final, -0.95)
    hi = np.full_like(v_final, 5.0)

    def f(x: np.ndarray) -> np.ndarray:
        disc = (1.0 + x)[:, None] ** (-t[None, :])
        return v_final * disc[:, -1] - contrib * disc.sum(axis=1)

    for _ in range(80):
        mid = (lo + hi) / 2.0
        positive = f(mid) > 0.0  # f csökkenő x-ben -> a gyök feljebb van
        lo = np.where(positive, mid, lo)
        hi = np.where(positive, hi, mid)
    return (lo + hi) / 2.0


def paired_bootstrap(
    r_a: np.ndarray, r_b: np.ndarray, v0_a: float, v0_b: float,
    block: int = BLOCK, seed: int = SEED,
) -> dict[str, float]:
    """A - B különbség statisztikái.

    - d_xirr: pénzáramlás-alapú éves hozam különbsége (pp) - ez a dolgozat
      fő hozammutatója. A bootstrap-mintákra a heti időhozamokból újraépített
      értékpályán számoljuk (ld. rebuild_final, xirr_weekly).
    - d_eur: a végérték különbsége (EUR).
    - d_shp: Sharpe-különbség.
    - d_twr: időhozam-alapú (TWR) éves hozamkülönbség (pp), csak összehasonlításként.
    """
    n = len(r_a)
    rng = np.random.default_rng(seed)
    idx = stationary_indices(n, rng, block)
    a, b = r_a[idx], r_b[idx]
    va, vb = rebuild_final(a, v0_a), rebuild_final(b, v0_b)
    d_x = (xirr_weekly(va, n) - xirr_weekly(vb, n)) * 100.0
    d_eur = va - vb
    d_shp = sharpe(a) - sharpe(b)
    d_twr = (ann_twr(a) - ann_twr(b)) * 100.0
    # pontbecslés az eredeti sorozaton
    pa = rebuild_final(r_a[None, :], v0_a)
    pb = rebuild_final(r_b[None, :], v0_b)
    pt_x = float((xirr_weekly(pa, n) - xirr_weekly(pb, n))[0] * 100.0)
    out = {
        "n_weeks": n,
        "d_xirr_pp": pt_x,
        "d_eur": float((pa - pb)[0]),
        "d_shp": float(sharpe(r_a) - sharpe(r_b)),
        "d_twr_pp": float((ann_twr(r_a) - ann_twr(r_b)) * 100.0),
    }
    for key, arr in (("xirr", d_x), ("eur", d_eur), ("shp", d_shp), ("twr", d_twr)):
        lo, hi = ci(arr)
        se = float(arr.std(ddof=1))
        out.update({f"{key}_lo": lo, f"{key}_hi": hi, f"{key}_se": se, f"{key}_mde": Z_MDE * se})
    out["p_xirr_boot"] = float(2 * min((d_x <= 0).mean(), (d_x >= 0).mean()))
    return out


def unpaired_sharpe_se(r: np.ndarray, seed: int = SEED) -> float:
    n = len(r)
    idx = stationary_indices(n, np.random.default_rng(seed), BLOCK)
    return float(sharpe(r[idx]).std(ddof=1))


# ---------------------------------------------------------------------------
# Oracle (tökéletes előrelátású) szimuláció a valódi motorral
# ---------------------------------------------------------------------------
def simulate(
    dates: pd.Series,
    prices: np.ndarray,
    *,
    disc: float,
    cash_cap: float | None,
    deferral: int | None,
    decide,  # (t, prices) -> invest_ratio
) -> dict[str, float]:
    profile = InvestmentProfile(
        nev="oracle",
        strategy_type="rule_based",
        kezdeti_toke=0.0,
        heti_befizetes=100.0,
        diszkrecionalis_arany=disc,
        megengedett_max_keszpenz_arany=cash_cap,
        halasztas_engedelyezve_ciklus=deferral,
        eladas_engedelyezve=False,
    )
    pf = Portfolio(0.0)
    alloc = CycleAllocator(profile)
    rows = []
    contributed = 0.0
    for t, price in enumerate(prices):
        pf.update_prices_and_add_dca(price, 100.0)
        contributed += 100.0
        asset_before = pf.asset_units * price
        a = alloc.allocate(
            cycle_contribution=100.0,
            invest_ratio=decide(t, prices),
            total_value=pf.total_value,
            asset_value=asset_before,
        )
        target_asset = asset_before + a.non_discretionary_invest + a.discretionary_invest
        pf.execute_allocation(
            target_invested_ratio=target_asset / pf.total_value if pf.total_value > EPS else 0.0,
            current_price=price,
            transaction_fee_pct=config.DEFAULT_TRANSACTION_FEE_PCT,
        )
        rows.append(
            {
                "Date": dates.iloc[t],
                "Total_Value": pf.total_value,
                "Cash": pf.cash,
                "Contributed": contributed,
                "Weekly_Contribution": 100.0,
            }
        )
    hist = pd.DataFrame(rows)
    out = calculate_performance_metrics(hist)
    out["_history"] = hist
    return out


def oracle_deciders(deferral: int | None):
    horizon = max(1, min(deferral if deferral is not None else 4, 4))

    def oracle1(t, p):  # tartsd vissza, ha a következő héten olcsóbb lesz
        return 0.0 if t + 1 < len(p) and p[t + 1] < p[t] else 1.0

    def oracleH(t, p):  # tartsd vissza, ha a következő H hétben lesz alacsonyabb ár
        nxt = p[t + 1 : t + 1 + horizon]
        return 0.0 if len(nxt) and nxt.min() < p[t] else 1.0

    def worst1(t, p):  # anti-oracle: pont akkor tart vissza, amikor drágul
        return 0.0 if t + 1 < len(p) and p[t + 1] > p[t] else 1.0

    return {"oracle_1w": oracle1, f"oracle_{horizon}w": oracleH, "anti_oracle_1w": worst1}


# ---------------------------------------------------------------------------
# Futások felsorolása
# ---------------------------------------------------------------------------
def collect_runs() -> list[dict]:
    runs: list[dict] = []

    def add(label, folder, model, prompt, disc, cash, deferral, group):
        runs.append(
            dict(label=label, dir=folder, model=model, prompt=prompt, disc=disc,
                 cash=cash, deferral=deferral, group=group)
        )

    r7 = next(RUNS.glob("run_007_*"))
    r8 = next(RUNS.glob("run_008_*"))
    add("run_007", r7, "Llama-3-8B (Ollama)", "v0", 0.5, None, 12, "teljes")
    add("run_008", r8, "Llama-3-70B", "v0", 0.5, None, 12, "teljes")
    gdir = RUNS / "grid_grid_hf8b_hf8b" / "combos"
    for d in sorted(gdir.iterdir()):
        cid = d.name  # pl. cash10_llm025_def02
        c, l, f = cid.split("_")
        cash = None if c == "cashnone" else int(c[4:]) / 100.0
        add(f"grid/{cid}", d, "Llama-3.1-8B (deepinfra)", "v0", int(l[3:]) / 100.0, cash, int(f[3:]), "rács")
    add("best_hf8b", RUNS / "grid_grid_best_hf8b" / "combos" / "cash10_llm025_def02",
        "Llama-3.1-8B (deepinfra)", "v1", 0.25, 0.10, 2, "v1")
    add("best_cloud", RUNS / "grid_grid_best_cloud" / "combos" / "cash10_llm025_def02",
        "Llama-3-70B", "v1", 0.25, 0.10, 2, "v1")
    return runs


def load(run: dict) -> dict[str, pd.DataFrame]:
    return {k: pd.read_csv(run["dir"] / f) for k, f in
            (("base", BASE_CSV), ("rule", RULE_CSV), ("llm", LLM_CSV))}


def spearman_boot(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Spearman-korreláció + stacionárius bootstrap CI (az átlagrangokon)."""
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    rho = float(np.corrcoef(rx, ry)[0, 1])
    n = len(x)
    idx = stationary_indices(n, np.random.default_rng(SEED), BLOCK)
    a, b = rx[idx], ry[idx]
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    den = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    rb = np.where(den > 0, (a * b).sum(axis=1) / np.where(den > 0, den, 1), 0.0)
    lo, hi = ci(rb)
    return rho, lo, hi


def cash_drag_decomposition(llm: pd.DataFrame, base: pd.DataFrame) -> dict[str, float]:
    """A heti hozamkülönbség felbontása cash drag-re és időzítési komponensre.

    Közelítés: r^LLM_t ~ (1 - c_{t-1}) * r_t, ahol c_{t-1} a hét elején
    (az előző heti allokáció után) készpénzben tartott hányad, r_t az ETF
    heti hozama. Ekkor a heti különbség d_t ~ -c_{t-1} * r_t, és
        E[d_t] = -E[c] * E[r]   (cash drag: a készpénz átlagos költsége)
                 - Cov(c, r)    (időzítés: a készpénz kapcsolata a következő hozammal).
    Ha az LLM-nek lenne időzítési képessége, a Cov(c, r) negatív lenne
    (a készpénzt azokra a hetekre tartaná, amikor az ETF esik).
    Mindent évesítve (x CYCLES_PER_YEAR), százalékpontban adunk meg.
    """
    price = llm["Current_Price"].to_numpy(float)
    r = price[1:] / price[:-1] - 1.0
    cash_share = (llm["Cash"] / llm["Total_Value"]).to_numpy(float)
    c = cash_share[:-1]  # a t-1. heti allokáció utáni készpénzarány
    d = weekly_returns(llm) - weekly_returns(base)  # tényleges különbség
    n = len(r)
    approx = -c * r
    drag = -c.mean() * r.mean() * CPY * 100.0
    timing = -float(np.cov(c, r, ddof=0)[0, 1]) * CPY * 100.0
    corr = float(np.corrcoef(c, r)[0, 1]) if c.std() > 0 else float("nan")
    idx = stationary_indices(n, np.random.default_rng(SEED), BLOCK)
    cb, rb = c[idx], r[idx]
    cov_b = ((cb - cb.mean(axis=1, keepdims=True)) * (rb - rb.mean(axis=1, keepdims=True))).mean(axis=1)
    timing_b = -cov_b * CPY * 100.0
    sd = cb.std(axis=1) * rb.std(axis=1)
    corr_b = np.where(sd > 0, cov_b / np.where(sd > 0, sd, 1.0), 0.0)
    t_lo, t_hi = ci(timing_b)
    c_lo, c_hi = ci(corr_b)
    return {
        "mean_cash_share_pct": float(c.mean() * 100),
        "actual_mean_diff_pp_yr": float(d.mean() * CPY * 100.0),
        "approx_mean_diff_pp_yr": float(approx.mean() * CPY * 100.0),
        "approx_fit_corr": float(np.corrcoef(d, approx)[0, 1]) if approx.std() > 0 else float("nan"),
        "cash_drag_pp_yr": float(drag),
        "timing_pp_yr": float(timing),
        "timing_lo": t_lo,
        "timing_hi": t_hi,
        "corr_cash_nextret": corr,
        "corr_lo": c_lo,
        "corr_hi": c_hi,
    }


def behaviour(llm: pd.DataFrame) -> dict[str, float]:
    held = llm["Discretionary_Cash_Held"].to_numpy(float)
    new = (llm["Weekly_Contribution"] - llm["Non_Discretionary_Invested"]).to_numpy(float)
    pool = new + np.concatenate([[0.0], held[:-1]])
    inv = llm["Discretionary_Invested"].to_numpy(float)
    frac = np.where(pool > EPS, inv / np.where(pool > EPS, pool, 1.0), 1.0)
    return {
        "weeks_with_deferral_pct": float((held > EPS).mean() * 100),
        "full_invest_weeks_pct": float((frac > 1 - 1e-6).mean() * 100),
        "mean_invest_fraction": float(frac.mean()),
        "hold_all_weeks_pct": float((frac < 1e-6).mean() * 100),
        "n_unique_sentiment": int(llm["Analyst_Sentiment"].nunique()),
        "sentiment_sd": float(llm["Analyst_Sentiment"].std()),
        "risk_medium_pct": float((llm["Analyst_Risk_Level"] == "medium").mean() * 100),
    }



def fmt(x, nd=2, sign=True):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def write_tables(pairs, beh, orc, cor, dec) -> None:
    """Markdown-táblák a dolgozati összefoglalóhoz (runs/bootstrap_results/tables.md)."""
    lines: list[str] = []
    main_runs = ["run_007", "run_008", "best_hf8b", "best_cloud"]
    lb = pairs[pairs.pair == "LLM-base"].set_index("run")
    ceil = (orc.groupby("run").apply(lambda g: g[~g.variant.str.startswith("anti")].d_twr_pp.max(),
                                       include_groups=False))
    ceil_x = (orc.groupby("run").apply(lambda g: g[~g.variant.str.startswith("anti")].d_xirr_pp.max(),
                                         include_groups=False))

    lines.append("## T1. Fő futások: LLM - passzív DCA (páros blokk-bootstrap, L=4, B=10000)\n")
    lines.append("| Futás | n (hét) | Δ éves hozam, XIRR (pp) | Δ éves hozam, időhozam (pp) | 95% CI (időhozam) | MDE (időhozam) | ΔSharpe | 95% CI (Sharpe) | MDE (Sharpe) | Δ végérték (EUR) |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in main_runs:
        x = lb.loc[r]
        lines.append(f"| {r} | {int(x.n_weeks)+1} | {fmt(x.d_xirr_pp,3)} | {fmt(x.d_twr_pp,3)} | "
                     f"[{fmt(x.twr_lo,3)}; {fmt(x.twr_hi,3)}] | {x.twr_mde:.3f} | {fmt(x.d_shp,3)} | "
                     f"[{fmt(x.shp_lo,3)}; {fmt(x.shp_hi,3)}] | {x.shp_mde:.3f} | {fmt(x.d_eur,1)} |")

    lines.append("\n## T2. Oracle-plafon (tökéletes előrelátású időzítő) és az LLM által megszerzett hányad\n")
    lines.append("| Futás | Plafon: Δ éves hozam, XIRR (pp) | Plafon: időhozam (pp) | Anti-oracle (XIRR, pp) | LLM (időhozam, pp) | Megszerzett hányad (pont) | 95% CI felső határ |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in main_runs:
        x = lb.loc[r]
        o = orc[orc.run == r]
        anti = o[o.variant.str.startswith("anti")].d_xirr_pp.iloc[0]
        c = ceil[r]
        lines.append(f"| {r} | {fmt(ceil_x[r],3)} | {fmt(c,3)} | {fmt(anti,3)} | {fmt(x.d_twr_pp,3)} | "
                     f"{x.d_twr_pp/c*100:+.0f}% | {x.twr_hi/c*100:+.0f}% |")

    lines.append("\n## T3. Cash drag és időzítés felbontása (heti különbség, pp/év, aritmetikai)\n")
    lines.append("| Futás | Átl. készpénz a hét elején (%) | Tényleges Δ | Cash drag | Időzítési komponens | 95% CI (időzítés) | corr(készpénz, köv. heti hozam) | 95% CI |")
    lines.append("|---|---|---|---|---|---|---|---|")
    d = dec.set_index("run")
    for r in main_runs:
        x = d.loc[r]
        lines.append(f"| {r} | {x.mean_cash_share_pct:.2f} | {fmt(x.actual_mean_diff_pp_yr,3)} | {fmt(x.cash_drag_pp_yr,3)} | "
                     f"{fmt(x.timing_pp_yr,3)} | [{fmt(x.timing_lo,3)}; {fmt(x.timing_hi,3)}] | {fmt(x.corr_cash_nextret,3)} | "
                     f"[{fmt(x.corr_lo,2)}; {fmt(x.corr_hi,2)}] |")

    lines.append("\n## T4. Viselkedés\n")
    lines.append("| Futás | Modell | Prompt | Halasztással töltött hetek (%) | Teljes befektetés hetei (%) | Átl. befektetett hányad | Átl. készpénz (%) | Különböző hangulatértékek | Hangulat szórása | „medium” kockázat (%) |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    b = beh.set_index("run")
    for r in main_runs:
        x = b.loc[r]
        lines.append(f"| {r} | {x.model} | {x.prompt} | {x.weeks_with_deferral_pct:.1f} | {x.full_invest_weeks_pct:.1f} | "
                     f"{x.mean_invest_fraction:.2f} | {x.avg_cash_pct:.2f} | {int(x.n_unique_sentiment)} | {x.sentiment_sd:.2f} | {x.risk_medium_pct:.0f} |")

    lines.append("\n## T5. Hangulat – hozam Spearman-korreláció (bootstrap 95% CI)\n")
    lines.append("| Futás | n | ρ(hangulat, következő heti hozam) | CI | ρ(hangulat, előző heti hozam) | CI |")
    lines.append("|---|---|---|---|---|---|")
    cc = cor[cor.run.isin(main_runs + ["grid/cash10_llm025_def02"])]
    for r in main_runs + ["grid/cash10_llm025_def02"]:
        a = cc[(cc.run == r) & (cc.target == "következő heti hozam")].iloc[0]
        c2 = cc[(cc.run == r) & (cc.target == "előző heti hozam")].iloc[0]
        lines.append(f"| {r} | {int(a.n)} | {fmt(a.rho,3)} | [{fmt(a.lo,2)}; {fmt(a.hi,2)}] | {fmt(c2.rho,3)} | [{fmt(c2.lo,2)}; {fmt(c2.hi,2)}] |")

    g = pairs[(pairs.pair == "LLM-base") & (pairs.group == "rács")].copy()
    g["cid"] = g.run.str.replace("grid/", "", regex=False)
    gd = dec[dec.group == "rács"].set_index("run")
    lines.append("\n## T6. A 27 kombinációs rács (Llama-3.1-8B, v0 prompt): LLM - passzív DCA\n")
    lines.append("| Kombináció | Átl. készpénz (%) | Δ éves hozam XIRR (pp) | Δ időhozam (pp) | 95% CI (időhozam) | ΔSharpe | 95% CI (Sharpe) | corr(készpénz, köv. hozam) | Plafon (időhozam, pp) | Megszerzett hányad CI-felső |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for _, x in g.sort_values("d_xirr_pp", ascending=False).iterrows():
        cl = ceil[x.run]
        lines.append(f"| {x.cid} | {x.a_avg_cash:.2f} | {fmt(x.d_xirr_pp,3)} | {fmt(x.d_twr_pp,3)} | "
                     f"[{fmt(x.twr_lo,2)}; {fmt(x.twr_hi,2)}] | {fmt(x.d_shp,3)} | [{fmt(x.shp_lo,3)}; {fmt(x.shp_hi,3)}] | "
                     f"{fmt(gd.loc[x.run].corr_cash_nextret,2)} | {fmt(cl,2)} | {x.twr_hi/cl*100:+.0f}% |")

    xs, ys = g.a_avg_cash.to_numpy(), g.d_xirr_pp.to_numpy()
    slope, icpt = np.polyfit(xs, ys, 1)
    r2 = np.corrcoef(xs, ys)[0, 1] ** 2
    gg = dec[dec.group == "rács"]
    lines.append("\n## T7. Rács - összegzés\n")
    lines.append(f"- kombinációk: {len(g)}; XIRR-hozamban a baseline fölött: {(g.d_xirr_pp > 0).sum()}; Sharpe-ban fölötte: {(g.d_shp > 0).sum()}")
    lines.append(f"- időhozam-CI teljesen 0 alatt: {(g.twr_hi < 0).sum()}; tartalmazza a 0-t: {((g.twr_lo <= 0) & (g.twr_hi >= 0)).sum()}; teljesen 0 fölött: {(g.twr_lo > 0).sum()}")
    lines.append(f"- Sharpe-CI teljesen 0 alatt: {(g.shp_hi < 0).sum()}; tartalmazza a 0-t: {((g.shp_lo <= 0) & (g.shp_hi >= 0)).sum()}; fölötte: {(g.shp_lo > 0).sum()}")
    lines.append(f"- dózis-hatás: ΔXIRR = {icpt:+.3f} {slope:+.3f} * átl.készpénz(%) (R² = {r2:.2f})")
    lines.append(f"- corr(készpénz, köv. hozam) a 27 kombinációban: átlag {gg.corr_cash_nextret.mean():+.3f}; pozitív: {(gg.corr_cash_nextret > 0).sum()}/27; CI-alsó > 0: {(gg.corr_lo > 0).sum()}")
    lines.append(f"- az időzítési komponens átlaga: {gg.timing_pp_yr.mean():+.3f} pp/év; a cash drag átlaga: {gg.cash_drag_pp_yr.mean():+.3f} pp/év; a kettő összege: {(gg.timing_pp_yr + gg.cash_drag_pp_yr).mean():+.3f}")
    lines.append(f"- az időhozam-MDE a rácson: medián {g.twr_mde.median():.2f} pp (min {g.twr_mde.min():.2f}, max {g.twr_mde.max():.2f})")
    ce = g.run.map(ceil)
    lines.append(f"- az oracle-plafon (időhozam) mediánja: {ce.median():.2f} pp; a plafon >= MDE: {(ce >= g.twr_mde).sum()}/27 kombinációban")
    lines.append(f"- a megszerzett hányad 95% CI felső határa: medián {(g.twr_hi / ce * 100).median():+.0f}%, max {(g.twr_hi / ce * 100).max():+.0f}%")
    for f_, lab in (("disc", "llm_ratio"), ("deferral", "max_halasztás"), ("cash", "max_cash")):
        t = g.groupby(f_, dropna=False)[["d_xirr_pp", "d_shp", "a_avg_cash"]].mean()
        lines.append(f"\n**{lab} szerinti átlagok:**\n")
        lines.append("| érték | átl. ΔXIRR (pp) | átl. ΔSharpe | átl. készpénz (%) |")
        lines.append("|---|---|---|---|")
        for k, row in t.iterrows():
            lines.append(f"| {k} | {fmt(row.d_xirr_pp,3)} | {fmt(row.d_shp,3)} | {row.a_avg_cash:.2f} |")

    ls = pairs[(pairs.pair == "LLM-rule") & pairs.run.isin(main_runs)].set_index("run")
    rb = pairs[(pairs.pair == "rule-base") & pairs.run.isin(["run_007", "best_hf8b"])].set_index("run")
    lines.append("\n## T8. LLM - szabályalapú (MA20) és szabály - baseline\n")
    lines.append("| Futás | Pár | Δ XIRR (pp) | Δ időhozam (pp) | 95% CI (időhozam) | ΔSharpe | 95% CI (Sharpe) |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in main_runs:
        x = ls.loc[r]
        lines.append(f"| {r} | LLM − szabály | {fmt(x.d_xirr_pp,3)} | {fmt(x.d_twr_pp,3)} | [{fmt(x.twr_lo,2)}; {fmt(x.twr_hi,2)}] | {fmt(x.d_shp,3)} | [{fmt(x.shp_lo,3)}; {fmt(x.shp_hi,3)}] |")
    for r, lab in (("run_007", "szabály − baseline (disc 50%, def 12)"), ("best_hf8b", "szabály − baseline (disc 25%, cash 10%, def 2)")):
        x = rb.loc[r]
        lines.append(f"| {r} | {lab} | {fmt(x.d_xirr_pp,3)} | {fmt(x.d_twr_pp,3)} | [{fmt(x.twr_lo,2)}; {fmt(x.twr_hi,2)}] | {fmt(x.d_shp,3)} | [{fmt(x.shp_lo,3)}; {fmt(x.shp_hi,3)}] |")

    ct = pairs[pairs.pair == "contrast"]
    lines.append("\n## T9. Modell- és promptkontrasztok (LLM − LLM, páros bootstrap)\n")
    lines.append("| Kontraszt | Δ XIRR (pp) | Δ időhozam (pp) | 95% CI (időhozam) | ΔSharpe | 95% CI (Sharpe) |")
    lines.append("|---|---|---|---|---|---|")
    for _, x in ct.iterrows():
        lines.append(f"| {x.desc} | {fmt(x.d_xirr_pp,3)} | {fmt(x.d_twr_pp,3)} | [{fmt(x.twr_lo,2)}; {fmt(x.twr_hi,2)}] | {fmt(x.d_shp,3)} | [{fmt(x.shp_lo,3)}; {fmt(x.shp_hi,3)}] |")

    allllm = pairs[(pairs.pair == "LLM-base") & pairs.group.isin(["teljes", "rács", "v1"])]
    lines.append("\n## T10. Összesített számlálók (31 LLM-konfiguráció; nem függetlenek)\n")
    lines.append(f"- konfigurációk: {len(allllm)}")
    lines.append(f"- XIRR-hozam > baseline: {(allllm.d_xirr_pp > 0).sum()}; Sharpe > baseline: {(allllm.d_shp > 0).sum()}")
    lines.append(f"- időhozam-CI teljesen 0 alatt: {(allllm.twr_hi < 0).sum()}; 0-t tartalmazza: {((allllm.twr_lo <= 0) & (allllm.twr_hi >= 0)).sum()}; teljesen 0 fölött: {(allllm.twr_lo > 0).sum()}")
    lines.append(f"- Sharpe-CI teljesen 0 alatt: {(allllm.shp_hi < 0).sum()}; 0-t tartalmazza: {((allllm.shp_lo <= 0) & (allllm.shp_hi >= 0)).sum()}; fölötte: {(allllm.shp_lo > 0).sum()}")

    (OUT / "tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
def main() -> None:
    runs = collect_runs()
    pair_rows, beh_rows, orc_rows, cor_rows, valid_rows, dec_rows = [], [], [], [], [], []
    llm_series: dict[str, tuple[np.ndarray, float]] = {}

    for run in runs:
        dfs = load(run)
        base, rule, llm = dfs["base"], dfs["rule"], dfs["llm"]
        r_b, r_r, r_l = (weekly_returns(d) for d in (base, rule, llm))
        n = len(r_b)

        m = {k: calculate_performance_metrics(d) for k, d in dfs.items()}
        common = dict(run=run["label"], group=run["group"], model=run["model"],
                      prompt=run["prompt"], disc=run["disc"], cash=run["cash"],
                      deferral=run["deferral"])

        v0 = {k: float(d["Total_Value"].iloc[0]) for k, d in dfs.items()}
        llm_series[run["label"]] = (r_l, v0["llm"])
        for name, ra, rb, ma, mb, va0, vb0 in (
            ("LLM-base", r_l, r_b, m["llm"], m["base"], v0["llm"], v0["base"]),
            ("LLM-rule", r_l, r_r, m["llm"], m["rule"], v0["llm"], v0["rule"]),
            ("rule-base", r_r, r_b, m["rule"], m["base"], v0["rule"], v0["base"]),
        ):
            res = paired_bootstrap(ra, rb, va0, vb0)
            res.update(common)
            res["pair"] = name
            res["d_xirr_official_pp"] = ma["annualized_return_pct"] - mb["annualized_return_pct"]
            res["d_sharpe_official"] = ma["sharpe_ratio"] - mb["sharpe_ratio"]
            res["a_xirr"] = ma["annualized_return_pct"]
            res["b_xirr"] = mb["annualized_return_pct"]
            res["a_sharpe"] = ma["sharpe_ratio"]
            res["b_sharpe"] = mb["sharpe_ratio"]
            res["a_avg_cash"] = ma["avg_cash_ratio_pct"]
            if name == "LLM-base":
                res["base_sharpe_se_unpaired"] = unpaired_sharpe_se(r_b)
            pair_rows.append(res)

        dec = cash_drag_decomposition(llm, base)
        dec.update(common)
        dec_rows.append(dec)

        # viselkedés
        beh = behaviour(llm)
        beh.update(common)
        beh["avg_cash_pct"] = m["llm"]["avg_cash_ratio_pct"]
        beh_rows.append(beh)

        # érzékenység a blokkhosszra (csak a fő futásokra)
        if run["group"] in ("teljes", "v1"):
            for L in (1, 8):
                res = paired_bootstrap(r_l, r_b, v0["llm"], v0["base"], block=L)
                res.update(common)
                res["pair"] = f"LLM-base (L={L})"
                pair_rows.append(res)

        # hangulat – hozam korreláció
        price = llm["Current_Price"].to_numpy(float)
        ret_past = np.r_[np.nan, price[1:] / price[:-1] - 1]
        ret_next = np.r_[price[1:] / price[:-1] - 1, np.nan]
        sent = llm["Analyst_Sentiment"].to_numpy(float)
        for lab, target in (("következő heti hozam", ret_next), ("előző heti hozam", ret_past)):
            ok = ~np.isnan(sent) & ~np.isnan(target)
            if ok.sum() > 10 and np.nanstd(sent[ok]) > 0:
                rho, lo, hi = spearman_boot(sent[ok], target[ok])
                cor_rows.append(dict(run=run["label"], group=run["group"], target=lab,
                                     n=int(ok.sum()), rho=rho, lo=lo, hi=hi))

        # validáció: a saját motor reprodukálja-e a CSV-t (rule + baseline)
        dates = base["Date"]
        prices = base["Current_Price"].to_numpy(float)
        if run["group"] in ("teljes", "rács", "v1"):
            ma_strat = MovingAverageStrategy()
            hist_prices: list[float] = []

            def rule_decider(t, p):
                return ma_strat.evaluate(list(p[: t + 1])).invest_ratio

            sim_rule = simulate(dates, prices, disc=run["disc"], cash_cap=run["cash"],
                                deferral=run["deferral"], decide=rule_decider)
            diff = abs(sim_rule["_history"]["Total_Value"].iloc[-1] - rule["Total_Value"].iloc[-1])
            valid_rows.append(dict(run=run["label"], rule_final_abs_diff=diff))

            # oracle plafon
            for oname, fn in oracle_deciders(run["deferral"]).items():
                sim = simulate(dates, prices, disc=run["disc"], cash_cap=run["cash"],
                               deferral=run["deferral"], decide=fn)
                r_o = weekly_returns(sim["_history"])
                bs = paired_bootstrap(r_o, r_b, float(sim["_history"]["Total_Value"].iloc[0]),
                                      v0["base"])
                orc_rows.append(dict(
                    run=run["label"], group=run["group"], variant=oname,
                    d_xirr_pp=sim["annualized_return_pct"] - m["base"]["annualized_return_pct"],
                    d_xirr_boot_pp=bs["d_xirr_pp"], d_twr_pp=bs["d_twr_pp"], d_shp=bs["d_shp"],
                    d_eur=bs["d_eur"],
                    avg_cash=sim["avg_cash_ratio_pct"], disc=run["disc"], cash=run["cash"],
                    deferral=run["deferral"],
                ))

    contrasts = (
        ("run_008", "run_007", "70B − 8B (v0, alapkonfig.)"),
        ("best_hf8b", "grid/cash10_llm025_def02", "v1 − v0 (Llama-3.1-8B, cash10/llm025/def02)"),
        ("best_cloud", "best_hf8b", "70B − 8B (v1, cash10/llm025/def02)"),
    )
    for a_lab, b_lab, desc in contrasts:
        (ra_, va_), (rb_, vb_) = llm_series[a_lab], llm_series[b_lab]
        res = paired_bootstrap(ra_, rb_, va_, vb_)
        res.update(run=a_lab, vs=b_lab, desc=desc, pair="contrast", group="kontraszt")
        pair_rows.append(res)

    pairs = pd.DataFrame(pair_rows)
    beh = pd.DataFrame(beh_rows)
    orc = pd.DataFrame(orc_rows)
    cor = pd.DataFrame(cor_rows)
    val = pd.DataFrame(valid_rows)
    dec = pd.DataFrame(dec_rows)
    for name, df in (("decomposition", dec), ("pairs", pairs), ("behaviour", beh), ("oracle", orc),
                     ("correlations", cor), ("validation", val)):
        df.to_csv(OUT / f"{name}.csv", index=False)

    write_tables(pairs, beh, orc, cor, dec)
    print(f"Motor-validáció (a szabályalapú profil végértékének eltérése a CSV-től): "
          f"max {val.rule_final_abs_diff.max():.6f} EUR")
    print(f"Mentve: {OUT}")


if __name__ == "__main__":
    main()
