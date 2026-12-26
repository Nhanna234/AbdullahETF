"""Sector rotation (Zerodha Varsity video, Dec 2026): a separate strategy from your ETF momentum rules.

Rules as shown in the video:
  * Universe: Nifty Auto, Bank, FMCG, IT, Metal, Pharma. The final version lets Gold (GOLDBEES) compete.
  * At each month-end close, rank by 1-month return. Trade on the first trading day of the next month.
  * Buy the best sector. If gold beats every sector, put 100% in gold.
  * Hold one month. No stop loss, no market filter.

This module holds only the logic. It has no Streamlit code. Everything else in the app is untouched.

No look-ahead: the pick made on the close of month t uses returns up to t only, and earns the return
from the execution day after t to the execution day after month t+1.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd

GOLD = "GOLDBEES"
CASH = "LIQUIDBEES"
NIFTY = "NIFTY50"

# key: (label, Yahoo index ticker, tradable ETF on NSE)
SECTORS = {
    "AUTO":   ("Nifty Auto",   "^CNXAUTO",   "AUTOBEES"),
    "BANK":   ("Nifty Bank",   "^NSEBANK",   "BANKBEES"),
    "FMCG":   ("Nifty FMCG",   "^CNXFMCG",   "FMCGIETF"),
    "IT":     ("Nifty IT",     "^CNXIT",     "ITBEES"),
    "METAL":  ("Nifty Metal",  "^CNXMETAL",  "METALIETF"),
    "PHARMA": ("Nifty Pharma", "^CNXPHARMA", "PHARMABEES"),
}
EXTRA_YAHOO = {GOLD: "GOLDBEES.NS", CASH: "LIQUIDBEES.NS", NIFTY: "^NSEI"}


@dataclass
class SectorParams:
    sectors: list = field(default_factory=lambda: list(SECTORS))
    lookback_months: int = 1        # ranking return window, in completed months
    rebalance_months: int = 1       # 1 = monthly (video), 3 = quarterly
    rebalance_offset: int = 0       # with quarterly: 0 = Mar/Jun/Sep/Dec, 1 = Jan/Apr/Jul/Oct, 2 = Feb/May/Aug/Nov
    use_gold: bool = True           # gold competes and takes 100% when it beats every sector
    top_k: int = 1                  # number of sectors held (video: 1)
    neg_to_cash: bool = False       # not in the video: sit in LiquidBEES if the winner's return is negative
    exec_lag: int = 1               # 1 = trade at the next trading day's close (first trading day of the month)
    cost_bps: float = 10.0          # per unit of turnover (each buy and each sell)
    slippage_pct: float = 0.0       # extra per unit of turnover, in percent
    tax_on: bool = False            # deduct short-term capital gains tax each financial year (April-March)
    stcg_equity: float = 0.20       # equity STCG rate (20% since 23-Jul-2024)
    stcg_gold: float = 0.30         # gold ETF short-term gains are taxed at your slab rate
    cash_rate_annual: float = 0.065  # fallback yield when LiquidBEES has no data

    def as_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- helpers
def _month_end(daily: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """Month-end closes, dropping the current unfinished month."""
    monthly = daily.resample("ME").last()
    last = daily.index.max().normalize()
    partial = last < monthly.index[-1].normalize()
    if partial:
        monthly = monthly.iloc[:-1]
    return monthly, bool(partial)


def _cash_series(daily: pd.DataFrame, rate: float) -> pd.Series:
    days = (daily.index - daily.index[0]).days.to_numpy(dtype=float)
    fallback = pd.Series((1 + rate) ** (days / 365.25), index=daily.index)
    if CASH in daily.columns and daily[CASH].notna().any():
        real = daily[CASH].ffill().bfill()
        return real.fillna(fallback)
    return fallback


def is_rebalance_month(month: int, params: SectorParams) -> bool:
    k = max(int(params.rebalance_months), 1)
    return k == 1 or month % k == params.rebalance_offset % k


def pick(returns_row: pd.Series, params: SectorParams) -> tuple[dict, str]:
    """Target weights for one decision, from each asset's lookback return. Returns (weights, reason)."""
    sec = returns_row.reindex(params.sectors).dropna().sort_values(ascending=False)
    if sec.empty:
        return {CASH: 1.0}, "no sector data"
    g = returns_row.get(GOLD, np.nan) if params.use_gold else np.nan
    if params.use_gold and pd.notna(g) and g > sec.iloc[0]:
        if params.neg_to_cash and g <= 0:
            return {CASH: 1.0}, f"gold led at {g:+.1%} but was negative: cash"
        return {GOLD: 1.0}, f"gold {g:+.1%} beat every sector (best {sec.index[0]} {sec.iloc[0]:+.1%})"
    chosen = list(sec.index[: max(int(params.top_k), 1)])
    if params.neg_to_cash:
        chosen = [s for s in chosen if sec[s] > 0]
        if not chosen:
            return {CASH: 1.0}, f"best sector {sec.index[0]} {sec.iloc[0]:+.1%} was negative: cash"
    w = 1.0 / len(chosen)
    return {s: w for s in chosen}, "best " + ", ".join(f"{s} {sec[s]:+.1%}" for s in chosen)


# --------------------------------------------------------------------------- backtest
def backtest(prices_daily: pd.DataFrame, params: SectorParams) -> dict:
    """prices_daily: one column per sector key, plus GOLDBEES, LIQUIDBEES (optional) and NIFTY50 (optional).

    Works on daily or monthly closes (with monthly closes set exec_lag=0).
    """
    daily = prices_daily.sort_index().copy()
    daily[CASH] = _cash_series(daily, params.cash_rate_annual)
    daily = daily.ffill()
    monthly, partial = _month_end(daily)
    assets = [s for s in params.sectors if s in daily.columns]
    if not assets:
        raise ValueError("None of the selected sectors has price data.")
    ranked_cols = assets + ([GOLD] if params.use_gold and GOLD in daily.columns else [])
    lb = monthly[ranked_cols] / monthly[ranked_cols].shift(params.lookback_months) - 1

    dates = monthly.index
    sig_pos = np.clip(daily.index.searchsorted(dates, side="right") - 1, 0, len(daily) - 1)
    exec_pos = np.minimum(sig_pos + params.exec_lag, len(daily) - 1)
    c_rate = params.cost_bps / 10_000 + params.slippage_pct / 100
    tradables = assets + [GOLD, CASH]

    units: dict = {}
    basis: dict = {}                 # money paid for each open position (for realised gains)
    nav = 1.0
    fy_gain = {"eq": 0.0, "gold": 0.0}
    rows, wrows = [], []
    started = False
    for i, t in enumerate(dates[:-1]):
        row = daily.iloc[exec_pos[i]]
        nxt_row = daily.iloc[exec_pos[i + 1]]
        if units:
            nav = sum(u * float(row[s]) for s, u in units.items())
        nav_pre = nav
        r = lb.loc[t]
        ready = r.reindex(assets).notna().any()
        if not started and not ready:
            continue
        started = True
        decide = ready and (is_rebalance_month(t.month, params) or not units)
        cost = 0.0
        tax = 0.0
        reason = ""
        turnover = 0.0
        if decide:
            target, reason = pick(r, params)
            cur = {s: units[s] * float(row[s]) / nav for s in units} if units else {}
            names = set(cur) | set(target)
            turnover = sum(abs(target.get(s, 0.0) - cur.get(s, 0.0)) for s in names)
            # realised gains on the part of each position that is sold
            for s, wc in cur.items():
                sold = max(wc - target.get(s, 0.0), 0.0)
                if sold <= 0 or s == CASH or wc <= 0:
                    continue
                frac = sold / wc
                proceeds = sold * nav * (1 - c_rate)
                gain = proceeds - basis[s] * frac
                basis[s] *= (1 - frac)
                fy_gain["gold" if s == GOLD else "eq"] += gain
            cost = turnover * c_rate
            nav_after = nav * (1 - cost)
            new_units = {s: w * nav_after / float(row[s]) for s, w in target.items() if w > 1e-12}
            basis = {s: basis.get(s, 0.0) + max(target[s] - cur.get(s, 0.0), 0.0) * nav_after
                     for s in new_units}
            units, nav = new_units, nav_after
        # financial-year tax, charged at the first decision after March
        if params.tax_on and t.month == 3:
            eq, gd = fy_gain["eq"], fy_gain["gold"]
            if eq < 0:
                gd, eq = gd + eq, 0.0
            if gd < 0:
                eq, gd = max(eq + gd, 0.0), 0.0
            tax_amt = eq * params.stcg_equity + gd * params.stcg_gold
            fy_gain = {"eq": 0.0, "gold": 0.0}
            if tax_amt > 0:
                tax = tax_amt / nav
                scale = 1 - tax
                units = {s: u * scale for s, u in units.items()}
                basis = {s: v * scale for s, v in basis.items()}
                nav *= scale
        nav_end = sum(u * float(nxt_row[s]) for s, u in units.items())
        net = nav_end / nav_pre - 1
        held = [s for s in units if s != CASH]
        rows.append({"date": dates[i + 1], "signal_date": t, "decided": decide,
                     "gross": nav_end / nav - 1, "cost": cost, "tax": tax, "net": net,
                     "turnover": turnover, "holding": ", ".join(held) if held else "LIQUIDBEES",
                     "reason": reason})
        wrows.append(pd.Series({s: units[s] * float(row[s]) / nav for s in units}).reindex(tradables)
                     .fillna(0.0).rename(dates[i + 1]))
        nav = nav_end
    if not rows:
        raise ValueError("Not enough history: the strategy needs at least "
                         f"{params.lookback_months + 2} month-ends of sector prices.")
    res = pd.DataFrame(rows).set_index("date")
    rets = monthly.pct_change()
    bench = {}
    if NIFTY in rets.columns and rets[NIFTY].notna().any():
        bench["Nifty 50"] = rets[NIFTY].reindex(res.index)
    if GOLD in rets.columns:
        bench["Gold (GOLDBEES)"] = rets[GOLD].reindex(res.index)
    return {"result": res, "weights": pd.DataFrame(wrows), "benchmarks": pd.DataFrame(bench, index=res.index),
            "monthly": monthly, "lookback": lb, "partial": partial, "params": params}


def latest_signal(prices_daily: pd.DataFrame, params: SectorParams) -> dict:
    """The pick from the last completed month-end, with every sector's lookback return."""
    daily = prices_daily.sort_index().ffill()
    monthly, partial = _month_end(daily)
    cols = [s for s in params.sectors if s in monthly.columns] + ([GOLD] if params.use_gold and GOLD in monthly.columns else [])
    lb = monthly[cols] / monthly[cols].shift(params.lookback_months) - 1
    t = lb.dropna(how="all").index.max()
    r = lb.loc[t]
    target, reason = pick(r, params)
    table = pd.DataFrame({"Name": [SECTORS[s][0] if s in SECTORS else "Gold (GOLDBEES)" for s in r.index],
                          f"{params.lookback_months}M return": r.values}, index=r.index)
    table = table.sort_values(f"{params.lookback_months}M return", ascending=False)
    table["Target weight"] = [target.get(s, 0.0) for s in table.index]
    return {"month_end": t, "target": target, "reason": reason, "table": table, "partial": partial,
            "rebalance_now": is_rebalance_month(t.month, params)}


def sensitivity(prices_daily: pd.DataFrame, params: SectorParams, metric_fn) -> pd.DataFrame:
    """CAGR and max drawdown for monthly / 2-monthly / quarterly rebalancing (every start month),
    and 1/3/6-month lookbacks. metric_fn(series) -> dict with 'CAGR' and 'Max drawdown'."""
    out = []
    for k in (1, 2, 3):
        for off in range(k):
            for lb in (1, 3, 6):
                p = SectorParams(**{**params.as_dict(), "rebalance_months": k, "rebalance_offset": off,
                                    "lookback_months": lb})
                try:
                    net = backtest(prices_daily, p)["result"]["net"]
                except ValueError:
                    continue
                m = metric_fn(net)
                label = {1: "Monthly", 2: "Every 2 months", 3: "Quarterly"}[k]
                if k == 3:
                    label += {0: " (Mar/Jun/Sep/Dec)", 1: " (Jan/Apr/Jul/Oct)", 2: " (Feb/May/Aug/Nov)"}[off]
                elif k == 2:
                    label += {0: " (even months)", 1: " (odd months)"}[off]
                out.append({"Rebalance": label, "Lookback": f"{lb}M", "CAGR": m.get("CAGR", np.nan),
                            "Max drawdown": m.get("Max drawdown", np.nan)})
    return pd.DataFrame(out)
