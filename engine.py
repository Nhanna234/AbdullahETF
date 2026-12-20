"""Strategy engine: data loading, monthly signals, regime filter, backtest and live orders.

No look-ahead: weights decided on the close of month t are earned over t -> t+1.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field

import numpy as np
import pandas as pd

from config import CASH_SYMBOL, DEFAULTS, UNIVERSE


# --------------------------------------------------------------------------- params
@dataclass
class StrategyParams:
    w3: float = DEFAULTS["w3"]
    w6: float = DEFAULTS["w6"]
    w12: float = DEFAULTS["w12"]
    min_ret_12m: float = DEFAULTS["min_ret_12m"]
    top_n: int = DEFAULTS["top_n"]
    ema_span: int = DEFAULTS["ema_span"]
    cost_bps: float = DEFAULTS["cost_bps"]
    slippage_pct: float = 0.0        # extra cost per unit of turnover, in percent (0.5 = 0.5%)
    cash_rate_annual: float = DEFAULTS["cash_rate_annual"]
    cash_symbol: str = CASH_SYMBOL
    regime_symbol: str = "NIFTY500"
    universe: list = field(default_factory=lambda: [u[0] for u in UNIVERSE])
    use_regime: bool = True          # False = pure momentum, used for the regime comparison

    def normalised_weights(self) -> tuple[float, float, float]:
        s = self.w3 + self.w6 + self.w12
        if s <= 0:
            raise ValueError("Momentum weights must sum to a positive number")
        return self.w3 / s, self.w6 / s, self.w12 / s

    def as_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- data
def month_end(prices_daily: pd.DataFrame) -> pd.DataFrame:
    """Last available close of each calendar month (daily -> monthly)."""
    prices_daily = prices_daily.sort_index()
    return prices_daily.resample("ME").last()


def completed_month_end(prices_daily: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """Month-end table that drops the current, unfinished calendar month.

    Decisions must use completed months only; a partial month would leak an incomplete close.
    Returns (monthly, latest_month_is_partial).
    """
    monthly = month_end(prices_daily)
    last_date = prices_daily.index.max().normalize()
    partial = last_date < monthly.index[-1].normalize() and last_date.month == monthly.index[-1].month
    if partial:
        monthly = monthly.iloc[:-1]
    return monthly, bool(partial)


def load_wide_csv(file) -> pd.DataFrame:
    """Wide CSV: first column = Date, remaining columns = one price series per symbol."""
    df = pd.read_csv(file)
    df = df.rename(columns={df.columns[0]: "Date"})
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date").sort_index()
    df.columns = [str(c).strip().upper() for c in df.columns]
    return df.apply(pd.to_numeric, errors="coerce")


def synthetic_prices(start="2019-01-01", end="2026-12-18", seed=7) -> pd.DataFrame:
    """Demo-only random-walk prices with regime-like drift. NOT real market data."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    symbols = [u[0] for u in UNIVERSE] + [CASH_SYMBOL, "NIFTY500", "NIFTYBEES", "MON100"]
    symbols = list(dict.fromkeys(symbols))
    data = {}
    for i, s in enumerate(symbols):
        mu = 0.0002 + 0.00015 * (i % 5) if s != CASH_SYMBOL else 0.00025
        sig = 0.004 if s == CASH_SYMBOL else 0.012 + 0.002 * (i % 4)
        r = rng.normal(mu, sig, len(dates))
        data[s] = 100 * np.exp(np.cumsum(r))
    return pd.DataFrame(data, index=dates)


# --------------------------------------------------------------------------- signals
def momentum_table(monthly: pd.DataFrame, params: StrategyParams) -> dict[str, pd.DataFrame]:
    """Per-month 3M/6M/12M returns, composite score and eligibility for each tradable ETF."""
    w3, w6, w12 = params.normalised_weights()
    assets = [c for c in params.universe if c in monthly.columns and c != params.cash_symbol]
    m = monthly[assets]
    r3, r6, r12 = (m / m.shift(k) - 1 for k in (3, 6, 12))
    score = w3 * r3 + w6 * r6 + w12 * r12
    eligible = (r12 > params.min_ret_12m) & score.notna()
    return {"r3": r3, "r6": r6, "r12": r12, "score": score, "eligible": eligible}


def regime_table(monthly: pd.DataFrame, params: StrategyParams) -> pd.DataFrame:
    """Regime = index month-end close above its EMA(ema_span) on month-end closes."""
    idx = monthly[params.regime_symbol]
    ema = idx.ewm(span=params.ema_span, adjust=False).mean()
    out = pd.DataFrame({"index": idx, "ema": ema})
    out["regime_on"] = (out["index"] > out["ema"]) & out["ema"].notna()
    return out


def target_weights(t_idx, mom: dict, regime: pd.DataFrame, params: StrategyParams,
                   assets: list[str]) -> pd.Series:
    """Target portfolio weights decided at month t close."""
    w = pd.Series(0.0, index=assets + [params.cash_symbol])
    regime_on = bool(regime.loc[t_idx, "regime_on"]) if t_idx in regime.index else False
    if not params.use_regime:
        regime_on = True
    if not regime_on:
        w[params.cash_symbol] = 1.0            # regime off: no fresh buys, all to LiquidBEES
        return w
    score_row = mom["score"].loc[t_idx]
    elig = mom["eligible"].loc[t_idx]
    candidates = score_row[elig].sort_values(ascending=False).head(params.top_n)
    slot = 1.0 / params.top_n
    for sym in candidates.index:
        w[sym] = slot
    w[params.cash_symbol] += 1.0 - w.sum()     # unfilled slots park in cash
    return w


# --------------------------------------------------------------------------- backtest
def backtest(prices_daily: pd.DataFrame, params: StrategyParams) -> dict:
    monthly, _ = completed_month_end(prices_daily)
    cash = params.cash_symbol
    if cash not in monthly.columns:
        monthly[cash] = np.nan
    mom = momentum_table(monthly, params)
    regime = regime_table(monthly, params)
    assets = list(mom["score"].columns)
    # Monthly simple returns for every series used
    rets = monthly.pct_change()
    fallback_cash = (1 + params.cash_rate_annual) ** (1 / 12) - 1
    cash_ret = rets[cash].fillna(fallback_cash)

    rows, weights_rows = [], []
    prev_w = pd.Series(0.0, index=assets + [cash])
    nav = 1.0
    navs = []
    dates = monthly.index
    for i, t in enumerate(dates[:-1]):                 # last month has no forward return
        no_regime_data = params.use_regime and pd.isna(regime.loc[t, "index"])
        if mom["score"].loc[t].notna().sum() == 0 or no_regime_data:
            continue                                  # warm-up: no ETF has 12M history yet
        w = target_weights(t, mom, regime, params, assets)
        nxt = dates[i + 1]
        asset_ret = rets.loc[nxt, assets].fillna(0.0)
        gross = float((w[assets] * asset_ret).sum() + w[cash] * cash_ret.loc[nxt])
        turnover = float((w - prev_w.reindex(w.index).fillna(0.0)).abs().sum())
        cost = turnover * (params.cost_bps / 10_000 + params.slippage_pct / 100)
        net = gross - cost
        nav *= (1 + net)
        navs.append((nxt, nav))
        rows.append({"date": nxt, "signal_date": t, "gross": gross, "cost": cost, "net": net,
                     "turnover": turnover, "regime_on": bool(regime.loc[t, "regime_on"]),
                     "n_holdings": int((w.drop(cash) > 0).sum()),
                     "holdings": ", ".join(w.drop(cash)[w.drop(cash) > 0].index)})
        weights_rows.append(w.rename(nxt))
        prev_w = w

    if not rows:
        reasons = []
        if params.regime_symbol not in monthly.columns or monthly[params.regime_symbol].notna().sum() == 0:
            reasons.append(f"the regime index '{params.regime_symbol}' has no data (set the correct Yahoo "
                           "ticker in the sidebar, or upload a CSV that includes it)")
        if monthly[[c for c in mom["score"].columns]].notna().sum().max() < 13:
            reasons.append("no ETF has 13 or more months of data (move the start date earlier)")
        if not reasons:
            reasons.append("no month had a complete signal (check the data)")
        raise ValueError("Backtest produced no trades: " + "; ".join(reasons) + ".")
    res = pd.DataFrame(rows).set_index("date")
    weights = pd.DataFrame(weights_rows)
    cash_series = cash_ret.reindex(res.index)
    bench = {}
    for label, sym in {"Nifty 50": "NIFTYBEES", "Nasdaq-100": "MON100"}.items():
        if sym in rets.columns:
            bench[label] = rets[sym].reindex(res.index)
    bench["Cash (LiquidBEES)"] = cash_series
    return {
        "monthly": monthly, "signals": mom, "regime": regime, "result": res,
        "weights": weights, "asset_returns": rets.reindex(res.index)[assets],
        "benchmarks": pd.DataFrame(bench), "params": params,
    }


# --------------------------------------------------------------------------- live
def live_signal(prices_daily: pd.DataFrame, params: StrategyParams) -> dict:
    """Signal using the most recent close; flags whether the latest month is complete."""
    monthly, partial = completed_month_end(prices_daily)
    last_date = prices_daily.index.max()
    t = monthly.index[-1]
    cash = params.cash_symbol
    if cash not in monthly.columns:
        monthly[cash] = np.nan
    mom = momentum_table(monthly, params)
    regime = regime_table(monthly, params)
    assets = list(mom["score"].columns)
    w = target_weights(t, mom, regime, params, assets)
    table = pd.DataFrame({
        "R3M": mom["r3"].loc[t], "R6M": mom["r6"].loc[t], "R12M": mom["r12"].loc[t],
        "Score": mom["score"].loc[t], "Eligible": mom["eligible"].loc[t],
    }).sort_values("Score", ascending=False)
    table["Target weight"] = w.reindex(table.index).fillna(0.0)
    return {
        "as_of": last_date, "month_end_used": t, "partial_month": partial,
        "regime_on": bool(regime.loc[t, "regime_on"]),
        "index_close": float(regime.loc[t, "index"]), "index_ema": float(regime.loc[t, "ema"]),
        "table": table, "weights": w,
        "latest_prices": prices_daily.ffill().iloc[-1],
    }


def rebalance_orders(target_w: pd.Series, capital: float, latest_prices: pd.Series,
                     current_qty: dict[str, int] | None = None) -> pd.DataFrame:
    """Whole-unit order list to move from current holdings to target weights.

    Orders are for manual execution; the app never places trades.
    """
    current_qty = current_qty or {}
    rows = []
    for sym, wt in target_w.items():
        if wt <= 0 and current_qty.get(sym, 0) == 0:
            continue
        px = latest_prices.get(sym, np.nan)
        target_value = capital * wt
        target_qty = int(np.floor(target_value / px)) if px and px > 0 else 0
        cur = int(current_qty.get(sym, 0))
        delta = target_qty - cur
        rows.append({"Symbol": sym, "Price": round(float(px), 2) if px == px else None,
                     "Target weight": wt, "Target qty": target_qty, "Current qty": cur,
                     "Action": "BUY" if delta > 0 else ("SELL" if delta < 0 else "HOLD"),
                     "Order qty": abs(delta),
                     "Est. value (Rs)": round(abs(delta) * px, 0) if px == px else None})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- trades
def trade_log(weights: pd.DataFrame, asset_returns: pd.DataFrame, cash_symbol: str) -> pd.DataFrame:
    """One row per holding episode: an ETF held in consecutive months.

    Trade return = compounded monthly ETF return over the months it was held (price return of the
    ETF itself, before the portfolio's costs). A new episode starts when an ETF leaves and re-enters.
    """
    w = weights.drop(columns=[cash_symbol], errors="ignore").fillna(0.0)
    r = asset_returns.reindex(w.index)[w.columns].fillna(0.0)
    rows = []
    for sym in w.columns:
        held = (w[sym] > 0).to_numpy()
        rets = r[sym].to_numpy()
        dates = w.index
        i = 0
        while i < len(held):
            if not held[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(held) and held[j + 1]:
                j += 1
            seg = rets[i:j + 1]
            ret = float(np.prod(1 + seg) - 1)
            rows.append({"ETF": sym, "Entry (month)": dates[i], "Exit (month)": dates[j],
                         "Months held": j - i + 1, "Trade return": ret,
                         "Result": "Win" if ret > 0 else "Loss"})
            i = j + 1
    if not rows:
        return pd.DataFrame(columns=["ETF", "Entry (month)", "Exit (month)", "Months held",
                                     "Trade return", "Result"])
    return pd.DataFrame(rows).sort_values("Entry (month)").reset_index(drop=True)


def trade_summary(trades: pd.DataFrame) -> dict:
    if trades.empty:
        return {"Trades": 0}
    ret = trades["Trade return"]
    wins, losses = ret[ret > 0], ret[ret <= 0]
    gross_win, gross_loss = wins.sum(), -losses.sum()
    return {
        "Trades": int(len(trades)),
        "Win rate": float((ret > 0).mean()),
        "Avg trade return": float(ret.mean()),
        "Median trade return": float(ret.median()),
        "Avg winner": float(wins.mean()) if len(wins) else np.nan,
        "Avg loser": float(losses.mean()) if len(losses) else np.nan,
        "Profit factor": float(gross_win / gross_loss) if gross_loss > 0 else np.nan,
        "Best trade": float(ret.max()),
        "Worst trade": float(ret.min()),
        "Avg months held": float(trades["Months held"].mean()),
    }


def trade_by_etf(trades: pd.DataFrame, contrib: pd.Series) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame()
    g = trades.groupby("ETF")
    out = pd.DataFrame({
        "Trades": g.size(),
        "Win rate": g["Result"].apply(lambda s: (s == "Win").mean()),
        "Avg trade return": g["Trade return"].mean(),
        "Best trade": g["Trade return"].max(),
        "Worst trade": g["Trade return"].min(),
        "Avg months held": g["Months held"].mean(),
    })
    out["Contribution (sum w×r, pp)"] = contrib.reindex(out.index).fillna(0.0) * 100
    return out.sort_values("Contribution (sum w×r, pp)", ascending=False)


def yearly_returns(net: pd.Series, bench: pd.Series, label: str = "Nifty 50") -> pd.DataFrame:
    """Calendar-year compounded returns; the current incomplete year is marked YTD."""
    years = net.index.year
    strat = (1 + net).groupby(years).prod() - 1
    b = (1 + bench.reindex(net.index).fillna(0.0)).groupby(years).prod() - 1
    last_year = net.index.max().year
    idx = [f"{y} YTD" if y == last_year and net.index.max().month < 12 else str(y) for y in strat.index]
    out = pd.DataFrame({"Strategy": strat.values, label: b.values}, index=idx)
    out["Excess (pp)"] = (out["Strategy"] - out[label]) * 100
    out["Beat benchmark"] = np.where(out["Excess (pp)"] > 0, "Yes", "No")
    return out


# --------------------------------------------------------------------------- stress test
def stress_entry(bt: dict, fill_prices: pd.DataFrame) -> dict:
    """Entry stress test: a newly bought position is filled at the first trading day's price of the month
    (pass daily HIGHs for the worst fill, or daily CLOSEs for the first-day close) instead of the prior
    month-end close. Only the month of a new purchase changes; positions held from earlier months are
    untouched. Costs are unchanged.

    bt: output of backtest() on the full (untrimmed) price history.
    fill_prices: daily prices (dates x symbols) used for the first-trading-day fill.
    """
    res, w, ar, monthly = bt["result"], bt["weights"], bt["asset_returns"], bt["monthly"]
    cash = bt["params"].cash_symbol
    gross = res["gross"].copy()
    h = fill_prices.copy()
    h.index = pd.to_datetime(h.index)
    prev = pd.Series(0.0, index=w.columns)
    rows, missing = [], 0
    for M in w.index:
        wm = w.loc[M].reindex(w.columns).fillna(0.0)
        sig = pd.Timestamp(res.loc[M, "signal_date"])
        for a in w.columns:
            if a == cash or wm[a] <= 1e-9 or prev[a] > 1e-9:
                continue                                   # not a new purchase this month
            r_base = float(ar.loc[M, a]) if a in ar.columns and pd.notna(ar.loc[M, a]) else 0.0
            close_prev = monthly.loc[sig, a] if a in monthly.columns else np.nan
            if a in h.columns:
                days = h[a][(h.index.year == M.year) & (h.index.month == M.month)].dropna()
            else:
                days = pd.Series(dtype=float)
            if days.empty or pd.isna(close_prev):
                missing += 1
                continue
            fill = float(days.iloc[0])
            r_stress = (1 + r_base) * (float(close_prev) / fill) - 1   # bought at the fill, sold at month-end close
            impact = float(wm[a]) * (r_stress - r_base)
            gross.loc[M] += impact
            rows.append({"Month": M, "ETF": a, "Weight": float(wm[a]), "Prior close": float(close_prev),
                         "First-day fill": fill, "Entry gap %": fill / float(close_prev) - 1,
                         "Impact on portfolio %": impact})
        prev = wm
    entries = pd.DataFrame(rows, columns=["Month", "ETF", "Weight", "Prior close", "First-day fill",
                                          "Entry gap %", "Impact on portfolio %"])
    return {"net": gross - res["cost"], "entries": entries, "missing": missing}
