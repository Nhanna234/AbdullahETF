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
    hold_rank: int = DEFAULTS["hold_rank"]                  # keep a holding while it ranks inside this
    reset_months: tuple = tuple(DEFAULTS["reset_months"])  # equal-weight reset at these month-ends
    use_trail_stop: bool = DEFAULTS["use_trail_stop"]
    trail_stop_pct: float = DEFAULTS["trail_stop_pct"]     # sell after this fall from peak close
    use_month_stop: bool = DEFAULTS["use_month_stop"]
    month_stop_pct: float = DEFAULTS["month_stop_pct"]     # sell after this fall within a month
    momentum_basis: str = "months"   # "months": month-end closes; "days": 63/126/252 trading days
    regime_mode: str = "ema_month"   # "ema_month": regime index vs EMA on month-ends; "sma_day": daily SMA
    sma_days: int = 200
    exec_lag: int = 0                 # 0: trade at the signal close; 1: trade at the next trading day's close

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


def _cash_daily(daily: pd.DataFrame, params: StrategyParams) -> pd.Series:
    """Daily LiquidBEES price: the real series where it exists, otherwise a compounding fallback."""
    days = (daily.index - daily.index[0]).days.to_numpy(dtype=float)
    fallback = pd.Series((1 + params.cash_rate_annual) ** (days / 365.25), index=daily.index)
    if params.cash_symbol in daily.columns:
        real = daily[params.cash_symbol].ffill().bfill()
        if real.notna().any():
            return real.fillna(fallback)
    return fallback


def _mark(units: dict, cash_units: float, row: pd.Series, cash: str) -> float:
    return sum(u * float(row[s]) for s, u in units.items()) + cash_units * float(row[cash])


def _weights(units: dict, cash_units: float, row: pd.Series, cash: str, nav: float) -> dict:
    w = {s: units[s] * float(row[s]) / nav for s in units}
    w[cash] = cash_units * float(row[cash]) / nav
    return w


def _run_path(units, peak, ref, cash_units, days, daily, params, c_rate, cash, off_days=frozenset()):
    """Intra-month stops, checked on every trading day.

    A stopped position is sold at that day's close; the proceeds sit in LiquidBEES until the next
    month-end decision. Mutates units, peak and ref. Returns (cash_units, stop_cost, stop_sales, notes).
    """
    stop_cost = stop_sales = 0.0
    notes = []
    for d in days:
        row = daily.loc[d]
        cash_px = float(row[cash])
        forced = d in off_days               # daily regime exit: full cash when the regime index is off
        for s in list(units):
            p = float(row[s])
            peak[s] = max(peak[s], p)
            hit = None
            if forced:
                hit = f"regime off: {params.regime_symbol} closed below its {params.sma_days}-day SMA"
            elif params.use_trail_stop and p <= (1 - params.trail_stop_pct) * peak[s]:
                hit = f"{params.trail_stop_pct:.0%} fall from peak close"
            elif params.use_month_stop and p <= (1 - params.month_stop_pct) * ref[s]:
                hit = f"{params.month_stop_pct:.0%} fall within the month"
            if hit is None:
                continue
            proceeds = units[s] * p
            fee = proceeds * c_rate
            stop_cost += fee
            stop_sales += proceeds
            cash_units += (proceeds - fee) / cash_px
            notes.append((s, f"{hit}, {d:%d-%b-%Y}"))
            del units[s], peak[s], ref[s]
    return cash_units, stop_cost, stop_sales, notes


def momentum_days(daily: pd.DataFrame, assets: list, sig_pos: np.ndarray, dates: pd.DatetimeIndex,
                  params: StrategyParams) -> dict:
    """Momentum on trading-day lookbacks (63 / 126 / 252 rows), sampled at each signal close."""
    w3, w6, w12 = params.normalised_weights()
    px = daily[assets]
    rs = {}
    valid = np.asarray(sig_pos) >= 0
    for key, k in (("r3", 63), ("r6", 126), ("r12", 252)):
        r = (px / px.shift(k) - 1).to_numpy()
        vals = np.full((len(dates), len(assets)), np.nan)
        vals[valid] = r[np.asarray(sig_pos)[valid]]
        rs[key] = pd.DataFrame(vals, index=dates, columns=assets)
    score = w3 * rs["r3"] + w6 * rs["r6"] + w12 * rs["r12"]
    eligible = (rs["r12"] > params.min_ret_12m) & score.notna()
    return {**rs, "score": score, "eligible": eligible}


def regime_daily(daily: pd.DataFrame, sig_pos: np.ndarray, dates: pd.DatetimeIndex,
                 params: StrategyParams) -> pd.DataFrame:
    """Regime on daily closes: close above its simple moving average (sma_days) at the signal close."""
    s = daily[params.regime_symbol]
    sma = s.rolling(params.sma_days, min_periods=params.sma_days).mean()
    pos = np.asarray(sig_pos)
    out = pd.DataFrame({"index": s.to_numpy()[pos], "ema": sma.to_numpy()[pos]}, index=dates)
    out["regime_on"] = (out["index"] > out["ema"]) & out["ema"].notna()
    return out


def _simulate(prices_daily: pd.DataFrame, params: StrategyParams, live: bool = False) -> dict:
    """Decisions at each completed month-end signal close; trades at the signal close (exec_lag=0) or the
    next trading day's close (exec_lag=1). Positions drift with price between resets. Daily stops run in
    between. No look-ahead: decisions use data up to the signal close only.
    """
    cash = params.cash_symbol
    daily = prices_daily.sort_index().copy()
    daily[cash] = _cash_daily(daily, params)
    daily = daily.ffill()
    monthly, partial = completed_month_end(daily)
    if params.regime_symbol not in monthly.columns:
        monthly[params.regime_symbol] = np.nan
    dates = monthly.index
    sig_pos = np.clip(np.asarray(daily.index.searchsorted(dates, side="right") - 1), 0, len(daily) - 1)
    exec_pos = np.minimum(sig_pos + params.exec_lag, len(daily) - 1)
    if params.momentum_basis == "days":
        assets_all = [c for c in params.universe if c in daily.columns and c != cash]
        mom = momentum_days(daily, assets_all, sig_pos, dates, params)
    else:
        mom = momentum_table(monthly, params)
    regime = regime_daily(daily, sig_pos, dates, params) if params.regime_mode == "sma_day" \
        else regime_table(monthly, params)
    off_days = frozenset()
    if params.use_regime and params.regime_mode == "sma_day":
        sd = daily[params.regime_symbol]
        smad = sd.rolling(params.sma_days, min_periods=params.sma_days).mean()
        off_days = frozenset(sd.index[(sd <= smad) & smad.notna()])
    assets = list(mom["score"].columns)
    rets = monthly.pct_change()
    c_rate = params.cost_bps / 10_000 + params.slippage_pct / 100
    N = params.top_n

    def ex_row(i):
        return daily.iloc[exec_pos[i]]

    units: dict = {}
    peak: dict = {}
    ref: dict = {}
    cash_units = 1.0 / float(ex_row(0)[cash])
    rows, wrows = [], []
    live_info = None
    for i, t in enumerate(dates):
        last = i == len(dates) - 1
        pt = ex_row(i)
        score_row = mom["score"].loc[t]
        warm = score_row.notna().sum() == 0
        has_regime = not pd.isna(regime.loc[t, "index"])
        no_regime_data = params.use_regime and not has_regime
        if (warm or no_regime_data) and not units:
            continue                                   # warm-up: nothing held and no complete signal yet
        nav_pre = _mark(units, cash_units, pt, cash)
        regime_on = bool(regime.loc[t, "regime_on"]) if has_regime else False
        if not params.use_regime:
            regime_on = True
        decided = not (warm or no_regime_data)
        dec_turnover = dec_cost = 0.0
        nav_after = nav_pre
        if decided:
            elig = mom["eligible"].loc[t]
            ranked = score_row[elig].sort_values(ascending=False)
            rank = {s: k + 1 for k, s in enumerate(ranked.index)}
            reset = t.month in params.reset_months
            cur = _weights(units, cash_units, pt, cash, nav_pre)
            kept = [s for s in units if regime_on and rank.get(s, np.inf) <= params.hold_rank]
            frac = {s: (1.0 / N if reset else cur[s]) for s in kept}
            if regime_on:
                cand = [s for s in ranked.index[:N] if s not in frac]
                k = min(max(N - len(kept), 0), len(cand))
                pick = cand[:k]
                if reset:
                    for s in pick:
                        frac[s] = 1.0 / N
                elif pick:
                    free = 1.0 - sum(frac.values())       # all released and parked cash goes to new names
                    for s in pick:
                        frac[s] = free / k
            cash_target = 1.0 - sum(frac.values())
            names = (set(cur) | set(frac)) - {cash}
            dec_turnover = (sum(abs(frac.get(s, 0.0) - cur.get(s, 0.0)) for s in names)
                            + abs(cash_target - cur.get(cash, 0.0)))
            dec_cost = dec_turnover * c_rate
            nav_after = nav_pre * (1 - dec_cost)
            old_peak = peak
            units = {s: frac[s] * nav_after / float(pt[s]) for s in frac if frac[s] > 1e-12}
            ref = {s: float(pt[s]) for s in units}
            peak = {s: max(old_peak.get(s, -np.inf), float(pt[s])) for s in units}
            cash_units = cash_target * nav_after / float(pt[cash])
        wt_target = _weights(units, cash_units, pt, cash, nav_after)
        if last:
            if live:
                live_info = {"decision_date": t, "decided": decided, "target": wt_target}
                days = daily.index[exec_pos[i] + 1:]
                cash_units, _, _, notes = _run_path(units, peak, ref, cash_units, days, daily, params, c_rate, cash, off_days)
                last_row = daily.iloc[-1]
                nav_last = _mark(units, cash_units, last_row, cash)
                live_info.update(stops=notes, last_date=daily.index[-1],
                                 current=_weights(units, cash_units, last_row, cash, nav_last))
            break
        nxt = dates[i + 1]
        held_after = [s for s in assets if s in units]
        days = daily.index[exec_pos[i] + 1: exec_pos[i + 1] + 1]
        cash_units, stop_cost, stop_sales, notes = _run_path(units, peak, ref, cash_units, days, daily, params,
                                                             c_rate, cash, off_days)
        nav_end = _mark(units, cash_units, ex_row(i + 1), cash)
        cost_ccy = nav_pre * dec_cost + stop_cost
        net = nav_end / nav_pre - 1
        cost = cost_ccy / nav_pre
        rows.append({"date": nxt, "signal_date": t, "gross": net + cost, "cost": cost, "net": net,
                     "turnover": dec_turnover + stop_sales / nav_pre, "regime_on": regime_on,
                     "n_holdings": len(held_after), "holdings": ", ".join(held_after),
                     "stops": "; ".join(f"{s}: {txt}" for s, txt in notes)})
        wrows.append(pd.Series(wt_target).reindex(assets + [cash]).fillna(0.0).rename(nxt))

    if live:
        return {"monthly": monthly, "signals": mom, "regime": regime, "daily": daily,
                "partial": partial, "live": live_info}
    if not rows:
        reasons = []
        if params.regime_symbol not in monthly.columns or monthly[params.regime_symbol].notna().sum() == 0:
            reasons.append(f"the regime index '{params.regime_symbol}' has no data (set the correct Yahoo "
                           "ticker in the sidebar, or upload a CSV that includes it)")
        if monthly[assets].notna().sum().max() < 13:
            reasons.append("no ETF has 13 or more months of data (move the start date earlier)")
        if not reasons:
            reasons.append("no month had a complete signal (check the data)")
        raise ValueError("Backtest produced no trades: " + "; ".join(reasons) + ".")
    res = pd.DataFrame(rows).set_index("date")
    weights = pd.DataFrame(wrows)
    cash_series = rets[cash].reindex(res.index)
    bench = {}
    for label, sym in {"Nifty 50": "NIFTYBEES", "Nasdaq-100": "MON100"}.items():
        if sym in rets.columns:
            bench[label] = rets[sym].reindex(res.index)
    bench["Cash (LiquidBEES)"] = cash_series
    return {"monthly": monthly, "signals": mom, "regime": regime, "result": res, "weights": weights,
            "asset_returns": rets.reindex(res.index)[assets], "benchmarks": pd.DataFrame(bench),
            "params": params, "daily": daily, "partial": partial}


def backtest(prices_daily: pd.DataFrame, params: StrategyParams) -> dict:
    out = _simulate(prices_daily, params)
    return {"monthly": out["monthly"], "signals": out["signals"], "regime": out["regime"],
            "result": out["result"], "weights": out["weights"], "asset_returns": out["asset_returns"],
            "benchmarks": out["benchmarks"], "params": params}


# --------------------------------------------------------------------------- live
def live_signal(prices_daily: pd.DataFrame, params: StrategyParams) -> dict:
    """Latest decision (last completed month-end) plus stops that have fired since then.

    'Target weight' is the decision taken at the last completed month-end. 'Current weight' is what the
    portfolio holds on the latest price date after any stop-outs since that decision.
    """
    out = _simulate(prices_daily, params, live=True)
    lv = out["live"]
    if lv is None:
        raise ValueError("No month has a complete signal yet. Move the start date earlier.")
    t, mom, regime = lv["decision_date"], out["signals"], out["regime"]
    cols = list(mom["score"].columns) + [params.cash_symbol]
    target = pd.Series(lv["target"]).reindex(cols).fillna(0.0)
    current = pd.Series(lv["current"]).reindex(cols).fillna(0.0)
    table = pd.DataFrame({
        "R3M": mom["r3"].loc[t], "R6M": mom["r6"].loc[t], "R12M": mom["r12"].loc[t],
        "Score": mom["score"].loc[t], "Eligible": mom["eligible"].loc[t],
    }).sort_values("Score", ascending=False)
    table["Target weight"] = target.reindex(table.index).fillna(0.0)
    table["Current weight"] = current.reindex(table.index).fillna(0.0)
    stop_map = dict(lv["stops"])
    table["Stop hit"] = [stop_map.get(s, "") for s in table.index]
    return {
        "as_of": lv["last_date"], "month_end_used": t, "partial_month": out["partial"],
        "decided": lv["decided"],
        "regime_on": bool(regime.loc[t, "regime_on"]),
        "index_close": float(regime.loc[t, "index"]), "index_ema": float(regime.loc[t, "ema"]),
        "table": table, "weights": current, "target_weights": target, "stops": lv["stops"],
        "latest_prices": out["daily"].iloc[-1],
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
