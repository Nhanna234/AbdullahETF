"""Shared settings and data loading for every page (kept in st.session_state)."""
from __future__ import annotations

import datetime as dt
import json

import pandas as pd
import streamlit as st

import engine
from config import BENCHMARKS, CASH_SYMBOL, CASH_YAHOO, DEFAULTS, REGIME_INDEX, UNIVERSE

REGIME_FALLBACKS = ["MONIFTY500.NS"]  # ETF proxy for Nifty 500 if the index has no Yahoo data

DEFAULT_CFG = {
    "source": "Yahoo Finance (live)",
    "start": dt.date.fromisoformat(DEFAULTS["start"]),
    "end": dt.date.today(),
    "universe": [u[0] for u in UNIVERSE],
    "w3": 40, "w6": 35, "w12": 25,
    "min12": 5.0,
    "hold_rank": DEFAULTS["hold_rank"],
    "trail_on": DEFAULTS["use_trail_stop"], "trail_pct": DEFAULTS["trail_stop_pct"] * 100,
    "month_on": DEFAULTS["use_month_stop"], "month_pct": DEFAULTS["month_stop_pct"] * 100,
    "top_n": DEFAULTS["top_n"],
    "use_regime": True,
    "regime_ticker": REGIME_INDEX["yahoo"],
    "ema": DEFAULTS["ema_span"],
    "cost": DEFAULTS["cost_bps"],
    "slippage": 0.5,
    "rf": DEFAULTS["risk_free_annual"] * 100,
    "log_scale": False,
    "capital": 1_000_000,
    "csv_bytes": None,
}


def cfg() -> dict:
    if "cfg" not in st.session_state:
        st.session_state["cfg"] = dict(DEFAULT_CFG)
    return st.session_state["cfg"]


def params_from(c: dict) -> engine.StrategyParams:
    return engine.StrategyParams(
        w3=c["w3"], w6=c["w6"], w12=c["w12"], min_ret_12m=c["min12"] / 100, top_n=c["top_n"],
        ema_span=c["ema"], cost_bps=c["cost"], slippage_pct=float(c.get("slippage", 0.0)),
        use_regime=c["use_regime"], universe=list(c["universe"]),
        hold_rank=int(c["hold_rank"]), use_trail_stop=bool(c["trail_on"]),
        trail_stop_pct=float(c["trail_pct"]) / 100, use_month_stop=bool(c["month_on"]),
        month_stop_pct=float(c["month_pct"]) / 100,
    )


def _yahoo_map(symbols: list[str], regime_ticker: str) -> dict:
    yahoo = {u[0]: u[1] for u in UNIVERSE}
    yahoo[CASH_SYMBOL] = CASH_YAHOO
    yahoo[REGIME_INDEX["name"]] = regime_ticker.strip() or REGIME_INDEX["yahoo"]
    for sym in BENCHMARKS.values():
        yahoo.setdefault(sym, f"{sym}.NS")
    return {s: yahoo[s] for s in symbols if s in yahoo}


@st.cache_data(ttl=3600, show_spinner="Downloading prices from Yahoo Finance…")
def _download(symbol_map: tuple, start: str, end: str, field: str = "Close") -> pd.DataFrame:
    import yfinance as yf
    mapping = dict(symbol_map)
    tickers = list(mapping.values())
    end_excl = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    raw = yf.download(tickers, start=start, end=end_excl, auto_adjust=True, progress=False, group_by="column")
    close = raw[field] if isinstance(raw.columns, pd.MultiIndex) else raw[[field]].rename(columns={field: tickers[0]})
    inv = {v: k for k, v in mapping.items()}
    close = close.rename(columns=inv)
    close.index = pd.to_datetime(close.index).tz_localize(None)
    return close.sort_index()


def load_highs(c: dict) -> pd.DataFrame:
    """Daily high prices for the universe (Yahoo only). Used by the entry stress test."""
    mapping = _yahoo_map(list(c["universe"]), c["regime_ticker"])
    highs = _download(tuple(sorted(mapping.items())), c["start"].isoformat(), c["end"].isoformat(), "High")
    return highs


def load_prices(c: dict) -> tuple[pd.DataFrame, str]:
    """Returns (daily closes cut to the chosen period, note). Raises on hard failure."""
    start, end = c["start"].isoformat(), c["end"].isoformat()
    symbols = sorted(set(c["universe"]) | {CASH_SYMBOL, REGIME_INDEX["name"]} | set(BENCHMARKS.values()))
    note = ""
    if c["source"] == "Yahoo Finance (live)":
        mapping = _yahoo_map(symbols, c["regime_ticker"])
        px = _download(tuple(sorted(mapping.items())), start, end)
        if REGIME_INDEX["name"] not in px.columns or px[REGIME_INDEX["name"]].notna().sum() == 0:
            for alt in REGIME_FALLBACKS:
                alt_map = {REGIME_INDEX["name"]: alt}
                alt_df = _download(tuple(sorted(alt_map.items())), start, end)
                if not alt_df.empty and alt_df.iloc[:, 0].notna().sum() > 0:
                    px[REGIME_INDEX["name"]] = alt_df.iloc[:, 0].reindex(px.index)
                    note = f"Nifty 500 index had no data on Yahoo; using {alt} as the regime proxy."
                    break
    elif c["source"] == "Upload CSV" and c["csv_bytes"] is not None:
        from io import BytesIO
        px = engine.load_wide_csv(BytesIO(c["csv_bytes"]))
    else:
        px = engine.synthetic_prices(start=start, end=end)
        note = "Synthetic demo data: random numbers, for testing only."
    px = px.loc[(px.index >= pd.Timestamp(start)) & (px.index <= pd.Timestamp(end))]
    if px.empty or px.dropna(how="all").empty:
        raise ValueError("No price data came back for this period. Check the internet connection, widen the dates, "
                         "or switch to Upload CSV / Synthetic demo in Strategy settings.")
    return px, note


def run_strategy(c: dict) -> dict:
    """Runs data load, backtest, regime-off comparison and live signal for the current settings.

    Raises ValueError with a readable message when the settings cannot produce a result.
    """
    if not c["universe"]:
        raise ValueError("Select at least one ETF in Strategy settings.")
    if c["start"] >= c["end"]:
        raise ValueError("End date must be after start date.")
    # Momentum needs 12 months of prior prices, so load 14 extra months and show results from the start date.
    warm = {**c, "start": (pd.Timestamp(c["start"]) - pd.DateOffset(months=14)).date()}
    prices, note = load_prices(warm)
    if c["use_regime"] and (REGIME_INDEX["name"] not in prices.columns
                            or prices[REGIME_INDEX["name"]].notna().sum() == 0):
        raise ValueError("No Nifty 500 data (index or MONIFTY500 proxy). Paste a working Yahoo ticker in "
                         "Strategy settings, or upload a CSV with a NIFTY500 column.")
    params = params_from(c)
    bt_full = engine.backtest(prices, params)
    stress, stress_note = None, ""
    if c["source"] == "Yahoo Finance (live)":
        try:
            highs = load_highs(warm)
            start_ts = pd.Timestamp(c["start"])
            stress = {}
            for name, fill in (("close", prices), ("high", highs)):
                out = engine.stress_entry(bt_full, fill)
                out["net"] = out["net"][out["net"].index >= start_ts]
                out["entries"] = out["entries"][out["entries"]["Month"] >= start_ts]
                stress[name] = out
        except Exception as exc:                       # stress test is optional; never block the backtest
            stress, stress_note = None, f"Stress test unavailable: {exc}"
    else:
        stress_note = "Stress test needs Yahoo Finance data (daily highs)."
    bt = _trim_backtest(bt_full, c["start"])
    ls = engine.live_signal(prices, params)
    bt_nr = _trim_backtest(engine.backtest(prices, engine.StrategyParams(**{**params.as_dict(), "use_regime": False})),
                           c["start"])
    if bt["result"].empty:
        raise ValueError("No monthly decisions fall inside this period. Choose a later start date or a longer period.")
    return {"prices": prices, "note": note, "params": params, "bt": bt, "bt_nr": bt_nr, "ls": ls,
            "stress": stress, "stress_note": stress_note}


def _trim_backtest(bt: dict, start: dt.date) -> dict:
    """Keep only monthly results from the start date onwards (warm-up months are used for signals only)."""
    t0 = pd.Timestamp(start)
    for key in ("result", "weights", "asset_returns", "benchmarks"):
        bt[key] = bt[key].loc[bt[key].index >= t0]
    return bt


def _settings_key(c: dict) -> str:
    keys = ["source", "start", "end", "universe", "w3", "w6", "w12", "min12", "top_n", "use_regime",
            "regime_ticker", "ema", "cost", "slippage", "hold_rank", "trail_on", "trail_pct",
            "month_on", "month_pct"]
    return json.dumps({k: (str(c[k]) if isinstance(c[k], (dt.date,)) else c[k]) for k in keys}, sort_keys=True, default=str)


@st.cache_data(ttl=3600, show_spinner="Running strategy…")
def _run_cached(settings_json: str, csv_bytes: bytes | None) -> dict:
    c = json.loads(settings_json)
    c["start"] = dt.date.fromisoformat(c["start"])
    c["end"] = dt.date.fromisoformat(c["end"])
    c["csv_bytes"] = csv_bytes
    return run_strategy(c)


def run_cached(c: dict) -> dict:
    """Same as run_strategy, but cached so switching tabs does not recompute."""
    payload = _settings_key(c)
    return _run_cached(payload, c.get("csv_bytes"))
