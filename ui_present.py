"""Present holdings page: target portfolio, entry prices, P&L since entry, rankings and order sheet."""
import datetime as dt

import numpy as np
import pandas as pd
import streamlit as st

import engine
from config import CASH_SYMBOL, UNIVERSE
from ui_state import cfg, load_prices, params_from
from ui_theme import header, kpi, pct


def _entry_price(monthly: pd.DataFrame, entry_month: pd.Timestamp, sym: str) -> float:
    """Entry price = close of the decision month (the month before the first month held)."""
    idx = monthly.index.get_loc(entry_month) if entry_month in monthly.index else None
    if idx is None or idx == 0:
        return np.nan
    return float(monthly[sym].iloc[idx - 1])


def _compute(c: dict, first_month: dt.date) -> dict:
    prices, note = load_prices(c)
    params = params_from(c)
    ls = engine.live_signal(prices, params)                       # the target for the coming month
    first = pd.Timestamp(first_month)
    sub = prices.loc[prices.index >= first - pd.DateOffset(months=14)]
    bt = engine.backtest(sub, params)
    monthly, _ = engine.completed_month_end(sub)
    trades = engine.trade_log(bt["weights"], bt["asset_returns"], CASH_SYMBOL)
    last_held = bt["weights"].iloc[-1] if len(bt["weights"]) else pd.Series(dtype=float)
    last_held_syms = set(last_held[last_held > 0].index) - {CASH_SYMBOL}
    rows = []
    target = ls["weights"]
    for sym, w in target.items():
        if sym == CASH_SYMBOL or w <= 0:
            continue
        ongoing = trades[(trades["ETF"] == sym) & (trades["Exit (month)"] == bt["weights"].index[-1])] if not trades.empty else pd.DataFrame()
        if sym in last_held_syms and not ongoing.empty:
            entry_month = pd.Timestamp(ongoing["Entry (month)"].iloc[0])
        else:
            entry_month = pd.Timestamp(ls["month_end_used"]) + pd.offsets.MonthEnd(1)  # new buy at next rebalance
        entry_px = _entry_price(monthly, entry_month, sym) if entry_month in monthly.index else float(monthly[sym].iloc[-1])
        latest = float(prices[sym].ffill().iloc[-1]) if sym in prices.columns else np.nan
        is_new = entry_month not in monthly.index
        rows.append({"ETF": sym, "Exposure": next((u[2] for u in UNIVERSE if u[0] == sym), ""),
                     "Weight": float(w), "Entry month": "Next rebalance" if is_new else entry_month.strftime("%b-%Y"),
                     "Entry price": entry_px, "Latest price": latest,
                     "Return since entry": latest / entry_px - 1 if entry_px and entry_px == entry_px else np.nan})
    holdings = pd.DataFrame(rows)
    parked = float(target.get(CASH_SYMBOL, 0.0))
    return {"ls": ls, "params": params, "holdings": holdings, "parked": parked, "note": note,
            "first_month": first, "prices": prices}


def _score_shade(col: pd.Series) -> list[str]:
    """Light-to-green shading for the Score column. Pure pandas, so no matplotlib is needed."""
    vals = pd.to_numeric(col, errors="coerce")
    lo, hi = vals.min(), vals.max()
    out = []
    for v in vals:
        if pd.isna(v) or not np.isfinite(hi - lo) or hi == lo:
            out.append("")
        else:
            t = (v - lo) / (hi - lo)
            out.append(f"background-color: rgba(31,122,77,{0.08 + 0.32 * t:.2f})")
    return out


def render():
    c = cfg()
    ls_preview = None
    try:
        prices_preview, _ = load_prices(c)
        ls_preview = engine.live_signal(prices_preview, params_from(c))
        signal_txt = f"{ls_preview['month_end_used']:%b %Y}"
        sub_txt = "Last completed monthly bar"
    except Exception:
        signal_txt, sub_txt = "—", "Load data in Strategy settings"
    right = (f'<div class="signal"><div class="k">Signal month</div>'
             f'<div class="v">{signal_txt}</div><div class="k">{sub_txt}</div></div>')
    header("Workspace / Present holdings", "Present holdings",
           "Review the portfolio the rules point to now, entry prices, P&L since entry, and pending orders.", right)

    f1, f2, f3 = st.columns([1.2, 1, 0.6])
    default_first = max(c["start"], (c["end"] - dt.timedelta(days=365 * 2)))
    first_month = f1.date_input("First month held", value=default_first, min_value=c["start"], max_value=c["end"],
                                help="The strategy is replayed from this month to compute entry dates and P&L.")
    f2.markdown(f"<div class='muted' style='padding-top:30px'>Universe: {len(c['universe'])} tradable ETFs · "
                f"top {c['top_n']} equal weight · parking in LiquidBEES</div>", unsafe_allow_html=True)
    f3.button("Show holdings", type="primary", width="stretch")  # recomputes on every change

    if c["start"] >= c["end"]:
        st.error("Fix the period in Strategy settings first.")
        return
    try:
        R = _compute(c, first_month)
    except Exception as exc:
        st.error(f"Could not compute holdings: {exc}")
        return
    if R["note"]:
        st.info(R["note"])
    ls, h, parked = R["ls"], R["holdings"], R["parked"]

    if c.get("rebalance") == "semiannual" and not ls.get("rebalance_due", True):
        st.info("Semi-annual rebalance: positions are held until the June or December close. "
                "No trades are due this month.")
    if ls["partial_month"]:
        st.info("This month is still open. Holdings use the last completed month-end close, "
                "so the next rebalance decision is taken at this month's close.")

    regime_cls = "badge-on" if ls["regime_on"] else "badge-off"
    regime_txt = "REGIME ON · invested" if ls["regime_on"] else "REGIME OFF · all in LiquidBEES"
    st.markdown(f'<div class="card"><span class="badge {regime_cls}">{regime_txt}</span> &nbsp; '
                f'<span class="muted">Nifty 500 {ls["index_close"]:,.0f} vs EMA{R["params"].ema_span} '
                f'{ls["index_ema"]:,.0f} · data to {ls["as_of"]:%d %b %Y} · holding since '
                f'{R["first_month"]:%b %Y}</span></div>', unsafe_allow_html=True)

    invested = 1 - parked
    wr = float((h["Weight"] * h["Return since entry"]).sum() / h["Weight"].sum()) if len(h) else np.nan
    k = st.columns(5)
    with k[0]: kpi("Positions", f"{len(h)}", f"of top {R['params'].top_n} slots")
    with k[1]: kpi("Invested", pct(invested, 0), "share in ETFs")
    with k[2]: kpi("Parked in LiquidBEES", pct(parked, 0), "unfilled or regime off")
    with k[3]: kpi("Capital", f"₹{c['capital']:,.0f}", "for order sizing")
    with k[4]: kpi("Return since entry", pct(wr), "weighted, price only", "pos" if wr and wr > 0 else "neg")

    st.markdown("#### Target portfolio")
    if h.empty:
        st.info("No ETF qualifies right now. The whole portfolio is parked in LiquidBEES.")
    else:
        h["Qty (at capital)"] = [int(np.floor(c["capital"] * w / p)) if p and p == p else 0
                                 for w, p in zip(h["Weight"], h["Latest price"])]
        h["Value (₹)"] = h["Qty (at capital)"] * h["Latest price"]
        h["P&L since entry (₹)"] = h["Qty (at capital)"] * (h["Latest price"] - h["Entry price"])
        st.dataframe(h.style.format({"Weight": "{:.1%}", "Entry price": "{:,.2f}", "Latest price": "{:,.2f}",
                                     "Return since entry": "{:+.1%}", "Value (₹)": "₹{:,.0f}",
                                     "P&L since entry (₹)": "₹{:+,.0f}", "Qty (at capital)": "{:,}"})
                     .map(lambda v: "color:#1f7a4d;font-weight:600" if isinstance(v, (int, float)) and v > 0 else
                          ("color:#b42318;font-weight:600" if isinstance(v, (int, float)) and v < 0 else ""),
                          subset=["Return since entry", "P&L since entry (₹)"]),
                     width="stretch", hide_index=True)
        st.caption("Entry price = close of the month before the first month held. Return excludes costs, "
                   "dividends and taxes. Quantities are rounded down to whole units.")

    st.markdown("#### Momentum ranking")
    tbl = ls["table"].copy()
    tbl["Eligible"] = tbl["Eligible"].map({True: "✅", False: "—"})
    tbl.index.name = "ETF"
    st.dataframe(tbl.style.format({"R3M": "{:.1%}", "R6M": "{:.1%}", "R12M": "{:.1%}", "Score": "{:.3f}",
                                   "Target weight": "{:.1%}"}).apply(_score_shade, subset=["Score"]),
                 width="stretch", height=420)

    st.markdown("#### Pending orders (manual execution)")
    st.caption("Enter the quantities you already hold. The app never places trades; orders are for your broker.")
    seed = pd.DataFrame({"Symbol": list(ls["weights"].index), "Current qty": 0})
    cur = st.data_editor(seed, hide_index=True, width="stretch", key="holdings_editor",
                         column_config={"Current qty": st.column_config.NumberColumn(min_value=0, step=1)})
    cur_qty = dict(zip(cur["Symbol"], cur["Current qty"].astype(int)))
    orders = engine.rebalance_orders(ls["weights"], float(c["capital"]), ls["latest_prices"], cur_qty)
    if not orders.empty:
        st.dataframe(orders.style.format({"Target weight": "{:.1%}", "Price": "{:,.2f}", "Est. value (Rs)": "₹{:,.0f}"}),
                     width="stretch", hide_index=True)
        st.download_button("Download order sheet (CSV)", orders.to_csv(index=False).encode(), "order_sheet.csv", "text/csv")
    st.caption("Prices are the latest close in the loaded data, not live quotes. Re-check before ordering.")
