"""Strategy settings page: data period, universe, momentum weights, regime, costs, capital."""
import datetime as dt

import pandas as pd
import streamlit as st

import engine
from config import UNIVERSE
from ui_state import DEFAULT_CFG, cfg, load_prices
from ui_theme import header


def render():
    c = cfg()
    header("Configuration / Strategy settings", "Strategy settings",
           "Every page reads these settings. Changes apply immediately.")

    left, right = st.columns([1.1, 1])
    with left:
        st.markdown("#### Data & period")
        c["source"] = st.radio("Price data", ["Yahoo Finance (live)", "Upload CSV", "Synthetic demo"],
                               index=["Yahoo Finance (live)", "Upload CSV", "Synthetic demo"].index(c["source"]),
                               horizontal=True)
        if c["source"] == "Upload CSV":
            up = st.file_uploader("Wide CSV: Date + one column per symbol (closes)", type=["csv"])
            if up is not None:
                c["csv_bytes"] = up.getvalue()
        st.caption("The backtest period is chosen on the Backtest page. Signals use 14 months of extra history "
                   "before the start date.")

        st.markdown("#### Momentum score")
        w1, w2, w3 = st.columns(3)
        c["w3"] = w1.number_input("3M weight %", 0, 100, int(c["w3"]), 5)
        c["w6"] = w2.number_input("6M weight %", 0, 100, int(c["w6"]), 5)
        c["w12"] = w3.number_input("12M weight %", 0, 100, int(c["w12"]), 5)
        total = c["w3"] + c["w6"] + c["w12"]
        if total == 0:
            st.error("At least one weight must be above 0.")
        else:
            st.caption(f"Entered total {total}%. Weights are normalised to 100%: "
                       f"3M {c['w3']/total:.0%} · 6M {c['w6']/total:.0%} · 12M {c['w12']/total:.0%}.")
        g1, g2 = st.columns(2)
        c["min12"] = g1.number_input("Minimum 12M return to qualify (%)", -50.0, 100.0, float(c["min12"]), 1.0,
                                     help="An ETF needs a 12-month return above this to be eligible. Default 5%.")
        c["top_n"] = g2.slider("Positions (equal weight, 1/N each)", 1, 5, int(c["top_n"]))
        c["hold_rank"] = st.slider("Sell when rank falls below (hold band)", int(c["top_n"]), 15, int(c["hold_rank"]),
                                   help="A holding stays while it ranks inside this number. New buys still come "
                                        "from the top N.")
        st.caption("Equal-weight reset to 1/N each at the June and December month-ends. Between resets, weights "
                   "drift with price.")

        st.markdown("#### Stop-losses (checked daily, in between month-ends)")
        s1, s2 = st.columns(2)
        c["trail_on"] = s1.toggle("Trailing stop from peak close", value=bool(c["trail_on"]))
        c["trail_pct"] = s1.number_input("Fall from peak close (%)", 1.0, 90.0, float(c["trail_pct"]), 1.0,
                                         disabled=not c["trail_on"])
        c["month_on"] = s2.toggle("Stop on fall within a month", value=bool(c["month_on"]))
        c["month_pct"] = s2.number_input("Fall within the month (%)", 1.0, 90.0, float(c["month_pct"]), 1.0,
                                         disabled=not c["month_on"])
        st.caption("A stopped position is sold at that day's close. Proceeds go to LiquidBEES until the next "
                   "month-end decision.")

    with right:
        st.markdown("#### Universe")
        all_syms = [u[0] for u in UNIVERSE]
        c["universe"] = st.multiselect("Tradable ETFs", all_syms, default=[s for s in c["universe"] if s in all_syms])
        uni = pd.DataFrame(UNIVERSE, columns=["ETF", "Yahoo", "Exposure", "Category", "Avg value ₹Cr/day", "Note"])
        st.dataframe(uni[["ETF", "Exposure", "Category", "Avg value ₹Cr/day", "Note"]].style.format(
            {"Avg value ₹Cr/day": "{:,.1f}"}), width="stretch", height=300, hide_index=True)

        st.markdown("#### Regime filter")
        c["use_regime"] = st.toggle("Nifty 500 vs EMA regime filter (ON = market gate)", value=bool(c["use_regime"]))
        e1, e2 = st.columns(2)
        c["ema"] = e1.number_input("EMA span (months)", 2, 24, int(c["ema"]), 1)
        c["regime_ticker"] = e2.text_input("Nifty 500 Yahoo ticker", value=c["regime_ticker"])

        st.markdown("#### Costs, risk & capital")
        k1, k2 = st.columns(2)
        c["cost"] = k1.number_input("Cost per unit turnover (bps)", 0.0, 100.0, float(c["cost"]), 1.0)
        c["slippage"] = k1.number_input("Slippage per unit turnover (%)", 0.0, 5.0, float(c.get("slippage", 0.5)), 0.1,
                                        help="Extra cost on every buy and sell, on top of the bps cost. 0.5 = 0.5%.")
        c["rf"] = k2.number_input("Risk-free rate (annual %)", 0.0, 15.0, float(c["rf"]), 0.25)
        c["capital"] = st.number_input("Capital for order sizing (₹)", 10_000, 100_000_000, int(c["capital"]), 10_000)
        c["log_scale"] = st.toggle("Log scale on equity curve", value=bool(c["log_scale"]))

    st.markdown("#### Data check (for the current backtest period)")
    try:
        prices, note = load_prices(c)
        if note:
            st.info(note)
        rows = []
        for col in prices.columns:
            s = prices[col].dropna()
            months = 0 if s.empty else (s.index.max() - s.index.min()).days / 30.44
            rows.append({"Symbol": col, "First": None if s.empty else s.index.min().date(),
                         "Last": None if s.empty else s.index.max().date(), "Months": round(months, 1),
                         "Status": "No data" if s.empty else ("Short (<13M)" if months < 13 else "OK")})
        st.dataframe(pd.DataFrame(rows), width="stretch", height=260, hide_index=True)
    except Exception as exc:  # shown to the user, never crashes the page
        st.error(f"Could not load prices: {exc}")

    if st.button("Reset to defaults", type="secondary"):
        st.session_state["cfg"] = dict(DEFAULT_CFG)
        st.rerun()
