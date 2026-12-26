"""Sector rotation page: the Zerodha Varsity sector momentum strategy, backtested on its own.

It has its own settings (kept apart from your ETF strategy), so nothing on the other pages changes.
"""
import datetime as dt

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import analytics as an
import sector_rotation as sr
from ui_state import _download, cfg, run_cached
from ui_theme import header, kpi, num, pct

DEFAULT_SR = {
    "start": dt.date(2018, 1, 1), "end": dt.date.today(), "basis": "Sector indices",
    "sectors": list(sr.SECTORS), "lookback": 1, "rebalance": "Monthly", "offset": 0, "top_k": 1,
    "use_gold": True, "neg_cash": False, "exec": "Next trading day close",
    "cost": 10.0, "slip": 0.25, "tax_on": True, "stcg_eq": 20.0, "stcg_gold": 30.0, "compare": True,
}
REBAL = {"Monthly": 1, "Every 2 months": 2, "Quarterly": 3}
OFFSETS = {0: "Mar / Jun / Sep / Dec", 1: "Jan / Apr / Jul / Oct", 2: "Feb / May / Aug / Nov"}


def _scfg() -> dict:
    if "sr_cfg" not in st.session_state:
        st.session_state["sr_cfg"] = dict(DEFAULT_SR)
    return st.session_state["sr_cfg"]


def _params(s: dict) -> sr.SectorParams:
    return sr.SectorParams(
        sectors=list(s["sectors"]), lookback_months=int(s["lookback"]), rebalance_months=REBAL[s["rebalance"]],
        rebalance_offset=int(s["offset"]), use_gold=bool(s["use_gold"]), top_k=int(s["top_k"]),
        neg_to_cash=bool(s["neg_cash"]), exec_lag=1 if s["exec"].startswith("Next") else 0,
        cost_bps=float(s["cost"]), slippage_pct=float(s["slip"]), tax_on=bool(s["tax_on"]),
        stcg_equity=float(s["stcg_eq"]) / 100, stcg_gold=float(s["stcg_gold"]) / 100)


def _load(s: dict) -> pd.DataFrame:
    """Daily closes from Yahoo: the six sectors (index or ETF), GOLDBEES, LIQUIDBEES and Nifty 50."""
    use_etf = s["basis"] == "Sector ETFs"
    mapping = {k: (f"{v[2]}.NS" if use_etf else v[1]) for k, v in sr.SECTORS.items()}
    mapping.update(sr.EXTRA_YAHOO)
    if use_etf:
        mapping[sr.NIFTY] = "NIFTYBEES.NS"
    start = (pd.Timestamp(s["start"]) - pd.DateOffset(months=int(s["lookback"]) + 14)).date()
    px = _download(tuple(sorted(mapping.items())), start.isoformat(), s["end"].isoformat())
    if px.empty or px[[c for c in sr.SECTORS if c in px.columns]].dropna(how="all").empty:
        raise ValueError("Yahoo Finance returned no sector prices. Try again in a minute, or widen the dates.")
    return px


def _equity(strategy: pd.Series, others: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    eq = (1 + strategy).cumprod() * 100
    fig.add_trace(go.Scatter(x=eq.index, y=eq, name="Sector rotation (net)",
                             line=dict(color=an.PALETTE["strategy"], width=3)))
    colours = [an.PALETTE["bench1"], an.PALETTE["bench2"], "#8a5a9e", an.PALETTE["cash"]]
    for c, col in zip(others.columns, colours):
        ser = others[c].dropna()
        if ser.empty:
            continue
        be = (1 + ser).cumprod() * 100
        fig.add_trace(go.Scatter(x=be.index, y=be, name=c, line=dict(color=col, width=1.8, dash="dot")))
    return an._layout(fig, "Growth of 100")


def _settings_form(s: dict) -> None:
    today = dt.date.today()
    with st.form("sr_form", border=True):
        a, b, c = st.columns([1, 1, 1.2])
        start = a.date_input("Start date", s["start"], min_value=dt.date(2008, 1, 1), max_value=today)
        end = b.date_input("End date", s["end"], min_value=dt.date(2008, 1, 1), max_value=today)
        basis = c.radio("Prices used", ["Sector indices", "Sector ETFs"], index=0 if s["basis"] == "Sector indices" else 1,
                        horizontal=True,
                        help="Indices have the longest history (from about 2011). ETFs are what you would actually buy "
                             "(AUTOBEES, BANKBEES, FMCGIETF, ITBEES, METALIETF, PHARMABEES), but FMCG and Metal ETFs "
                             "only started trading recently, so early months use fewer sectors.")
        d, e, f, g = st.columns(4)
        lookback = d.selectbox("Ranking return", [1, 2, 3, 6, 12], index=[1, 2, 3, 6, 12].index(int(s["lookback"])),
                               format_func=lambda m: f"{m}-month return", help="Video: 1-month return.")
        rebalance = e.selectbox("Rebalance", list(REBAL), index=list(REBAL).index(s["rebalance"]),
                                help="Video: monthly. Quarterly cut its return sharply in the video.")
        offset = f.selectbox("Quarterly months", list(OFFSETS), index=int(s["offset"]),
                             format_func=lambda o: OFFSETS[o],
                             help="Which month-ends a quarterly or 2-monthly rebalance uses. Ignored when monthly.")
        top_k = g.selectbox("Sectors held", [1, 2, 3], index=int(s["top_k"]) - 1, help="Video: 1 (the best sector).")
        sectors = st.multiselect("Sectors", list(sr.SECTORS), default=s["sectors"],
                                 format_func=lambda k: sr.SECTORS[k][0])
        h, i, j = st.columns(3)
        use_gold = h.toggle("Gold competes (100% gold when it beats every sector)", s["use_gold"])
        neg_cash = i.toggle("Cash if the winner fell (not in the video)", s["neg_cash"])
        execution = j.radio("Trade at", ["Next trading day close", "Month-end close"],
                            index=0 if s["exec"].startswith("Next") else 1, horizontal=True,
                            help="Video: first trading day of the month.")
        k, l, m, n, o = st.columns([1, 1, 1.1, 1, 1])
        cost = k.number_input("Cost per trade (bps)", 0.0, 200.0, float(s["cost"]), 5.0,
                              help="Brokerage, STT and charges, on each buy and each sell.")
        slip = l.number_input("Slippage per trade (%)", 0.0, 2.0, float(s["slip"]), 0.05,
                              help="Price you lose to the bid-ask spread. Thin ETFs (FMCGIETF, METALIETF) cost more.")
        tax_on = m.toggle("Deduct short-term tax", s["tax_on"],
                          help="Every holding lasts under a year, so all gains are short-term. "
                               "Charged once a year at the March month-end, after offsetting losses.")
        stcg_eq = n.number_input("Equity tax (%)", 0.0, 40.0, float(s["stcg_eq"]), 1.0)
        stcg_gold = o.number_input("Gold tax (%)", 0.0, 40.0, float(s["stcg_gold"]), 1.0,
                                   help="Gold ETF gains held under 12 months are taxed at your income slab.")
        compare = st.checkbox("Compare with my ETF strategy (uses its current Strategy settings)", s["compare"])
        if st.form_submit_button("Run backtest", type="primary"):
            s.update(start=start, end=end, basis=basis, lookback=lookback, rebalance=rebalance, offset=offset,
                     top_k=top_k, sectors=sectors or list(sr.SECTORS), use_gold=use_gold, neg_cash=neg_cash,
                     exec=execution, cost=cost, slip=slip, tax_on=tax_on, stcg_eq=stcg_eq, stcg_gold=stcg_gold,
                     compare=compare)


def _rules_tab() -> None:
    st.markdown("""
**Where this comes from.** Zerodha Varsity's video of 25-Dec-2026, a demo of backtesting with ChatGPT and Kite.

**The rules as shown**
1. Universe: Nifty Auto, Bank, FMCG, IT, Metal and Pharma. The final version adds Gold (GOLDBEES).
2. On the first trading day of each month, rank by the previous month's return.
3. Buy the best one. If gold beat every sector, put 100% in gold.
4. Hold for one month, then repeat. No stop loss and no market filter.

**What this page does differently from the video**
- The video bought the **top 2 stocks** inside the winning sector. This page buys the **sector itself** (index or ETF),
  because your app is ETF-based and because the video's stock picks used today's index members for past years,
  which inflates the result (survivorship bias).
- Costs, slippage and short-term tax are switched on by default. The video showed none of them.

**Caveats to keep in mind**
- Index prices exclude dividends (about 1 to 1.5% a year). Nifty 50 here is the price index too, so the comparison is fair.
- One sector at a time means no diversification: a bad month hits the whole portfolio.
- The Sensitivity tab shows how much the result depends on small choices. A rule that only works on one
  calendar is luck, not an edge.
- Research only. The app never places trades.
""")


def render():
    s = _scfg()
    header("Workspace / Sector rotation", "Sector rotation",
           "The Varsity sector momentum strategy: best sector by last month's return, gold competes. "
           "Separate from your ETF strategy; its settings are not changed.")
    _settings_form(s)
    if s["start"] >= s["end"]:
        st.error("End date must be after start date.")
        return
    p = _params(s)
    try:
        with st.spinner("Downloading prices and running…"):
            px = _load(s)
            bt = sr.backtest(px, p)
    except Exception as exc:
        st.error(str(exc))
        return
    res = bt["result"]
    res = res[res.index >= pd.Timestamp(s["start"])]
    if len(res) < 3:
        st.warning("Too few months in this period. Choose an earlier start date.")
        return
    net, bench = res["net"], bt["benchmarks"].reindex(res.index)
    gross = (1 + res["net"]) / (1 - res["cost"]) / (1 - res["tax"]) - 1
    years = len(res) / 12
    nifty = bench["Nifty 50"] if "Nifty 50" in bench else None
    m = an.compute_metrics(net, 0.065, nifty)
    mg = an.compute_metrics(gross, 0.065)
    mn = an.compute_metrics(nifty, 0.065) if nifty is not None and nifty.notna().sum() > 2 else {}

    avail = [k for k in s["sectors"] if k in px.columns and px[k].notna().any()]
    first = {k: px[k].first_valid_index() for k in avail}
    late = {k: d for k, d in first.items() if d is not None and d > pd.Timestamp(s["start"])}
    st.markdown(f"<div class='card' style='padding:10px 16px'><b>Results</b> {res.index.min():%b %Y} → "
                f"{res.index.max():%b %Y} · {len(res)} months · prices: {s['basis'].lower()} · "
                f"data to {px.index.max():%d %b %Y}</div>", unsafe_allow_html=True)
    if late:
        st.info("Started later than your start date, so earlier months rank fewer sectors: "
                + ", ".join(f"{k} ({d:%b %Y})" for k, d in late.items()))
    missing = [k for k in s["sectors"] if k not in avail]
    if missing:
        st.warning("No Yahoo data for: " + ", ".join(missing) + ". They are left out.")

    k = st.columns(4)
    with k[0]: kpi("CAGR (after costs & tax)" if p.tax_on else "CAGR (after costs)", pct(m.get("CAGR")),
                   f"Before costs and tax {pct(mg.get('CAGR'))}", "pos" if m.get("CAGR", 0) > 0 else "neg")
    with k[1]: kpi("Max drawdown", pct(m.get("Max drawdown")), "Peak-to-trough, month-end",
                   "pos" if m.get("Max drawdown", -1) >= -0.15 else "neg")
    with k[2]: kpi("Nifty 50 CAGR", pct(mn.get("CAGR")), f"Max drawdown {pct(mn.get('Max drawdown'))}")
    with k[3]: kpi("Sharpe", num(m.get("Sharpe")), "rf 6.5%")
    k2 = st.columns(4)
    with k2[0]: kpi("Costs per year", pct(res["cost"].sum() / years), f"{res['turnover'].sum() / years:.0f}× turnover a year")
    with k2[1]: kpi("Tax per year", pct(res["tax"].sum() / years) if p.tax_on else "off", "Short-term gains tax")
    with k2[2]: kpi("Months in gold", f"{(res['holding'] == sr.GOLD).sum()}", f"of {len(res)}")
    with k2[3]: kpi("Hit rate", pct(m.get("Hit rate (months > 0)"), 0), "Months with a gain")

    t_perf, t_sens, t_now, t_log, t_rules = st.tabs(
        ["Performance", "Sensitivity", "This month's pick", "Monthly log", "Rules & caveats"])

    with t_perf:
        others = bench.copy()
        if s["compare"]:
            try:
                R = run_cached(cfg())
                mine = R["bt"]["result"]["net"]
                others["My ETF strategy"] = mine.reindex(res.index)
                cover = mine.index.intersection(res.index)
                if len(cover) < len(res):
                    st.caption(f"Your ETF strategy covers {len(cover)} of these {len(res)} months "
                               f"(its own period is set in Strategy settings / Backtest).")
            except Exception as exc:
                st.caption(f"Your ETF strategy could not be run for comparison: {exc}")
        st.plotly_chart(_equity(net, others), width="stretch")
        st.plotly_chart(an.drawdown_chart(net, bench), width="stretch")
        rows = {"Sector rotation (net)": m, "Sector rotation (before costs & tax)": mg}
        for c in others.columns:
            ser = others[c].dropna()
            if len(ser) > 2:
                rows[c + (" (its months only)" if len(ser) < len(res) else "")] = an.compute_metrics(ser, 0.065)
        keys = ["CAGR", "Max drawdown", "Ann. volatility", "Sharpe", "Calmar", "Worst month", "Positive years %"]
        tbl = pd.DataFrame({name: {kk: v.get(kk) for kk in keys} for name, v in rows.items()}).T
        st.dataframe(tbl.style.format({c: "{:.1%}" for c in ["CAGR", "Max drawdown", "Ann. volatility",
                                                             "Worst month", "Positive years %"]}
                                      | {"Sharpe": "{:.2f}", "Calmar": "{:.2f}"}, na_rep="—"), width="stretch")
        yr = pd.DataFrame({"Sector rotation": (1 + net).groupby(net.index.year).prod() - 1})
        for c in others.columns:
            ser = others[c].dropna()
            yr[c] = (1 + ser).groupby(ser.index.year).prod() - 1
        st.markdown("#### Calendar-year returns")
        st.dataframe(yr.style.format("{:.1%}", na_rep="—"), width="stretch")

    with t_sens:
        st.caption("Same costs and tax as above. Each row changes only the rebalance calendar or the ranking return. "
                   "If small changes swing the result a lot, the headline number is fragile.")
        if st.button("Run sensitivity (takes a few seconds)", key="sr_sens"):
            sens = sr.sensitivity(px, p, lambda r: an.compute_metrics(
                r[r.index >= pd.Timestamp(s["start"])], 0.065))
            piv_c = sens.pivot(index="Rebalance", columns="Lookback", values="CAGR")
            piv_d = sens.pivot(index="Rebalance", columns="Lookback", values="Max drawdown")
            order = [r for r in sens["Rebalance"].unique()]
            a, b = st.columns(2)
            a.markdown("**CAGR**")
            a.dataframe(piv_c.reindex(order).style.format("{:.1%}"),
                        width="stretch")
            b.markdown("**Max drawdown**")
            b.dataframe(piv_d.reindex(order).style.format("{:.1%}"),
                        width="stretch")
            st.caption(f"Spread of CAGR across these {len(sens)} variants: {sens['CAGR'].min():.1%} to "
                       f"{sens['CAGR'].max():.1%}.")

    with t_now:
        try:
            ls = sr.latest_signal(px, p)
            st.markdown(f"**Signal from the {ls['month_end']:%d %b %Y} close:** {ls['reason']}.")
            if not ls["rebalance_now"]:
                st.info("This month is not a rebalance month under your calendar, so the current holding is kept.")
            if ls["partial"]:
                st.caption("The current month is unfinished, so it is not used. The next signal comes after this month's close.")
            st.dataframe(ls["table"].style.format({ls["table"].columns[1]: "{:+.1%}", "Target weight": "{:.0%}"}),
                         width="stretch")
            st.caption("Prices are the last close in the data, not live quotes. The app never places trades.")
        except Exception as exc:
            st.error(f"No signal available: {exc}")

    with t_log:
        log = res[["signal_date", "holding", "reason", "net", "cost", "tax"]].copy()
        log["signal_date"] = pd.to_datetime(log["signal_date"]).dt.strftime("%b %Y")
        log.index = log.index.strftime("%b %Y")
        log.columns = ["Decided at", "Held", "Why", "Return (net)", "Cost", "Tax"]
        st.dataframe(log.iloc[::-1].style.format({"Return (net)": "{:+.2%}", "Cost": "{:.2%}", "Tax": "{:.2%}"}),
                     width="stretch")
        st.download_button("Export monthly log", res.to_csv().encode(), "sector_rotation_log.csv", "text/csv")

    with t_rules:
        _rules_tab()
