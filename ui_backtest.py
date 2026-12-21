"""Backtest page: performance, yearly vs Nifty 50, ETF contribution, trades, risk analytics, log."""
import datetime as dt

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import analytics as an
import engine
from config import CASH_SYMBOL, REGIME_INDEX, UNIVERSE
from ui_state import cfg, run_cached, effective
from ui_theme import header, kpi, num, pct


def _selected_month(ev, bt):
    """Month-end index of the clicked grid cell; the latest held month when nothing is clicked."""
    try:
        pts = ev["selection"]["points"]
    except Exception:
        pts = []
    if not pts:
        return bt["weights"].index.max()
    x, y = pts[-1].get("x"), pts[-1].get("y")
    if x not in an.MONTH_LABELS:            # YEAR or NIFTY 50 cell: keep the latest month
        return bt["weights"].index.max()
    year, month = int(str(y).rstrip("*")), an.MONTH_LABELS.index(x) + 1
    for ts in bt["weights"].index:
        if ts.year == year and ts.month == month:
            return ts
    return None


def _held_panel(bt, month, c):
    """What the portfolio held during one month: weights set at the prior close, and each ETF's return that month."""
    if month is None:
        st.info("No holdings for that month: it is before the results start or outside the data.")
        return
    w = bt["weights"].loc[month]
    ar = bt["asset_returns"].loc[month]
    rr = bt["result"].loc[month]
    signal = pd.Timestamp(rr["signal_date"])
    cat = {u[0]: u[3] for u in UNIVERSE}
    held = w.drop(CASH_SYMBOL, errors="ignore")
    held = held[held > 1e-9].sort_values(ascending=False)
    cash_w = float(w.get(CASH_SYMBOL, 0.0))
    st.markdown(f"#### Held through {month:%b-%y}")
    st.caption(f"Positions were set at the {signal:%b-%y} close. Return = each ETF's return during {month:%b-%y}.")
    st.markdown(f"**{len(held)} of {c['top_n']} slots** · {cash_w:.1%} in LiquidBEES · "
                f"strategy return {float(rr['net']):+.2%}")
    if held.empty:
        st.info(f"100% LiquidBEES in {month:%b-%y}: regime was OFF or no ETF qualified.")
        return
    df = pd.DataFrame({
        "ETF": held.index,
        "Category": [cat.get(s, "") for s in held.index],
        "Weight": held.values,
        "Return in month": [float(ar.get(s, np.nan)) for s in held.index],
    })
    st.dataframe(df, hide_index=True, width="stretch",
                 column_config={
                     "Weight": st.column_config.ProgressColumn("Weight", format="percent", min_value=0, max_value=1),
                     "Return in month": st.column_config.NumberColumn("Return in month", format="percent"),
                 })


def render():
    c = cfg()
    header("Workspace / Backtest", "Backtest",
           "Choose a period, then run the rules over it. Benchmarks: Nifty 50 (NIFTYBEES) and Nasdaq-100 (MON100).")

    today = dt.date.today()

    def _preset(years: int | None, since: dt.date | None = None):
        def cb():
            end = today
            start = since if since else end.replace(year=end.year - years)
            c["start"], c["end"] = start, end
            st.session_state["bt_start"], st.session_state["bt_end"] = start, end
        return cb

    st.markdown("<div class='muted' style='margin:4px 0 6px'>Quick range</div>", unsafe_allow_html=True)
    pcols = st.columns(6)
    pcols[0].button("1 year", on_click=_preset(1), width="stretch")
    pcols[1].button("3 years", on_click=_preset(3), width="stretch")
    pcols[2].button("5 years", on_click=_preset(5), width="stretch")
    pcols[3].button("Since 2020", on_click=_preset(0, dt.date(2020, 1, 1)), width="stretch")
    pcols[4].button("Since 2015", on_click=_preset(0, dt.date(2015, 1, 1)), width="stretch")
    pcols[5].button("Max (2010)", on_click=_preset(0, dt.date(2010, 1, 1)), width="stretch")

    with st.form("bt_period", border=True):
        f1, f2, f3 = st.columns([1, 1, 0.6])
        if "bt_start" not in st.session_state:
            st.session_state["bt_start"] = c["start"]
            st.session_state["bt_end"] = c["end"]
        new_start = f1.date_input("Start date", key="bt_start", min_value=dt.date(2010, 1, 1), max_value=today)
        new_end = f2.date_input("End date", key="bt_end", min_value=dt.date(2010, 1, 1), max_value=today)
        f3.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        submitted = f3.form_submit_button("Run backtest", type="primary", width="stretch")
        if submitted:
            c["start"], c["end"] = new_start, new_end

    st.caption("Reminder: after you change a date, press **Run backtest**. The charts and tables below only change "
               "when you run it. Check the Showing line matches the period you want.")
    if c["start"] >= c["end"]:
        st.error("End date must be after start date.")
        return
    if (c["end"] - c["start"]).days < 28:
        st.warning("Choose a period of at least one month.")
        return

    try:
        with st.spinner("Running backtest…"):
            R = run_cached(c)
    except Exception as exc:
        st.error(str(exc))
        st.info("Fix the issue in Strategy settings. The backtest page will then fill in.")
        return
    if R["note"]:
        st.info(R["note"])

    bt, bt_nr, prices = R["bt"], R["bt_nr"], R["prices"]
    res, net, bench = bt["result"], bt["result"]["net"], bt["benchmarks"]
    gross = res["gross"]
    rf = c["rf"] / 100
    nifty_s = bench.iloc[:, 0]
    m = an.compute_metrics(net, rf, nifty_s)
    nifty = an.compute_metrics(nifty_s, rf)
    first_dec, last_dec = res.index.min(), res.index.max()

    st.markdown(f"<div class='card' style='padding:10px 16px'><b>Requested</b> {c['start']:%d %b %Y} → "
                f"{c['end']:%d %b %Y} &nbsp;·&nbsp; <b>Results</b> {first_dec:%b %Y} → {last_dec:%b %Y} "
                f"&nbsp;·&nbsp; {len(res)} monthly decisions &nbsp;·&nbsp; "
                f"data to {prices.index.max():%d %b %Y}</div>", unsafe_allow_html=True)
    if c["use_regime"] and (first_dec - pd.Timestamp(c["start"])).days > 45:
        _e = effective(c)
        reg_name = _e["regime_symbol"] if _e["regime_mode"] == "sma_day" else REGIME_INDEX["name"]
        reg_first = prices[reg_name].first_valid_index() if reg_name in prices.columns else None
        reg_txt = f"{reg_first:%b %Y}" if reg_first is not None else "an unknown date"
        st.warning(f"Results begin {first_dec:%b %Y}, not {c['start']:%b %Y}. The Nifty 500 regime series has no "
                   f"data before {reg_txt}, so earlier months are "
                   "skipped. Starting earlier will not change the results until that series has earlier history.")

    trades_all = engine.trade_log(bt["weights"], bt["asset_returns"], CASH_SYMBOL)
    n_trades = engine.trade_summary(trades_all).get("Trades", 0)

    hl, hr = st.columns([2.2, 1])
    with hl:
        st.markdown("<div style='font-family:Fraunces,serif;font-size:1.6rem;font-weight:600;margin-top:6px'>"
                    "Performance overview</div>"
                    f"<div class='muted'>Strategy · {c['start']:%b %Y} to {last_dec:%b %Y} · benchmark Nifty 50</div>",
                    unsafe_allow_html=True)
    with hr:
        tg, dl = st.columns([1.3, 1])
        view = tg.segmented_control("View", ["Net", "Gross"], default="Net", key="pv_view",
                                    label_visibility="collapsed") or "Net"
        ser = net if view == "Net" else gross
        dl.download_button("Export", pd.DataFrame({f"{view} return": ser}).to_csv().encode(),
                           "monthly_returns.csv", "text/csv", width="stretch")

    mv = an.compute_metrics(ser, rf, nifty_s)
    k = st.columns(4)
    with k[0]: kpi("Total return", f"{mv['Total return']*100:+.1f}%",
                   "After trading costs" if view == "Net" else "Before trading costs",
                   "pos" if mv["Total return"] > 0 else "neg")
    with k[1]: kpi("CAGR", f"{mv['CAGR']*100:+.1f}%", "Annualized growth", "pos" if mv["CAGR"] > 0 else "neg")
    with k[2]: kpi("Max drawdown", pct(mv["Max drawdown"]), "Peak-to-trough decline",
                   "pos" if mv["Max drawdown"] >= -0.15 else "neg")
    with k[3]: kpi("Trade entries", f"{n_trades}", "Over the selected period")
    k2 = st.columns(4)
    with k2[0]: kpi("Nifty 50 CAGR", pct(nifty["CAGR"]), f"Strategy {(m['CAGR']-nifty['CAGR'])*100:+.1f} pp")
    with k2[1]: kpi("Sharpe (net)", num(m["Sharpe"]), f"rf {c['rf']:.2f}%")
    with k2[2]: kpi("Calmar (net)", num(m["Calmar"]), "CAGR ÷ |max DD|")
    with k2[3]: kpi("Time in LiquidBEES", pct((res["n_holdings"] == 0).mean(), 0),
                    f"{int((~res['regime_on']).sum())} regime-off months")

    t_perf, t_year, t_trades, t_risk, t_log = st.tabs(
        ["Performance", "Yearly & ETFs", "Trades", "Risk analytics", "Rebalance log"])

    with t_perf:
        ck = f"{c['start']}_{c['end']}"
        st.plotly_chart(an.equity_chart(net, bench, res["regime_on"], log=c["log_scale"]),
                        width="stretch", key=f"eq_{ck}")
        a, b = st.columns(2)
        with a: st.plotly_chart(an.drawdown_chart(net, bench), width="stretch", key=f"dd_{ck}")
        with b: st.plotly_chart(an.holdings_chart(bt["weights"]), width="stretch", key=f"hold_{ck}")
        st.markdown("#### Monthly returns (net, after costs)")
        st.caption("Click a month to see the ETFs held in that month. YEAR and NIFTY 50 are calendar-year totals. "
                   "* = part-year.")
        grid_col, held_col = st.columns([1.75, 1])
        fig, _labels, _years = an.monthly_grid(net, nifty_s)
        with grid_col:
            ev = st.plotly_chart(fig, width="stretch", key=f"grid_{ck}",
                                 on_select="rerun", selection_mode="points")
        with held_col:
            _held_panel(bt, _selected_month(ev, bt), c)

        st.markdown("#### Entry stress test: new positions filled on the first trading day")
        st.caption("Baseline fills each new purchase at the prior month-end close. The other two fill it on the first "
                   "trading day of that month: at that day's close, or at its high (the worst fill that day). "
                   "Slippage and bps costs are the same in all three.")
        if R.get("stress") is None:
            st.info(R.get("stress_note") or "Stress test not available for this run.")
        else:
            S = R["stress"]
            series = {"Baseline (prior close)": net,
                      "First-day close": S["close"]["net"],
                      "First-day high (worst)": S["high"]["net"]}
            mets = {name: an.compute_metrics(sr, rf, nifty_s) for name, sr in series.items()}

            def _fmt(metric, v):
                if metric == "Total return":
                    return f"{v*100:+.1f}%"
                if metric in ("CAGR", "Max drawdown"):
                    return pct(v)
                return num(v)

            table_rows = []
            for metric in ["Total return", "CAGR", "Max drawdown", "Sharpe", "Calmar"]:
                table_rows.append({"Metric": metric, **{n: _fmt(metric, mets[n][metric]) for n in series}})
            st.dataframe(pd.DataFrame(table_rows).set_index("Metric"), width="stretch")
            base_cagr = mets["Baseline (prior close)"]["CAGR"]
            st.markdown(f"CAGR change vs baseline: first-day close **{(mets['First-day close']['CAGR']-base_cagr)*100:+.2f} pp**"
                        f" · first-day high **{(mets['First-day high (worst)']['CAGR']-base_cagr)*100:+.2f} pp**")

            pick = st.radio("Show entries for", ["First-day close", "First-day high (worst)"], horizontal=True,
                            key=f"stress_pick_{c['start']}_{c['end']}")
            key = "close" if pick == "First-day close" else "high"
            ent = S[key]["entries"]
            miss = S[key].get("missing", 0)
            st.caption(f"{len(ent)} new purchases re-priced. {miss} purchases had no price for that day and were kept "
                       "at the prior close.")
            if ent.empty:
                st.info("No new purchases in this period.")
            else:
                ent = ent.copy()
                ent["Month"] = ent["Month"].dt.strftime("%b-%Y")
                st.dataframe(ent.style.format({"Weight": "{:.1%}", "Prior close": "{:,.2f}",
                                               "First-day fill": "{:,.2f}", "Entry gap %": "{:+.2%}",
                                               "Impact on portfolio %": "{:+.3%}"}),
                             hide_index=True, width="stretch")

    with t_year:
        yr = engine.yearly_returns(net, bench.iloc[:, 0], "Nifty 50")
        if "Nasdaq-100" in bench.columns:
            mon = (1 + bench["Nasdaq-100"].reindex(net.index).fillna(0.0)).groupby(net.index.year).prod() - 1
            yr["Nasdaq-100 (MON100)"] = mon.values
        full = yr[~yr.index.str.contains("YTD")]
        beat = int((full["Excess (pp)"] > 0).sum())
        st.markdown(f"#### Strategy beat Nifty 50 in **{beat} of {len(full)}** full calendar years")
        fmt = {"Strategy": "{:.1%}", "Nifty 50": "{:.1%}", "Excess (pp)": "{:+.1f}"}
        if "Nasdaq-100 (MON100)" in yr:
            fmt["Nasdaq-100 (MON100)"] = "{:.1%}"
        st.dataframe(yr.style.format(fmt).map(
            lambda v: "color:#1f7a4d;font-weight:600" if v == "Yes" else ("color:#b42318;font-weight:600" if v == "No" else ""),
            subset=["Beat benchmark"]), width="stretch")
        st.plotly_chart(an.yearly_bar(yr, "Nifty 50"), width="stretch")

        st.markdown("#### Which ETFs drove the returns")
        contrib = an.contribution(bt["weights"], bt["asset_returns"])
        st.plotly_chart(an.contribution_bar(contrib), width="stretch")
        st.dataframe(contrib.style.format({"Sum of monthly contributions": "{:.2%}",
                                           "Avg weight when held %": "{:.1f}",
                                           "Contribution / yr (approx)": "{:.2%}"}), width="stretch")
        st.caption("Contribution = sum over months of weight × ETF return. Shows which ETFs drove results; "
                   "it is not an exact compounded P&L.")

    with t_trades:
        trades = engine.trade_log(bt["weights"], bt["asset_returns"], CASH_SYMBOL)
        if trades.empty:
            st.info("No trades in this period.")
        else:
            ts = engine.trade_summary(trades)
            contrib = an.contribution(bt["weights"], bt["asset_returns"])
            r1 = st.columns(4)
            with r1[0]: kpi("Trades taken", f"{ts['Trades']}", f"avg {ts['Avg months held']:.1f} months held")
            with r1[1]: kpi("Winners", pct(ts["Win rate"]), "trades with return > 0",
                            "pos" if ts["Win rate"] >= 0.5 else "neg")
            with r1[2]: kpi("Avg trade return", pct(ts["Avg trade return"]), f"median {pct(ts['Median trade return'])}")
            with r1[3]: kpi("Profit factor", num(ts["Profit factor"]), "sum of wins ÷ sum of losses")
            r2 = st.columns(3)
            with r2[0]: kpi("Avg winner", pct(ts["Avg winner"]))
            with r2[1]: kpi("Avg loser", pct(ts["Avg loser"]))
            with r2[2]: kpi("Best / worst trade", f"{pct(ts['Best trade'], 0)} / {pct(ts['Worst trade'], 0)}")
            st.markdown("#### Per-ETF trade record")
            per = engine.trade_by_etf(trades, contrib["Sum of monthly contributions"])
            st.dataframe(per.style.format({"Win rate": "{:.0%}", "Avg trade return": "{:.2%}", "Best trade": "{:.2%}",
                                           "Worst trade": "{:.2%}", "Avg months held": "{:.1f}",
                                           "Contribution (sum w×r, pp)": "{:+.1f}"}), width="stretch")
            st.plotly_chart(an.trade_hist(trades), width="stretch")
            tl = trades.copy()
            tl["Entry (month)"] = tl["Entry (month)"].dt.strftime("%b-%Y")
            tl["Exit (month)"] = tl["Exit (month)"].dt.strftime("%b-%Y")
            st.markdown("#### Every trade")
            st.dataframe(tl.style.format({"Trade return": "{:.2%}"}), width="stretch", height=340)
            st.download_button("Download trade log (CSV)", trades.to_csv(index=False).encode(), "trades.csv", "text/csv")
        st.caption("Trade = one continuous holding of an ETF. Trade return = compounded ETF return while held, "
                   "before portfolio costs. Win = trade return above 0%.")

    with t_risk:
        table = an.compare_table(net, bench, rf)
        pct_rows = {"CAGR", "Total return", "Ann. volatility", "Max drawdown", "VaR 95% (monthly, hist.)",
                    "CVaR 95% (monthly, hist.)", "Hit rate (months > 0)", "Best month", "Worst month",
                    "Positive years %", "Alpha (ann., Jensen)", "Tracking error"}
        order = ["CAGR", "Total return", "Ann. volatility", "Sharpe", "Sortino", "Max drawdown", "Calmar",
                 "Ulcer index", "Longest underwater (months)", "VaR 95% (monthly, hist.)", "CVaR 95% (monthly, hist.)",
                 "Hit rate (months > 0)", "Best month", "Worst month", "Positive years %", "Beta",
                 "Alpha (ann., Jensen)", "Tracking error", "Information ratio", "Upside capture",
                 "Downside capture", "Correlation", "Skew", "Excess kurtosis"]
        table = table.reindex(order)
        out = table.astype(object)
        for r in out.index:
            for col in out.columns:
                v = out.loc[r, col]
                if v is None or (isinstance(v, float) and np.isnan(v)):
                    out.loc[r, col] = "—"
                elif r in pct_rows:
                    out.loc[r, col] = f"{v*100:.2f}%"
                elif r == "Longest underwater (months)":
                    out.loc[r, col] = f"{int(v)}"
                else:
                    out.loc[r, col] = f"{v:.3f}"
        st.markdown("#### Institutional risk table: strategy vs benchmarks")
        st.dataframe(out, width="stretch", height=760)
        st.markdown("#### Regime filter: ON vs OFF (pure momentum)")
        ron, roff = an.compute_metrics(net, rf, bench.iloc[:, 0]), an.compute_metrics(bt_nr["result"]["net"], rf, bench.iloc[:, 0])
        q = st.columns(3)
        with q[0]: kpi("CAGR, regime ON", pct(ron["CAGR"]), f"OFF: {pct(roff['CAGR'])}")
        with q[1]: kpi("Max DD, regime ON", pct(ron["Max drawdown"]), f"OFF: {pct(roff['Max drawdown'])}",
                       "pos" if ron["Max drawdown"] > roff["Max drawdown"] else "neg")
        with q[2]: kpi("Sharpe, regime ON", num(ron["Sharpe"]), f"OFF: {num(roff['Sharpe'])}")
        eq_on = (1 + net).cumprod() * 100
        eq_off = ((1 + bt_nr["result"]["net"]).cumprod()).reindex(net.index).ffill() * 100
        f = go.Figure()
        f.add_trace(go.Scatter(x=eq_on.index, y=eq_on, name="Regime ON", line=dict(color=an.PALETTE["strategy"], width=3)))
        f.add_trace(go.Scatter(x=eq_off.index, y=eq_off, name="Regime OFF", line=dict(color=an.PALETTE["bench1"], width=2)))
        st.plotly_chart(an._layout(f, "Growth of 100: regime filter on vs off"), width="stretch")
        st.plotly_chart(an.rolling_chart(net, bench.iloc[:, 0]), width="stretch")
        a, b = st.columns(2)
        with a: st.plotly_chart(an.return_hist(net), width="stretch")
        with b: st.plotly_chart(an.correlation_chart(bt["asset_returns"]), width="stretch")

    with t_log:
        log_df = res[["holdings", "regime_on", "n_holdings", "gross", "cost", "net", "turnover"]].copy()
        log_df.index = log_df.index.strftime("%Y-%m")
        log_df.columns = ["Holdings", "Regime on", "# ETFs", "Gross", "Cost", "Net", "Turnover"]
        st.dataframe(log_df.style.format({"Gross": "{:.2%}", "Cost": "{:.2%}", "Net": "{:.2%}", "Turnover": "{:.2f}"}),
                     width="stretch", height=460)
        st.download_button("Download monthly backtest (CSV)", res.to_csv().encode(), "backtest_monthly.csv", "text/csv")
