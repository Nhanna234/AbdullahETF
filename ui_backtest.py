"""Backtest page: performance, yearly vs Nifty 50, ETF contribution, trades, risk analytics, log."""
import datetime as dt

import numpy as np
import plotly.graph_objects as go
import streamlit as st

import analytics as an
import engine
from config import CASH_SYMBOL
from ui_state import cfg, run_cached
from ui_theme import header, kpi, num, pct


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
    rf = c["rf"] / 100
    m = an.compute_metrics(net, rf, bench.iloc[:, 0])
    nifty = an.compute_metrics(bench.iloc[:, 0], rf)
    st.markdown(f"<div class='card' style='padding:10px 16px'><b>Showing</b> {c['start']:%d %b %Y} → "
                f"{c['end']:%d %b %Y} &nbsp;·&nbsp; {len(res)} monthly decisions &nbsp;·&nbsp; "
                f"data to {prices.index.max():%d %b %Y}</div>", unsafe_allow_html=True)

    k = st.columns(6)
    with k[0]: kpi("CAGR", pct(m["CAGR"]), f"Total {pct(m['Total return'], 0)}", "pos" if m["CAGR"] > 0 else "neg")
    with k[1]: kpi("Nifty 50 CAGR", pct(nifty["CAGR"]), f"Strategy {(m['CAGR']-nifty['CAGR'])*100:+.1f} pp")
    with k[2]: kpi("Sharpe", num(m["Sharpe"]), f"rf {c['rf']:.2f}%")
    with k[3]: kpi("Max drawdown", pct(m["Max drawdown"]), "target ≥ −15%",
                   "pos" if m["Max drawdown"] >= -0.15 else "neg")
    with k[4]: kpi("Calmar", num(m["Calmar"]), "CAGR ÷ |max DD|")
    with k[5]: kpi("Time in LiquidBEES", pct((res["n_holdings"] == 0).mean(), 0),
                   f"{int((~res['regime_on']).sum())} regime-off months")

    t_perf, t_year, t_trades, t_risk, t_log = st.tabs(
        ["Performance", "Yearly & ETFs", "Trades", "Risk analytics", "Rebalance log"])

    with t_perf:
        st.plotly_chart(an.equity_chart(net, bench, res["regime_on"], log=c["log_scale"]), width="stretch")
        a, b = st.columns(2)
        with a: st.plotly_chart(an.drawdown_chart(net, bench), width="stretch")
        with b: st.plotly_chart(an.holdings_chart(bt["weights"]), width="stretch")
        st.markdown("#### Monthly returns heat map (strategy, %)")
        st.plotly_chart(an.monthly_heatmap(net), width="stretch")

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
