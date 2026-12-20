"""Institutional-style performance and risk analytics, plus Plotly charts.

All return inputs are monthly simple returns. Annualisation uses 12 periods per year.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PPY = 12
PALETTE = {
    "strategy": "#1d4137", "bench1": "#b8860b", "bench2": "#4f6d8a",
    "cash": "#94a3b8", "neg": "#b42318", "grid": "rgba(20,48,42,0.10)", "text": "#1f2a27",
}


# --------------------------------------------------------------------------- metrics
def drawdown(r: pd.Series) -> pd.Series:
    eq = (1 + r).cumprod()
    return eq / eq.cummax() - 1


def longest_underwater(r: pd.Series) -> int:
    dd = drawdown(r) < 0
    runs, cur = [], 0
    for flag in dd:
        cur = cur + 1 if flag else 0
        runs.append(cur)
    return max(runs) if runs else 0


def compute_metrics(r: pd.Series, rf_annual: float = 0.065, bench: pd.Series | None = None) -> dict:
    r = r.dropna()
    n = len(r)
    if n < 3:
        return {}
    rf_m = (1 + rf_annual) ** (1 / PPY) - 1
    eq = (1 + r).cumprod()
    years = n / PPY
    cagr = eq.iloc[-1] ** (1 / years) - 1
    vol = r.std(ddof=1) * np.sqrt(PPY)
    excess = r - rf_m
    sharpe = excess.mean() / r.std(ddof=1) * np.sqrt(PPY) if r.std(ddof=1) > 0 else np.nan
    downside = np.sqrt(np.mean(np.minimum(excess, 0) ** 2)) * np.sqrt(PPY)
    sortino = excess.mean() * PPY / downside if downside > 0 else np.nan
    dd = drawdown(r)
    mdd = dd.min()
    var95 = np.quantile(r, 0.05)
    cvar95 = r[r <= var95].mean()
    out = {
        "CAGR": cagr, "Total return": eq.iloc[-1] - 1, "Ann. volatility": vol,
        "Sharpe": sharpe, "Sortino": sortino, "Max drawdown": mdd,
        "Calmar": cagr / abs(mdd) if mdd < 0 else np.nan,
        "Ulcer index": np.sqrt(np.mean((dd * 100) ** 2)),
        "Longest underwater (months)": longest_underwater(r),
        "VaR 95% (monthly, hist.)": var95, "CVaR 95% (monthly, hist.)": cvar95,
        "Skew": r.skew(), "Excess kurtosis": r.kurt(),
        "Hit rate (months > 0)": (r > 0).mean(),
        "Best month": r.max(), "Worst month": r.min(),
        "Positive years %": None,
    }
    yearly = (1 + r).groupby(r.index.year).prod() - 1
    out["Positive years %"] = (yearly > 0).mean()
    if bench is not None:
        b = bench.reindex(r.index).dropna()
        p = r.reindex(b.index)
        if len(b) >= 3 and b.var(ddof=1) > 0:
            beta = np.cov(p, b, ddof=1)[0, 1] / b.var(ddof=1)
            alpha_ann = (p.mean() - beta * b.mean()) * PPY
            te = (p - b).std(ddof=1) * np.sqrt(PPY)
            ir = (p - b).mean() * PPY / te if te > 0 else np.nan
            up, dn = b > 0, b < 0
            upcap = p[up].mean() / b[up].mean() if b[up].mean() != 0 else np.nan
            dncap = p[dn].mean() / b[dn].mean() if b[dn].mean() != 0 else np.nan
            out.update({"Beta": beta, "Alpha (ann., Jensen)": alpha_ann, "Tracking error": te,
                        "Information ratio": ir, "Upside capture": upcap, "Downside capture": dncap,
                        "Correlation": p.corr(b)})
    return out


def compare_table(strategy: pd.Series, benches: pd.DataFrame, rf: float) -> pd.DataFrame:
    cols = {"Strategy": compute_metrics(strategy, rf, benches.iloc[:, 0] if benches.shape[1] else None)}
    for c in benches.columns:
        cols[c] = compute_metrics(benches[c], rf, strategy)
    return pd.DataFrame(cols)


def monthly_return_table(r: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame({"r": r})
    df["y"], df["m"] = df.index.year, df.index.month
    t = df.pivot_table(index="y", columns="m", values="r", aggfunc="sum")
    t = t.reindex(columns=range(1, 13))
    t["Year"] = (1 + r).groupby(r.index.year).prod().reindex(t.index).values - 1
    t.columns = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec", "Year"]
    return t


def contribution(weights: pd.DataFrame, asset_returns: pd.DataFrame) -> pd.DataFrame:
    """Return contribution per asset (weight x return), annualised by compounding simple sums."""
    w = weights.reindex(asset_returns.index).fillna(0.0)
    cols = [c for c in asset_returns.columns if c in w.columns]
    contrib = w[cols] * asset_returns[cols].fillna(0.0)
    years = len(contrib) / PPY
    total = contrib.sum()
    return pd.DataFrame({
        "Sum of monthly contributions": total,
        "Avg weight when held %": w[cols].where(w[cols] > 0).mean() * 100,
        "Months held": (w[cols] > 0).sum(),
        "Contribution / yr (approx)": total / years if years else np.nan,
    }).sort_values("Sum of monthly contributions", ascending=False)


# --------------------------------------------------------------------------- charts
def _layout(fig, title=None, height=420, log=False):
    fig.update_layout(
        template="plotly_white", title=title, height=height,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, system-ui, sans-serif", color=PALETTE["text"]),
        legend=dict(orientation="h", y=1.08, x=0), margin=dict(l=10, r=10, t=60, b=10),
        hovermode="x unified",
    )
    fig.update_xaxes(gridcolor=PALETTE["grid"], zeroline=False)
    fig.update_yaxes(gridcolor=PALETTE["grid"], zeroline=False)
    if log:
        fig.update_yaxes(type="log")
    return fig


def equity_chart(strategy: pd.Series, benches: pd.DataFrame, regime_on: pd.Series | None = None,
                 log: bool = False) -> go.Figure:
    fig = go.Figure()
    eq = (1 + strategy).cumprod() * 100
    fig.add_trace(go.Scatter(x=eq.index, y=eq, name="Strategy", line=dict(color=PALETTE["strategy"], width=3)))
    colours = [PALETTE["bench1"], PALETTE["bench2"], PALETTE["cash"]]
    for c, col in zip(benches.columns, colours):
        be = (1 + benches[c].fillna(0)).cumprod() * 100
        fig.add_trace(go.Scatter(x=be.index, y=be, name=c, line=dict(color=col, width=1.8, dash="dot")))
    if regime_on is not None:
        off = regime_on.reindex(eq.index).fillna(True)
        for d in off[~off].index:
            fig.add_vrect(x0=d - pd.Timedelta(days=15), x1=d + pd.Timedelta(days=15),
                          fillcolor=PALETTE["neg"], opacity=0.08, line_width=0)
    return _layout(fig, "Growth of 100 (shaded = regime OFF, in LiquidBEES)", log=log)


def drawdown_chart(strategy: pd.Series, benches: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=drawdown(strategy).index, y=drawdown(strategy) * 100, name="Strategy",
                             fill="tozeroy", line=dict(color=PALETTE["neg"]), fillcolor="rgba(180,35,24,0.18)"))
    for c, col in zip(benches.columns[:2], [PALETTE["bench1"], PALETTE["bench2"]]):
        d = drawdown(benches[c].dropna()) * 100
        fig.add_trace(go.Scatter(x=d.index, y=d, name=c, line=dict(color=col, width=1.4, dash="dot")))
    fig.add_hline(y=-15, line=dict(color=PALETTE["bench1"], dash="dash"), annotation_text="15% DD target")
    return _layout(fig, "Drawdown (%)")


def rolling_chart(strategy: pd.Series, bench: pd.Series | None, window: int = 12) -> go.Figure:
    rf = 0.0
    roll_ret = (1 + strategy).rolling(window).apply(np.prod, raw=True) - 1
    roll_vol = strategy.rolling(window).std() * np.sqrt(PPY)
    roll_sh = (strategy.rolling(window).mean() * PPY) / roll_vol
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=(f"Rolling {window}M return %", f"Rolling {window}M volatility %",
                                        f"Rolling {window}M Sharpe (rf=0)"))
    fig.add_trace(go.Scatter(x=roll_ret.index, y=roll_ret * 100, line=dict(color=PALETTE["strategy"]),
                             showlegend=False), 1, 1)
    fig.add_trace(go.Scatter(x=roll_vol.index, y=roll_vol * 100, line=dict(color=PALETTE["bench1"]),
                             showlegend=False), 2, 1)
    fig.add_trace(go.Scatter(x=roll_sh.index, y=roll_sh, line=dict(color=PALETTE["bench2"]),
                             showlegend=False), 3, 1)
    if bench is not None:
        br = (1 + bench.dropna()).rolling(window).apply(np.prod, raw=True) - 1
        fig.add_trace(go.Scatter(x=br.index, y=br * 100, line=dict(color=PALETTE["cash"], dash="dot"),
                                 name="Benchmark"), 1, 1)
    fig.update_layout(height=640)
    return _layout(fig, None, height=640)


def monthly_heatmap(r: pd.Series) -> go.Figure:
    t = monthly_return_table(r)
    years = [str(y) for y in t.index]
    z = (t.drop(columns="Year") * 100).values
    text = [[("" if np.isnan(v) else f"{v:.1f}") for v in row] for row in z]
    fig = go.Figure(go.Heatmap(z=z, x=t.columns[:12], y=years, text=text, texttemplate="%{text}",
                               colorscale=[[0, "#b42318"], [0.5, "#fbf8f1"], [1, "#1d4137"]],
                               zmid=0, showscale=False))
    return _layout(fig, "Monthly returns (%)", height=max(260, 40 * len(years) + 120))


def holdings_chart(weights: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for c in weights.columns:
        fig.add_trace(go.Scatter(x=weights.index, y=weights[c] * 100, name=c, stackgroup="one",
                                 mode="lines", line=dict(width=0.5)))
    return _layout(fig, "Portfolio weights over time (%)", height=400)


def correlation_chart(asset_returns: pd.DataFrame) -> go.Figure:
    corr = asset_returns.dropna(axis=1, how="all").corr()
    fig = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1,
                               colorscale="RdYlGn", reversescale=False,
                               text=np.round(corr.values, 2), texttemplate="%{text}"))
    return _layout(fig, "Monthly return correlation (tradable ETFs)", height=520)


def return_hist(r: pd.Series) -> go.Figure:
    fig = go.Figure(go.Histogram(x=r * 100, nbinsx=40, marker_color=PALETTE["strategy"], opacity=0.85))
    var95 = np.quantile(r.dropna(), 0.05) * 100
    fig.add_vline(x=var95, line=dict(color=PALETTE["neg"], dash="dash"), annotation_text="VaR 95%")
    return _layout(fig, "Distribution of monthly returns (%)", height=340)


def yearly_bar(yr: pd.DataFrame, label: str = "Nifty 50") -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Bar(x=yr.index, y=yr["Strategy"] * 100, name="Strategy", marker_color=PALETTE["strategy"]))
    fig.add_trace(go.Bar(x=yr.index, y=yr[label] * 100, name=label, marker_color=PALETTE["bench1"]))
    return _layout(fig, "Calendar-year returns: strategy vs " + label + " (%)", height=380)


def contribution_bar(contrib: pd.DataFrame) -> go.Figure:
    s = contrib["Sum of monthly contributions"].sort_values() * 100
    colors = [PALETTE["strategy"] if v >= 0 else PALETTE["neg"] for v in s.values]
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h", marker_color=colors,
                           text=[f"{v:+.1f}" for v in s.values], textposition="outside"))
    return _layout(fig, "Which ETFs drove the return (sum of monthly weight × return, pp)",
                   height=max(320, 34 * len(s) + 120))


def trade_hist(trades: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Histogram(x=trades["Trade return"] * 100, nbinsx=30, marker_color=PALETTE["bench2"]))
    return _layout(fig, "Distribution of trade returns (%)", height=320)


MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def monthly_grid(strategy: pd.Series, bench: pd.Series) -> tuple[go.Figure, list[str], list[int]]:
    """Month-by-year grid: 12 months, then YEAR (strategy) and NIFTY 50 totals.

    Returns (figure, row labels, row years). Part-years are marked with '*'.
    """
    t = monthly_return_table(strategy)
    years = [int(y) for y in t.index]
    first, last = strategy.index.min(), strategy.index.max()
    labels = []
    for y in years:
        part = (y == last.year and last.month < 12) or (y == first.year and first.month > 1)
        labels.append(f"{y}*" if part else str(y))
    nb = (1 + bench.reindex(strategy.index).fillna(0.0)).groupby(strategy.index.year).prod() - 1
    nb = nb.reindex(years)
    months = t[MONTH_LABELS].values * 100
    yearly = t["Year"].values * 100
    nifty = nb.values * 100
    z = np.column_stack([months, yearly, nifty])
    text = []
    for row in z:
        cells = []
        for j, v in enumerate(row):
            if np.isnan(v):
                cells.append("")
            elif j < 12:
                cells.append(f"{v:.1f}")
            else:
                cells.append(f"{v:+.1f}%")
        text.append(cells)
    x = MONTH_LABELS + ["YEAR", "NIFTY 50"]
    m = np.nanmax(np.abs(z)) if np.isfinite(z).any() else 1.0
    fig = go.Figure(go.Heatmap(
        z=z, x=x, y=labels, text=text, texttemplate="%{text}", textfont=dict(size=12),
        colorscale=[[0, "#b42318"], [0.5, "#fbf8f1"], [1, "#1d4137"]],
        zmin=-m, zmax=m, showscale=False, xgap=3, ygap=3,
        hovertemplate="%{y} %{x}: %{z:.2f}%<extra></extra>"))
    fig.update_yaxes(autorange="reversed", type="category")
    fig.update_xaxes(side="top", type="category")
    fig = _layout(fig, None, height=max(280, 36 * len(years) + 70))
    fig.update_layout(margin=dict(l=50, r=10, t=30, b=10))
    return fig, labels, years
