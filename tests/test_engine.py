"""Sanity tests for the strategy engine. Run: python -m pytest -q tests"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analytics  # noqa: E402
import engine  # noqa: E402


def _prices(seed=1, months=40):
    return engine.synthetic_prices(start="2019-01-01", end="2026-12-18", seed=seed)


def test_weights_sum_to_one_every_month():
    out = engine.backtest(_prices(), engine.StrategyParams())
    w = out["weights"]
    assert np.allclose(w.sum(axis=1), 1.0)


def test_top_n_equal_weight_and_cash_fill():
    px = _prices()
    out = engine.backtest(px, engine.StrategyParams(top_n=3))
    w = out["weights"]
    risky = w.drop(columns=engine.StrategyParams().cash_symbol)
    for _, row in risky.iterrows():
        nonzero = row[row > 0]
        assert len(nonzero) in (0, 3) or np.allclose(nonzero, 1 / 3)  # equal weight, or all cash


def test_regime_off_means_all_cash():
    out = engine.backtest(_prices(), engine.StrategyParams())
    res, w = out["result"], out["weights"]
    cash = engine.StrategyParams().cash_symbol
    off_dates = res.index[~res["regime_on"].values]
    for d in off_dates:
        assert np.isclose(w.loc[d, cash], 1.0)


def test_min_12m_gate_blocks_negative_trailers():
    # Price path that only falls: no ETF should ever qualify with a 0% gate
    idx = pd.bdate_range("2020-01-01", "2024-12-31")
    syms = ["NIFTYBEES", "MON100", "GOLDBEES", "LIQUIDBEES", "NIFTY500"]
    data = {s: 100 * np.exp(np.cumsum(np.full(len(idx), -0.0005))) for s in syms}
    # Regime index must stay ON so the gate, not the regime, is what blocks trades
    data["NIFTY500"] = 100 * np.exp(np.cumsum(np.full(len(idx), 0.0008)))
    px = pd.DataFrame(data, index=idx)
    p = engine.StrategyParams(universe=["NIFTYBEES", "MON100", "GOLDBEES"], min_ret_12m=0.0)
    out = engine.backtest(px, p)
    assert (out["result"]["n_holdings"] == 0).all()


def test_no_look_ahead_future_prices_do_not_change_past_weights():
    px = _prices()
    p = engine.StrategyParams()
    base = engine.backtest(px, p)["weights"]
    shocked = px.copy()
    cutoff = pd.Timestamp("2023-06-30")
    shocked.loc[shocked.index > cutoff] = shocked.loc[shocked.index > cutoff] * 3.0  # wild future change
    new = engine.backtest(shocked, p)["weights"]
    common = base.index[base.index <= cutoff]
    assert np.allclose(base.loc[common].values, new.loc[common].values)


def test_costs_reduce_returns():
    px = _prices()
    free = engine.backtest(px, engine.StrategyParams(cost_bps=0))["result"]["net"]
    costly = engine.backtest(px, engine.StrategyParams(cost_bps=50))["result"]["net"]
    assert (1 + free).prod() > (1 + costly).prod()


def test_partial_month_is_excluded():
    px = _prices()  # ends 18-Dec-2026, so December is incomplete
    monthly, partial = engine.completed_month_end(px)
    assert partial is True
    assert monthly.index[-1] == pd.Timestamp("2026-11-30")


def test_metrics_sane_on_known_series():
    r = pd.Series([0.01] * 24, index=pd.date_range("2022-01-31", periods=24, freq="ME"))
    m = analytics.compute_metrics(r, 0.0)
    assert np.isclose(m["CAGR"], (1.01) ** 12 - 1)
    assert m["Max drawdown"] == 0.0
    assert m["Longest underwater (months)"] == 0


def test_rebalance_orders_whole_units():
    w = pd.Series({"NIFTYBEES": 0.5, "GOLDBEES": 0.5, "LIQUIDBEES": 0.0})
    px = pd.Series({"NIFTYBEES": 300.0, "GOLDBEES": 100.0, "LIQUIDBEES": 1000.0})
    orders = engine.rebalance_orders(w, 100_000, px, {})
    row = orders.set_index("Symbol").loc["NIFTYBEES"]
    assert row["Target qty"] == 166 and row["Action"] == "BUY"


def test_regime_off_does_not_need_regime_data():
    """With the regime filter off, months without Nifty 500 data must still be backtested."""
    px = _prices(seed=3)
    px.loc[px.index < "2023-12-01", "NIFTY500"] = np.nan
    p = engine.StrategyParams(w3=0.4, w6=0.35, w12=0.25, min_ret_12m=0.0, top_n=3, ema_span=10,
                              cost_bps=10, cash_rate_annual=0.065, use_regime=False,
                              universe=[u[0] for u in __import__("config").UNIVERSE])
    bt = engine.backtest(px, p)
    assert bt["result"].index.min() < pd.Timestamp("2023-06-01")


def test_semiannual_trades_only_after_june_and_december_close():
    """Decisions are taken at the June and December close, so trades appear in July and January rows only."""
    px = _prices(seed=5)
    p = engine.StrategyParams(w3=0.4, w6=0.35, w12=0.25, min_ret_12m=0.0, top_n=3, ema_span=10,
                              cost_bps=10, cash_rate_annual=0.065, use_regime=False, rebalance="semiannual",
                              universe=[u[0] for u in __import__("config").UNIVERSE])
    bt = engine.backtest(px, p)
    res, w = bt["result"], bt["weights"]
    first = res.index[0]
    trade_months = res.index[(res["turnover"] > 1e-9) & (res.index != first)]
    assert len(trade_months) > 0
    assert set(trade_months.month) <= {1, 7}, f"trades outside Jan/Jul rows: {sorted(set(trade_months.month))}"
    for m in w.index:
        held = w.loc[m].drop(p.cash_symbol)
        held = held[held > 1e-9]
        if m.month in (1, 7) and len(held) == 3:
            assert np.allclose(held.values, 1 / 3), f"not equal weight in {m:%b %Y}"


def test_zero_6m_weight_scores_only_3m_and_12m():
    """With the 6M weight at zero, the score is the normalised 3M and 12M blend only."""
    px = _prices(seed=2)
    p = engine.StrategyParams(w3=40, w6=0, w12=25, universe=[u[0] for u in __import__("config").UNIVERSE])
    mom = engine.momentum_table(px.resample("ME").last(), p)
    r3, r12, score = mom["r3"], mom["r12"], mom["score"]
    expected = (40 / 65) * r3 + (25 / 65) * r12
    assert np.allclose(score.values, expected.values, equal_nan=True)
