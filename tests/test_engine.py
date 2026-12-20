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


def test_stress_entry_arithmetic_and_only_new_buys_change():
    """Prior close 100, first-day high 110, month close 105 (+5%). Bought at the high, the return is 105/110 - 1."""
    import types
    sig, M1, M2 = pd.Timestamp("2021-01-31"), pd.Timestamp("2021-02-28"), pd.Timestamp("2021-03-31")
    res = pd.DataFrame({"gross": [0.05, 0.05], "net": [0.05, 0.05], "cost": [0.0, 0.0],
                        "signal_date": [sig, M1]}, index=[M1, M2])
    w = pd.DataFrame({"AAA": [1.0, 1.0], "LIQUIDBEES": [0.0, 0.0]}, index=[M1, M2])
    ar = pd.DataFrame({"AAA": [0.05, 0.05]}, index=[M1, M2])
    monthly = pd.DataFrame({"AAA": [100.0, 105.0, 105.0]}, index=[sig, M1, M2])
    bt = {"result": res, "weights": w, "asset_returns": ar, "monthly": monthly,
          "params": types.SimpleNamespace(cash_symbol="LIQUIDBEES")}
    highs = pd.DataFrame({"AAA": [110.0, 110.0]}, index=[pd.Timestamp("2021-02-01"), pd.Timestamp("2021-03-01")])
    out = engine.stress_entry(bt, highs)
    assert np.isclose(out["net"].loc[M1], 105 / 110 - 1)        # the new purchase in Feb is re-priced
    assert np.isclose(out["net"].loc[M2], 0.05)                 # March: held, not a new purchase, unchanged
    assert len(out["entries"]) == 1 and out["missing"] == 0


def test_slippage_lowers_every_month_with_trades():
    px = _prices(seed=4)
    base = engine.StrategyParams(use_regime=False, universe=[u[0] for u in __import__("config").UNIVERSE])
    a = engine.backtest(px, base)["result"]["net"]
    b = engine.backtest(px, engine.StrategyParams(**{**base.as_dict(), "slippage_pct": 0.5}))["result"]["net"]
    assert (a.index == b.index).all()
    assert (b <= a + 1e-12).all()
    assert (a - b).max() > 0
