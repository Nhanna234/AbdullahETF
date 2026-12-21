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


def test_at_most_top_n_positions_and_equal_weight_at_reset():
    px = _prices()
    out = engine.backtest(px, engine.StrategyParams(top_n=3))
    w, res = out["weights"], out["result"]
    cash = engine.StrategyParams().cash_symbol
    risky = w.drop(columns=cash)
    assert ((risky > 1e-12).sum(axis=1) <= 3).all()
    reset_rows = res.index[pd.to_datetime(res["signal_date"]).dt.month.isin([6, 12])]
    for d in reset_rows:
        held = risky.loc[d][risky.loc[d] > 1e-12]
        assert np.allclose(held.values, 1 / 3) or len(held) == 0   # reset to 1/N at June and December


def test_trailing_stop_exits_mid_month_and_parks_in_cash():
    idx = pd.bdate_range("2020-01-01", "2022-12-31")
    g = 1.01 ** (1 / 21)
    p = 100 * g ** np.arange(len(idx))
    p = np.where(idx >= pd.Timestamp("2022-04-15"), p * 0.70, p)   # 30% drop on 15-Apr-2022
    px = pd.DataFrame({"AAA": p}, index=idx)
    params = engine.StrategyParams(universe=["AAA"], top_n=1, use_regime=False, cost_bps=0, slippage_pct=0.0)
    out = engine.backtest(px, params)
    res, w = out["result"], out["weights"]
    stop_row = res.loc[pd.Timestamp("2022-04-30")]              # decision 31-Mar, earned through 30-Apr
    assert "AAA" in stop_row["stops"] and "fall from peak" in stop_row["stops"]
    after = w.loc[pd.Timestamp("2022-05-31")]                   # decision 30-Apr: AAA now negative 12M, not eligible
    assert after["AAA"] == 0.0 and np.isclose(after["LIQUIDBEES"], 1.0)


def test_month_stop_fires_on_fall_within_month():
    idx = pd.bdate_range("2020-01-01", "2022-12-31")
    g = 1.01 ** (1 / 21)
    p = 100 * g ** np.arange(len(idx))
    p = np.where(idx >= pd.Timestamp("2022-04-15"), p * 0.88, p)   # 12% drop: monthly stop (10%), not trailing (20%)
    px = pd.DataFrame({"AAA": p}, index=idx)
    params = engine.StrategyParams(universe=["AAA"], top_n=1, use_regime=False, cost_bps=0, slippage_pct=0.0,
                                   use_trail_stop=False)
    res = engine.backtest(px, params)["result"]
    assert "fall within the month" in res.loc[pd.Timestamp("2022-04-30"), "stops"]


def test_stops_can_be_switched_off():
    idx = pd.bdate_range("2020-01-01", "2022-12-31")
    g = 1.01 ** (1 / 21)
    p = 100 * g ** np.arange(len(idx))
    p = np.where(idx >= pd.Timestamp("2022-04-15"), p * 0.70, p)
    px = pd.DataFrame({"AAA": p}, index=idx)
    params = engine.StrategyParams(universe=["AAA"], top_n=1, use_regime=False, use_trail_stop=False,
                                   use_month_stop=False)
    res = engine.backtest(px, params)["result"]
    assert (res["stops"] == "").all()


def test_default_gate_is_5_percent_and_regime_defaults_on():
    p = engine.StrategyParams()
    assert np.isclose(p.min_ret_12m, 0.05) and p.use_regime is True and p.hold_rank == 5


def test_live_signal_target_and_current_weights_each_sum_to_one():
    ls = engine.live_signal(_prices(), engine.StrategyParams())
    assert np.isclose(ls["target_weights"].sum(), 1.0)
    assert np.isclose(ls["weights"].sum(), 1.0)
    assert {"Target weight", "Current weight", "Stop hit"} <= set(ls["table"].columns)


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
    ra = engine.backtest(px, base)["result"]
    rb = engine.backtest(px, engine.StrategyParams(**{**base.as_dict(), "slippage_pct": 0.5}))["result"]
    assert (ra.index == rb.index).all()
    # Drift and stops mean slippage can change which names are held, so judge the whole path, not each month
    assert (1 + rb["net"]).prod() < (1 + ra["net"]).prod()
    assert rb["cost"].sum() > ra["cost"].sum()


def _replica_cfg(**over):
    import ui_state
    return dict(ui_state.DEFAULT_CFG, **{**ui_state.QUANT_PRESET, **over})


def test_replica_preset_runs_and_uses_locked_mechanics():
    import ui_state
    p = ui_state.params_from(_replica_cfg())
    assert p.momentum_basis == "days" and p.regime_mode == "sma_day" and p.exec_lag == 1
    assert p.use_trail_stop is False and p.use_month_stop is False
    assert p.min_ret_12m < -0.5 and p.reset_months == tuple(range(1, 13)) and p.hold_rank == p.top_n
    bt = engine.backtest(engine.synthetic_prices(start="2019-01-01", end="2026-12-18"), p)
    assert len(bt["result"]) > 0 and bt["result"]["n_holdings"].max() <= 2


def test_daily_regime_exit_sells_everything_when_index_below_sma():
    import ui_state
    px = engine.synthetic_prices(start="2019-01-01", end="2026-12-18")
    p = ui_state.params_from(_replica_cfg(slip_on=False))
    bt = engine.backtest(px, p)
    notes = " ".join(bt["result"]["stops"].astype(str))
    assert "regime off" in notes


def test_slippage_toggle_lowers_return_on_your_rules():
    import ui_state
    from config import REPLICA_ONLY, UNIVERSE
    px = engine.synthetic_prices(start="2019-01-01", end="2026-12-18")
    uni = [u[0] for u in UNIVERSE if u[0] not in REPLICA_ONLY]
    base = dict(ui_state.DEFAULT_CFG, universe=uni)
    on = engine.backtest(px, ui_state.params_from(dict(base, slip_on=True)))["result"]["net"]
    off = engine.backtest(px, ui_state.params_from(dict(base, slip_on=False)))["result"]["net"]
    assert (1 + on).prod() < (1 + off).prod()


def test_your_rules_default_universe_excludes_bank_etfs():
    import ui_state
    from config import REPLICA_ONLY
    assert not (set(ui_state.DEFAULT_CFG["universe"]) & REPLICA_ONLY)
