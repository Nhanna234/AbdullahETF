"""Checks for the sector rotation strategy. Run: python -m pytest -q tests"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sector_rotation as sr  # noqa: E402


def _monthly(n=30, seed=3):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-01-31", periods=n, freq="ME")
    cols = list(sr.SECTORS) + [sr.GOLD, sr.NIFTY]
    r = rng.normal(0.01, 0.06, (n, len(cols)))
    return pd.DataFrame(100 * np.cumprod(1 + r, axis=0), index=idx, columns=cols)


def test_pick_uses_only_past_returns_and_earns_next_month():
    px = _monthly()
    p = sr.SectorParams(exec_lag=0, cost_bps=0, use_gold=False)
    res = sr.backtest(px, p)["result"]
    for d, row in res.iterrows():
        t = row["signal_date"]
        past = (px.loc[t, list(sr.SECTORS)] / px.shift(1).loc[t, list(sr.SECTORS)] - 1).idxmax()
        assert row["holding"] == past
        assert np.isclose(row["net"], px.loc[d, past] / px.loc[t, past] - 1)


def test_gold_takes_everything_when_it_beats_every_sector():
    row = pd.Series({**{k: 0.02 for k in sr.SECTORS}, sr.GOLD: 0.05})
    w, _ = sr.pick(row, sr.SectorParams(top_k=2))
    assert w == {sr.GOLD: 1.0}
    w, _ = sr.pick(row, sr.SectorParams(use_gold=False, top_k=2))
    assert len(w) == 2 and np.isclose(sum(w.values()), 1.0)


def test_quarterly_only_trades_in_quarter_months():
    px = _monthly(40)
    res = sr.backtest(px, sr.SectorParams(exec_lag=0, rebalance_months=3, rebalance_offset=0))["result"]
    changes = res["holding"].ne(res["holding"].shift())
    months = pd.to_datetime(res.loc[changes, "signal_date"]).dt.month.iloc[1:]
    assert months.isin([3, 6, 9, 12]).all()


def test_costs_and_tax_reduce_returns():
    px = _monthly(40)
    free = sr.backtest(px, sr.SectorParams(exec_lag=0, cost_bps=0))["result"]["net"]
    paid = sr.backtest(px, sr.SectorParams(exec_lag=0, cost_bps=30, tax_on=True))["result"]["net"]
    assert (1 + paid).prod() < (1 + free).prod()


def test_partial_month_is_not_used():
    px = _monthly(24)
    px.loc[px.index[-1] + pd.Timedelta(days=10)] = px.iloc[-1] * 2   # unfinished month with a big move
    ls = sr.latest_signal(px, sr.SectorParams())
    assert ls["month_end"] == px.index[-2] and ls["partial"]
