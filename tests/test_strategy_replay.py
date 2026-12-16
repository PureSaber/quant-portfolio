import numpy as np
import pandas as pd
import pytest

from quant_portfolio.strategy_replay import allocate, dependence, metrics, plan, replay


def sample():
    return pd.DataFrame(
        np.random.default_rng(3).normal(size=(50, 3)) * [0.02, 0.01, 0.03],
        index=pd.date_range("2023-01-06", periods=50, freq="W-FRI"),
        columns=["a", "b", "c"],
    )


def schedule(r):
    calendar = r.index[26:-1]
    closed = pd.Series(False, index=calendar)
    closed.iloc[4] = True
    return plan(r, r.a, calendar, closed, budget=lambda history, w: w / 2)


def test_execution_and_future_prices_cannot_affect_signal():
    r = sample()
    s = schedule(r)
    r.iloc[26:] = r.iloc[26:] * 2
    other = schedule(r)
    assert list(s)[:2] == [r.index[26], r.index[31]]
    for key, target in s[r.index[26]].items():
        np.testing.assert_allclose(target, other[r.index[26]][key])
        assert target.min() >= 0 and target.sum() <= 1 + 1e-10
    assert s[r.index[26]]["cash_b"].sum() == pytest.approx(2 / 3)
    assert s[r.index[26]]["drop_b"].sum() == pytest.approx(1)
    assert s[r.index[26]]["budget"].sum() == pytest.approx(0.5)


def test_closed_form_diagonal():
    x = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]]) * [0.01, 0.02]
    r = pd.DataFrame(x, index=sample().index[:4], columns=["a", "b"])
    results = allocate(r, True)
    for k in ["erc", "inverse", "diversify"]:
        np.testing.assert_allclose(results[k], [2 / 3, 1 / 3])
    for k in ["hrp", "minvar"]:
        np.testing.assert_allclose(results[k], [0.8, 0.2])
    assert results["regime"][0] == 0.25
    assert results["vol"].sum() < 1


def test_no_free_rebalancing():
    r = sample().iloc[:3, :2] * 0
    r.iloc[1] = [0.1, -0.1]
    p = replay(
        r, {r.index[0]: [0.5, 0.5], r.index[2]: [0, 0]}, reserve=0.1, capital=1000, fee_bp=10
    )
    np.testing.assert_allclose(p.cash, [99.1, 99.1, 998.2])
    np.testing.assert_allclose(p.fee, [0.9, 0, 0.9])
    assert p.weight_a.iloc[1] > p.weight_b.iloc[1]
    assert metrics(p, 1000)["total"] == pytest.approx(-0.0018)
    assert metrics(p, 1000)["drawdown"] == pytest.approx(-0.0018)
    lots = replay(r, {r.index[0]: [0.5, 0.5]}, integer=True, capital=1000, fee_bp=0)
    assert lots.units_a.tolist() == [4, 4, 4]
    assert all(lots.cash == 200)


def test_ex_post_risk_rows_and_rolling():
    r = sample()
    d = dependence(r, r.a < 0)
    assert len(d) == 3 * (2 + 25)
    assert d.iloc[1].n == (r.a < 0).sum()
    assert d.iloc[2]["corr"] == pytest.approx(r.a[:26].corr(r.b[:26]))


def test_invalid():
    r = sample()
    bad = r.copy()
    bad.iloc[3, 0] = np.nan
    for frame in [bad, r.iloc[::-1], r * 0, r.iloc[:1]]:
        with pytest.raises(ValueError):
            allocate(frame)
    for tgt in [[-1, 1, 1], [1, 1, 0], [0, 0], [0, np.nan, 0]]:
        with pytest.raises(ValueError):
            replay(r, {r.index[1]: tgt})
    with pytest.raises(ValueError):
        replay(r, {}, fee_bp=500)
    with pytest.raises(ValueError):
        replay(r, {r.index[0] - pd.Timedelta(days=1): [0] * 3})
    with pytest.raises(ValueError):
        dependence(r, r.a.iloc[:-1] < 0)
    with pytest.raises(ValueError):
        plan(r, r.b, r.index, r.b.isna())
    with pytest.raises(ValueError):
        plan(r, r.b, r.index, ~r.b.isna())
    with pytest.raises(ValueError):
        plan(r, r.b, r.index, r.b.isna(), interval=0)
