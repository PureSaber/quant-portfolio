"""Lagged, long-only allocation across net strategy indices. Cash earns zero."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from .methods import (
    equal_risk_contribution_weights,
    hierarchical_risk_parity_weights,
    ledoit_wolf_covariance,
)


def validate(frame):
    if (
        not isinstance(frame.index, pd.DatetimeIndex)
        or frame.index.hasnans
        or not frame.index.is_monotonic_increasing
        or not frame.index.is_unique
        or not frame.columns.is_unique
        or frame.empty
        or not np.isfinite(frame).all().all()
        or (frame <= -1).any().any()
    ):
        raise ValueError("expected complete, ordered unique returns above -100%")


def _minimum(cov, constraint):
    # Exact active-set enumeration for a small strategy universe. At a fixed
    # volatility-weighted sum, minimizing variance maximizes diversification.
    if len(cov) > 10:
        raise ValueError("active set search limited to ten strategies")
    best, objective = None, np.inf
    for n in range(1, len(cov) + 1):
        for cols in combinations(range(len(cov)), n):
            x = np.zeros(len(cov))
            x[list(cols)] = np.linalg.solve(cov[np.ix_(cols, cols)], constraint[list(cols)])
            if x.min() < 0:
                continue
            x /= x @ constraint
            score = x @ cov @ x
            if score < objective:
                best, objective = x, score
    return best / best.sum()


def allocate(history, risk_off=False, target=0.06):
    """Use past volatility and shrink the correlation matrix, preserving scale."""
    validate(history)
    sigma = history.std()
    if len(history) < 2 or (sigma <= 0).any() or not np.isfinite(target) or target <= 0:
        raise ValueError("positive historical volatility and target required")
    n = len(sigma)
    cov = ledoit_wolf_covariance(
        history / sigma, annualization=52 * len(history) / (len(history) - 1)
    ) * np.outer(sigma, sigma)
    equal = np.ones(n) / n
    inv = 1 / sigma.to_numpy()
    scale = min(1.0, target / np.sqrt(equal @ cov.to_numpy() @ equal))
    regime = equal.copy()
    if risk_off:
        regime[0] *= 0.5
    return {
        "equal": equal,
        "inverse": inv / inv.sum(),
        "erc": equal_risk_contribution_weights(cov).reindex(history.columns).to_numpy(),
        "minvar": _minimum(cov.to_numpy(), np.ones(n)),
        "hrp": hierarchical_risk_parity_weights(cov).reindex(history.columns).to_numpy(),
        "diversify": _minimum(cov.to_numpy(), sigma.to_numpy()),
        "vol": scale * equal,
        "regime": regime,
        "stacked": regime * scale,
    }


def plan(returns, benchmark, calendar, closed, window=26, interval=4, budget=None):
    """Use completed returns strictly before each execution date."""
    validate(returns)
    if (
        returns.shape[1] < 2
        or window < 13
        or interval < 1
        or len(calendar) == 0
        or not calendar.is_monotonic_increasing
        or not calendar.is_unique
        or not returns.index.equals(benchmark.index)
        or not np.isfinite(benchmark).all()
        or not calendar.equals(closed.index)
        or closed.isna().any()
    ):
        raise ValueError("invalid lookback, calendar or benchmark")
    schedule = {}
    n = len(returns.columns)
    due = 0
    for i, date in enumerate(calendar):
        if i < due or closed.iloc[i]:
            continue
        j = returns.index.searchsorted(date)
        if j < window:
            raise ValueError("insufficient history")
        sample = returns.iloc[j - window : j]
        choices = allocate(sample, (1 + benchmark.iloc[j - 13 : j]).prod() < 1)
        if budget is not None:
            choices["budget"] = budget(sample, choices["equal"].copy())
        for j, key in enumerate(returns):
            keep = np.ones(n)
            keep[j] = 0
            choices["cash_" + key] = keep / n
            choices["drop_" + key] = keep / (n - 1)
        choices["cash"] = np.zeros(n)
        schedule[date] = choices
        due = i + interval
    if not schedule:
        raise ValueError("no execution weeks")
    return schedule


def _funded_delta(units, desired, prices, cash, rate, integer):
    """Settle sales first. Only scale new purchases when two-sided fees need it."""
    delta = desired - units
    sales = np.maximum(-delta, 0)
    buys = np.maximum(delta, 0)
    available = cash + (sales @ prices) * (1 - rate)
    required = (buys @ prices) * (1 + rate)
    if required <= available:
        return delta
    buys *= available / required
    if integer:
        buys = np.floor(buys)
    return buys - sales


def replay(returns, targets, *, fee_bp=5, reserve=0.01, capital=10_000_000, integer=False):
    """Reserve cash before fees. Pro-rate unaffordable buys after funding all sales."""
    validate(returns)
    rate = fee_bp / 10000
    if not (0 <= rate <= reserve < 1 and np.isfinite(capital) and capital > 0):
        raise ValueError("invalid cost, cash reserve or capital")
    if set(targets).difference(returns.index):
        raise ValueError("unknown execution date")
    cash = prev = float(capital)
    units = np.zeros(len(returns.columns))
    prices = np.full(len(units), 100.0)
    rows = []
    for date, moves in zip(returns.index, returns.to_numpy(), strict=True):
        pnl = units * prices * moves
        prices = prices * (1 + moves)
        before = cash + units @ prices
        delta = np.zeros_like(units)
        if date in targets:
            w = np.asarray(targets[date], float)
            if (
                w.shape != units.shape
                or not np.isfinite(w).all()
                or w.min() < 0
                or w.sum() > 1 + 1e-10
            ):
                raise ValueError("invalid weights")
            desired = before * (1 - reserve) * w / prices
            if integer:
                desired = np.floor(desired)
            delta = _funded_delta(units, desired, prices, cash, rate, integer)
            units = units + delta
        traded = np.abs(delta) @ prices
        fees = traded * rate
        cash -= delta @ prices + fees
        # A fully funded purchase can leave a negative floating-point residue.
        if -8 * np.spacing(before) <= cash < 0:
            cash = 0.0
        nav = cash + units @ prices
        if cash < 0 or not np.isclose(nav - prev, pnl.sum() - fees, atol=1e-6, rtol=1e-10):
            raise ArithmeticError("cash or NAV did not reconcile")
        row = {
            "date": date,
            "nav": nav,
            "cash": cash,
            "net": nav / prev - 1,
            "fee": fees,
            "turnover": traded / before,
        }
        for key, values in (
            ("weight", units * prices / nav),
            ("pnl", pnl),
            ("units", units),
            ("trade", delta),
            ("price", prices),
        ):
            row.update({key + "_" + k: v for k, v in zip(returns, values, strict=True)})
        rows.append(row)
        prev = nav
    return pd.DataFrame(rows).set_index("date")


def metrics(path, capital=10_000_000):
    nav = path.nav.to_numpy()
    drawdown = nav / np.maximum.accumulate(np.r_[capital, nav])[1:] - 1
    return {
        "weeks": len(nav) - 1,
        "total": nav[-1] / capital - 1,
        "vol": path.net.iloc[1:].std() * np.sqrt(52),
        "drawdown": drawdown.min(),
        "turnover": path.turnover.sum(),
        "fees": path.fee.sum() / capital,
        "exposure": (1 - path.cash / path.nav).iloc[:-1].mean(),
    }


def dependence(frame, downside, window=26):
    """Pairwise unconditional, downside and trailing correlations with row counts."""
    validate(frame)
    if not downside.index.equals(frame.index) or downside.isna().any() or window < 2:
        raise ValueError("invalid downside mask or window")
    rows = []
    for a, b in combinations(frame, 2):
        for name, df in (("all", frame), ("down", frame.loc[downside])):
            rows.append(
                {
                    "a": a,
                    "b": b,
                    "sample": name,
                    "n": len(df),
                    "corr": df[a].corr(df[b]) if len(df) > 1 else np.nan,
                }
            )
        for d, c in frame[a].rolling(window).corr(frame[b]).iloc[window - 1 :].items():
            rows.append({"a": a, "b": b, "sample": str(d.date()), "n": window, "corr": c})
    return pd.DataFrame(rows)
