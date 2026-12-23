"""Reproducible allocation example using only synthetic weekly returns."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from quant_portfolio.strategy_replay import dependence, metrics, plan, replay

POLICIES = (
    "equal",
    "inverse",
    "erc",
    "minvar",
    "hrp",
    "diversify",
    "vol",
    "regime",
    "cash_relative",
    "drop_relative",
    "cash",
)


def synthetic_returns():
    dates = pd.date_range("2020-01-03", periods=131, freq="W-FRI", name="date")
    rng = np.random.default_rng(731)
    shocks = rng.standard_normal((4, len(dates)))
    market = pd.Series(0.001 + 0.018 * shocks[0], index=dates, name="benchmark")
    market.iloc[55:65] -= 0.025
    market.iloc[65:75] += 0.018
    returns = pd.DataFrame(
        {
            "equity": 0.9 * market + 0.008 * shocks[1],
            "trend": 0.0006 - 0.15 * market + 0.012 * shocks[2],
            "relative": 0.0003 + 0.004 * shocks[3],
        }
    )
    return returns, market


def run(out: Path):
    out.mkdir(parents=True, exist_ok=False)
    returns, market = synthetic_returns()
    calendar = returns.index[26:-1]
    closed = pd.Series(False, index=calendar)
    schedule = plan(returns, market, calendar, closed)
    live = returns.iloc[26:].copy()
    live.iloc[0] = 0  # Opening mark. First return earned one week later.
    returns.join(market).to_csv(out / "synthetic_returns.csv")
    dependence(live.iloc[1:], market.iloc[27:] < 0).to_csv(out / "correlations.csv", index=False)
    rows, paths = [], []
    for name in POLICIES:
        orders = {date: choices[name] for date, choices in schedule.items()}
        path = replay(live, orders, integer=True)
        rows.append({"policy": name, **metrics(path)})
        paths.append(path.assign(policy=name))
    pd.concat(paths).to_csv(out / "paths.csv")
    summary = pd.DataFrame(rows).set_index("policy")
    summary.to_csv(out / "comparison.csv")
    print("SYNTHETIC DEMONSTRATION | 104 weekly returns | 5 bp per side")
    print(summary[["total", "vol", "drawdown", "fees"]].to_string(float_format="{:.2%}".format))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    run(parser.parse_args().out)
