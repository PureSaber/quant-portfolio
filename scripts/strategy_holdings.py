"""Reconstruct daily US pair targets and check them against the archived account."""

import numpy as np
import pandas as pd
from quant_stat_arb.config import load_yaml, resolve_config
from quant_stat_arb.holdout import FORMATION, GAP, PERIODS, TRADE, account, pair_plans
from quant_stat_arb.neutral import apply_market_model, fit_market_model


def reconstruct(work, out, baseline):
    root = work / "stat-arb-dev"
    universe = root / "outputs/wide/holdout/universe.csv"
    selected = root / "outputs/wide/holdout/pairs.csv"
    config = root / "configs/synthetic.yaml"
    price = work / "us/prices.parquet"
    prices = pd.read_parquet(price, columns=["close"]).close.unstack("symbol").sort_index()
    cfg = resolve_config(load_yaml(config))
    pairs = pd.read_csv(selected).query("group=='corr'")
    members = pd.read_csv(universe, dtype={"sector": str}, parse_dates=["start"])
    dates = prices.loc[slice(*PERIODS["holdout"])].index
    targets, industries, styles = [], [], []
    for fold, m in members.groupby("fold"):
        labels = m.set_index("symbol").sector
        start = prices.index.get_loc(m.start.iloc[0])
        stop = min(start + TRADE, prices.index.get_loc(dates[-3]))
        frame = prices.iloc[start - FORMATION - GAP : stop][[*labels.index, "SPY"]].ffill()
        train = frame.iloc[:FORMATION]
        alpha, beta = fit_market_model(train[labels.index], train.SPY)
        residual = apply_market_model(frame[labels.index], frame.SPY, alpha, beta)
        rows = pairs.loc[pairs.fold == fold, ["y", "x", "alpha", "beta"]]
        plans, _ = pair_plans(
            list(rows.itertuples(index=False, name=None)),
            residual,
            labels.to_dict(),
            beta,
            cfg["trade"],
            cfg["book"],
            "corr",
        )
        w = plans["corr_rearm"][0]
        targets.append(w)
        stock = w[labels.index]
        sector = stock.T.groupby(labels).sum().T
        industries.append(sector)
        momentum = train[labels.index].iloc[-1] / train[labels.index].iloc[-61] - 1
        volatility = train[labels.index].pct_change(fill_method=None).tail(60).std()
        styles.append(
            pd.DataFrame(
                {
                    "gross": w.abs().sum(axis=1),
                    "max_sector_net": sector.abs().max(axis=1),
                    "beta": stock @ pd.Series(beta) + w.SPY,
                    "momentum_rank": stock @ (momentum.rank(pct=True) - 0.5),
                    "volatility_rank": stock @ (volatility.rank(pct=True) - 0.5),
                }
            )
        )
    orders = pd.concat(targets).reindex(dates).fillna(0.0)
    ledger = account(
        prices.loc[dates, orders.columns],
        orders.to_numpy(),
        np.ones(len(dates), bool),
        cfg["costs"],
        1,
        1,
    )
    pd.testing.assert_index_equal(ledger.index, baseline.index, check_names=False)
    np.testing.assert_allclose(
        ledger[["net", "exposure", "turnover"]],
        baseline[["net", "exposure", "turnover"]],
        atol=1e-8,
        rtol=0,
    )
    pd.concat(industries).fillna(0).to_csv(out / "arb_industry.csv", index_label="signal")
    pd.concat(styles).to_csv(out / "arb_style.csv", index_label="signal")
    return [price, universe, selected, config]
