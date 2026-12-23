"""Read local research artifacts. No network access, credentials or real accounts."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import risk_study as cta
from strategy_holdings import reconstruct

PERIODS = {
    "history": ("three", "2023-05-12", "2025-12-12"),
    "review": ("expand", "2026-01-16", "2026-09-18"),
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return pd.read_csv(path, parse_dates=["date"]).set_index("date")


def currency(charts):
    def leg(symbol):
        data = json.loads((charts / (symbol + "=X.json")).read_bytes())["chart"]["result"][0]
        return pd.Series(
            data["indicators"]["quote"][0]["close"],
            index=pd.to_datetime(data["timestamp"], unit="s").normalize(),
        )

    return (leg("HKD") / leg("CNYHKD")).dropna()


def weekly(series, grid):
    if (
        not series.index.is_unique
        or not series.index.is_monotonic_increasing
        or series.isna().any()
        or (series <= 0).any()
    ):
        raise ValueError("invalid index levels")
    levels = series.resample("W-FRI").last().reindex(grid)
    if levels.ffill(limit=1).isna().any() or pd.isna(levels.iloc[-1]):
        raise ValueError("missing endpoint or more than one unmarked week")
    return levels.ffill(), levels.isna()


def metals(work, root, nav):
    rules = json.loads((root / "shfe_rules.json").read_bytes())
    frames = cta.panels(work / "expand/cta", rules)
    positions = (
        read(root / "runs/third-final/lots.csv").query("strategy=='vol9'").drop(columns="strategy")
    )
    net, _fees, margin, qty = cta.account(frames, positions.shift(-2, fill_value=0), rules)
    np.testing.assert_allclose(qty, positions)
    np.testing.assert_allclose(10_000_000 + net.sum(axis=1).cumsum(), nav.vol9, rtol=0, atol=0.001)
    return net, margin


def industry_map(root, industry):
    pos = pd.read_csv(root / "base/positions.csv", dtype={"symbol": str}, parse_dates=["date"])
    hist = pd.read_csv(industry, dtype={"asset": str}).rename(columns={"asset": "symbol"})
    hist["published"] = (
        pd.to_datetime(hist.available_at, utc=True)
        .dt.tz_convert("Asia/Shanghai")
        .dt.tz_localize(None)
    )
    joined = pd.merge_asof(
        pos.sort_values("date"),
        hist.sort_values("published"),
        by="symbol",
        left_on="date",
        right_on="published",
        allow_exact_matches=False,
    )
    joined["industry"] = joined.industry.fillna("unknown")
    by = joined.groupby(["date", "industry"]).value.sum().unstack(fill_value=0)
    return by.div(read(root / "base/nav.csv").nav.reindex(by.index), axis=0)


def sources(work, repos, industry, out):
    charts = work / "phase4/markets/v1/raw/charts"
    sh = repos / "quant-cta"
    base = sh / "runs/third-final"
    arb = work / "stat-arb-dev/outputs/risks2/holdout_liquid"
    crypto = repos / "quant-crypto-research/runs/third-final/daily.csv"
    files = [
        base / "nav.csv",
        base / "lots.csv",
        industry,
        sh / "shfe_rules.json",
        sh / "risk_study.py",
        crypto,
        work / "us-v2/continuous_nav.csv",
        work / "us/nav.csv",
        work / "regime-timing/hs300-daily.csv",
        charts / "HKD=X.json",
        charts / "CNYHKD=X.json",
        arb / "daily.csv",
        arb / "pairs.csv",
        work / "expand/cn/holdings-at-signal.csv",
    ]
    files += [
        work / "expand/cta" / f
        for f in ("long-1x-ledger.csv", "multi-1x-ledger.csv", "bars.parquet")
    ]
    fx = currency(charts)
    nav = read(base / "nav.csv")
    net, margin = metals(work, sh, nav)
    net.assign(margin=margin).to_csv(out / "cta_ledger.csv")
    stat = read(arb / "daily.csv").query("selection=='corr' and gate=='none' and scenario=='next'")
    files.extend(reconstruct(work, out, stat))
    if stat.stale.sum() or not stat.index.is_unique:
        raise ValueError("invalid baseline data")
    us = pd.read_csv(work / "us-v2/continuous_nav.csv", parse_dates=["session"]).set_index(
        "session"
    )
    panel = pd.DataFrame()
    for key, (src, first, last) in PERIODS.items():
        root = work / src / "cn"
        grid = pd.date_range(first, last, freq="W-FRI")
        files.extend([root / "base/nav.csv", root / "base/positions.csv"])
        china = read(root / "base/nav.csv")
        series = {
            "cn": china.nav,
            "benchmark": china.benchmark,
            "cta": nav.vol9,
            "carry": nav.vol_carry,
            "arb": (1 + stat.net).cumprod(),
            "spy": read(work / "us/nav.csv").spy,
            "fx": fx,
        }
        marks, closed = {}, {}
        for name, s in series.items():
            marks[name], closed[name] = weekly(s, grid)
        df = pd.DataFrame(marks)
        df["closed"] = pd.DataFrame(closed)[["cn", "cta", "arb", "fx"]].any(axis=1)
        df["us"] = (
            us.original_standard.resample("W-FRI").last().where(lambda s: s.index <= us.index.max())
        )
        df["segment"] = key
        df["margin_fraction"] = margin.resample("W-FRI").last().ffill() / df.cta
        for label, products in (("gold", ["au"]), ("metals", ["au", "ag"])):
            pnl = net[products].sum(axis=1).cumsum().resample("W-FRI").last().ffill()
            df[label] = pnl.reindex(grid).diff() / df.cta.shift()
        panel = pd.concat([panel, df])
        industry_map(root, industry).loc[first:last].to_csv(out / (key + "_industry.csv"))
    panel.to_csv(out / "inputs.csv", index_label="date")
    diagnostic = []
    for year in (2024, 2025):
        f = sh / f"runs/vx{year}/multi-1x/nav.csv"
        files.append(f)
        idx = read(f).nav.resample("W-FRI").last()
        diagnostic.append(idx.pct_change(fill_method=None).iloc[1:-1])
    extra = pd.DataFrame({"vx": pd.concat(diagnostic)})
    raw = read(crypto).query("asset in ['BTC','ETH'] and policy=='net'")
    if len(raw) != 720 or raw.index.nunique() != 360:
        raise ValueError("incomplete crypto sample")
    raw.index = raw.index.tz_localize(None)
    basis = raw.groupby(level=0).mean(numeric_only=True)
    for name, pnl in (
        ("crypto", basis.net_bp),
        ("crypto5", basis.net_bp - 200 * basis.capital_years),
    ):
        extra = extra.join(
            (pnl.resample("W-FRI").sum().iloc[1:-1] / 10000).rename(name), how="outer"
        )
    extra.to_csv(out / "satellites.csv", index_label="date")
    style = read(work / "regime-timing/hs300-daily.csv")
    daily = style.set_index(pd.to_datetime(style.return_date))
    timing = (1 + daily[["full_net", "rules_net"]]).resample("W-FRI").prod(min_count=1) - 1
    timing["rules_weight"] = daily.rules_weight.resample("W-FRI").mean()
    timing = timing.loc[: daily.index.max()]
    pairs = pd.read_csv(arb / "pairs.csv").query("selection=='corr'").copy()
    pairs[["asof", "y", "x", "same_issuer", "momentum_60d", "volatility_60d", "factor_gap"]].to_csv(
        out / "pair_style.csv", index=False
    )
    hold = pd.read_csv(work / "expand/cn/holdings-at-signal.csv").query("variant=='base'")
    hold.groupby("asof")[["mom", "lowvol", "value"]].mean().to_csv(out / "cn_style.csv")
    timing.to_csv(out / "timing.csv", index_label="date")
    hashes = {
        "/".join(f.parts[-4:]).replace(chr(92), "").removeprefix("../"): digest(f) for f in files
    }
    if len(hashes) != len(files):
        raise ValueError("ambiguous source names")
    (out / "sources.json").write_text(json.dumps(hashes, indent=2), encoding="utf8")
    return panel, extra, timing
