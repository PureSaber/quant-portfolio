"""Offline Studio bridge for dated strategy units, never broker orders."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quant_portfolio.strategy_replay import metrics, plan, replay

KEYS = ("cn", "cta", "arb", "us", "carry", "crypto")
METHODS = ("equal", "inverse", "erc", "minvar", "hrp", "vol", "budget", "manual")


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def number(v, lo, hi):
    v = float(v)
    if not lo <= v <= hi:
        raise ValueError(f"参数应在 {lo} 至 {hi} 之间")
    return v


def panel(data, keys, segment):
    if segment not in ("history", "review", "crypto"):
        raise ValueError("未知样本区间")
    if "crypto" in keys and segment != "crypto":
        raise ValueError("加密策略仅覆盖 2025 年，请选择共同区间")
    if segment == "crypto" and "crypto" not in keys:
        raise ValueError("请选择加密资金费策略或改用其他区间")
    inputs = data / "inputs.csv"
    df = pd.read_csv(inputs, index_col="date", parse_dates=True)
    if not df.index.is_unique or not df.index.is_monotonic_increasing:
        raise ValueError("输入日期重复或倒序")
    hashes = {inputs.name: digest(inputs)}

    def series(name):
        sub = df[df.segment == name].copy()
        if "us" in keys:
            sub = sub.loc[: sub.us.last_valid_index()]
        local = sub[["cn", "cta", "arb", "us", "carry", "benchmark"]].copy()
        local[["arb", "us"]] = local[["arb", "us"]].mul(sub.fx, axis=0)
        return local.pct_change(fill_method=None).iloc[1:], sub

    previous, _ = series("history")
    r, sub = series("review" if segment == "review" else "history")
    if segment == "crypto":
        src = data / "satellites.csv"
        hashes[src.name] = digest(src)
        crypto = pd.read_csv(src, index_col="date", parse_dates=True).crypto.dropna()
        if not crypto.index.is_unique:
            raise ValueError("资金费率日期重复")
        r["crypto"] = (1 + crypto) * (1 + sub.fx.pct_change(fill_method=None)) - 1
        r = r.loc[crypto.index.min() : crypto.index.max()]
    if (
        r[list(keys) + ["benchmark"]].isna().any().any()
        or (r.index.to_series().diff().dropna() != pd.Timedelta(weeks=1)).any()
    ):
        raise ValueError("共同交易周不完整，不能填补缺口")
    if segment == "review":
        history = pd.concat([previous.tail(26), r])
        live = r[list(keys)].reindex(sub.index).copy()
    else:
        history = r
        live = r[list(keys)].iloc[26:].copy()
    if len(live) < 3:
        raise ValueError("没有足够热身和测试数据")
    live.iloc[0] = 0
    return history, live, sub.closed.loc[live.index[:-1]], hashes


def portfolio(req, data, out):
    from strategy_account import account, loss_limit

    keys = req["keys"]
    if (
        not isinstance(keys, list)
        or not 2 <= len(keys) <= len(KEYS)
        or len(keys) != len(set(keys))
        or not set(keys) <= set(KEYS)
    ):
        raise ValueError("请至少选择两种不同策略")
    method = req["method"]
    if method not in METHODS:
        raise ValueError("无效配置方法")
    capital = int(req["capital"])
    number(capital, 10000, 1000000000)
    fee = number(req["fee"], 0, 100)
    period = number(req["interval"], 1, 13)
    if not period.is_integer():
        raise ValueError("调仓间隔应为整周")
    cap = number(req["budget"], 0.1, 20) / 100
    hist, live, closed, hashes = panel(data, keys, req["segment"])
    audit = []
    choices = plan(
        hist[keys],
        hist.benchmark,
        live.index[:-1],
        closed,
        interval=int(period),
        budget=lambda x, w: loss_limit(x, w, audit, limit_fraction=cap),
    )
    if method == "manual":
        weights = np.array([number(req["weights"][k], 0, 100) for k in keys]) / 100
        if not np.isclose(weights.sum(), 1, rtol=0, atol=1e-8):
            raise ValueError("所选策略的自定比例之和须为 100%")
    orders = {d: weights if method == "manual" else v[method] for d, v in choices.items()}
    baseline = {d: v["equal"] for d, v in choices.items()}
    actual = replay(live, orders, fee_bp=fee, capital=capital, integer=True)
    equal = replay(live, baseline, fee_bp=fee, capital=capital, integer=True)
    book = account(actual, keys, out / "account", fee_bp=fee, capital=capital)
    result = metrics(actual, capital)
    from quant_risk_monitor.analytics import risk_contributions

    result["baseline"] = metrics(equal, capital)["total"]
    result["fee_cash"] = float(actual.fee.sum())
    result["attribution"] = {k: float(actual["pnl_" + k].sum()) for k in keys}
    result["last_weights"] = {k: float(actual["weight_" + k].iloc[-1]) for k in keys}
    if (
        abs(
            sum(result["attribution"].values())
            - result["fee_cash"]
            - (actual.nav.iloc[-1] - capital)
        )
        > 0.01
    ):
        raise ArithmeticError("分项贡献未对平")
    risk_window = hist.loc[: live.index[-1], keys].tail(26)
    weights = pd.Series(result["last_weights"])
    if weights.sum() > 0:
        risk = risk_contributions(weights, risk_window.cov() * 52)
        risk.to_csv(out / "risk.csv", index_label="strategy")
        result["risk"] = risk.risk_contribution.to_dict()
    actual["equal"] = equal.nav
    actual.to_csv(out / "path.csv", index_label="date")
    pd.DataFrame.from_dict(orders, orient="index", columns=keys).to_csv(
        out / "targets.csv", index_label="date"
    )
    pd.DataFrame(audit).to_csv(out / "budget.csv", index=False)
    return {
        "kind": "portfolio",
        "seed": [[str(i.date()), *row.tolist()] for i, row in risk_window.iterrows()],
        "book": book,
        "metrics": result,
        "hashes": hashes,
        "chart": [[str(i.date()), v.nav, v.equal] for i, v in actual.iterrows()],
    }


def prediction(req, work, out):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from stock_trend.labels import make_labels
    from stock_trend.purged_cv import PurgedTimeSeriesSplit

    index = req["index"]
    if index not in ("hs300", "csi500", "csi1000"):
        raise ValueError("不支持的指数")
    horizon = int(req["horizon"])
    if horizon not in (1, 5, 10, 20):
        raise ValueError("预测天数无效")
    file = work / "regime-timing" / (index + "-daily.csv")
    raw = pd.read_csv(file, parse_dates=["return_date"]).set_index("return_date").market_return
    if raw.isna().any() or not raw.index.is_unique or not raw.index.is_monotonic_increasing:
        raise ValueError("指数收益序列缺失或日期异常")
    nav = (1 + raw).cumprod()
    x = pd.DataFrame(
        {
            "r1": raw,
            "r5": nav.pct_change(5),
            "r20": nav.pct_change(20),
            "vol": raw.rolling(20).std(),
        }
    )
    y = make_labels(nav, forward_days=horizon)
    x = x.loc[y.notna()].dropna()
    y = y.loc[x.index].astype(int)
    records = []
    for fold, (train, test) in enumerate(
        PurgedTimeSeriesSplit(5, label_horizon=horizon, embargo_days=1).split(x)
    ):
        if train[-1] + horizon >= test[0]:
            raise ValueError("标签时间重叠")
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
        model.fit(x.iloc[train], y.iloc[train])
        pred = model.predict_proba(x.iloc[test])[:, 1]
        records.append(
            pd.DataFrame(
                {
                    "fold": fold + 1,
                    "train_end": x.index[train[-1]],
                    "label_end": x.index[train[-1] + horizon],
                    "probability": pred,
                    "actual": y.iloc[test],
                    "baseline": int(y.iloc[train].mean() >= 0.5),
                },
                index=x.index[test],
            )
        )
    f = pd.concat(records)
    f.to_csv(out / "path.csv", index_label="date")
    return {
        "kind": "prediction",
        "hashes": {file.name: digest(file)},
        "count": len(f),
        "accuracy": float(((f.probability >= 0.5) == f.actual).mean()),
        "baseline": float((f.baseline == f.actual).mean()),
        "folds": [
            [
                int(i),
                str(g.label_end.iloc[0].date()),
                str(g.index[0].date()),
                str(g.index[-1].date()),
                len(g),
                float(((g.probability >= 0.5) == g.actual).mean()),
            ]
            for i, g in f.groupby("fold")
        ],
    }


def standalone(req, root, out):
    key = req["kind"]
    if key == "cta":
        file = root / "quant-cta/runs/fourth/nav.csv"
        df = pd.read_csv(file, index_col=0, parse_dates=True)
        column = req["cta"]
        if column not in ("vol9", "erc9", "ex_precious", "all_mom20"):
            raise ValueError("未知 CTA 策略")
        lines = df[[column, "vol9_5d"]].copy()
        lines = lines / lines.iloc[0]
    elif key == "crypto":
        file = root / "quant-crypto-research/runs/third-final/daily.csv"
        frame = pd.read_csv(file, parse_dates=["date"])
        asset = req["asset"]
        if asset not in ("BTC", "ETH"):
            raise ValueError("未知品种")
        series = frame.loc[frame.asset == asset].pivot(
            index="date", columns="policy", values="net_bp"
        )
        # dynamic_carry reports daily P&L in basis points of fixed starting capital.
        lines = 1 + series[["net", "reset"]].cumsum(skipna=False) / 10000
        lines.loc[lines.index.min() - pd.Timedelta(days=1)] = 1
        lines = lines.sort_index()
    else:
        raise ValueError("未知研究类型")
    if (
        not lines.index.is_unique
        or not lines.index.is_monotonic_increasing
        or not np.isfinite(lines).all().all()
    ):
        raise ValueError("策略序列不完整")
    lines.to_csv(out / "path.csv")
    return {
        "kind": key,
        **({"pnl_basis": "fixed_capital"} if key == "crypto" else {}),
        "hashes": {file.name: digest(file)},
        "chart": [
            [str(i.date()), a, b] for i, (a, b) in zip(lines.index, lines.values, strict=True)
        ],
    }


def forward(req, out):
    """Start a fresh week-end strategy-unit account. Replay only observed levels."""
    from strategy_account import account, loss_limit

    parent = out.parent.parent
    config = json.loads((parent / "request.json").read_text("utf8"))
    prior = json.loads((parent / "result.json").read_text("utf8"))
    if config["kind"] != "portfolio" or not prior.get("seed"):
        raise ValueError("请重新运行组合并保留近期风险估计样本")
    keys = config["keys"]
    previous = []
    for folder in sorted(out.parent.glob("????-??-??")):
        previous.append(json.loads((folder / "request.json").read_text("utf8")))
    samples = previous + [req]
    dates = pd.DatetimeIndex([s["date"] for s in samples])
    if (dates.dayofweek != 4).any() or (
        dates.to_series().diff().iloc[1:] != pd.Timedelta(weeks=1)
    ).any():
        raise ValueError("观察期不连续，保留旧台账，请重新运行方案开始新的观察")
    levels = pd.DataFrame(
        [{k: number(s["levels"][k], 1e-10, 1e12) for k in keys} for s in samples],
        index=dates,
    )
    live = levels.pct_change(fill_method=None)
    live.iloc[0] = 0
    rows = prior["seed"]
    seed = pd.DataFrame(
        [r[1:] for r in rows], index=pd.to_datetime([r[0] for r in rows]), columns=keys
    )
    if seed.index.max() >= dates[0]:
        raise ValueError("起始观察时间不晚于历史输入")
    hist = pd.concat([seed, live.iloc[1:]])
    audit = []
    schedule = plan(
        hist,
        pd.Series(0.0, index=hist.index),
        dates,
        pd.Series(False, index=dates),
        interval=int(config["interval"]),
        budget=lambda x, w: loss_limit(x, w, audit, limit_fraction=float(config["budget"]) / 100),
    )
    method = config["method"]
    orders = {
        d: (
            [float(config["weights"][k]) / 100 for k in keys]
            if method == "manual"
            else item[method]
        )
        for d, item in schedule.items()
    }
    capital = int(config["capital"])
    fee = float(config["fee"])
    path = replay(live, orders, fee_bp=fee, capital=capital, integer=True)
    if previous:
        last = out.parent / previous[-1]["date"]
        old = pd.read_csv(last / "path.csv", index_col=0, parse_dates=True)
        pd.testing.assert_frame_equal(
            old,
            path.iloc[:-1],
            check_names=False,
            check_freq=False,
            atol=1e-7,
            rtol=1e-11,
        )
    book = account(path, keys, out / "account", fee_bp=fee, capital=capital)
    path.to_csv(out / "path.csv", index_label="date")
    return {
        "kind": "observation",
        "book": book,
        "observations": len(samples),
        "date": req["date"],
        "fee": float(path.fee.iloc[-1]),
        "nav": float(path.nav.iloc[-1]),
        "initial": capital,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--data", type=Path, help="Folder containing weekly portfolio inputs")
    args = parser.parse_args()
    out = args.out
    req = json.loads((out / "request.json").read_text("utf8"))
    if req["kind"] == "portfolio":
        result = portfolio(req, args.data or args.work / "portfolio-study-1216", out)
    elif req["kind"] == "observation":
        result = forward(req, out)
    elif req["kind"] == "prediction":
        result = prediction(req, args.work, out)
    else:
        result = standalone(req, Path(__file__).resolve().parents[2], out)
    result["program_sha256"] = digest(Path(__file__))
    (out / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2), "utf8"
    )


if __name__ == "__main__":
    main()
