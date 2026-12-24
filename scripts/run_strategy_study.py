"""Run an offline multi-strategy comparison and reconcile the two paper policies."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from quant_risk_monitor.analytics import risk_contributions
from strategy_account import account, loss_limit
from strategy_inputs import PERIODS, sources
from strategy_report import report
from strategy_verify import studio, verify

from quant_portfolio.strategy_replay import dependence, metrics, plan, replay

CORE = ["cn", "cta", "arb"]


def matrix(df, mode):
    cols = CORE + ["benchmark", "carry", "spy", "fx", "us"]
    frame = df[cols].copy()
    if mode != "local":
        for k in ("arb", "us"):
            frame[k] *= frame.fx
    r = frame.pct_change(fill_method=None)
    r["metals"] = df.metals
    r["gold"] = df.gold
    r["other"] = r.cta - r.metals
    r["active"] = r.cn - r.benchmark
    r["arb_local"] = df.arb.pct_change(fill_method=None)
    r["fx_pnl"] = r.arb - r.arb_local
    return r.iloc[1:]


def bootstrap(a, b):
    # Paired circular four-week blocks, retaining opening fees once.
    n = len(a) - 1
    i = np.random.default_rng(231).integers(n, size=(3000, (n + 3) // 4))
    draws = ((i[:, :, None] + np.arange(4)) % n).reshape(len(i), -1)[:, :n]

    def total(p):
        return (1 + p.net.iloc[0]) * (1 + p.net.to_numpy()[1:][draws]).prod(axis=1)

    return np.quantile(total(a) - total(b), [0.025, 0.975])


def compare_paths(panel, mode, out):
    keys = CORE + ["us"] if mode == "four" else CORE
    last = None
    rows, paths, risks, budgets, checks, attribution = [], [], [], [], [], []
    for seg in PERIODS:
        df = panel.loc[panel.segment == seg].copy()
        if mode == "four":
            df = df.loc[: df.us.last_valid_index()]
        r = matrix(df, mode)
        r.to_csv(out / f"{seg}_{mode}_returns.csv")
        if mode == "cny":
            use = r.drop(columns="us")
            dependence(use, (r.cn + r.cta) < 0).to_csv(out / f"{seg}_dependence.csv", index=False)
            for t in range(26, len(r) + 1):
                risk = risk_contributions(
                    pd.Series(1 / 3, index=CORE), r[CORE].iloc[t - 26 : t].cov() * 52
                )
                risks.append(risk.assign(date=r.index[t - 1], segment=seg))
        history = r if last is None else pd.concat([last.tail(26), r])
        live = r[keys].reindex(df.index[27:] if last is None else df.index).copy()
        live.iloc[0] = 0
        last = r
        calendar = live.index[:-1]
        audit = []
        choices = plan(
            history[keys],
            history.benchmark,
            calendar,
            df.closed.loc[calendar],
            budget=lambda x, w, log=audit: loss_limit(x, w, log),
        )
        budgets.extend([dict(x, segment=seg) for x in audit])
        if mode == "cny":
            targets = []
            for date, items in choices.items():
                for policy, v in items.items():
                    targets.append(
                        dict(date=date, policy=policy, **dict(zip(keys, v, strict=True)))
                    )
            pd.DataFrame(targets).to_csv(out / f"{seg}_targets.csv", index=False)
        for bp in [0, 5, 15] if mode == "cny" else [5]:
            results = {}
            for policy in next(iter(choices.values())):
                orders = {d: v[policy] for d, v in choices.items()}
                results[policy] = replay(live, orders, fee_bp=bp, integer=True)
            if mode == "cny":
                orders = {d: v["equal"] for d, v in choices.items()}
                for name, key, values in (
                    ("usd_cash", "arb", r.fx),
                    ("no_metals", "cta", r.other),
                    ("half_fx", "arb", r.arb_local + 0.5 * r.fx_pnl),
                ):
                    scenario = live.copy()
                    scenario[key] = values.reindex(live.index)
                    scenario.iloc[0] = 0
                    results[name] = replay(scenario, orders, fee_bp=bp, integer=True)
            for policy in ("budget", "regime", "stacked", "vol"):
                # Descriptive control only. Match average target gross in hindsight.
                size = np.mean([v[policy].sum() for v in choices.values()])
                results[policy + "_constant"] = replay(
                    live,
                    {d: np.full(len(keys), size / len(keys)) for d in choices},
                    fee_bp=bp,
                    integer=True,
                )
            for policy, p in results.items():
                control = "cash_arb" if policy == "equal" else "equal"
                low, high = bootstrap(p, results[control])
                row = dict(
                    segment=seg,
                    mode=mode,
                    bp=bp,
                    policy=policy,
                    first=p.index[0],
                    last=p.index[-1],
                    **metrics(p),
                    control=control,
                    low=low,
                    high=high,
                )
                rows.append(row)
                if bp != 5 or policy in {"usd_cash", "no_metals", "half_fx"}:
                    continue
                paths.append(p.assign(policy=policy, segment=seg, mode=mode))
                pnl = p[["pnl_" + k for k in keys]].copy()
                pnl.columns = keys
                pnl["fees"] = -p.fee
                if mode == "cny":
                    pnl["fx_translation"] = (
                        p.weight_arb.shift().fillna(0)
                        * p.nav.shift().fillna(0)
                        * r.fx_pnl.reindex(p.index).fillna(0)
                    )
                    pnl["arb"] -= pnl.fx_translation
                    pnl["gold_silver"] = (
                        p.weight_cta.shift().fillna(0)
                        * p.nav.shift().fillna(0)
                        * r.metals.reindex(p.index).fillna(0)
                    )
                    pnl["cta"] -= pnl.gold_silver
                contributions = pnl.div(p.nav.shift(), axis=0).iloc[1:]
                if not np.isclose(pnl.sum().sum() / 1e7, row["total"], atol=1e-9):
                    raise RuntimeError("attribution mismatch")
                for name in pnl:
                    share = (
                        contributions[name].cov(p.net.iloc[1:]) / p.net.iloc[1:].var()
                        if p.net.iloc[1:].var() > 0
                        else np.nan
                    )
                    attribution.append(
                        {
                            "mode": mode,
                            "segment": seg,
                            "policy": policy,
                            "component": name,
                            "return_points": pnl[name].sum() / 1e7,
                            "variance_share": share,
                        }
                    )
                if mode == "cny" and policy in {"budget", "equal", "erc", "cash_arb"}:
                    checks.append(
                        dict(segment=seg, policy=policy, **account(p, keys, out / seg / policy))
                    )
    if risks:
        pd.concat(risks).to_csv(out / "rolling_risk.csv", index_label="strategy")
    pd.DataFrame(budgets).to_csv(out / f"{mode}_budgets.csv", index=False)
    return pd.DataFrame(rows), pd.concat(paths), pd.DataFrame(checks), pd.DataFrame(attribution)


def overlaps(panel, extra, timing, out):
    pairs, overlays = [], []
    for seg in PERIODS:
        df = panel[panel.segment == seg]
        x = matrix(df, "local").join(extra)
        x["base"] = (x.cn + x.cta) / 2
        x["us_active"] = x.us - x.spy
        x["cn_trend"] = (1 + x.benchmark).rolling(13).apply(np.prod).shift() - 1
        for a, b in [
            ("cn", "cta"),
            ("active", "cta"),
            ("active", "other"),
            ("gold", "vx"),
            ("metals", "vx"),
            ("carry", "crypto"),
            ("carry", "crypto5"),
            ("arb", "us"),
            ("arb", "active"),
            ("arb", "spy"),
            ("arb", "base"),
            ("fx", "base"),
        ]:
            d = x[[a, b, "cn"]].dropna() if a != "cn" else x[[a, b]].dropna()
            if len(d) < 5:
                continue
            down = d[d.cn < 0]
            pairs.append(
                {
                    "segment": seg,
                    "a": a,
                    "b": b,
                    "n": len(d),
                    "corr": d[a].corr(d[b]),
                    "down_n": len(down),
                    "down_corr": down[a].corr(down[b]) if len(down) > 2 else None,
                    "both_negative": int(((d[a] < 0) & (d[b] < 0)).sum()),
                }
            )
        # Compare observed daily index timing to an independent portfolio overlay.
        z = timing.reindex(x.index).dropna()
        t = matrix(df, "cny")[CORE].mean(axis=1)
        scale = (0.06 / (t.rolling(13).std() * np.sqrt(52))).clip(upper=1).shift(2)
        z = z.join(scale.rename("cap")).dropna()
        z = z.join(matrix(df, "cny")[["cta", "arb"]])
        for name in ("none", "timing", "global", "both"):
            timing_on = name in ("timing", "both")
            global_on = name in ("global", "both")
            cap = z.cap if global_on else pd.Series(1.0, index=z.index)
            cn = z.rules_net if timing_on else z.full_net
            net = (cn + z.cta + z.arb) * cap / 3
            net -= cap.diff().abs().fillna(0) * 0.0005
            value = (1 + net).cumprod()
            overlays.append(
                {
                    "segment": seg,
                    "name": name,
                    "n": len(z),
                    "overlap": int(((z.cap < 1) & (z.rules_weight < 1 - 1e-6)).sum()),
                    "total": value.iloc[-1] - 1,
                    "drawdown": (value / value.cummax().clip(lower=1) - 1).min(),
                    "vol": net.std() * np.sqrt(52),
                }
            )
        x.to_csv(out / f"{seg}_exposures.csv")
    pd.DataFrame(pairs).to_csv(out / "overlap.csv", index=False)
    pd.DataFrame(overlays).to_csv(out / "timing_ablation.csv", index=False)


def run(work, repos, industry, out, paper_exec):
    out.mkdir(parents=True)
    panel, extra, timing = sources(work, repos, industry, out)
    overlaps(panel, extra, timing, out)
    result = [compare_paths(panel, mode, out) for mode in ("local", "cny", "four")]
    for name, frames in zip(
        ("comparison", "paths", "accounts", "attribution"), zip(*result, strict=True), strict=True
    ):
        pd.concat(frames).to_csv(out / (name + ".csv"), index=name == "paths")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(paper_exec.resolve() / "src") + os.pathsep + env.get("PYTHONPATH", "")
    subprocess.run(
        [sys.executable, str(Path(__file__).with_name("strategy_shadow.py")), str(out)],
        env=env,
        check=True,
    )
    verify(out)
    report(out)
    studio(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "repos", "industry", "out", "paper_exec"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
