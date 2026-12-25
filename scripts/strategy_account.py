"""One continuous CNY book of synthetic strategy units, with paper-sim projections."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pandas as pd
from quant_execution.continuous import SharedCapitalAccount
from quant_paper_sim.engine import append_nav, save_portfolio, write_holdings_csv
from quant_paper_sim.models import Holding, PortfolioState
from quant_risk_monitor.allocation import allocate_budget
from quant_studio.nav import comparison_fragment, parse_nav_csv

from quant_portfolio.continuous_study import _account


def loss_limit(sample, weights, audit, *, limit_fraction=0.03):
    # Chain only observed increments. No return assigned to the calendar gap.
    levels = (1 + sample).cumprod()
    baseline = (sample.index[0] - pd.Timedelta(weeks=1)).tz_localize("UTC")
    history = [{"as_of": baseline, "nav": {k: 1 for k in sample}}]
    for t, row in levels.iterrows():
        history.append({"as_of": t.tz_localize("UTC"), "nav": row.to_dict()})
    shares, info = allocate_budget(
        {k: Decimal(1) / len(sample.columns) for k in sample},
        history,
        history[-1]["as_of"],
        window=len(sample),
        volatility_floor="0.001",
    )
    # Loss is the largest observed one-week decline. Never increase exposure.
    shock = (-sample.min()).clip(lower=0.001)
    for i, k in enumerate(sample):
        limit = limit_fraction * float(shares[k])
        weights[i] = min(weights[i], limit / shock[k])
        audit.append(
            {
                "signal": sample.index[-1],
                "strategy": k,
                "method": info["method"],
                "share": float(shares[k]),
                "limit": limit,
                "shock": shock[k],
                "target": weights[i],
            }
        )
    return weights


def account(path, keys, out, fee_bp=5, capital=10_000_000):
    out.mkdir(parents=True)
    template = Path(__file__).resolve().parents[1] / "examples/continuous/plan.json"
    plan = json.loads(template.read_bytes())
    opened = (path.index.min() - pd.Timedelta(days=1)).strftime("%Y-%m-%dT00:00:00Z")
    unit = dict(
        plan["instruments"][0],
        settlement_currency="CNY",
        available_at=opened,
        effective_from=opened,
        price_tick={"units": 1, "scale": 8},
    )
    plan.update(
        instruments=[dict(unit, instrument_id=k, native_symbol=k) for k in keys],
        opened_at=opened,
        base_currency="CNY",
        owners={k: "portfolio" for k in keys},
        allocations={"portfolio": {"CNY": str(capital)}},
    )
    book: SharedCapitalAccount = _account(plan)
    rates = Decimal(str(fee_bp)) / 10000
    errors = []
    for day, row in path.iterrows():
        at = day.strftime("%Y-%m-%dT23:59:00Z")
        marks = {k: format(row["price_" + k], ".8f") for k in keys}
        events = [{"kind": "mark", "instrument_id": k, "price": p} for k, p in marks.items()]
        for k in sorted(keys, key=lambda k: row["trade_" + k]):
            q = int(row["trade_" + k])
            if q != row["trade_" + k]:
                raise ValueError("integer shares required")
            if q:
                fee = (abs(q) * Decimal(marks[k]) * rates).quantize(Decimal("0.00000001"))
                events.append(
                    {
                        "kind": "fill",
                        "instrument_id": k,
                        "price": marks[k],
                        "sleeve": "portfolio",
                        "quantity": str(q),
                        "fee": format(fee, "f"),
                        "settles_at": at,
                    }
                )
        for seq, event in enumerate(events, 1):
            book.apply(
                dict(event, event_id=f"{day.date()}-{seq}", sequence=seq, at=at, available_at=at)
            )
        snapshot = book.ledger.snapshot(book.last_key[0])
        cash = float(book.liquidity()["CNY"])
        holdings = [
            Holding(k, int(v.to_decimal()), float(marks[k])) for k, v in snapshot.positions.items()
        ]
        state = PortfolioState(str(day.date()), cash, holdings, capital)
        errors.append(
            max(
                abs(float(snapshot.nav.to_decimal()) - row.nav),
                abs(state.nav - row.nav),
                abs(cash - row.cash),
            )
        )
        if cash < 0 or errors[-1] > 0.01:
            raise ArithmeticError(f"unreconciled book on {day}: {errors[-1]}")
        append_nav(out / "nav.csv", state)
    save_portfolio(out / "portfolio.json", state)
    write_holdings_csv(out / "holdings.csv", state)
    result = book.report()
    if result["pending"] or any(e["margin_call"] for e in result["history"]):
        raise ArithmeticError("settlement or cash shortfall")
    result.update(
        instrument_semantics="synthetic_strategy_units", sample_kind="retrospective", fee_bp=fee_bp
    )
    setup = {
        k: plan[k]
        for k in (
            "opened_at",
            "instruments",
            "owners",
            "allocations",
            "base_currency",
            "opening_fx",
        )
    }
    (out / "configuration.json").write_text(json.dumps(setup), encoding="utf8")
    (out / "ledger.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf8")
    (out / "checkpoint.json").write_text(json.dumps(book.checkpoint()), encoding="utf8")
    return {
        "orders": sum(e["kind"] == "fill" for e in result["events"]),
        "error": max(errors),
        "cash": cash,
        "nav": state.nav,
    }


def compare(folder):
    def series(name):
        return parse_nav_csv(folder / name / "nav.csv", initial_nav="10000000")

    return comparison_fragment(
        series("budget"),
        series("equal"),
        benchmark_label="资金等权",
        currency="CNY",
        strategy_label="动态损失预算",
        comparison_title="同一资金规模的两条模拟路径",
    )
