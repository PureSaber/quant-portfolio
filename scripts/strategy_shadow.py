"""Separate, synthetic A-share lot-size stress using paper-sim's batch replay."""

import json
from decimal import Decimal
from importlib.resources import files

from quant_paper_sim import engine as paper
from quant_paper_sim.instrument_catalog import _catalog_from_payload
from quant_paper_sim.models import SignalBundle, TargetPosition


def shadow(path, targets, out):
    # Local fixture aliases are never resolved to underlying market securities.
    symbols = {"cn": "600991", "cta": "600992", "arb": "600993"}
    seed = files("quant_paper_sim").joinpath("data/cn_a_core_fixture_v1.json")
    template = json.loads(seed.read_bytes())
    template["logical_id"] = "synthetic-strategy-lot-test"
    template["records"] = [
        dict(
            template["records"][0],
            provider_symbol=k,
            instrument_id="CN.XSHG." + k,
            native_symbol=k + ".XSHG",
            available_at="2020-01-01T00:00:00+00:00",
            effective_from="2020-01-01T00:00:00+00:00",
        )
        for k in symbols.values()
    ]
    catalog = _catalog_from_payload(template)
    config = paper._execution_config(
        {
            "instrument_rule_profile": paper.INSTRUMENT_RULE_PROFILE_VERSION,
            "commission_rate": "0.0005",
            "stamp_duty_rate": "0",
        },
        catalog,
    )
    log = paper.new_log(initial_cash=Decimal(10000000), execution_config=config)
    for date, w in targets.items():
        signals = SignalBundle(
            as_of=str(date.date()),
            regime_scale=float(sum(w)),
            cash_reserve=0.01,
            targets=[
                TargetPosition(symbol, float(weight), round(path.loc[date, "price_" + key], 2))
                for (key, symbol), weight in zip(symbols.items(), w, strict=True)
            ],
        )
        log["steps"].append(
            paper._step_record(
                signals,
                source={
                    "kind": "python_api",
                    "path": "synthetic_strategy_lots",
                    "sha256": paper.sha256_payload(signals.to_dict()),
                    "market_data_semantics": "paper_research_close_not_live",
                },
                catalog=catalog,
                execution_config=config,
            )
        )
    log = paper.seal_log(log)
    compiled = paper._compile(log, catalog)
    for step, view in zip(log["steps"], compiled.steps, strict=True):
        step["replay_evidence"] = {
            "fill_ids": list(view.fill_ids),
            "event_ids": list(view.event_ids),
        }
    log["steps"][-1]["cumulative_result"] = paper.execution_payload(
        compiled.runtime.engine.artifacts.result, version=paper.SCHEMA_VERSION
    )
    log = paper.seal_log(log)
    compiled = paper._compile(log, catalog)
    state = paper._portfolio_from(compiled, log, log["steps"][-1]["as_of"])
    out.mkdir()
    paper._commit(
        paper.StatePaths(out.resolve()), log, compiled, state, paper._latest_trades(compiled)
    )
    (out / "synthetic_catalog.json").write_text(json.dumps(template), encoding="utf8")
    (out / "synthetic_aliases.json").write_text(json.dumps(symbols), encoding="utf8")
    prices = {v: path.iloc[-1]["price_" + k] for k, v in symbols.items()}
    return state.cash + sum(item.shares * prices[item.symbol] for item in state.holdings)


if __name__ == "__main__":
    import sys
    from pathlib import Path

    import pandas as pd

    folder = Path(sys.argv[1])
    summary = []
    paths = pd.read_csv(folder / "paths.csv", parse_dates=["date"]).set_index("date")
    for seg in ("history", "review"):
        targets = pd.read_csv(folder / f"{seg}_targets.csv", parse_dates=["date"]).set_index("date")
        for name in ("budget", "equal"):
            sample = paths.query("mode=='cny' and segment==@seg and policy==@name")
            signals = {
                d: w.to_numpy()
                for d, w in targets.query("policy==@name")[["cn", "cta", "arb"]].iterrows()
            }
            nav = shadow(sample, signals, folder / seg / ("synthetic_100_" + name))
            summary.append(
                {
                    "segment": seg,
                    "policy": name,
                    "steps": len(signals),
                    "mark": nav,
                    "delta": nav - sample.nav.iloc[-1],
                }
            )
    pd.DataFrame(summary).to_csv(folder / "lot_stress.csv", index=False)
