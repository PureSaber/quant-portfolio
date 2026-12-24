"""Verify account identities independently and build two declared Studio run bundles."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from quant_studio.nav import collect_outputs

from quant_portfolio.continuous_study import _account


def verify(out: Path):
    paths = pd.read_csv(out / "paths.csv")
    summary = pd.read_csv(out / "comparison.csv")
    if summary.duplicated(["policy", "mode", "segment", "bp"]).any():
        raise ValueError("duplicate policy comparisons")
    main = paths.query("mode=='cny'")
    checks = []
    for (period, name), p in main.groupby(["segment", "policy"]):
        capital = 10_000_000
        previous = p.nav.shift(fill_value=capital)
        np.testing.assert_allclose(
            p.nav - previous, p.filter(regex="^pnl_").sum(axis=1) - p.fee, atol=1e-6
        )
        np.testing.assert_allclose(
            p.nav,
            p.cash + sum(p["units_" + k] * p["price_" + k] for k in ("cn", "cta", "arb")),
            atol=1e-6,
            rtol=0,
        )
        if p.cash.min() < 0:
            raise ValueError("negative cash")
        expected = summary.query("segment==@period and mode=='cny' and bp==5 and policy==@name")
        np.testing.assert_allclose(p.nav.iloc[-1] / capital - 1, expected.total.item(), atol=1e-10)
        folder = out / period / name
        if (folder / "checkpoint.json").exists():
            book = _account(json.loads((folder / "configuration.json").read_bytes()))
            book.restore(json.loads((folder / "checkpoint.json").read_bytes()))
            expected_nav = pd.read_csv(folder / "nav.csv")
            nav = pd.DataFrame(book.history)
            nav["date"] = nav["at"].str[:10]
            values = nav.groupby("date").nav.last().astype(float)
            if list(values.index) != list(expected_nav.date):
                raise ValueError("checkpoint calendar mismatch")
            np.testing.assert_allclose(values, expected_nav.nav, atol=1e-6, rtol=0)
            checks.append(
                {
                    "segment": period,
                    "policy": name,
                    "marks": len(values),
                    "max_error": max(abs(values.to_numpy() - p.nav.to_numpy())),
                }
            )
    if len(checks) != 8:
        raise ValueError("incomplete checkpoint set")
    pd.DataFrame(checks).to_csv(out / "restored.csv", index=False)


def studio(out: Path):
    for period in ("history", "review"):
        root = out / "studio" / period
        target = root / "strategy-output"
        target.mkdir(parents=True)
        for path in out.glob("*.csv"):
            shutil.copyfile(path, target / path.name)
        shutil.copyfile(out / "index.html", target / "report.html")
        for name, file in [("equal", "benchmark_nav.csv"), ("budget", "nav.csv")]:
            shutil.copyfile(out / period / name / "nav.csv", target / file)
        shutil.copyfile(out / period / "budget/holdings.csv", target / "holdings.csv")
        mapping = {
            name: name for name in ["nav.csv", "benchmark_nav.csv", "report.html", "holdings.csv"]
        }
        result = collect_outputs(root, root, [], result_files=mapping, initial_nav="10000000")
        (root / "bundle.json").write_text(
            json.dumps(
                {
                    "files": mapping,
                    "report": result,
                    "initial_nav": 10000000,
                    "base": "CNY",
                    "policy": "budget",
                    "benchmark": "equal",
                    "segment": period,
                },
                indent=2,
            ),
            encoding="utf8",
        )
