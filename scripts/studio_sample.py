"""Create offline synthetic strategy inputs in a NEW directory only."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def generate(target):
    dates = pd.date_range("2025-01-03", periods=44, freq="W-FRI", name="date")
    rng = np.random.default_rng(1225)
    series = pd.DataFrame(
        rng.normal(0.001, 0.012, (len(dates), 6)),
        index=dates,
        columns=["cn", "cta", "arb", "us", "carry", "benchmark"],
    )
    inputs = (1 + series).cumprod()
    inputs["fx"] = 7.0
    inputs["segment"] = "history"
    inputs["closed"] = False
    request = {
        "kind": "portfolio",
        "keys": ["cn", "cta", "arb"],
        "method": "budget",
        "segment": "history",
        "fee": 5,
        "capital": 1000000,
        "interval": 4,
        "budget": 3,
    }
    target.mkdir(parents=True, exist_ok=False)
    inputs.to_csv(target / "inputs.csv")
    (target / "request.json").write_text(json.dumps(request, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    generate(parser.parse_args().target)
