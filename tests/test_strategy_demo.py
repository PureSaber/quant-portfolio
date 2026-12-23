from pathlib import Path
from runpy import run_path

import numpy as np
import pandas as pd
import pytest


def test_strategy_demo(tmp_path):
    example = Path(__file__).resolve().parents[1] / "scripts" / "run_strategy_demo.py"
    demo = run_path(str(example))
    out = tmp_path / "demo"
    demo["run"](out)
    result = pd.read_csv(out / "comparison.csv", index_col="policy")
    assert len(result) == 11
    assert (result.weeks == 104).all()
    assert result.loc["cash", "total"] == 0
    assert result.loc["equal", "fees"] > 0
    paths = pd.read_csv(out / "paths.csv")
    assert (paths.cash >= 0).all()
    assert (paths.groupby("policy").size() == 105).all()
    last = paths.groupby("policy").nav.last().reindex(result.index)
    np.testing.assert_allclose(last / 10_000_000 - 1, result.total, atol=1e-12)
    assert len(pd.read_csv(out / "synthetic_returns.csv")) == 131
    assert len(pd.read_csv(out / "correlations.csv").query("sample == 'down'")) == 3
    with pytest.raises(FileExistsError):
        demo["run"](out)
