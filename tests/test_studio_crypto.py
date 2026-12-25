from pathlib import Path
from runpy import run_path

import pandas as pd
import pytest


def test_crypto_uses_fixed_capital_and_keeps_initial_point(tmp_path, monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    standalone = run_path(str(scripts / "studio_replay.py"))["standalone"]
    root = tmp_path / "quant-crypto-research/runs/third-final"
    root.mkdir(parents=True)
    (root / "daily.csv").write_text(
        "date,asset,policy,net_bp\n"
        "2025-01-02,BTC,net,1000\n2025-01-02,BTC,reset,-500\n"
        "2025-01-03,BTC,net,-1000\n2025-01-03,BTC,reset,500\n"
    )
    result = standalone({"kind": "crypto", "asset": "BTC"}, tmp_path, tmp_path)
    assert result["pnl_basis"] == "fixed_capital"
    assert result["chart"][0] == ["2025-01-01", 1, 1]
    assert result["chart"][1][1:] == pytest.approx([1.1, 0.95])
    assert result["chart"][2] == ["2025-01-03", 1, 1]
    assert pd.read_csv(tmp_path / "path.csv").net.tolist() == pytest.approx([1, 1.1, 1])
