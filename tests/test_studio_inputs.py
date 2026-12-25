from pathlib import Path

import pandas as pd
import pytest


def test_offline_weekly_panel_and_rejections(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from studio_replay import panel
    from studio_sample import generate

    folder = tmp_path / "offline"
    generate(folder)
    with pytest.raises(FileExistsError):
        generate(folder)
    keys = ["cn", "cta", "arb"]
    history, live, closed, hashes = panel(folder, keys, "history")
    assert len(history) == 43 and len(live) == 17
    assert live.iloc[0].eq(0).all() and live.index[:-1].equals(closed.index)
    assert len(hashes["inputs.csv"]) == 64
    with pytest.raises(ValueError, match="加密"):
        panel(folder, [*keys, "crypto"], "history")
    source = folder / "inputs.csv"
    frame = pd.read_csv(source)
    frame.drop(index=20).to_csv(source, index=False)
    with pytest.raises(ValueError, match="不完整"):
        panel(folder, keys, "history")
    frame.iloc[::-1].to_csv(source, index=False)
    with pytest.raises(ValueError, match="倒序"):
        panel(folder, keys, "history")
