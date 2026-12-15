# quant-portfolio

Multi-strategy portfolio allocator for paper trading.

## Commands

从仓库根目录按 README 的 Quick start 安装锁定依赖。先核对样例的总净值、组合权重与时间警告。
Studio 的 A 股模板经上游仓调用组合求解与手数修复。修改该路径时另测 `tests/test_feasibility_diagnostics.py`。
共享资金的跨期核对按 [连续资金说明](docs/CONTINUOUS_CAPITAL.md) 执行。

```bash
quant-portfolio status --config configs/factor_allocator_smoke.yaml
pytest -q
ruff check src tests
```
