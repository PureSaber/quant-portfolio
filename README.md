# Quant Research Portfolio

## 多策略历史回放

[组合研究与复跑说明](docs/STRATEGY_REPLAY.md)用同一笔模拟本金比较八种配置，逐项拆出金银、外币折算和费用。可从现有净收益表运行，也可用本地研究快照生成 Studio 组合面板与可恢复账本。

按下方 Quick start 安装后，用合成周收益试跑全部八种配置与三个对照。示例无需下载行情或安装私有策略仓库。输出目录须为新目录。

```bash
python scripts/run_strategy_demo.py --out state/strategy-demo
```

打开 `comparison.csv` 比较净收益和回撤，查看 `paths.csv` 核对每周的持仓、现金与费用。

## 第一次核对组合

在仓库根目录按 [Quick start](#quick-start) 安装锁定环境，保留 cvxpy 1.7.5。
运行 `quant-portfolio status --config configs/factor_allocator_smoke.yaml`，用随仓样例查看
`combined_weights`、`total_nav` 和时间警告。省略 `--out` 只在终端显示结果。
要从预期收益和历史收益求权重，查看 `quant-portfolio optimize --help`。
需核对同一笔资金的连续盈亏时，改用[共享账户演示](docs/CONTINUOUS_CAPITAL.md)。

**Studio** 接入点是 A 股四类因子模板 `a-share-four-factor`。上游 A 股仓可调用组合求解和整数手数修复。
先核对当次配置、目标权重及成交记录，避免把静态净值汇总当作共享资金回测。

The legacy CSV allocator requires NAVs at one common snapshot time by default.
Set `as_of` for a historical cutoff and `max_nav_age_days` to explicitly permit older NAVs;
carried values are reported with warnings and their age. Holdings must be unique by symbol,
long-only, total at most one, and dated at the selected NAV. Historical undated files require
`holdings_as_of` on the strategy entry. Undated latest holdings remain supported with an
unverified-time warning; future `available_at` values are rejected in either case.
These CSV status results do not certify a replayed shared account.

[Continuous shared capital and paired revisions](docs/CONTINUOUS_CAPITAL.md) add
a runnable frozen-policy study on QExec's shared account and QDK's immutable lineage.

A small, reviewable portfolio of quantitative-research engineering patterns:

- deterministic synthetic data generation;
- causal signal construction with no look-ahead;
- transparent transaction-cost accounting;
- multi-strategy portfolio allocation;
- causal cross-asset long/short target construction with QExec order suggestions;
- reproducible YAML-driven runs, tests, and machine-readable artifacts.

> **Data scope** · The standalone demos use synthetic data. The strategy replay report summarizes historical simulations from separate local datasets. Raw market data, private holdings and account journals are excluded. No results represent live trading.

## What this demonstrates

| Area | Evidence in this repository |
|---|---|
| Research discipline | lagged rolling features, explicit costs, deterministic seeds |
| Engineering | typed Python, CLI entry points, YAML configs, CI, pytest, Ruff |
| Portfolio construction | strategy-book budgeting, holdings aggregation, optional factor tilts |
| Reproducibility | fixed fixtures plus CSV/JSON outputs that can be reconciled |
| Risk awareness | drawdown, turnover, cost and disclosure checks |

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install --no-deps -r requirements.lock
python -m pip check
python -m pip install --no-deps --no-build-isolation -e .
python -m pip check
pytest -q
python scripts/run_synthetic_demo.py
```

The demo writes:

```text
artifacts/synthetic_demo/metrics.json
artifacts/synthetic_demo/synthetic_series.csv
```

Each report is labeled `SYNTHETIC DEMONSTRATION — NOT INVESTMENT PERFORMANCE`.

## Existing allocator CLI

```bash
quant-portfolio status \
  --config configs/factor_allocator_smoke.yaml \
  --out state/portfolio.json
```

The allocator combines versioned strategy-book NAV and holdings fixtures, then optionally applies a normalized synthetic factor tilt.
`total_nav` uses the normalized strategy capital budgets at full calculation precision,
independently of `position_scale`. Each book reports `capital_weight`, the invested
`budget_weight`, and the reserve `cash_weight` released by scaling; the reserve is retained
in NAV and is not inserted as a security into `combined_weights`.
Strategy weights must be finite and nonnegative with a positive finite total;
`position_scale` must be finite and within [0, 1]. Boolean values are not numeric
configuration values. NAV observations must be finite and nonnegative, and holdings
weights must be finite. Invalid inputs fail before a status file is written; status JSON
rejects NaN and infinity.
The tilt preserves the invested budget after `position_scale`; zero factor weight leaves
holdings unchanged. Symbols without a score keep their original weights, and scores for
symbols outside the holdings are ignored. Redistribution stays within the scored sleeve's
existing budget. A tilt that removes every funded position fails explicitly.
Security identifiers are strings: CSV input preserves leading zeros and identifiers such as
`NA`; Parquet symbol columns must already contain strings. Blank identifiers are rejected.

## Cost-aware optimizer

For exact-period, multi-currency strategy/asset results, the
[PIT sleeve study](docs/SLEEVE_STUDY.md) adds causal dynamic allocation, same-constraint
benchmarks, cash/FX handling, correlation and diversification diagnostics. It reuses the
existing allocators and requires explicit return/publication semantics from producers.
The [capacity and cost study](docs/CAPACITY_STUDY.md) scans capital, turnover and liquidity
with the existing cost models and offers chronological, explicitly noncausal cost diagnostics.

```bash
quant-portfolio optimize \
  --expected-returns expected_returns.csv \
  --returns asset_returns_wide.csv \
  --current-weights current_weights.csv \
  --linear-costs linear_costs.csv \
  --liquidity liquidity.csv \
  --max-weight 0.10 \
  --max-turnover 0.40 \
  --out state/target_portfolio.json
```

The optimizer uses a shrinkage/PSD-repaired covariance and jointly enforces budget, asset
bounds, turnover, group caps, and optional linear factor-exposure bounds while charging linear
costs. Covariance estimation is `diagonal` (fixed shrinkage, default 0.2), `ledoit_wolf`,
`ewma`, `constant_correlation`, `oas`, or `random_matrix`.
`factor_model_covariance` builds `X F X' + diag(D)`. `benchmark_weights` switches the risk
term to active variance `(w - w_b)' Σ (w - w_b)`, and `factor_bound_reference="active"`
bounds `X'(w - w_b)` directly. `max_tracking_error` is a hard cap on that active volatility.
Square-root impact enters that same objective when ADV, volatility, an impact coefficient and
portfolio NAV are supplied; `square_root_impact_cost` remains available as a standalone
estimate. `weight_steps` then chooses integer lots around the continuous solution and may
leave residual cash. Infeasible intersections fail explicitly, and every returned portfolio
is rechecked against all configured constraints.

`optimize_max_sharpe` and `optimize_max_diversification` are separate ratio objectives on the
same long-only feasible set. `optimize_cvar` maximizes expected return minus historical CVaR.
`optimize_evar` uses entropic value at risk and `optimize_cdar` uses conditional drawdown at
risk. Those three path solvers accept `max_drawdown`, a cap on the drop in cumulative simple
return. `optimize_multiperiod` plans a finite sequence of long-only rebalances and charges
linear costs between dates. Each date jointly enforces asset bounds, group caps and turnover,
and every returned row is checked again. The first trade and its cost are measured from the
real `current_weights`, including any required correction of an initially out-of-bounds
holding. An insufficient turnover budget fails explicitly. The cross-asset solver is separate:
it projects leverage, margin,
venue and participation limits, then searches quantity steps instead of only rounding toward
zero after the fact.

Research recipes can call `validate_research_allocation` and
`research_allocation_weights` with `equal`, `inverse_vol`, `risk_parity`, `hrp`, `cvar`,
`evar`, `cdar`, `max_sharpe`, `max_diversification`, or `cost_aware`. `inverse_vol` ignores
correlation. `risk_parity` equalizes `w_i (Σw)_i`. `hrp` is hierarchical risk parity.
`cvar`, `evar` and `cdar` use the scenarios in the lookback window. `cost_aware` delegates
to the mean-variance optimizer. Its `expected_return_model` is `score` (the raw score is μ),
`ic_vol` (Grinold `IC * volatility * z-score`), or `black_litterman` (those scaled scores are
views around `risk_aversion * Σ w_market`). `covariance_estimator` on the covariance modes is
`diagonal`, `ledoit_wolf`, `factor`, `ewma`, `constant_correlation`, `oas`, or `random_matrix`.
All modes return a long-only sleeve whose sum equals the explicit invested limit and whose
names obey the same absolute position cap. `max_turnover` is measured from the real current
portfolio and includes selling holdings omitted from the new score set; a budget too small
for the required sleeve change fails explicitly. The `cost_aware` mode accepts the same
factor inputs plus a validated `covariance_override`. Factor bounds stay absolute unless
`factor_bound_reference` is `active`. Benchmark-relative inputs and square-root impact
require an invested limit of 1, because the sleeve solver is fully invested.
The `equal` mode also accepts absolute factor bounds. It projects its 1/N target
onto the joint budget, position, factor and turnover feasible set, including
liquidation outside the selected universe. Bounds remain fractions of total NAV,
so a cash sleeve does not rescale the declared economic exposure limits.
An optional covariance override is checked for finite values, symmetry and PSD
but does not change the equal-weight objective. Tracking-error checks remain the
caller's responsibility; the equal mode does not claim covariance optimization.
Missing model inputs, non-finite values, incomplete covariance estimates,
and solver non-convergence also fail closed.

## Cross-asset target API

`simulate_market` rebalances from a policy that sees only past returns, then charges linear
and optional square-root costs and lets weights drift. Its decision index must be unique,
strictly increasing and contain no missing values: use a `DatetimeIndex`, `PeriodIndex`, or
finite numeric step index. Convert date strings explicitly before calling; unordered input
is rejected before any policy call. `cpcv_splits`,
`deflated_sharpe_ratio` and `probability_of_backtest_overfitting` are the purged-split,
deflated-Sharpe and CSCV overfit diagnostics for those simulated returns.

`quant_portfolio.optimize_cross_asset` consumes an immutable QExec `PortfolioRiskSnapshot`,
QDK `InstrumentSpec`, and explicit point-in-time price, FX and ADV observations. It supports
long/short, cash-aware gross/net leverage, instrument/asset-class/currency/venue/strategy caps,
margin, turnover, participation, liquidation-horizon, linear-cost and square-root-impact limits.
It either returns a deterministic `TargetPortfolio` plus a fixed-point report, or a structured
failure containing the binding constraints. `target_to_order_intents` is the only output path;
it emits QExec `OrderIntent` suggestions and never alters a ledger, positions, or cash.

The module has no live-order, network, or credential capability. Missing, future, duplicate, or
non-finite PIT inputs fail closed.

## Optimizer protocol v2 and migration

`allocate_research` returns an `AllocationResult` with continuous account weights,
independent constraint residuals, forecast/risk units, exact solver versions and
backend attempts. `research_allocation_weights` remains a Series convenience API.
New configurations explicitly specify `protocol_version: 2`, `mode`,
`risk_objective: absolute|active`, `forecast_horizon_sessions` and
`expected_return_model: ic_vol|provided|none`. For example:

```yaml
allocation:
  protocol_version: 2
  mode: cost_aware
  risk_objective: absolute
  forecast_horizon_sessions: 5
  expected_return_model: ic_vol
  lookback: 120
  min_observations: 20
  ic_lookback: 120
  ic_min_periods: 20
  max_turnover: 2.0
  timeout_seconds: 30
```

The expected-return and risk penalty use the declared decision horizon. Costs
are charged once per rebalance. Covariance inputs and tracking-error limits are
annualized. IC uses only labels available and matured by the decision, selects
non-overlapping periods and fails on insufficient history. `provided` forecasts
must cover every candidate. Black–Litterman remains an explicit lower-level
views API; v2 does not infer missing views or market weights.

Mean–variance maximizes forecast return minus half the risk-aversion coefficient
times variance and trading costs. `active` centers risk on the full benchmark
and is currently supported by `cost_aware`. Target methods minimize squared
distance to equal, inverse-volatility, risk-parity or HRP targets plus declared
cost penalties; risk-contribution changes are reported. Ratio methods maximize
the positive excess-return/volatility or weighted-volatility/portfolio-volatility
ratio; transaction costs are reported and checked during executable repair,
but are not subtracted from these ratio definitions. CVaR/CDaR use exact empirical
tail-risk auxiliary variables; EVaR uses exponential cones. Their objectives are
forecast return minus risk aversion times scenario risk and trading costs.
CDaR uses cumulative simple-return paths, not compounded wealth drawdowns.

All constraints enter the same problem, including trades out of the candidate
pool. Cash is retained in whole-account weights; benchmark weights are never
renormalized to the candidate pool or invested sleeve. `RiskSnapshot` carries
X/F/D or a dense covariance, availability time, horizon, annualization and model
identity. The factor path never constructs an asset-by-asset covariance.
HRP/risk-parity target construction currently requires explicit dense candidate
covariance; research configuration rejects their combination with factor-only
Barra inputs. The default exposure definitions are unchanged.

CVXPY 1.7.5, OSQP 1.0.5 and Clarabel 0.11.1 are pinned. OSQP may retry the same
problem in Clarabel; an inaccurate result is never directly published. Failures
distinguish `infeasible`, `not_converged`, `numerical_failure`, `timeout`,
`no_positive_excess_return`, `undefined_ratio` and `repair_failed`. The legacy
mean–variance algorithm is available only through `solver_backend="legacy"`
for comparison; it is never an automatic fallback. Integer targets use exact
execution-layer cash quotes and deterministic local repair. They are verified
feasible targets, with no claim of a global integer optimum.

Configurations without a protocol version retain their score interpretation
and are marked as compatibility mode. Solver correctness fixes can change their
weights. Exact historical reproduction requires the original frozen environment;
new runs receive new identities and must not overwrite previous evidence.

Run `scripts/benchmark_optimizer.py --help` for the seeded 200/1,000/6,000 asset
factor benchmark. The regression suite contains the bounded-simplex KKT failure,
three six-asset projection cases, joint-turnover maximum Sharpe, pool-external
benchmark/cash tests and 200 independent SLSQP objective comparisons.

## M6 governance and reproducibility (historical baseline)

The original `0.4.2` governance baseline consumed these annotated internal tags.
The optimizer upgrade pins its reviewed protocol and execution revisions in
`pyproject.toml` and `requirements.lock` instead:

- `quant-data-kit v0.8.1` (`b5621379e1a15562371be31c03f354a6acf512e4`)
- `quant-execution v0.5.1` (`99ab9b1445d72164fa4e8c6d1ebde859b80dba1f`)

`[tool.quant-workspace]` declares the real QDK `puresaber.instrument-spec` input and QExec
`puresaber.execution.account-snapshot`/`puresaber.execution.order-intent` boundaries. The
portfolio optimizer only reads snapshots and emits order suggestions; it cannot alter the ledger.
`requirements.lock` is the sole audited Python3.10-3.12 lock for runtime, development, and
editable-build requirements. Rebuild it only from Python3.10 with:

```bash
python -m piptools compile --extra dev --build-deps-for editable --allow-unsafe --strip-extras \
  --resolver backtracking --index-url https://pypi.org/simple \
  --constraint requirements-constraints.txt --output-file requirements.lock pyproject.toml
```

Run the four locked installation commands above, Ruff check/format, the full test suite, and the
synthetic demo before proposing a release. To roll back this governance update, use `git revert`
for the governing commit so `pyproject.toml`, constraints, and `requirements.lock` move together;
never move, delete, or recreate existing tags or historical research artifacts.

## Repository map

```text
src/quant_portfolio/
├── allocator.py           # multi-book allocation and optional factor tilt
├── cross_asset.py          # causal cross-asset targets -> QExec OrderIntent suggestions
├── objectives.py           # Sharpe, diversification, EVaR, CDaR and lot search
├── evaluation.py           # causal simulator, CPCV, deflated Sharpe and PBO
├── cli.py                 # command-line interface
└── synthetic_spread.py    # synthetic generator + causal, cost-aware demo
configs/
├── factor_allocator_smoke.yaml
└── synthetic_spread_demo.yaml
scripts/
└── run_synthetic_demo.py
docs/
├── ARCHITECTURE.md
└── DISCLOSURE.md
tests/
└── ...
```

## Important limitations

Portfolio `status` selects factor observations at or before its reported `as_of`.
NAV rows are ordered by parsed timestamps. Date-only labels mean the end of that UTC day;
explicit timestamps are compared in UTC (naive timestamps are treated as UTC).
Factors may supply `available_at` to exclude late publications and revisions. Without that
column, `date` is assumed to be the availability date. Undated files must declare
`factor_scores.as_of` in the config. Ambiguous duplicate observations and invalid dates fail
validation; holdings without eligible scores retain their original allocation.

- The synthetic process is intentionally simple and is not calibrated to a real market.
- A positive synthetic backtest does not imply investability or future returns.
- Execution, liquidity, capacity, financing, taxes, and market-impact models are incomplete.
- This code is educational and is not investment advice.

See [Disclosure and data policy](docs/DISCLOSURE.md) and [Architecture](docs/ARCHITECTURE.md).

[Studio 组合离线样例、工作区依赖与输入格式](docs/STUDIO_REPLAY.md)
