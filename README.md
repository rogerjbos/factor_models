# factor_models — C++ port

C++ port of the Rust `factor_models` repo (factor-based risk models and
portfolio attribution, equivalent to the R `fit.factor.models` package).
Built stage by stage, each stage verified against the Rust tests and,
where a Rust binary exists, against the Rust program's own output.

## Status

- **Stage 1 — done.** Core types, utilities (CSV I/O, covariance /
  correlation), the statistical (PCA) risk model, reporting (risk
  summary + per-security report), and the `risk_model` driver.
  Verified: 138 ported test checks pass, and on the sample data the
  C++ output matches the Rust `risk_model` binary digit for digit
  (factor counts, specific risks, total risk, tracking error,
  R-squared, predicted beta).
- **Stage 2 — done.** Fundamental risk model (`fit_fundamental`),
  attribution (`fit_attribution`), and contribution analysis with
  Carino linking (`fit_contribution`); the driver's
  `--model-type fundamental` mode is wired (see deviations below).
  Verified: 208 test checks pass, including the Rust attribution
  unit tests' exact values (1e-12) and an independent
  normal-equations cross-check of the fundamental fit. (The Rust
  test suite itself currently cannot rebuild on the Mini — the
  `ethnum` crate fails under rustc 1.99 — so no fresh Rust-side
  prints were available for this stage; the prebuilt Rust binaries
  still run.)
- **Stage 3 — done.** The `correlation` binary: ClickHouse returns
  fetch (stocks + crypto, listwise-deletion alignment), correlation
  and covariance matrices, marginal risk contributions, ERC and
  risk-budget portfolios, plus the driver's table / CSV / JSON
  output. Verified: 287 test checks pass, and in a live run against
  Ace (AAPL, MSFT, NVDA, btc, eth over 2024) the C++ binary's JSON
  matches the Rust binary's to machine precision (max matrix
  difference 1.1e-16, ERC converged in the same 13 iterations) and
  the printed tables are byte-identical.

## Build & run

```bash
cmake -B build -S .
cmake --build build -j

./build/factor_tests                 # ported Rust test suite
./build/risk_model \
  --returns data/sample_returns.csv \
  --portfolio data/sample_portfolio.csv \
  --benchmark data/sample_benchmark.csv

# Correlation binary (needs PG set; fetches live returns from ClickHouse)
./build/correlation --stocks AAPL,MSFT,NVDA --crypto btc,eth \
    --start 2024-01-01 --end 2024-12-31 --erc

# Portfolio attribution (needs PG set): statistical (PCA) factor
# attribution of a C++ backtester portfolio run. The backtester run
# must have been made with --accounting-reports (holdings.csv).
./build/portfolio_attribution \
    --holdings ~/cpp_home/backtester/pf_runs/LC1/star/holdings.csv \
    --server mini
```

## Fundamental model on real data (`fundamental_model`, v1 — 2026-11-30)

```bash
PG=... ./build/fundamental_model --start 2025-01-01 --end 2025-12-31 \
    --holdings ~/cpp_home/backtester/pf_runs/LC/<run>/holdings.csv \
    --out fundamental_out
```

- **Exposures are monthly, factor returns are daily** (the Barra
  construction; no daily factor generation is needed). Monthly
  cross-sections come from ClickHouse `equity.factors` — the
  master_backtesting monthly files, permaTicker-keyed and mapped to
  trading symbols via `equity.fundamentals_list` — and are winsorized
  (1%/99%), z-scored and composited over the full ~10k-name
  cross-section by `fundamental_factors.cpp`: size (log mcap), beta
  (Predicted.Beta), value / quality / profitability / growth composites
  of the `val_*`/`qua_*` columns, plus one dummy per sector (11). The
  ~47 raw columns are *not* used individually: several groups are
  near-duplicates, and the raw set has no size/beta/sector dimension.
- **Estimation** (`fit_fundamental_tv` in `risk_models.cpp`): for each
  trading day, the cross-sectional regression over a broad universe
  (default top 2,000 by mcap among names present in both the first and
  last cross-section; ≥60% daily-return coverage) uses the most recent
  month-end exposures dated *before* that day. Factor covariance is
  the sample covariance of the daily factor-return series; the model's
  exposures are the last in-force cross-section. Note the sector
  factor returns are *absolute* sector returns (the dummies span the
  market), while the continuous factors are slopes given the sectors.
  The both-end-cross-sections universe is survivorship-biased — fine
  for risk estimation, noted here so attribution totals are read with
  that in mind.
- **Outputs**: `factor_returns.csv`, `factor_covariance.csv`,
  `specific_risk.csv`, `exposures_latest.csv`. With `--holdings`:
  portfolio risk at the last snapshot ≤ `--end`
  (`portfolio_risk_metrics.csv`; factor contributions there are daily
  variance units, as in the Rust reporting format) and **monthly
  attribution** clipped to [--start, --end]
  (`fundamental_attribution_summary.csv` / `_periodic.csv`):
  start-of-month exposures (first sector dropped — `fit_attribution`
  adds its own market intercept), compounded monthly returns, Carino
  linking via the existing `fit_contribution`.
- **Investability filter** (universe mode, added 2026-11-30):
  point-in-time per cross-section — a name stays in a month only if
  its last close before that month-end is at least `--min-price`
  (default **$1**) and its trailing-60-trading-day mean dollar
  volume is at least `--min-adv` (default **$50k**); either leg is
  disabled by setting it to 0. Stats come from `equity.usd`
  (`query_investability`). The filter runs before standardization,
  so filtered names leave the cross-section, the estimation universe
  and the benchmark alike. Motivation: unfiltered Micro is 6,538
  names, most of them dead or untradeable; the defaults keep ~1,200
  of the currently-trading ones.
- **`--universe NAME`** (added 2026-11-30, Roger's design): a
  backtester universe (LC, MC, SC, Micro, Stocks, ETF, or one batch
  like LC1; membership from `equity.univ`, current snapshot, combined
  names expanded exactly as the backtester expands them — Micro is
  all six Micro batches: the batches are the old R job's random
  splits of each universe, so taking only Micro1–4 dropped a random
  third of Micro; fixed everywhere 2026-11-30). The cross-sections are filtered to members
  *before* standardization, so winsorizing / z-scores / composites /
  sector sets are universe-relative (a size z of +1 in Micro means
  large *for a micro-cap*), and the members replace the top-2000 cut
  as the estimation universe. The universe also becomes the
  **benchmark**: its cap-weighted portfolio (mcap from the factor
  cross-sections) is passed to the risk report (tracking error,
  predicted beta, R² become real) and to the monthly attribution,
  whose contributions are then *active* (portfolio − benchmark,
  Carino-linked to the active return). Factor models from different
  universes are not comparable — the factors themselves are
  universe-relative.
- Verified 2026-11-30: 2025 window, LC `tf13_rsi_supertrend` holdings —
  17 factors, 1,587 names, 250 days, ~4 s end to end; attributed total
  +37.77% (market +64.50%, size −35.75%, residual +27.29%, mean monthly
  R² 0.121). The negative 2025 size return is corroborated by the
  independent daily regression (cumulative daily size factor −0.21):
  within sectors, smaller names beat larger ones across the broad
  universe that year.

## Portfolio attribution (statistical model)

`portfolio_attribution` decomposes a portfolio backtest's return into
principal-component factor contributions plus a specific (residual)
contribution. Method, in brief:

- Periods are the intervals between the run's snapshot dates; the
  weights are the start-of-interval holdings (`holdings.csv`), so the
  decomposition is gross of commissions — the gap to the snapshots'
  own total return is printed as a reconciliation line.
- The statistical model is estimated ex-post on the ever-held
  tickers' daily total returns (`equity.stock_returns`) over the run's
  window: a pairwise-complete covariance (the tickers form no balanced
  panel) feeds `fit_statistical_from_covariance`; factor count by
  effective rank or minimize, capped by `--max-factors` (default 5).
- Per interval, asset returns are the compounded daily returns, and
  factor returns are the least-squares projection of the interval
  cross-section on the PCA loadings — no market intercept (PC1 carries
  the market move). Contributions use the existing `fit_contribution`
  with Carino linking, so the linked pieces sum exactly to the
  attributed total.
- Outputs land in `<holdings dir>/attribution/`:
  `attribution_summary.csv` (linked contribution per PC + residual)
  and `attribution_periodic.csv` (per-interval contributions).

By default the loadings are static and estimated on the same window
being attributed (ex-post). `--walk-forward DAYS` (added 2026-11-30)
removes that limit: the model is re-estimated per interval on the
trailing DAYS trading days of returns dated on or before the
interval's start snapshot, so no return from the attributed interval
(or later) enters its own attribution — the live-process view. The
factor count is fixed by the first interval's fit so PC names
aggregate across intervals; consecutive models are sign-aligned
(align_statistical_model) and a PC ordering swap is printed as a
warning rather than silently relabelled. `--wf-step N` re-estimates
only every Nth interval (the star LC run has 1,731 daily snapshots;
step 21 ≈ monthly re-estimation). Remaining limits: crypto runs are
not supported (the fetch is the stock-returns query); the first
intervals of a run have shorter trailing windows (the fetch reaches
back ~2 calendar days per requested trading day, and the window is
whatever history exists).

Eigen 3.4 (headers only) and clickhouse-cpp v2.6.2 are fetched by
CMake; no other dependencies.

## Layout

| File | Rust counterpart |
|---|---|
| `data_structures.h` | `src/data_structures.rs` (all types, incl. stage 2/3) |
| `utilities.h/.cpp` | `src/utilities.rs` |
| `risk_models.h/.cpp` | `src/risk_models.rs` |
| `attribution.h/.cpp` | `src/attribution.rs` |
| `reporting.h/.cpp` | `src/reporting.rs` |
| `correlation.h/.cpp` | `src/correlation.rs` (math + alignment) |
| `clickhouse_fetch.h/.cpp` | `src/correlation.rs` (ClickHouse fetch) |
| `correlation_main.cpp` | `src/bin/correlation.rs` |
| `statistical_attribution.h/.cpp` | no Rust counterpart — the bridge from the statistical model to `fit_contribution` |
| `portfolio_attribution_main.cpp` | no Rust counterpart — the `portfolio_attribution` binary |
| `main.cpp` | `src/main.rs` (the `risk_model` binary) |
| `tests/factor_tests.cpp` | `tests/*.rs` + the in-module unit tests |
| `data/` | the Rust repo's sample CSVs |

## Porting notes

- **Matrices** are `std::vector<std::vector<double>>`, the direct
  counterpart of the Rust structs' `Vec<Vec<f64>>`. Eigen is used
  internally for the eigendecomposition, SVD pseudo-inverse, and
  (in later stages) least squares.
- **Eigenvector signs are arbitrary.** The C++ PCA loadings may come
  out sign-flipped vs the Rust/LAPACK ones. Everything the reports
  derive from them (specific risk, reconstructed covariance,
  portfolio risk, contributions) is sign-invariant, and the
  Rust-vs-C++ comparison above confirms it.
- **Factor contributions** are stored in a `std::map` (sorted by
  name). The Rust uses a `HashMap`, whose iteration order is
  nondeterministic, so no output ordering is lost.
- **Errors** are exceptions carrying the Rust messages (e.g.
  "Unknown method: ...", "Missing required column: ...") where the
  Rust returns an `anyhow` error.
- **Not ported** (DataFrame-shaped Rust helpers with no matrix
  counterpart): `balanced_panel`, `zscore`, `data_cast` — all no-op
  stubs in the Rust — and `rolling_correlation` /
  DataFrame `calculate_covariance`, which are `unimplemented!` there.
- **Driver deviations** (defaults behave exactly like `main.rs`):
  input paths are used as given instead of being resolved against
  `CARGO_MANIFEST_DIR`; `--periods-per-year` and `--calc-inverse`
  are honored instead of the hardcoded 12.0 / false in `main.rs`;
  and `--model-type fundamental` actually fits the fundamental
  model — `main.rs` parses the flag but always fits the statistical
  one. The exposures matrix uses each security's first-period row
  and the file's numeric columns (so `sector` is excluded), the
  construction in the Rust `fundamental_test.rs`.
- **Transport difference** (stage 3): the Rust ClickHouse client
  speaks HTTP on port 8123; the C++ fetch uses clickhouse-cpp's
  native protocol on port 9000 (the backtester port's pattern). The
  SQL, servers, user, database, and PG password convention are
  identical, and the live outputs match to machine precision.
