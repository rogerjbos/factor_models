// ============================================================================
//  correlation.h — correlation matrices for a mix of stocks and crypto,
//  and Equal Risk Contribution (risk-parity) optimization, mirroring
//  the Rust src/correlation.rs.
//
//  Returns come from the `equity` ClickHouse database (see
//  clickhouse_fetch.h): stocks from equity.stock_returns, crypto from
//  equity.crypto_returns; trt1d is a daily total return in percent,
//  divided by 100. Stocks and crypto trade on different calendars, so
//  the series are aligned with listwise deletion: only dates on which
//  every requested symbol has a return are kept.
// ============================================================================

#pragma once

#include <cstddef>
#include <string>
#include <tuple>
#include <vector>

#include "data_structures.h"

// ClickHouse servers holding the `equity` database.
enum class ChServer { Ace, Mini };

// LAN address / display name of a server, as hardcoded in the Rust.
std::string ch_server_host(ChServer server);
std::string ch_server_name(ChServer server);

// Pivot return rows into a T x N matrix using listwise deletion: only
// dates present for every symbol in `symbol_order` are kept.
// `symbol_order` defines the column order; symbols with no rows are
// dropped (with a warning to stderr). Returns the matrix, the
// surviving symbols (in order), and the number of common dates.
// Throws std::runtime_error when no requested symbol has data, or
// fewer than 2 common dates remain.
std::tuple<Matrix, std::vector<std::string>, std::size_t> build_aligned_matrix(
    const std::vector<ReturnRow>& rows,
    const std::vector<std::string>& symbol_order);

// The client-free core of the Rust correlation_matrix(): align the
// rows, then compute the correlation and covariance matrices.
CorrelationResult correlation_result_from_rows(
    const std::vector<ReturnRow>& rows,
    const std::vector<std::string>& symbol_order);

// Build a covariance matrix from a correlation matrix and per-asset
// standard deviations: V[i,j] = corr[i,j] * sd_i * sd_j (mirrors
// MBESS::cor2cov in the R test cases). Throws std::runtime_error when
// the matrix is not square or the stdev length mismatches.
Matrix cor_to_cov(const Matrix& corr, const std::vector<double>& stdev);

// Portfolio volatility sqrt(w'Vw) (R's `risk`).
double portfolio_risk(const std::vector<double>& w, const Matrix& cov);

// Marginal contribution to risk per asset: (Vw)_i / sqrt(w'Vw)
// (R's `mctr`); zeros when the portfolio risk is 0.
std::vector<double> marginal_risk_contributions(const std::vector<double>& w,
                                                const Matrix& cov);

// Risk contribution per asset: w_i * MCTR_i. These sum (Euler) to the
// portfolio risk.
std::vector<double> risk_contributions(const std::vector<double>& w,
                                       const Matrix& cov);

// Solve the Equal Risk Contribution (risk-parity) portfolio: every
// asset contributes the same fraction (1/n) of total portfolio risk.
ErcResult equal_risk_contribution(const Matrix& cov);

// Solve a general risk-budgeting portfolio: asset i contributes
// fraction budget[i] of total risk. Budget entries must be positive;
// they are normalized to sum to 1 internally. Uses cyclical
// coordinate descent on the convex log-barrier formulation
// (Griveau-Billion, Richard & Roncalli 2013): at the optimum of
// 1/2 w'Vw - sum_i b_i log(w_i), w_i (Vw)_i = b_i for every i.
ErcResult risk_budget_portfolio(const Matrix& cov,
                                const std::vector<double>& budget);
