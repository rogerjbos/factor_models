// ============================================================================
//  risk_models.h — risk model fitting, mirroring the Rust
//  src/risk_models.rs. Stage 1: the statistical (PCA) model.
//  fit_fundamental follows in stage 2.
// ============================================================================

#pragma once

#include <string>
#include <vector>

#include "data_structures.h"

// Fit the statistical risk model using PCA.
//
// * `returns` - Historical returns matrix (T x N)
// * `method` - "effective_rank" or "minimize" for factor selection
// * `calc_inverse` - Whether to calculate the inverse covariance matrix
//
// Throws std::runtime_error on an unknown method (the Rust returns an
// anyhow error with the same message).
StatisticalRiskModel fit_statistical(const Matrix& returns,
                                     std::vector<std::string> security_ids,
                                     const std::string& method,
                                     bool calc_inverse);

// Factor-count selection by effective rank (entropy of the eigenvalue
// shares): k = round(exp(entropy)), clamped to [1, N - 2]. Exposed for
// the test harness; `eigenvalues_desc` must be in descending order.
std::size_t calculate_effective_rank(const std::vector<double>& eigenvalues_desc);

// Fit the statistical risk model from a covariance matrix directly,
// instead of from a returns matrix. Added for portfolio attribution,
// where the covariance is estimated pairwise from daily returns (each
// pair over its common dates) because the ever-held tickers do not form
// a balanced panel. Specific risk comes from the covariance diagonal:
// sqrt(max(cov_ii - sum_k lambda_k * L_ik^2, 0)), which equals the
// projection-residual std that fit_statistical computes in the time
// domain when `covariance` is the sample covariance of a returns
// matrix. A pairwise covariance need not be positive semidefinite, so
// eigenvalues are clamped at zero here. Throws std::runtime_error on a
// non-square matrix, an id-count mismatch, or an unknown method.
StatisticalRiskModel fit_statistical_from_covariance(
    const Matrix& covariance, std::vector<std::string> security_ids,
    const std::string& method, bool calc_inverse);

// Fit the fundamental risk model: per-period cross-sectional regressions
// of returns on the exposures (N x K) give factor returns; the factor
// covariance is their sample covariance and specific risk is the
// per-security residual std. `use_parkinson` is accepted for signature
// parity with the Rust and ignored there too. Throws std::runtime_error
// when the exposures row count does not match the securities.
FundamentalRiskModel fit_fundamental(const Matrix& returns,
                                     const Matrix& exposures,
                                     std::vector<std::string> security_ids,
                                     std::vector<std::string> factor_names,
                                     bool use_parkinson,
                                     bool calc_inverse);

// Result of the time-varying fundamental fit: the model (whose
// factor_exposures are the LAST period's exposures, the ones a current
// portfolio actually holds) plus the full per-period factor-return
// series the covariance was estimated from.
struct FundamentalTvResult {
    FundamentalRiskModel model;
    Matrix factor_returns;  // T x K
};

// Fit the fundamental risk model with time-varying exposures:
// exposures_by_period[t] is the N x K exposure matrix in force for
// period t (for daily returns, the most recent monthly cross-section
// dated before that day). Each period's factor returns come from that
// period's own cross-sectional regression (SVD pseudo-inverse of
// X_t' X_t, as in fit_fundamental); the factor covariance is the
// sample covariance of the factor-return series and specific risk is
// the per-security residual std over all periods. This is the
// construction real fundamental models (Barra et al.) use: exposures
// step monthly with the fundamentals, factor returns are observed
// daily. Throws std::runtime_error on shape mismatches.
FundamentalTvResult fit_fundamental_tv(
    const Matrix& returns, const std::vector<Matrix>& exposures_by_period,
    std::vector<std::string> security_ids,
    std::vector<std::string> factor_names, bool calc_inverse);
