// ============================================================================
//  reporting.h — risk metrics and reports, mirroring the Rust
//  src/reporting.rs.
// ============================================================================

#pragma once

#include <string>
#include <vector>

#include "data_structures.h"

// Comprehensive risk summary: total risk, tracking error, R-squared,
// predicted beta, factor contributions to variance, and the specific
// risk contribution. When `benchmark_weights` is null, tracking error
// is 0 and R-squared / beta are 1 (the Rust defaults).
RiskMetrics risk_summary_report(const Matrix& factor_loadings,
                                const Matrix& factor_covariance,
                                const std::vector<double>& specific_risk,
                                const std::vector<double>& portfolio_weights,
                                const std::vector<double>* benchmark_weights,
                                const std::vector<std::string>& security_ids,
                                const std::vector<std::string>& factor_names,
                                double periods_per_year);

// Per-security risk metrics (ivol, predicted beta, risk contribution,
// scaled factor exposures), replicating the R fit.risk.summary.report()
// per-security output. Throws std::runtime_error on dimension mismatch,
// with the Rust message.
std::vector<SecurityRiskMetrics> per_security_risk_report(
    const Matrix& factor_loadings,
    const Matrix& factor_covariance,
    const std::vector<double>& specific_risk,
    const std::vector<std::string>& security_ids,
    const std::vector<double>& benchmark_weights);

// Portfolio (or active) risk: sqrt(w' Sigma w) annualized by
// sqrt(periods_per_year). Exposed for the test harness (the Rust tests
// it in-module).
double calculate_portfolio_risk(const Matrix& factor_loadings,
                                const Matrix& factor_covariance,
                                const std::vector<double>& specific_risk,
                                const std::vector<double>& weights,
                                double periods_per_year);

// Save risk metrics to a CSV file in the Rust format.
void save_risk_metrics_csv(const RiskMetrics& metrics,
                           const std::string& output_path);
