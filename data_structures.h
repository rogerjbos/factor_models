// ============================================================================
//  data_structures.h — core types, mirroring the Rust src/data_structures.rs.
//
//  Matrices are std::vector<std::vector<double>> (row-major), the direct
//  counterpart of the Rust Vec<Vec<f64>> used in the model structs.
//  Dates are ISO strings ("2020-01-31"); nothing in the models does date
//  arithmetic, so no date type is needed.
// ============================================================================

#pragma once

#include <map>
#include <optional>
#include <string>
#include <vector>

using Matrix = std::vector<std::vector<double>>;

// Security data with returns, weights, and factor exposures
struct SecurityData {
    std::string id;
    std::string date;  // ISO date
    double return_val = 0.0;
    std::optional<double> weight;
    std::map<std::string, double> exposures;
};

// Results from factor attribution model
struct AttributionResults {
    // Regression dates, ascending; all per-period vectors below align to this
    std::vector<std::string> dates;
    // Factor names in estimation order (intercept "market" first)
    std::vector<std::string> factor_names;
    // Factor returns by date (T x K, keyed by factor name)
    std::vector<std::map<std::string, double>> factor_returns;
    // Per-date residuals keyed by security id
    std::vector<std::map<std::string, double>> residuals;
    // Per-date security exposures, each vector aligned to `factor_names`
    std::vector<std::map<std::string, std::vector<double>>> exposures;
    // R-squared values by date
    std::vector<double> r_squared;
    // Factor covariance matrix
    std::optional<Matrix> factor_covariance;
    // Residual covariance matrix
    std::optional<Matrix> residual_covariance;
};

// Statistical risk model results (PCA-based)
struct StatisticalRiskModel {
    // Number of factors selected
    std::size_t num_factors = 0;
    // Factor loadings (N x K matrix)
    Matrix factor_loadings;
    // Factor covariance matrix (K x K)
    Matrix factor_covariance;
    // Specific (idiosyncratic) risk per security (N vector)
    std::vector<double> specific_risk;
    // Security IDs corresponding to rows
    std::vector<std::string> security_ids;
    // Total covariance matrix (N x N) - optional due to size
    std::optional<Matrix> covariance_matrix;
    // Inverse covariance matrix for optimization - optional
    std::optional<Matrix> inverse_covariance;
};

// Fundamental risk model results (exposure-based)
struct FundamentalRiskModel {
    // Factor names
    std::vector<std::string> factor_names;
    // Factor loadings/exposures (N x K matrix)
    Matrix factor_exposures;
    // Factor covariance matrix (K x K)
    Matrix factor_covariance;
    // Specific risk per security (N vector)
    std::vector<double> specific_risk;
    // Security IDs corresponding to rows
    std::vector<std::string> security_ids;
    // Total covariance matrix (N x N) - optional due to size
    std::optional<Matrix> covariance_matrix;
    // Inverse covariance matrix - optional
    std::optional<Matrix> inverse_covariance;
};

// Per-security risk metrics from a statistical risk model
struct SecurityRiskMetrics {
    std::string security_id;
    double ivol = 0.0;              // specific_risk * 100 (daily % std dev)
    double predicted_beta = 0.0;    // beta vs benchmark
    double risk_contribution = 0.0; // % of total tracking variance
    std::vector<double> factor_exposures;  // scaled factor loadings * 100
};

// Portfolio risk metrics
struct RiskMetrics {
    // Total portfolio risk (annualized volatility)
    double total_risk = 0.0;
    // Tracking error vs benchmark (annualized)
    double tracking_error = 0.0;
    // R-squared vs benchmark
    double r_squared = 0.0;
    // Predicted beta vs benchmark
    double predicted_beta = 0.0;
    // Factor contributions to variance (std::map: sorted by factor name;
    // the Rust HashMap's iteration order is nondeterministic anyway)
    std::map<std::string, double> factor_contributions;
    // Specific risk contribution to variance
    double specific_risk_contribution = 0.0;
};

// A single (symbol, date, return) observation from ClickHouse
struct ReturnRow {
    std::string symbol;
    std::string date;  // ISO date
    double ret = 0.0;
};

// Correlation matrix together with the symbols labelling its rows/columns
struct CorrelationResult {
    // Symbols in row/column order (stocks as requested, then crypto);
    // symbols with no data over the window are omitted
    std::vector<std::string> symbols;
    // N x N Pearson correlation matrix aligned with `symbols`
    Matrix matrix;
    // N x N sample covariance matrix aligned with `symbols`
    Matrix covariance;
    // Number of common dates used after alignment
    std::size_t num_observations = 0;
};

// Equal Risk Contribution optimization result
struct ErcResult {
    // Optimized long-only weights, normalized to sum to 1
    std::vector<double> weights;
    // Portfolio volatility sqrt(w'Vw) at the solution
    double risk = 0.0;
    // Marginal contribution to risk per asset: (Vw)_i / risk
    std::vector<double> mctr;
    // Risk contribution per asset: w_i * MCTR_i (sums to `risk`)
    std::vector<double> risk_contrib;
    // Relative risk contribution: risk_contrib_i / risk (sums to 1)
    std::vector<double> relative_contrib;
    // Number of coordinate-descent sweeps performed
    std::size_t iterations = 0;
    // Whether the sweep-to-sweep change fell below the tolerance
    bool converged = false;
};

// Factor contribution results
struct ContributionResults {
    // Per-period factor contributions (unlinked single-period values)
    std::vector<std::map<std::string, double>> periodic_returns;
    // Per-period residual/specific contribution
    std::vector<double> periodic_residuals;
    // Per-period total portfolio return (factors + residual; exact identity)
    std::vector<double> periodic_totals;
    // Carino-linked factor contributions; together with
    // `residual_contribution` they sum exactly to `total_return`
    std::map<std::string, double> aggregated_returns;
    // Carino-linked residual/specific contribution
    double residual_contribution = 0.0;
    // Total portfolio return over all periods (geometric)
    double total_return = 0.0;
};
