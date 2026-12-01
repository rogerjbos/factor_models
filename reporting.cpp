// ============================================================================
//  reporting.cpp — see reporting.h. Mirrors the Rust src/reporting.rs,
//  including its conventions: the R-squared is the approximation
//  1 - TE^2 / total_risk^2 clamped to [0, 1], and the per-security
//  report's "active weights" are -benchmark (the R script's
//  portfolioWeight = 0 convention).
// ============================================================================

#include "reporting.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>

namespace {

// Portfolio factor exposures: e_j = sum_i w_i * L_ij
std::vector<double> factor_exposures(const Matrix& factor_loadings,
                                     const std::vector<double>& weights) {
    const std::size_t n = weights.size();
    const std::size_t k = factor_loadings.empty() ? 0 : factor_loadings[0].size();
    std::vector<double> exposures(k, 0.0);
    for (std::size_t j = 0; j < k; ++j)
        for (std::size_t i = 0; i < n; ++i)
            exposures[j] += weights[i] * factor_loadings[i][j];
    return exposures;
}

// e' * Sigma_f * e
double factor_quadratic(const std::vector<double>& exposures,
                        const Matrix& factor_covariance) {
    const std::size_t k = exposures.size();
    double out = 0.0;
    for (std::size_t i = 0; i < k; ++i)
        for (std::size_t j = 0; j < k; ++j)
            out += exposures[i] * factor_covariance[i][j] * exposures[j];
    return out;
}

// sum_i w_i^2 * s_i^2
double specific_quadratic(const std::vector<double>& specific_risk,
                          const std::vector<double>& weights) {
    double out = 0.0;
    for (std::size_t i = 0; i < weights.size(); ++i)
        out += weights[i] * weights[i] * specific_risk[i] * specific_risk[i];
    return out;
}

double calculate_tracking_error(const Matrix& factor_loadings,
                                const Matrix& factor_covariance,
                                const std::vector<double>& specific_risk,
                                const std::vector<double>& portfolio_weights,
                                const std::vector<double>& benchmark_weights,
                                double periods_per_year) {
    std::vector<double> active(portfolio_weights.size());
    for (std::size_t i = 0; i < active.size(); ++i)
        active[i] = portfolio_weights[i] - benchmark_weights[i];
    return calculate_portfolio_risk(factor_loadings, factor_covariance,
                                    specific_risk, active, periods_per_year);
}

double calculate_r_squared(double total_risk, double tracking_error) {
    const double r2 = 1.0 - (tracking_error * tracking_error) /
                                (total_risk * total_risk);
    return std::max(0.0, std::min(1.0, r2));
}

double calculate_predicted_beta(const Matrix& factor_loadings,
                                const Matrix& factor_covariance,
                                const std::vector<double>& specific_risk,
                                const std::vector<double>& portfolio_weights,
                                const std::vector<double>& benchmark_weights) {
    // beta = Cov(r_p, r_b) / Var(r_b) = (w_p' Sigma w_b) / (w_b' Sigma w_b)
    const std::vector<double> port_exp = factor_exposures(factor_loadings, portfolio_weights);
    const std::vector<double> bench_exp = factor_exposures(factor_loadings, benchmark_weights);

    double covariance = 0.0;
    const std::size_t k = port_exp.size();
    for (std::size_t i = 0; i < k; ++i)
        for (std::size_t j = 0; j < k; ++j)
            covariance += port_exp[i] * factor_covariance[i][j] * bench_exp[j];
    for (std::size_t i = 0; i < portfolio_weights.size(); ++i)
        covariance += portfolio_weights[i] * benchmark_weights[i] *
                      specific_risk[i] * specific_risk[i];

    const double bench_var = factor_quadratic(bench_exp, factor_covariance) +
                             specific_quadratic(specific_risk, benchmark_weights);
    return covariance / bench_var;
}

std::map<std::string, double> calculate_factor_contributions(
    const Matrix& factor_loadings,
    const Matrix& factor_covariance,
    const std::vector<double>& weights,
    const std::vector<std::string>& factor_names) {
    const std::vector<double> exposures = factor_exposures(factor_loadings, weights);
    const std::size_t k = exposures.size();

    std::map<std::string, double> contributions;
    for (std::size_t f = 0; f < k; ++f) {
        double factor_var = 0.0;
        for (std::size_t j = 0; j < k; ++j)
            factor_var += exposures[f] * factor_covariance[f][j] * exposures[j];
        contributions[factor_names[f]] = factor_var;
    }
    return contributions;
}

double round2(double x) { return std::round(x * 100.0) / 100.0; }

}  // namespace

double calculate_portfolio_risk(const Matrix& factor_loadings,
                                const Matrix& factor_covariance,
                                const std::vector<double>& specific_risk,
                                const std::vector<double>& weights,
                                double periods_per_year) {
    // sigma_p = sqrt(w' Sigma w), Sigma = L Sigma_f L' + Sigma_s
    const std::vector<double> exposures = factor_exposures(factor_loadings, weights);
    const double variance = factor_quadratic(exposures, factor_covariance) +
                            specific_quadratic(specific_risk, weights);
    return std::sqrt(variance) * std::sqrt(periods_per_year);
}

RiskMetrics risk_summary_report(const Matrix& factor_loadings,
                                const Matrix& factor_covariance,
                                const std::vector<double>& specific_risk,
                                const std::vector<double>& portfolio_weights,
                                const std::vector<double>* benchmark_weights,
                                const std::vector<std::string>& /*security_ids*/,
                                const std::vector<std::string>& factor_names,
                                double periods_per_year) {
    RiskMetrics metrics;
    metrics.total_risk = calculate_portfolio_risk(
        factor_loadings, factor_covariance, specific_risk, portfolio_weights,
        periods_per_year);

    if (benchmark_weights != nullptr) {
        metrics.tracking_error = calculate_tracking_error(
            factor_loadings, factor_covariance, specific_risk,
            portfolio_weights, *benchmark_weights, periods_per_year);
        metrics.r_squared =
            calculate_r_squared(metrics.total_risk, metrics.tracking_error);
        metrics.predicted_beta = calculate_predicted_beta(
            factor_loadings, factor_covariance, specific_risk,
            portfolio_weights, *benchmark_weights);
    } else {
        metrics.tracking_error = 0.0;
        metrics.r_squared = 1.0;
        metrics.predicted_beta = 1.0;
    }

    metrics.factor_contributions = calculate_factor_contributions(
        factor_loadings, factor_covariance, portfolio_weights, factor_names);
    metrics.specific_risk_contribution =
        specific_quadratic(specific_risk, portfolio_weights);
    return metrics;
}

std::vector<SecurityRiskMetrics> per_security_risk_report(
    const Matrix& factor_loadings,
    const Matrix& factor_covariance,
    const std::vector<double>& specific_risk,
    const std::vector<std::string>& security_ids,
    const std::vector<double>& benchmark_weights) {
    const std::size_t n = security_ids.size();
    const std::size_t k = factor_covariance.size();

    if (factor_loadings.size() != n || specific_risk.size() != n ||
        benchmark_weights.size() != n) {
        throw std::runtime_error(
            "Dimension mismatch: n_securities=" + std::to_string(n) +
            ", loadings=" + std::to_string(factor_loadings.size()) +
            ", specific_risk=" + std::to_string(specific_risk.size()) +
            ", bm_weights=" + std::to_string(benchmark_weights.size()));
    }

    // Benchmark factor exposures and variance.
    const std::vector<double> bm_exp = factor_exposures(factor_loadings, benchmark_weights);
    const double bm_var = factor_quadratic(bm_exp, factor_covariance) +
                          specific_quadratic(specific_risk, benchmark_weights);

    // Sigma_f * f_bm, for Cov(r_i, r_bm).
    std::vector<double> sigma_f_bm(k, 0.0);
    for (std::size_t a = 0; a < k; ++a)
        for (std::size_t b = 0; b < k; ++b)
            sigma_f_bm[a] += factor_covariance[a][b] * bm_exp[b];

    std::vector<double> predicted_betas(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        double cov_i_bm = 0.0;
        for (std::size_t j = 0; j < k; ++j)
            cov_i_bm += factor_loadings[i][j] * sigma_f_bm[j];
        cov_i_bm += benchmark_weights[i] * specific_risk[i] * specific_risk[i];
        predicted_betas[i] = bm_var > 1e-20 ? cov_i_bm / bm_var : 0.0;
    }

    // Active weights: equal-weight portfolio (0) vs benchmark -> -bm_w.
    std::vector<double> active_weights(n);
    for (std::size_t i = 0; i < n; ++i) active_weights[i] = -benchmark_weights[i];

    const std::vector<double> active_exp =
        factor_exposures(factor_loadings, active_weights);
    std::vector<double> sigma_f_active(k, 0.0);
    for (std::size_t a = 0; a < k; ++a)
        for (std::size_t b = 0; b < k; ++b)
            sigma_f_active[a] += factor_covariance[a][b] * active_exp[b];

    const double total_tracking_var =
        factor_quadratic(active_exp, factor_covariance) +
        specific_quadratic(specific_risk, active_weights);

    std::vector<double> risk_contributions(n, 0.0);
    if (std::abs(total_tracking_var) > 1e-20) {
        for (std::size_t i = 0; i < n; ++i) {
            double mctr_half = 0.0;
            for (std::size_t j = 0; j < k; ++j)
                mctr_half += factor_loadings[i][j] * sigma_f_active[j];
            mctr_half += active_weights[i] * specific_risk[i] * specific_risk[i];
            risk_contributions[i] =
                active_weights[i] * mctr_half / total_tracking_var * 100.0;
        }
    }

    std::vector<SecurityRiskMetrics> results;
    results.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        SecurityRiskMetrics m;
        m.security_id = security_ids[i];
        m.ivol = round2(specific_risk[i] * 100.0);
        m.predicted_beta = round2(predicted_betas[i]);
        m.risk_contribution = round2(risk_contributions[i]);
        // Factor exposures: L[i][j] * sqrt(eigenvalue_j) * 100 (not rounded)
        for (std::size_t j = 0; j < k; ++j)
            m.factor_exposures.push_back(factor_loadings[i][j] *
                                         std::sqrt(factor_covariance[j][j]) * 100.0);
        results.push_back(m);
    }
    return results;
}

void save_risk_metrics_csv(const RiskMetrics& metrics,
                           const std::string& output_path) {
    std::ofstream out(output_path);
    if (!out) throw std::runtime_error("Failed to create output CSV file: " + output_path);

    char buf[128];
    auto line4 = [&out, &buf](const std::string& name, double value) {
        std::snprintf(buf, sizeof(buf), "%.4f", value);
        out << name << ',' << buf << '\n';
    };

    out << "Metric,Value\n";
    line4("Total Risk", metrics.total_risk);
    line4("Tracking Error", metrics.tracking_error);
    line4("R-Squared", metrics.r_squared);
    line4("Predicted Beta", metrics.predicted_beta);
    line4("Specific Risk Contribution", metrics.specific_risk_contribution);

    out << "\nFactor,Contribution\n";
    for (const auto& [factor, contrib] : metrics.factor_contributions)
        line4(factor, contrib);
}
