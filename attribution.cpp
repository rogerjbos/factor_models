// ============================================================================
//  attribution.cpp — see attribution.h. Mirrors the Rust
//  src/attribution.rs. Least squares is an SVD pseudo-inverse solve
//  (Eigen JacobiSVD), as ndarray-linalg's LeastSquaresSvd is in the
//  Rust; both produce the minimum-norm least-squares solution.
// ============================================================================

#include "attribution.h"

#include <Eigen/Dense>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {

// Carino linking coefficient term: ln(1+r)/r, with the r -> 0 limit of
// 1. Returns 1 for degenerate inputs (r <= -1).
double carino_term(double r) {
    if (r <= -1.0 || std::abs(r) < 1e-12) return 1.0;
    return std::log(1.0 + r) / r;
}

}  // namespace

AttributionResults fit_attribution(std::vector<SecurityData> returns,
                                   bool /*robust*/) {
    if (returns.empty())
        throw std::runtime_error("No return data provided");

    // Group data by date (std::map keeps the dates sorted ascending;
    // input order is preserved within each date).
    std::map<std::string, std::vector<const SecurityData*>> by_date;
    for (const auto& data : returns) by_date[data.date].push_back(&data);

    // Deterministic factor order: intercept first, then the first
    // record's exposure names in sorted order (std::map order).
    std::vector<std::string> factor_names;
    factor_names.push_back(MARKET_FACTOR);
    for (const auto& [name, value] : returns[0].exposures) {
        (void)value;
        factor_names.push_back(name);
    }
    const std::size_t n_factors = factor_names.size();

    AttributionResults out;
    out.factor_names = factor_names;

    for (const auto& [date, securities] : by_date) {
        out.dates.push_back(date);
        const std::size_t n_securities = securities.size();

        // Exposure matrix X (N x K) and return vector r (N).
        Eigen::MatrixXd exposures(static_cast<Eigen::Index>(n_securities),
                                  static_cast<Eigen::Index>(n_factors));
        Eigen::VectorXd returns_vec(static_cast<Eigen::Index>(n_securities));
        for (std::size_t i = 0; i < n_securities; ++i) {
            const SecurityData& sec = *securities[i];
            returns_vec[static_cast<Eigen::Index>(i)] = sec.return_val;
            exposures(static_cast<Eigen::Index>(i), 0) = 1.0;  // market intercept
            for (std::size_t k = 1; k < n_factors; ++k) {
                const auto it = sec.exposures.find(factor_names[k]);
                exposures(static_cast<Eigen::Index>(i),
                          static_cast<Eigen::Index>(k)) =
                    it == sec.exposures.end() ? 0.0 : it->second;
            }
        }

        // Least-squares solve of X f = r; on solver failure the Rust
        // falls back to zero factor returns.
        const Eigen::JacobiSVD<Eigen::MatrixXd> svd(
            exposures, Eigen::ComputeThinU | Eigen::ComputeThinV);
        Eigen::VectorXd factor_ret(static_cast<Eigen::Index>(n_factors));
        if (svd.info() == Eigen::Success) {
            factor_ret = svd.solve(returns_vec);
        } else {
            factor_ret.setZero();
        }

        std::map<std::string, double> factor_map;
        for (std::size_t k = 0; k < n_factors; ++k)
            factor_map[factor_names[k]] = factor_ret[static_cast<Eigen::Index>(k)];
        out.factor_returns.push_back(factor_map);

        // Residuals, the exposures used, and R-squared for this date.
        const Eigen::VectorXd predicted = exposures * factor_ret;
        std::map<std::string, double> period_residuals;
        std::map<std::string, std::vector<double>> period_exposures;
        double ss_res = 0.0, ss_tot = 0.0;
        const double mean_return = returns_vec.mean();
        for (std::size_t i = 0; i < n_securities; ++i) {
            const SecurityData& sec = *securities[i];
            const double residual =
                returns_vec[static_cast<Eigen::Index>(i)] -
                predicted[static_cast<Eigen::Index>(i)];
            period_residuals[sec.id] = residual;
            std::vector<double> row(n_factors);
            for (std::size_t k = 0; k < n_factors; ++k)
                row[k] = exposures(static_cast<Eigen::Index>(i),
                                   static_cast<Eigen::Index>(k));
            period_exposures[sec.id] = row;

            ss_res += residual * residual;
            const double dev =
                returns_vec[static_cast<Eigen::Index>(i)] - mean_return;
            ss_tot += dev * dev;
        }
        out.residuals.push_back(period_residuals);
        out.exposures.push_back(period_exposures);
        out.r_squared.push_back(ss_tot > 0.0 ? 1.0 - ss_res / ss_tot : 0.0);
    }

    out.factor_covariance = std::nullopt;
    out.residual_covariance = std::nullopt;
    return out;
}

ContributionResults fit_contribution(
    const AttributionResults& attribution,
    const std::vector<std::map<std::string, double>>& portfolio_weights,
    const std::vector<std::map<std::string, double>>& benchmark_weights) {
    if (attribution.factor_returns.empty())
        throw std::runtime_error("No factor returns in attribution results");

    const std::size_t n_periods = attribution.factor_returns.size();
    if (portfolio_weights.size() != n_periods)
        throw std::runtime_error("Portfolio weights (" +
                                 std::to_string(portfolio_weights.size()) +
                                 ") must match number of periods (" +
                                 std::to_string(n_periods) + ")");

    const std::vector<std::string>& factor_names = attribution.factor_names;
    ContributionResults out;
    std::size_t uncovered = 0;

    for (std::size_t t = 0; t < n_periods; ++t) {
        const auto& factor_rets = attribution.factor_returns[t];
        const auto& period_exposures = attribution.exposures[t];
        const auto& period_residuals = attribution.residuals[t];

        // Active weights: portfolio minus benchmark (no benchmark entry
        // for a period degenerates to absolute portfolio attribution).
        std::map<std::string, double> active;
        for (const auto& [id, w] : portfolio_weights[t]) active[id] += w;
        if (t < benchmark_weights.size())
            for (const auto& [id, w] : benchmark_weights[t]) active[id] -= w;

        // Portfolio factor exposures B_k and residual pickup S.
        std::vector<double> b(factor_names.size(), 0.0);
        double residual = 0.0;
        for (const auto& [id, w] : active) {
            if (w == 0.0) continue;
            const auto xit = period_exposures.find(id);
            const auto eit = period_residuals.find(id);
            if (xit != period_exposures.end() && eit != period_residuals.end()) {
                const std::vector<double>& x = xit->second;
                for (std::size_t k = 0; k < x.size(); ++k) b[k] += w * x[k];
                residual += w * eit->second;
            } else {
                // Held security absent from that day's regression: it
                // can't be attributed, drop with a count.
                ++uncovered;
            }
        }

        std::map<std::string, double> period_contrib;
        double period_total = residual;
        for (std::size_t k = 0; k < factor_names.size(); ++k) {
            const auto fit = factor_rets.find(factor_names[k]);
            const double f = fit == factor_rets.end() ? 0.0 : fit->second;
            const double contribution = b[k] * f;
            period_contrib[factor_names[k]] = contribution;
            period_total += contribution;
        }

        out.periodic_returns.push_back(period_contrib);
        out.periodic_residuals.push_back(residual);
        out.periodic_totals.push_back(period_total);
    }

    if (uncovered > 0)
        std::cerr << "Warning: fit_contribution: " << uncovered
                  << " position-day(s) had no regression coverage and were "
                     "excluded\n";

    // Geometric total return and Carino linking, so the linked
    // contributions sum exactly to the compound return.
    double total = 1.0;
    for (double r : out.periodic_totals) total *= 1.0 + r;
    out.total_return = total - 1.0;

    const double denom = carino_term(out.total_return);
    double residual_contribution = 0.0;
    for (std::size_t t = 0; t < n_periods; ++t) {
        const double link = carino_term(out.periodic_totals[t]) / denom;
        for (const auto& [name, c] : out.periodic_returns[t])
            out.aggregated_returns[name] += link * c;
        residual_contribution += link * out.periodic_residuals[t];
    }
    out.residual_contribution = residual_contribution;
    return out;
}
