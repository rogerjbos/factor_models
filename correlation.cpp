// ============================================================================
//  correlation.cpp — see correlation.h. Mirrors the Rust
//  src/correlation.rs (the ClickHouse fetch itself lives in
//  clickhouse_fetch.cpp, the only TU that includes clickhouse headers).
// ============================================================================

#include "correlation.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>

#include "utilities.h"

namespace {

// Shortest round-trip formatting, for error messages that embed a
// value (the Rust formats f64 with Display, which is also shortest).
std::string fmt_value(double v) {
    char buf[40];
    const auto res = std::to_chars(buf, buf + sizeof(buf), v);
    return std::string(buf, res.ptr);
}

double quadratic_form(const std::vector<double>& w, const Matrix& cov) {
    const std::size_t n = w.size();
    double total = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        double row = 0.0;
        for (std::size_t j = 0; j < n; ++j) row += cov[i][j] * w[j];
        total += w[i] * row;
    }
    return total;
}

std::vector<double> cov_times(const std::vector<double>& w, const Matrix& cov) {
    const std::size_t n = w.size();
    std::vector<double> out(n, 0.0);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) out[i] += cov[i][j] * w[j];
    return out;
}

}  // namespace

std::string ch_server_host(ChServer server) {
    return server == ChServer::Ace ? "192.168.86.46" : "192.168.86.56";
}

std::string ch_server_name(ChServer server) {
    return server == ChServer::Ace ? "Ace" : "Mini";
}

std::tuple<Matrix, std::vector<std::string>, std::size_t> build_aligned_matrix(
    const std::vector<ReturnRow>& rows,
    const std::vector<std::string>& symbol_order) {
    // (symbol -> (date -> return)); non-finite returns are skipped and
    // a later duplicate overwrites an earlier one, as in the Rust.
    std::map<std::string, std::map<std::string, double>> by_symbol;
    for (const auto& r : rows)
        if (std::isfinite(r.ret)) by_symbol[r.symbol][r.date] = r.ret;

    // Keep requested symbols that actually have data, preserving order.
    std::vector<std::string> present;
    for (const auto& s : symbol_order) {
        if (by_symbol.count(s)) {
            present.push_back(s);
        } else {
            std::cerr << "Warning: No return data for symbol '" << s
                      << "' over the window; dropping it\n";
        }
    }

    if (present.empty())
        throw std::runtime_error(
            "None of the requested symbols had any return data over the window");

    // Common dates = intersection of the date sets across all present
    // symbols (std::set iteration is ascending, as with BTreeSet).
    std::set<std::string> common;
    bool first = true;
    for (const auto& s : present) {
        std::set<std::string> dates;
        for (const auto& [date, ret] : by_symbol[s]) dates.insert(date);
        if (first) {
            common = dates;
            first = false;
        } else {
            std::set<std::string> next;
            std::set_intersection(common.begin(), common.end(), dates.begin(),
                                  dates.end(), std::inserter(next, next.begin()));
            common = next;
        }
    }
    const std::vector<std::string> common_dates(common.begin(), common.end());

    const std::size_t t = common_dates.size();
    const std::size_t n = present.size();
    if (t < 2)
        throw std::runtime_error(
            "Only " + std::to_string(t) + " common date(s) across " +
            std::to_string(n) +
            " symbol(s) after alignment; need at least 2. "
            "Widen the date range or reduce the symbol set.");

    Matrix matrix(t, std::vector<double>(n, 0.0));
    for (std::size_t j = 0; j < n; ++j) {
        const auto& series = by_symbol[present[j]];
        for (std::size_t i = 0; i < t; ++i)
            matrix[i][j] = series.at(common_dates[i]);  // present by construction
    }
    return {matrix, present, t};
}

CorrelationResult correlation_result_from_rows(
    const std::vector<ReturnRow>& rows,
    const std::vector<std::string>& symbol_order) {
    auto [matrix, symbols, t] = build_aligned_matrix(rows, symbol_order);
    CorrelationResult out;
    out.symbols = symbols;
    out.matrix = calculate_correlation_matrix(matrix);
    out.covariance = calculate_covariance_matrix(matrix);
    out.num_observations = t;
    return out;
}

Matrix cor_to_cov(const Matrix& corr, const std::vector<double>& stdev) {
    const std::size_t r = corr.size();
    const std::size_t c = r == 0 ? 0 : corr[0].size();
    if (r != c)
        throw std::runtime_error("Correlation matrix must be square, got " +
                                 std::to_string(r) + "x" + std::to_string(c));
    if (stdev.size() != r)
        throw std::runtime_error("stdev length (" + std::to_string(stdev.size()) +
                                 ") must match correlation dimension (" +
                                 std::to_string(r) + ")");
    Matrix cov(r, std::vector<double>(c, 0.0));
    for (std::size_t i = 0; i < r; ++i)
        for (std::size_t j = 0; j < c; ++j)
            cov[i][j] = corr[i][j] * stdev[i] * stdev[j];
    return cov;
}

double portfolio_risk(const std::vector<double>& w, const Matrix& cov) {
    return std::sqrt(std::max(quadratic_form(w, cov), 0.0));
}

std::vector<double> marginal_risk_contributions(const std::vector<double>& w,
                                                const Matrix& cov) {
    const double risk = portfolio_risk(w, cov);
    const std::vector<double> vw = cov_times(w, cov);
    if (risk <= 0.0) return std::vector<double>(w.size(), 0.0);
    std::vector<double> out(w.size());
    for (std::size_t i = 0; i < w.size(); ++i) out[i] = vw[i] / risk;
    return out;
}

std::vector<double> risk_contributions(const std::vector<double>& w,
                                       const Matrix& cov) {
    const std::vector<double> mctr = marginal_risk_contributions(w, cov);
    std::vector<double> out(w.size());
    for (std::size_t i = 0; i < w.size(); ++i) out[i] = w[i] * mctr[i];
    return out;
}

ErcResult equal_risk_contribution(const Matrix& cov) {
    const std::size_t n = cov.size();
    if (n == 0)
        throw std::runtime_error("Covariance matrix has no assets (0 rows)");
    const std::vector<double> budget(n, 1.0 / static_cast<double>(n));
    return risk_budget_portfolio(cov, budget);
}

ErcResult risk_budget_portfolio(const Matrix& cov,
                                const std::vector<double>& budget) {
    const std::size_t n = cov.size();
    const std::size_t ncols = n == 0 ? 0 : cov[0].size();
    if (ncols != n)
        throw std::runtime_error("Covariance matrix must be square, got " +
                                 std::to_string(n) + "x" + std::to_string(ncols));
    if (n == 0)
        throw std::runtime_error("Covariance matrix has no assets (0 rows)");
    if (budget.size() != n)
        throw std::runtime_error("Risk budget length (" +
                                 std::to_string(budget.size()) +
                                 ") must match covariance dimension (" +
                                 std::to_string(n) + ")");
    for (double b : budget)
        if (!(b > 0.0) || !std::isfinite(b))
            throw std::runtime_error("All risk budgets must be positive and finite");
    // Variances must be positive for the coordinate update to be well defined.
    for (std::size_t i = 0; i < n; ++i) {
        const double v = cov[i][i];
        if (!(v > 0.0) || !std::isfinite(v))
            throw std::runtime_error("Asset " + std::to_string(i) +
                                     " has non-positive or non-finite variance (" +
                                     fmt_value(v) + "); cannot run ERC");
    }

    // Normalize the budget so the contributions are comparable across assets.
    double budget_sum = 0.0;
    for (double x : budget) budget_sum += x;
    std::vector<double> b(n);
    for (std::size_t i = 0; i < n; ++i) b[i] = budget[i] / budget_sum;

    // Initialize at inverse-volatility weights (the exact answer when
    // assets are uncorrelated, and a strong warm start otherwise).
    std::vector<double> w(n);
    for (std::size_t i = 0; i < n; ++i) w[i] = 1.0 / std::sqrt(cov[i][i]);

    const std::size_t max_iter = 100000;
    const double tol = 1e-12;

    std::size_t iterations = 0;
    bool converged = false;
    for (std::size_t sweep = 0; sweep < max_iter; ++sweep) {
        ++iterations;
        double max_delta = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            // alpha = sum_{j != i} V[i,j] * w[j]
            double alpha = 0.0;
            for (std::size_t j = 0; j < n; ++j)
                if (j != i) alpha += cov[i][j] * w[j];
            const double v_ii = cov[i][i];
            // Solve V[i,i] w_i^2 + alpha w_i - b_i = 0, positive root.
            const double disc = alpha * alpha + 4.0 * v_ii * b[i];
            const double new_wi = (-alpha + std::sqrt(disc)) / (2.0 * v_ii);
            max_delta = std::max(max_delta, std::abs(new_wi - w[i]));
            w[i] = new_wi;
        }
        if (max_delta < tol) {
            converged = true;
            break;
        }
    }

    // Normalize to a fully-invested, long-only portfolio (sum w = 1).
    double sum = 0.0;
    for (double x : w) sum += x;
    if (!(sum > 0.0))
        throw std::runtime_error(
            "ERC optimization produced a non-positive weight sum; check the covariance");
    for (double& x : w) x /= sum;

    ErcResult out;
    out.weights = w;
    out.risk = portfolio_risk(w, cov);
    out.mctr = marginal_risk_contributions(w, cov);
    out.risk_contrib = risk_contributions(w, cov);
    out.relative_contrib.assign(n, 0.0);
    if (out.risk > 0.0)
        for (std::size_t i = 0; i < n; ++i)
            out.relative_contrib[i] = out.risk_contrib[i] / out.risk;
    out.iterations = iterations;
    out.converged = converged;
    return out;
}
