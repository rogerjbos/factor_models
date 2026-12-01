// ============================================================================
//  statistical_attribution.cpp — see statistical_attribution.h.
//  Least squares is the same Eigen JacobiSVD solve the attribution
//  module uses, so the factor returns are the minimum-norm
//  least-squares solution when a period's cross-section is thin.
// ============================================================================

#include "statistical_attribution.h"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>

std::map<std::string, double> compound_interval_returns(
    const std::map<std::string, std::map<std::string, double>>& daily,
    const std::string& start_exclusive, const std::string& end_inclusive) {
    std::map<std::string, double> growth;  // ticker -> prod(1 + r)
    for (const auto& [date, by_ticker] : daily) {
        if (date <= start_exclusive || date > end_inclusive) continue;
        for (const auto& [ticker, ret] : by_ticker) {
            auto it = growth.find(ticker);
            if (it == growth.end())
                growth[ticker] = 1.0 + ret;
            else
                it->second *= 1.0 + ret;
        }
    }
    std::map<std::string, double> out;
    for (const auto& [ticker, g] : growth) out[ticker] = g - 1.0;
    return out;
}

std::vector<std::map<std::string, double>> compound_all_intervals(
    const std::map<std::string, std::map<std::string, double>>& daily,
    const std::vector<std::string>& boundaries) {
    std::vector<std::map<std::string, double>> growth(
        boundaries.empty() ? 0 : boundaries.size() - 1);
    std::size_t interval = 0;  // daily dates arrive in ascending order
    for (const auto& [date, by_ticker] : daily) {
        while (interval + 1 < boundaries.size() &&
               date > boundaries[interval + 1])
            ++interval;
        if (boundaries.empty() || date <= boundaries.front() ||
            date > boundaries.back())
            continue;
        // Invariant: boundaries[interval] < date <= boundaries[interval+1].
        for (const auto& [ticker, ret] : by_ticker) {
            auto it = growth[interval].find(ticker);
            if (it == growth[interval].end())
                growth[interval][ticker] = 1.0 + ret;
            else
                it->second *= 1.0 + ret;
        }
    }
    for (auto& period : growth)
        for (auto& [ticker, g] : period) g -= 1.0;
    return growth;
}

std::pair<Matrix, std::vector<std::string>> pairwise_covariance(
    const std::map<std::string, std::map<std::string, double>>& daily,
    const std::vector<std::string>& tickers, std::size_t min_obs) {
    // Per-ticker series as (date index, return) pairs, ascending by
    // date because `daily` is a std::map: pair overlaps are then a
    // two-pointer merge instead of repeated map lookups.
    std::map<std::string, std::vector<std::pair<std::size_t, double>>> series;
    std::size_t date_idx = 0;
    for (const auto& [date, by_ticker] : daily) {
        (void)date;
        for (const auto& [ticker, ret] : by_ticker)
            series[ticker].push_back({date_idx, ret});
        ++date_idx;
    }

    std::vector<std::string> keep;
    for (const std::string& t : tickers) {
        const auto it = series.find(t);
        if (it != series.end() && it->second.size() >= min_obs)
            keep.push_back(t);
    }

    const std::size_t n = keep.size();
    Matrix cov(n, std::vector<double>(n, 0.0));
    for (std::size_t i = 0; i < n; ++i) {
        const auto& si = series[keep[i]];
        for (std::size_t j = i; j < n; ++j) {
            const auto& sj = series[keep[j]];
            // Common dates, with pair-specific means (two passes over
            // the merged overlap).
            double sum_i = 0.0, sum_j = 0.0;
            std::size_t count = 0;
            std::size_t a = 0, b = 0;
            while (a < si.size() && b < sj.size()) {
                if (si[a].first < sj[b].first) ++a;
                else if (sj[b].first < si[a].first) ++b;
                else {
                    sum_i += si[a].second;
                    sum_j += sj[b].second;
                    ++count;
                    ++a;
                    ++b;
                }
            }
            if (count < min_obs || count < 2) {
                cov[i][j] = cov[j][i] = 0.0;
                continue;
            }
            const double mean_i = sum_i / static_cast<double>(count);
            const double mean_j = sum_j / static_cast<double>(count);
            double ss = 0.0;
            a = 0;
            b = 0;
            while (a < si.size() && b < sj.size()) {
                if (si[a].first < sj[b].first) ++a;
                else if (sj[b].first < si[a].first) ++b;
                else {
                    ss += (si[a].second - mean_i) * (sj[b].second - mean_j);
                    ++a;
                    ++b;
                }
            }
            cov[i][j] = cov[j][i] = ss / static_cast<double>(count - 1);
        }
    }
    return {cov, keep};
}

namespace {

// One period of statistical attribution against `model`, with the
// factor space fixed at `k_factors` columns (the model's own columns,
// zero-padded or truncated to fit). Appends to `out`.
void attribute_one_period(const StatisticalRiskModel& model,
                          std::size_t k_factors,
                          const std::vector<std::string>& factor_names,
                          const std::map<std::string, double>& rets,
                          AttributionResults& out) {
    std::map<std::string, std::size_t> row_of;
    for (std::size_t i = 0; i < model.security_ids.size(); ++i)
        row_of[model.security_ids[i]] = i;
    auto loading = [&model](std::size_t row, std::size_t k) {
        return k < model.num_factors ? model.factor_loadings[row][k] : 0.0;
    };

    std::vector<std::string> covered;
    for (const auto& [id, ret] : rets) {
        (void)ret;
        if (row_of.count(id)) covered.push_back(id);
    }

    Eigen::VectorXd factor_ret(static_cast<Eigen::Index>(k_factors));
    factor_ret.setZero();
    if (!covered.empty() && k_factors > 0) {
        Eigen::MatrixXd x(static_cast<Eigen::Index>(covered.size()),
                          static_cast<Eigen::Index>(k_factors));
        Eigen::VectorXd r(static_cast<Eigen::Index>(covered.size()));
        for (std::size_t i = 0; i < covered.size(); ++i) {
            const std::size_t row = row_of[covered[i]];
            r[static_cast<Eigen::Index>(i)] = rets.at(covered[i]);
            for (std::size_t k = 0; k < k_factors; ++k)
                x(static_cast<Eigen::Index>(i),
                  static_cast<Eigen::Index>(k)) = loading(row, k);
        }
        const Eigen::JacobiSVD<Eigen::MatrixXd> svd(
            x, Eigen::ComputeThinU | Eigen::ComputeThinV);
        if (svd.info() == Eigen::Success) factor_ret = svd.solve(r);
    }

    std::map<std::string, double> factor_map;
    for (std::size_t k = 0; k < k_factors; ++k)
        factor_map[factor_names[k]] = factor_ret[static_cast<Eigen::Index>(k)];
    out.factor_returns.push_back(factor_map);

    std::map<std::string, double> period_residuals;
    std::map<std::string, std::vector<double>> period_exposures;
    double ss_res = 0.0, ss_tot = 0.0, mean_ret = 0.0;
    for (const std::string& id : covered) mean_ret += rets.at(id);
    if (!covered.empty())
        mean_ret /= static_cast<double>(covered.size());
    for (const auto& [id, ret] : rets) {
        const auto it = row_of.find(id);
        if (it == row_of.end()) {
            period_exposures[id] = std::vector<double>(k_factors, 0.0);
            period_residuals[id] = ret;
            continue;
        }
        const std::size_t row = it->second;
        std::vector<double> xrow(k_factors);
        double predicted = 0.0;
        for (std::size_t k = 0; k < k_factors; ++k) {
            xrow[k] = loading(row, k);
            predicted += xrow[k] * factor_ret[static_cast<Eigen::Index>(k)];
        }
        period_exposures[id] = xrow;
        const double residual = ret - predicted;
        period_residuals[id] = residual;
        ss_res += residual * residual;
        const double dev = ret - mean_ret;
        ss_tot += dev * dev;
    }
    out.residuals.push_back(period_residuals);
    out.exposures.push_back(period_exposures);
    out.r_squared.push_back(ss_tot > 0.0 ? 1.0 - ss_res / ss_tot : 0.0);
}

std::vector<std::string> pc_names(std::size_t k) {
    std::vector<std::string> names;
    for (std::size_t i = 0; i < k; ++i)
        names.push_back("PC" + std::to_string(i + 1));
    return names;
}

}  // namespace

AttributionResults build_statistical_attribution(
    const StatisticalRiskModel& model,
    const std::vector<std::string>& period_labels,
    const std::vector<std::map<std::string, double>>& period_returns) {
    AttributionResults out;
    out.factor_names = pc_names(model.num_factors);
    out.dates = period_labels;
    for (const auto& rets : period_returns)
        attribute_one_period(model, model.num_factors, out.factor_names,
                             rets, out);
    return out;
}

AttributionResults build_statistical_attribution_wf(
    const std::vector<StatisticalRiskModel>& models,
    const std::vector<std::string>& period_labels,
    const std::vector<std::map<std::string, double>>& period_returns) {
    if (models.size() != period_returns.size())
        throw std::runtime_error(
            "build_statistical_attribution_wf: one model per period "
            "required");
    AttributionResults out;
    const std::size_t k_factors = models.empty() ? 0 : models[0].num_factors;
    out.factor_names = pc_names(k_factors);
    out.dates = period_labels;
    for (std::size_t t = 0; t < period_returns.size(); ++t)
        attribute_one_period(models[t], k_factors, out.factor_names,
                             period_returns[t], out);
    return out;
}

std::vector<int> align_statistical_model(const StatisticalRiskModel& reference,
                                         StatisticalRiskModel& model) {
    std::map<std::string, std::size_t> ref_row;
    for (std::size_t i = 0; i < reference.security_ids.size(); ++i)
        ref_row[reference.security_ids[i]] = i;
    const std::size_t k_ref = reference.num_factors;
    const std::size_t k_mod = model.num_factors;
    // dot[j][k] = <reference PC j, model PC k> over common securities.
    std::vector<std::vector<double>> dot(k_ref,
                                         std::vector<double>(k_mod, 0.0));
    for (std::size_t i = 0; i < model.security_ids.size(); ++i) {
        const auto it = ref_row.find(model.security_ids[i]);
        if (it == ref_row.end()) continue;
        const std::size_t r = it->second;
        for (std::size_t j = 0; j < k_ref; ++j)
            for (std::size_t k = 0; k < k_mod; ++k)
                dot[j][k] += reference.factor_loadings[r][j] *
                             model.factor_loadings[i][k];
    }
    std::vector<int> best(k_mod, -1);
    for (std::size_t k = 0; k < k_mod; ++k) {
        double best_abs = -1.0;
        for (std::size_t j = 0; j < k_ref; ++j)
            if (std::abs(dot[j][k]) > best_abs) {
                best_abs = std::abs(dot[j][k]);
                best[k] = static_cast<int>(j);
            }
        // Sign fix against the same-index reference column.
        if (k < k_ref && dot[k][k] < 0.0)
            for (std::size_t i = 0; i < model.security_ids.size(); ++i)
                model.factor_loadings[i][k] = -model.factor_loadings[i][k];
    }
    return best;
}
