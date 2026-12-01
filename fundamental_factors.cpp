// ============================================================================
//  fundamental_factors.cpp — see fundamental_factors.h.
// ============================================================================

#include "fundamental_factors.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>

namespace {

const double kNaN = std::numeric_limits<double>::quiet_NaN();

// Composite membership: raw column -> composite. Sign is +1 for every
// member in v1: each listed column is defined so that a higher value
// means "more" of the named trait (higher earnings yield = cheaper,
// higher ROIC = more profitable, higher asset growth = faster growth).
const std::map<std::string, std::vector<std::string>>& composites() {
    static const std::map<std::string, std::vector<std::string>> kComposites = {
        {"value",
         {"val_EP_q", "val_CFP_q", "val_salesToPrice", "val_ebitdaToEv",
          "val_fcfToPrice", "val_revToPrice", "qua_divYield",
          "qua_buybackYield_nonneg"}},
        {"quality",
         {"qua_gpta", "val_GPA_q", "val_assetTurnover", "qua_cashConversion",
          "val_ebitdaMargin"}},
        {"profitability",
         {"val_ROIC", "val_ROA_q", "val_ROAssets", "val_ROSales", "val_CFROI"}},
        {"growth",
         {"val_Ag", "val_Yg", "val_Gprof", "salesGrAvg10Y", "qua_gprev"}},
    };
    return kComposites;
}

double finite_or_nan(double v) { return std::isfinite(v) ? v : kNaN; }

double raw_value(const RawFactorRow& row, const std::string& column) {
    const auto it = row.values.find(column);
    if (it == row.values.end()) return kNaN;
    return finite_or_nan(it->second);
}

// Winsorize (1%/99%) + z-score one column across the cross-section.
// Missing values stay NaN here; callers substitute the neutral 0.
std::vector<double> zscore_column(const std::vector<double>& raw) {
    std::vector<double> sorted;
    sorted.reserve(raw.size());
    for (double v : raw)
        if (std::isfinite(v)) sorted.push_back(v);
    std::vector<double> out(raw.size(), kNaN);
    if (sorted.size() < 2) return out;
    std::sort(sorted.begin(), sorted.end());
    auto pct = [&sorted](double p) {
        const double idx = p * static_cast<double>(sorted.size() - 1);
        const std::size_t lo = static_cast<std::size_t>(idx);
        const std::size_t hi = std::min(lo + 1, sorted.size() - 1);
        const double frac = idx - static_cast<double>(lo);
        return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
    };
    const double lo = pct(0.01), hi = pct(0.99);
    double mean = 0.0;
    std::size_t n = 0;
    std::vector<double> clipped(raw.size(), kNaN);
    for (std::size_t i = 0; i < raw.size(); ++i) {
        if (!std::isfinite(raw[i])) continue;
        clipped[i] = std::min(std::max(raw[i], lo), hi);
        mean += clipped[i];
        ++n;
    }
    mean /= static_cast<double>(n);
    double var = 0.0;
    for (double v : clipped)
        if (std::isfinite(v)) var += (v - mean) * (v - mean);
    var /= static_cast<double>(n - 1);
    const double sd = std::sqrt(var);
    if (!(sd > 0.0)) return out;
    for (std::size_t i = 0; i < raw.size(); ++i)
        if (std::isfinite(clipped[i])) out[i] = (clipped[i] - mean) / sd;
    return out;
}

double neutral(double v) { return std::isfinite(v) ? v : 0.0; }

}  // namespace

const std::vector<std::string>& fundamental_raw_columns() {
    static const std::vector<std::string> kColumns = [] {
        std::vector<std::string> cols = {"mcap", "Predicted.Beta"};
        for (const auto& [name, members] : composites()) {
            (void)name;
            cols.insert(cols.end(), members.begin(), members.end());
        }
        std::sort(cols.begin(), cols.end());
        cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
        return cols;
    }();
    return kColumns;
}

const std::vector<std::string>& fundamental_continuous_factors() {
    static const std::vector<std::string> kFactors = {
        "size", "beta", "value", "quality", "profitability", "growth"};
    return kFactors;
}

Matrix build_standardized_exposures(const std::vector<RawFactorRow>& rows,
                                    const ExposureOptions& options,
                                    std::vector<std::string>* factor_names_out) {
    const std::size_t n = rows.size();

    // Z-scored raw columns, computed once per distinct column.
    std::map<std::string, std::vector<double>> z;
    auto zcolumn = [&](const std::string& column) -> const std::vector<double>& {
        auto it = z.find(column);
        if (it != z.end()) return it->second;
        std::vector<double> raw(n);
        for (std::size_t i = 0; i < n; ++i) raw[i] = raw_value(rows[i], column);
        return z.emplace(column, zscore_column(raw)).first->second;
    };

    // size: z of log(mcap) (mcap <= 0 / missing -> missing).
    std::vector<double> log_mcap(n, kNaN);
    for (std::size_t i = 0; i < n; ++i) {
        const double m = raw_value(rows[i], "mcap");
        if (std::isfinite(m) && m > 0.0) log_mcap[i] = std::log(m);
    }
    const std::vector<double> size_z = zscore_column(log_mcap);
    const std::vector<double>& beta_z = zcolumn("Predicted.Beta");

    // Composites: mean of member z-scores, then re-z-scored.
    std::map<std::string, std::vector<double>> composite_z;
    for (const auto& [name, members] : composites()) {
        std::vector<double> mean(n, kNaN);
        for (std::size_t i = 0; i < n; ++i) {
            double sum = 0.0;
            std::size_t cnt = 0;
            for (const std::string& m : members) {
                const double v = zcolumn(m)[i];
                if (std::isfinite(v)) {
                    sum += v;
                    ++cnt;
                }
            }
            if (cnt > 0) mean[i] = sum / static_cast<double>(cnt);
        }
        composite_z[name] = zscore_column(mean);
    }

    // Sector list (sorted, deterministic).
    std::set<std::string> sector_set;
    for (const auto& r : rows)
        if (!r.sector.empty()) sector_set.insert(r.sector);
    std::vector<std::string> sectors(sector_set.begin(), sector_set.end());
    if (options.drop_first_sector && !sectors.empty())
        sectors.erase(sectors.begin());

    if (factor_names_out) {
        *factor_names_out = fundamental_continuous_factors();
        for (const std::string& s : sectors)
            factor_names_out->push_back("sector:" + s);
    }

    const std::size_t k_cont = fundamental_continuous_factors().size();
    Matrix out(n, std::vector<double>(k_cont + sectors.size(), 0.0));
    for (std::size_t i = 0; i < n; ++i) {
        out[i][0] = neutral(size_z[i]);
        out[i][1] = neutral(beta_z[i]);
        out[i][2] = neutral(composite_z["value"][i]);
        out[i][3] = neutral(composite_z["quality"][i]);
        out[i][4] = neutral(composite_z["profitability"][i]);
        out[i][5] = neutral(composite_z["growth"][i]);
        for (std::size_t s = 0; s < sectors.size(); ++s)
            out[i][k_cont + s] = (rows[i].sector == sectors[s]) ? 1.0 : 0.0;
    }
    return out;
}

std::map<std::string, double> cap_weights(
    const std::vector<RawFactorRow>& rows) {
    std::map<std::string, double> best;  // symbol -> largest mcap seen
    for (const RawFactorRow& r : rows) {
        const auto it = r.values.find("mcap");
        if (it == r.values.end() || !std::isfinite(it->second) ||
            it->second <= 0.0)
            continue;
        const auto cur = best.find(r.symbol);
        if (cur == best.end() || it->second > cur->second)
            best[r.symbol] = it->second;
    }
    double total = 0.0;
    for (const auto& [sym, m] : best) total += m;
    std::map<std::string, double> out;
    if (total <= 0.0) return out;
    for (const auto& [sym, m] : best) out[sym] = m / total;
    return out;
}
