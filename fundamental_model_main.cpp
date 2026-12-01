// ============================================================================
//  fundamental_model_main.cpp — the `fundamental_model` binary: the
//  fundamental (Sharadar-factor) risk model on real data, plus optional
//  monthly fundamental attribution of a backtester portfolio run.
//
//  Method (v1, see fundamental_factors.h for the factor definitions):
//    * Exposures are MONTHLY. The monthly factor cross-sections that
//      master_backtesting writes to equity.factors (permaTicker-keyed,
//      mapped to trading symbols here) are winsorized / z-scored /
//      composited cross-sectionally — standardization is computed over
//      the full ~10k-name cross-section, not just the model universe.
//    * Factor returns are DAILY. For each trading day in [start, end]
//      the cross-sectional regression uses the most recent month-end
//      exposures dated BEFORE that day (no look-ahead), over a broad
//      estimation universe (default: the 2,000 largest names present
//      in both the first and last cross-section — a survivorship-
//      biased universe, acceptable for v1 risk estimation and noted
//      in the output). fit_fundamental_tv gives the factor-return
//      series, its covariance, and per-name specific risk; the model's
//      exposures are the last cross-section's.
//    * With --holdings (a backtester holdings.csv with daily
//      snapshots): portfolio risk from the latest snapshot under the
//      estimated model, and MONTHLY attribution — periods are the
//      calendar months spanned by the snapshots, asset returns are
//      compounded daily returns, exposures are the start-of-period
//      cross-section, and fit_attribution + fit_contribution (Carino
//      linking) decompose the portfolio return into market / factor /
//      residual contributions.
//
//  Outputs (in --out):
//    factor_returns.csv        date + one column per factor
//    factor_covariance.csv     daily factor covariance, labelled
//    specific_risk.csv         symbol, daily and annualized specific risk
//    exposures_latest.csv      symbol + latest standardized exposures
//    portfolio_risk_metrics.csv  (only with --holdings)
//    fundamental_attribution_summary.csv / _periodic.csv (with --holdings)
//
//  Examples:
//    PG=... ./build/fundamental_model --start 2025-01-01 --end 2025-12-31
//    PG=... ./build/fundamental_model --start 2024-01-01 --end 2025-12-31
//        --holdings ~/cpp_home/backtester/pf_runs/LC1/star/holdings.csv
//
//  The ClickHouse password is read from the PG environment variable.
// ============================================================================

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "attribution.h"
#include "clickhouse_fetch.h"
#include "correlation.h"
#include "fundamental_factors.h"
#include "reporting.h"
#include "risk_models.h"
#include "statistical_attribution.h"
#include "utilities.h"

namespace {

struct Args {
    std::string server = "ace";
    std::string universe;                 // optional backtester universe
    std::string start;                    // required
    std::string end;                      // default: latest factor period
    std::string holdings;                 // optional holdings.csv
    std::string out = "fundamental_out";
    std::size_t max_universe = 2000;
    double min_coverage = 0.6;            // fraction of trading days
    double min_price = 1.0;      // investability filter (universe mode)
    double min_adv = 50000.0;   // mean daily $ volume, trailing 60d
};

[[noreturn]] void usage_error(const std::string& msg) {
    std::cerr
        << "error: " << msg << "\n"
        << "usage: fundamental_model --start YYYY-MM-DD [options]\n"
        << "      --end YYYY-MM-DD     estimation end (default: latest "
           "factor period)\n"
        << "      --server ace|mini    ClickHouse server (default ace)\n"
        << "      --min-price X        investability filter, universe mode "
           "only: drop names whose last close before each\n"
        << "                           cross-section is below X (default "
           "1; 0 disables the price leg)\n"
        << "      --min-adv X          drop names whose trailing-60d mean "
           "daily dollar volume is below X (default 50000;\n"
        << "                           0 disables the volume leg)\n"
        << "      --universe NAME      backtester universe (LC, MC, SC, "
           "Micro, Stocks, ETF, or a batch like LC1): cross-sections and\n"
        << "                           standardization are scoped to its "
           "members, it becomes the estimation universe, and its\n"
        << "                           cap-weighted portfolio is the "
           "benchmark for risk and attribution\n"
        << "      --holdings FILE      backtester holdings.csv: adds "
           "portfolio risk + monthly attribution\n"
        << "      --out DIR            output directory (default "
           "fundamental_out)\n"
        << "      --max-universe N     estimation universe size by mcap "
           "(default 2000)\n"
        << "      --min-coverage F     min fraction of trading days with "
           "a return (default 0.6)\n";
    std::exit(2);
}

std::string fmt(double v) {
    if (std::isnan(v)) return "NaN";
    if (std::isinf(v)) return v > 0 ? "inf" : "-inf";
    char buf[64];
    const auto res = std::to_chars(buf, buf + sizeof buf, v);
    return std::string(buf, res.ptr);
}

double parse_double(const std::string& s, const std::string& what) {
    try {
        return std::stod(s);
    } catch (const std::exception&) {
        throw std::runtime_error("bad number for " + what + ": '" + s + "'");
    }
}

// Shift an ISO date by whole months (day clamped into the target month).
std::string add_months(const std::string& iso, int months) {
    std::tm tm{};
    tm.tm_year = std::stoi(iso.substr(0, 4)) - 1900;
    tm.tm_mon = std::stoi(iso.substr(5, 2)) - 1 + months;
    tm.tm_mday = std::stoi(iso.substr(8, 2));
    tm.tm_hour = 12;
    tm.tm_isdst = 0;
    timegm(&tm);  // normalizes the shifted month/year fields in place
    char buf[16];
    std::strftime(buf, sizeof buf, "%Y-%m-%d", &tm);
    return buf;
}

// One cross-section's exposures, standardized over its full name set,
// then aligned to a fixed symbol order.
struct AlignedCrossSection {
    std::string period;
    std::vector<std::string> factor_names;
    // symbol -> exposure row (only symbols present in the cross-section)
    std::unordered_map<std::string, std::vector<double>> by_symbol;
};

AlignedCrossSection align_cross_section(const FactorCrossSection& cs,
                                        const ExposureOptions& options) {
    AlignedCrossSection out;
    out.period = cs.period;
    // Dedupe by symbol (ticker reuse can put two permaTickers on one
    // symbol): keep the larger-mcap row.
    std::map<std::string, RawFactorRow> dedup;
    for (const RawFactorRow& r : cs.rows) {
        const auto it = dedup.find(r.symbol);
        if (it == dedup.end()) {
            dedup.emplace(r.symbol, r);
        } else {
            auto mcap = [](const RawFactorRow& x) {
                const auto i = x.values.find("mcap");
                return i == x.values.end() ? -1.0 : i->second;
            };
            if (mcap(r) > mcap(it->second)) it->second = r;
        }
    }
    std::vector<RawFactorRow> rows;
    rows.reserve(dedup.size());
    for (auto& [sym, r] : dedup) rows.push_back(std::move(r));
    const Matrix x = build_standardized_exposures(rows, options,
                                                  &out.factor_names);
    for (std::size_t i = 0; i < rows.size(); ++i)
        out.by_symbol.emplace(rows[i].symbol, x[i]);
    return out;
}

// Universe-aligned N x K matrix for one cross-section (zero rows for
// symbols the cross-section does not cover).
Matrix aligned_matrix(const AlignedCrossSection& cs,
                      const std::vector<std::string>& universe,
                      std::size_t k) {
    Matrix out(universe.size(), std::vector<double>(k, 0.0));
    for (std::size_t i = 0; i < universe.size(); ++i) {
        const auto it = cs.by_symbol.find(universe[i]);
        if (it != cs.by_symbol.end()) out[i] = it->second;
    }
    return out;
}

void write_csv_rows(const std::string& path,
                    const std::vector<std::string>& header,
                    const std::vector<std::vector<std::string>>& rows) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("cannot write " + path);
    for (std::size_t i = 0; i < header.size(); ++i)
        out << (i ? "," : "") << header[i];
    out << "\n";
    for (const auto& row : rows) {
        for (std::size_t i = 0; i < row.size(); ++i)
            out << (i ? "," : "") << row[i];
        out << "\n";
    }
}

}  // namespace

int main(int argc, char** argv) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) usage_error("missing value for " + flag);
            return argv[++i];
        };
        if (a == "--server") args.server = value(a);
        else if (a == "--universe") args.universe = value(a);
        else if (a == "--min-price") args.min_price = std::stod(value(a));
        else if (a == "--min-adv") args.min_adv = std::stod(value(a));
        else if (a == "--start") args.start = value(a);
        else if (a == "--end") args.end = value(a);
        else if (a == "--holdings") args.holdings = value(a);
        else if (a == "--out") args.out = value(a);
        else if (a == "--max-universe")
            args.max_universe = static_cast<std::size_t>(std::stoul(value(a)));
        else if (a == "--min-coverage")
            args.min_coverage = std::stod(value(a));
        else if (a == "--help" || a == "-h")
            usage_error("fundamental_model: fundamental risk model on real data");
        else usage_error("unknown argument '" + a + "'");
    }
    if (args.start.empty()) usage_error("--start is required");

    try {
        std::string server_lower = args.server;
        std::transform(server_lower.begin(), server_lower.end(),
                       server_lower.begin(),
                       [](unsigned char c) { return std::tolower(c); });
        ChServer server;
        if (server_lower == "ace") server = ChServer::Ace;
        else if (server_lower == "mini") server = ChServer::Mini;
        else throw std::runtime_error("Unknown --server '" + server_lower + "'");

        // ---- Universe membership (backtester universes, current
        // snapshot from equity.univ). ----
        std::set<std::string> members;
        if (!args.universe.empty()) {
            const std::vector<std::string> tickers =
                query_universe_tickers(server, args.universe);
            members.insert(tickers.begin(), tickers.end());
            if (members.size() < 50)
                throw std::runtime_error("universe '" + args.universe +
                                         "' has only " +
                                         std::to_string(members.size()) +
                                         " members in equity.univ");
            std::printf("universe %s: %zu member tickers (equity.univ, "
                        "current snapshot)\n",
                        args.universe.c_str(), members.size());
        }

        // ---- Monthly factor cross-sections (2 extra months of lead so
        // the first trading day has an in-force cross-section). ----
        const std::string fetch_from = add_months(args.start, -2);
        const std::string fetch_to = args.end.empty() ? "2100-01-01" : args.end;
        const std::vector<FactorCrossSection> cross_sections =
            query_factor_cross_sections(server, fetch_from, fetch_to);
        if (cross_sections.size() < 2)
            throw std::runtime_error("fewer than 2 factor cross-sections in range");
        if (args.end.empty()) args.end = cross_sections.back().period;
        // Scope the cross-sections to the universe BEFORE
        // standardization, so winsorizing / z-scores / composites /
        // sector sets are all universe-relative.
        std::vector<FactorCrossSection> scoped_sections;
        if (!members.empty()) {
            for (const FactorCrossSection& cs : cross_sections) {
                FactorCrossSection f;
                f.period = cs.period;
                for (const RawFactorRow& r : cs.rows)
                    if (members.count(r.symbol)) f.rows.push_back(r);
                scoped_sections.push_back(std::move(f));
            }
        } else {
            scoped_sections = cross_sections;
        }
        // Investability filter (universe mode; Roger's design for
        // Micro): point-in-time per cross-section — a name stays in a
        // month only if, as of that month-end, its last close was at
        // least --min-price and its trailing-60-trading-day mean
        // dollar volume at least --min-adv. Applied before
        // standardization, so filtered names leave the cross-section,
        // the estimation universe and the cap-weighted benchmark.
        if (!members.empty() &&
            (args.min_price > 0.0 || args.min_adv > 0.0)) {
            std::set<std::string> syms;
            std::vector<std::string> periods;
            for (const FactorCrossSection& cs : scoped_sections) {
                periods.push_back(cs.period);
                for (const RawFactorRow& r : cs.rows) syms.insert(r.symbol);
            }
            const std::vector<std::string> sym_vec(syms.begin(), syms.end());
            const auto invest = query_investability(server, sym_vec, periods);
            std::size_t first_before = 0, first_after = 0, last_before = 0,
                        last_after = 0;
            for (std::size_t i = 0; i < scoped_sections.size(); ++i) {
                FactorCrossSection& cs = scoped_sections[i];
                const auto pit = invest.find(cs.period);
                std::vector<RawFactorRow> kept_rows;
                for (const RawFactorRow& r : cs.rows) {
                    bool ok = false;
                    if (pit != invest.end()) {
                        const auto sit = pit->second.find(r.symbol);
                        if (sit != pit->second.end())
                            ok = (args.min_price <= 0.0 ||
                                  sit->second.last_close >= args.min_price) &&
                                 (args.min_adv <= 0.0 ||
                                  sit->second.adv >= args.min_adv);
                    }
                    if (ok) kept_rows.push_back(r);
                }
                if (i == 0) {
                    first_before = cs.rows.size();
                    first_after = kept_rows.size();
                }
                if (i + 1 == scoped_sections.size()) {
                    last_before = cs.rows.size();
                    last_after = kept_rows.size();
                }
                cs.rows = std::move(kept_rows);
            }
            std::printf("investability filter (price >= %.2f, ADV60 >= "
                        "%.0f): cross-section names %zu -> %zu (first), "
                        "%zu -> %zu (last)\n",
                        args.min_price, args.min_adv, first_before,
                        first_after, last_before, last_after);
        }
        const std::vector<FactorCrossSection>& model_sections =
            scoped_sections;
        std::printf("factor cross-sections: %zu, %s to %s (%zu names in latest)\n",
                    cross_sections.size(), cross_sections.front().period.c_str(),
                    cross_sections.back().period.c_str(),
                    cross_sections.back().rows.size());

        // Standardized exposures per cross-section (full-name z-scores),
        // in two flavours: with all sector dummies (risk fit) and with
        // the first sector dropped (attribution, which adds its own
        // market intercept).
        std::vector<AlignedCrossSection> aligned, aligned_attr;
        for (const FactorCrossSection& cs : model_sections) {
            aligned.push_back(align_cross_section(cs, ExposureOptions{}));
            ExposureOptions attr_opts;
            attr_opts.drop_first_sector = true;
            aligned_attr.push_back(align_cross_section(cs, attr_opts));
        }
        const std::vector<std::string> factor_names =
            aligned.back().factor_names;
        const std::size_t k_factors = factor_names.size();

        // ---- Estimation universe: in both the in-force-at-start and
        // the last cross-section, largest by last-cross-section mcap. ----
        std::size_t first_idx = 0;
        for (std::size_t i = 0; i < model_sections.size(); ++i)
            if (model_sections[i].period < args.start) first_idx = i;
        std::vector<std::string> universe;
        if (!members.empty()) {
            for (const auto& [sym, row] : aligned.back().by_symbol) {
                (void)row;
                if (aligned[first_idx].by_symbol.count(sym))
                    universe.push_back(sym);
            }
            std::sort(universe.begin(), universe.end());
            std::printf("estimation universe: %zu names (universe members "
                        "in both end cross-sections)\n",
                        universe.size());
        } else {
            std::vector<std::pair<double, std::string>> by_mcap;
            for (const auto& [sym, row] : aligned.back().by_symbol) {
                if (!aligned[first_idx].by_symbol.count(sym)) continue;
                const RawFactorRow* raw = nullptr;
                for (const RawFactorRow& r : model_sections.back().rows)
                    if (r.symbol == sym) { raw = &r; break; }
                double mcap = 0.0;
                if (raw) {
                    const auto it = raw->values.find("mcap");
                    if (it != raw->values.end()) mcap = it->second;
                }
                by_mcap.emplace_back(mcap, sym);
            }
            std::sort(by_mcap.begin(), by_mcap.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
            for (const auto& [m, sym] : by_mcap) {
                if (universe.size() >= args.max_universe) break;
                universe.push_back(sym);
            }
            std::sort(universe.begin(), universe.end());
            std::printf("estimation universe: %zu names (top %zu by mcap of "
                        "%zu in both end cross-sections)\n",
                        universe.size(), args.max_universe, by_mcap.size());
        }

        // ---- Daily returns for the universe. ----
        const std::vector<ReturnRow> ret_rows =
            query_stock_returns(server, universe, args.start, args.end);
        std::map<std::string, std::map<std::string, double>> daily;
        for (const ReturnRow& r : ret_rows) daily[r.date][r.symbol] = r.ret;
        if (daily.size() < 20)
            throw std::runtime_error("too few trading days with returns");
        std::vector<std::string> days;
        for (const auto& [d, m] : daily) days.push_back(d);
        std::printf("daily returns: %zu rows over %zu trading days, %s to %s\n",
                    ret_rows.size(), days.size(), days.front().c_str(),
                    days.back().c_str());

        // Coverage filter, then the T x N returns matrix (remaining
        // gaps filled with 0 = no trade that day).
        std::vector<std::string> kept;
        {
            std::unordered_map<std::string, std::size_t> counts;
            for (const auto& [d, m] : daily)
                for (const auto& [sym, v] : m) counts[sym]++;
            const std::size_t need = static_cast<std::size_t>(
                args.min_coverage * static_cast<double>(days.size()));
            for (const std::string& sym : universe)
                if (counts[sym] >= need) kept.push_back(sym);
        }
        std::printf("coverage filter (>= %.0f%% of days): %zu of %zu names kept\n",
                    100.0 * args.min_coverage, kept.size(), universe.size());
        if (kept.size() < k_factors + 5)
            throw std::runtime_error("too few names survive the coverage filter");
        Matrix returns(days.size(), std::vector<double>(kept.size(), 0.0));
        {
            std::unordered_map<std::string, std::size_t> col;
            for (std::size_t i = 0; i < kept.size(); ++i) col[kept[i]] = i;
            for (std::size_t t = 0; t < days.size(); ++t)
                for (const auto& [sym, v] : daily[days[t]]) {
                    const auto it = col.find(sym);
                    if (it != col.end()) returns[t][it->second] = v;
                }
        }

        // ---- Exposures in force per trading day (latest period < day).
        std::vector<Matrix> exposures_by_day;
        exposures_by_day.reserve(days.size());
        for (const std::string& day : days) {
            std::size_t idx = 0;
            bool found = false;
            for (std::size_t i = 0; i < model_sections.size(); ++i)
                if (model_sections[i].period < day) { idx = i; found = true; }
            if (!found)
                std::printf("warning: no cross-section before %s; using earliest\n",
                            day.c_str());
            exposures_by_day.push_back(
                aligned_matrix(aligned[idx], kept, k_factors));
        }

        // ---- The fit. ----
        const FundamentalTvResult fit = fit_fundamental_tv(
            returns, exposures_by_day, kept, factor_names, false);
        const FundamentalRiskModel& model = fit.model;

        std::filesystem::create_directories(args.out);
        {
            std::vector<std::string> header = {"date"};
            header.insert(header.end(), factor_names.begin(), factor_names.end());
            std::vector<std::vector<std::string>> rows;
            for (std::size_t t = 0; t < days.size(); ++t) {
                std::vector<std::string> row = {days[t]};
                for (double v : fit.factor_returns[t]) row.push_back(fmt(v));
                rows.push_back(std::move(row));
            }
            write_csv_rows(args.out + "/factor_returns.csv", header, rows);
        }
        {
            std::vector<std::string> header = {"factor"};
            header.insert(header.end(), factor_names.begin(), factor_names.end());
            std::vector<std::vector<std::string>> rows;
            for (std::size_t i = 0; i < k_factors; ++i) {
                std::vector<std::string> row = {factor_names[i]};
                for (double v : model.factor_covariance[i]) row.push_back(fmt(v));
                rows.push_back(std::move(row));
            }
            write_csv_rows(args.out + "/factor_covariance.csv", header, rows);
        }
        {
            std::vector<std::vector<std::string>> rows;
            for (std::size_t i = 0; i < kept.size(); ++i)
                rows.push_back({kept[i], fmt(model.specific_risk[i]),
                                fmt(model.specific_risk[i] * std::sqrt(252.0))});
            write_csv_rows(args.out + "/specific_risk.csv",
                           {"symbol", "specific_risk_daily",
                            "specific_risk_annualized"},
                           rows);
        }
        {
            std::vector<std::string> header = {"symbol"};
            header.insert(header.end(), factor_names.begin(), factor_names.end());
            // The model's own exposures: the cross-section in force on
            // the last estimation day, aligned to `kept`.
            const Matrix& latest = model.factor_exposures;
            std::vector<std::vector<std::string>> rows;
            for (std::size_t i = 0; i < kept.size(); ++i) {
                std::vector<std::string> row = {kept[i]};
                for (double v : latest[i]) row.push_back(fmt(v));
                rows.push_back(std::move(row));
            }
            write_csv_rows(args.out + "/exposures_latest.csv", header, rows);
        }

        std::printf("\nfundamental model: %zu factors, %zu names, %zu days\n",
                    k_factors, kept.size(), days.size());
        std::printf("factor vols (annualized):\n");
        for (std::size_t i = 0; i < k_factors; ++i)
            std::printf("  %-28s %7.2f%%\n", factor_names[i].c_str(),
                        100.0 * std::sqrt(std::max(0.0, model.factor_covariance[i][i])) *
                            std::sqrt(252.0));
        double mean_spec = 0.0;
        for (double v : model.specific_risk) mean_spec += v;
        std::printf("mean specific risk (annualized): %.2f%%\n",
                    100.0 * mean_spec / static_cast<double>(model.specific_risk.size()) *
                        std::sqrt(252.0));
        std::printf("wrote factor_returns.csv, factor_covariance.csv, "
                    "specific_risk.csv, exposures_latest.csv to %s\n",
                    args.out.c_str());

        // ---- Optional: portfolio risk + monthly attribution. ----
        if (!args.holdings.empty()) {
            const CsvTable htab = read_csv(args.holdings);
            const int h_date = htab.column_index("date");
            const int h_ticker = htab.column_index("ticker");
            const int h_weight = htab.column_index("weight");
            if (h_date < 0 || h_ticker < 0 || h_weight < 0)
                throw std::runtime_error(
                    "holdings.csv needs date,ticker,weight columns");
            std::map<std::string, std::map<std::string, double>> weights_by_date;
            for (const auto& row : htab.rows)
                weights_by_date[row[h_date]][row[h_ticker]] =
                    parse_double(row[h_weight], "weight");
            if (weights_by_date.size() < 2)
                throw std::runtime_error("holdings.csv has < 2 snapshot dates");

            // Portfolio risk at the last snapshot on or before --end.
            auto last_it = weights_by_date.upper_bound(args.end);
            if (last_it == weights_by_date.begin())
                throw std::runtime_error("no holdings snapshot on or before --end");
            --last_it;
            const auto& last_weights = last_it->second;
            std::vector<double> w(kept.size(), 0.0);
            double covered = 0.0, total_w = 0.0;
            {
                std::unordered_map<std::string, std::size_t> col;
                for (std::size_t i = 0; i < kept.size(); ++i) col[kept[i]] = i;
                for (const auto& [sym, weight] : last_weights) {
                    total_w += weight;
                    const auto it = col.find(sym);
                    if (it != col.end()) {
                        w[it->second] = weight;
                        covered += weight;
                    }
                }
            }
            // Cap-weighted universe benchmark (when --universe is
            // set): weights from the last cross-section's mcap,
            // renormalized over the names the model covers.
            std::vector<double> bench_vec;
            const std::vector<double>* bench_ptr = nullptr;
            double bench_covered = 0.0;
            if (!members.empty()) {
                const std::map<std::string, double> bw =
                    cap_weights(model_sections.back().rows);
                bench_vec.assign(kept.size(), 0.0);
                double sum = 0.0;
                for (std::size_t i = 0; i < kept.size(); ++i) {
                    const auto it = bw.find(kept[i]);
                    if (it != bw.end()) {
                        bench_vec[i] = it->second;
                        sum += it->second;
                    }
                }
                if (sum > 0.0) {
                    for (double& v : bench_vec) v /= sum;
                    bench_ptr = &bench_vec;
                    bench_covered = sum;
                }
            }
            const RiskMetrics metrics = risk_summary_report(
                model.factor_exposures, model.factor_covariance,
                model.specific_risk, w, bench_ptr, model.security_ids,
                model.factor_names, 252.0);
            save_risk_metrics_csv(metrics,
                                  args.out + "/portfolio_risk_metrics.csv");
            std::printf("\nportfolio risk at %s: total %.2f%% annualized "
                        "(weights covered by the model: %.1f%% of %.1f%%)\n",
                        last_it->first.c_str(),
                        100.0 * metrics.total_risk,
                        total_w > 0 ? 100.0 * covered / total_w : 0.0,
                        100.0 * total_w);
            // factor_contributions are per-period (daily) variance
            // contributions B_f (F B)_f; report them as shares of the
            // total daily variance, alongside the specific share.
            {
                const double daily_var =
                    std::pow(metrics.total_risk / std::sqrt(252.0), 2.0);
                if (bench_ptr)
                std::printf("vs cap-weighted %s benchmark (%.1f%% of "
                            "benchmark cap in the model): tracking error "
                            "%.2f%%, predicted beta %.3f, R-squared %.3f\n",
                            args.universe.c_str(), 100.0 * bench_covered,
                            100.0 * metrics.tracking_error,
                            metrics.predicted_beta, metrics.r_squared);
            std::printf("factor contributions (share of variance):\n");
                for (const auto& [name, c] : metrics.factor_contributions)
                    std::printf("  %-28s %7.2f%%\n", name.c_str(),
                                daily_var > 0 ? 100.0 * c / daily_var : 0.0);
                std::printf("  %-28s %7.2f%%\n", "(specific)",
                            daily_var > 0
                                ? 100.0 * metrics.specific_risk_contribution /
                                      daily_var
                                : 0.0);
            }

            // Monthly attribution, clipped to the estimation window:
            // boundaries = first in-window snapshot of each calendar
            // month + the last in-window snapshot.
            std::map<std::string, std::map<std::string, double>>
                weights_window;
            for (const auto& [date, wts] : weights_by_date)
                if (date >= args.start && date <= args.end)
                    weights_window[date] = wts;
            std::vector<std::string> boundaries;
            std::string last_month;
            for (const auto& [date, wts] : weights_window) {
                (void)wts;
                const std::string month = date.substr(0, 7);
                if (month != last_month) {
                    boundaries.push_back(date);
                    last_month = month;
                }
            }
            if (!weights_window.empty() &&
                boundaries.back() != weights_window.rbegin()->first)
                boundaries.push_back(weights_window.rbegin()->first);
            if (boundaries.size() < 2) {
                std::printf("\nholdings have < 1 month of snapshots inside "
                            "[%s, %s]; skipping attribution\n",
                            args.start.c_str(), args.end.c_str());
                return 0;
            }
            const std::size_t n_periods = boundaries.size() - 1;
            const std::vector<std::map<std::string, double>> period_returns =
                compound_all_intervals(daily, boundaries);

            std::vector<SecurityData> attr_data;
            std::vector<std::map<std::string, double>> period_weights;
            std::vector<std::map<std::string, double>> bench_weights;
            for (std::size_t t = 0; t < n_periods; ++t) {
                period_weights.push_back(weights_window[boundaries[t]]);
                // Exposures in force at the period start.
                std::size_t idx = 0;
                for (std::size_t i = 0; i < model_sections.size(); ++i)
                    if (model_sections[i].period <= boundaries[t]) idx = i;
                if (!members.empty())
                    bench_weights.push_back(
                        cap_weights(model_sections[idx].rows));
                const AlignedCrossSection& cs = aligned_attr[idx];
                for (const auto& [sym, ret] : period_returns[t]) {
                    const auto it = cs.by_symbol.find(sym);
                    if (it == cs.by_symbol.end()) continue;
                    SecurityData d;
                    d.id = sym;
                    d.date = boundaries[t + 1];
                    d.return_val = ret;
                    for (std::size_t f = 0; f < cs.factor_names.size(); ++f)
                        d.exposures[cs.factor_names[f]] = it->second[f];
                    attr_data.push_back(std::move(d));
                }
            }
            const AttributionResults attr = fit_attribution(attr_data, false);
            const ContributionResults contrib = fit_contribution(
                attr, period_weights,
                members.empty()
                    ? std::vector<std::map<std::string, double>>{}
                    : bench_weights);
            double mean_r2 = 0.0;
            for (double v : attr.r_squared) mean_r2 += v;
            mean_r2 /= static_cast<double>(attr.r_squared.size());
            {
                std::ofstream out(args.out +
                                  "/fundamental_attribution_summary.csv");
                out << "factor,contribution\n";
                for (const std::string& name : attr.factor_names)
                    out << name << "," << fmt(contrib.aggregated_returns.at(name))
                        << "\n";
                out << "residual," << fmt(contrib.residual_contribution) << "\n";
                out << "total," << fmt(contrib.total_return) << "\n";
            }
            {
                std::ofstream out(args.out +
                                  "/fundamental_attribution_periodic.csv");
                out << "end_date,total";
                for (const std::string& name : attr.factor_names)
                    out << "," << name;
                out << ",residual\n";
                for (std::size_t t = 0; t < n_periods; ++t) {
                    out << boundaries[t + 1] << ","
                        << fmt(contrib.periodic_totals[t]);
                    for (const std::string& name : attr.factor_names)
                        out << "," << fmt(contrib.periodic_returns[t].at(name));
                    out << "," << fmt(contrib.periodic_residuals[t]) << "\n";
                }
            }
            std::printf("\nmonthly fundamental attribution (Carino-linked, "
                        "%zu periods, mean R2 %.3f%s):\n",
                        n_periods, mean_r2,
                        members.empty()
                            ? ""
                            : ", active vs cap-weighted universe benchmark");
            for (const std::string& name : attr.factor_names)
                std::printf("  %-28s %+8.2f%%\n", name.c_str(),
                            100.0 * contrib.aggregated_returns.at(name));
            std::printf("  %-28s %+8.2f%%\n", "residual",
                        100.0 * contrib.residual_contribution);
            std::printf("  %-28s %+8.2f%%\n", "total",
                        100.0 * contrib.total_return);
            std::printf("wrote portfolio_risk_metrics.csv and "
                        "fundamental_attribution_*.csv to %s\n",
                        args.out.c_str());
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "fundamental_model failed: %s\n", e.what());
        return 1;
    }
}
