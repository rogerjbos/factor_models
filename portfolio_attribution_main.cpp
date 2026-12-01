// ============================================================================
//  portfolio_attribution_main.cpp — the `portfolio_attribution` binary:
//  statistical (PCA) factor attribution of a portfolio backtest run.
//
//  Reads a portfolio run's accounting reports (holdings.csv +
//  daily_snapshots.csv, written by the C++ backtester's
//  --accounting-reports), estimates the statistical risk model on the
//  ever-held tickers' daily total returns (equity.stock_returns via
//  ClickHouse, pairwise covariance — the tickers do not form a balanced
//  panel), and decomposes the portfolio's return between consecutive
//  snapshots into principal-component factor contributions plus a
//  specific (residual) contribution, Carino-linked so the pieces sum
//  exactly to the attributed total. See statistical_attribution.h for
//  the method and the deliberate choices (no market intercept). The
//  default model is static, estimated ex-post over the run's own
//  window; --walk-forward DAYS instead re-estimates it on the trailing
//  DAYS trading days before each interval (a live process's view),
//  with --wf-step to throttle re-estimation on dense snapshots.
//
//  The attributed total is gross of trading costs: weights are the
//  start-of-interval holdings, so commissions and the final liquidation
//  show up in the reconciliation gap against the snapshots' own total
//  return, printed at the end.
//
//  Examples:
//    ./portfolio_attribution --holdings pf_runs/LC/star/holdings.csv
//    ./portfolio_attribution --holdings <dir>/holdings.csv
//        --server mini --max-factors 3 --out <dir>/attribution
//
//  The ClickHouse password is read from the PG environment variable.
// ============================================================================

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "attribution.h"
#include "clickhouse_fetch.h"
#include "correlation.h"
#include "risk_models.h"
#include "statistical_attribution.h"
#include "utilities.h"

namespace {

struct Args {
    std::string holdings;                 // path to holdings.csv (required)
    std::string snapshots;                // default: alongside holdings
    std::string server = "ace";
    std::string method = "effective_rank";
    int max_factors = 5;                  // 0 = no cap
    std::size_t min_obs = 30;
    int walk_forward = 0;  // >0: trailing trading days per re-estimation
    int wf_step = 1;       // re-estimate every Nth interval (WF only)
    std::string out;                      // default: <holdings dir>/attribution
    bool verbose = false;
};

[[noreturn]] void usage_error(const std::string& msg) {
    std::cerr
        << "error: " << msg << "\n"
        << "usage: portfolio_attribution --holdings <holdings.csv> [options]\n"
        << "      --snapshots FILE     daily_snapshots.csv [default: next to "
           "holdings]\n"
        << "      --server ace|mini    ClickHouse server (default ace)\n"
        << "      --method NAME        effective_rank|minimize (default "
           "effective_rank)\n"
        << "      --max-factors N      cap on PCA factors (default 5, 0 = "
           "no cap)\n"
        << "      --min-obs N          min daily returns per ticker (default "
           "30)\n"
        << "      --out DIR            output directory [default: "
           "<holdings dir>/attribution]\n"
        << "      --walk-forward DAYS  re-estimate the model on the "
           "trailing DAYS trading days before each\n"
        << "                           interval (e.g. 252); 0 = static "
           "ex-post model over the whole window (default)\n"
        << "      --wf-step N          walk-forward only: re-estimate every "
           "Nth interval and reuse the model\n"
        << "                           in between (default 1 = every "
           "interval; ~21 throttles daily snapshots to monthly)\n"
        << "  -v                       verbose\n";
    std::exit(2);
}

std::string fmt(double v) {  // shortest round-trip, as in the other tools
    if (std::isnan(v)) return "NaN";
    if (std::isinf(v)) return v > 0 ? "inf" : "-inf";
    char buf[64];
    const auto res = std::to_chars(buf, buf + sizeof buf, v);
    return std::string(buf, res.ptr);
}

// Civil-date arithmetic (Howard Hinnant's algorithms) for shifting
// the returns fetch back before the first snapshot in walk-forward
// mode.
long long days_from_civil(int y, unsigned m, unsigned d) {
    y -= m <= 2;
    const long long era = (y >= 0 ? y : y - 399) / 400;
    const unsigned yoe = static_cast<unsigned>(y - era * 400);
    const unsigned doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
    const unsigned doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return era * 146097 + static_cast<long long>(doe) - 719468;
}

std::string shift_date(const std::string& iso, long long delta_days) {
    const int y = std::stoi(iso.substr(0, 4));
    const unsigned m = static_cast<unsigned>(std::stoi(iso.substr(5, 2)));
    const unsigned d = static_cast<unsigned>(std::stoi(iso.substr(8, 2)));
    long long z = days_from_civil(y, m, d) + delta_days + 719468;
    const long long era = (z >= 0 ? z : z - 146096) / 146097;
    const unsigned doe = static_cast<unsigned>(z - era * 146097);
    const unsigned yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    long long yy = static_cast<long long>(yoe) + era * 400;
    const unsigned doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    const unsigned mp = (5 * doy + 2) / 153;
    const unsigned dd = doy - (153 * mp + 2) / 5 + 1;
    const unsigned mm = mp + (mp < 10 ? 3 : -9);
    yy += mm <= 2;
    char buf[16];
    std::snprintf(buf, sizeof buf, "%04lld-%02u-%02u", yy, mm, dd);
    return buf;
}

double parse_double(const std::string& s, const std::string& what) {
    try {
        return std::stod(s);
    } catch (const std::exception&) {
        throw std::runtime_error("bad number for " + what + ": '" + s + "'");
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
        if (a == "--holdings") args.holdings = value(a);
        else if (a == "--snapshots") args.snapshots = value(a);
        else if (a == "--server") args.server = value(a);
        else if (a == "--method") args.method = value(a);
        else if (a == "--max-factors") args.max_factors = std::stoi(value(a));
        else if (a == "--min-obs")
            args.min_obs = static_cast<std::size_t>(std::stoul(value(a)));
        else if (a == "--out") args.out = value(a);
        else if (a == "--walk-forward")
            args.walk_forward = std::stoi(value(a));
        else if (a == "--wf-step") args.wf_step = std::stoi(value(a));
        else if (a == "-v" || a == "--verbose") args.verbose = true;
        else usage_error("unknown argument '" + a + "'");
    }
    if (args.holdings.empty())
        usage_error("--holdings <holdings.csv> is required");

    try {
        const std::filesystem::path holdings_path(args.holdings);
        const std::string holdings_dir =
            holdings_path.has_parent_path()
                ? holdings_path.parent_path().string()
                : ".";
        if (args.snapshots.empty())
            args.snapshots = holdings_dir + "/daily_snapshots.csv";
        if (args.out.empty()) args.out = holdings_dir + "/attribution";

        // ---- Holdings: date -> ticker -> weight; snapshot totals. ----
        const CsvTable htab = read_csv(args.holdings);
        const int h_date = htab.column_index("date");
        const int h_ticker = htab.column_index("ticker");
        const int h_weight = htab.column_index("weight");
        if (h_date < 0 || h_ticker < 0 || h_weight < 0)
            throw std::runtime_error(
                "holdings.csv needs date,ticker,weight columns");
        std::map<std::string, std::map<std::string, double>> weights_by_date;
        std::set<std::string> union_tickers;
        for (const auto& row : htab.rows) {
            weights_by_date[row[h_date]][row[h_ticker]] =
                parse_double(row[h_weight], "weight");
            union_tickers.insert(row[h_ticker]);
        }
        if (weights_by_date.size() < 2)
            throw std::runtime_error(
                "holdings.csv has fewer than 2 snapshot dates");

        const CsvTable stab = read_csv(args.snapshots);
        const int s_date = stab.column_index("date");
        const int s_total = stab.column_index("total_value");
        if (s_date < 0 || s_total < 0)
            throw std::runtime_error(
                "daily_snapshots.csv needs date,total_value columns");
        std::map<std::string, double> total_by_date;
        for (const auto& row : stab.rows)
            total_by_date[row[s_date]] =
                parse_double(row[s_total], "total_value");

        std::vector<std::string> dates;
        for (const auto& [date, w] : weights_by_date) {
            (void)w;
            if (!total_by_date.count(date))
                throw std::runtime_error("no snapshot total for holdings "
                                         "date " +
                                         date);
            dates.push_back(date);
        }
        const std::string first_date = dates.front();
        const std::string last_date = dates.back();
        std::printf("portfolio attribution: %zu snapshot date(s), %zu "
                    "ever-held ticker(s), %s to %s\n",
                    dates.size(), union_tickers.size(), first_date.c_str(),
                    last_date.c_str());

        // ---- Daily returns for the ever-held tickers. ----
        std::string server_lower = args.server;
        std::transform(server_lower.begin(), server_lower.end(),
                       server_lower.begin(),
                       [](unsigned char c) { return std::tolower(c); });
        ChServer server;
        if (server_lower == "ace") server = ChServer::Ace;
        else if (server_lower == "mini") server = ChServer::Mini;
        else throw std::runtime_error("Unknown --server '" + server_lower + "'");

        const std::vector<std::string> ticker_vec(union_tickers.begin(),
                                                  union_tickers.end());
        // Walk-forward mode needs pre-window history: fetch roughly
        // two calendar days per requested trading day extra.
        const std::string fetch_from =
            args.walk_forward > 0
                ? shift_date(first_date,
                             -(2LL * args.walk_forward + 30))
                : first_date;
        const std::vector<ReturnRow> rows =
            query_stock_returns(server, ticker_vec, fetch_from, last_date);
        std::map<std::string, std::map<std::string, double>> daily;
        for (const ReturnRow& r : rows) daily[r.date][r.symbol] = r.ret;
        std::printf("fetched %zu daily return row(s) over %zu date(s)\n",
                    rows.size(), daily.size());

        // ---- Periods between consecutive snapshots. ----
        const std::size_t n_periods = dates.size() - 1;
        std::vector<std::string> labels;
        std::vector<std::map<std::string, double>> period_weights;
        for (std::size_t t = 1; t < dates.size(); ++t) {
            labels.push_back(dates[t]);
            period_weights.push_back(weights_by_date[dates[t - 1]]);
        }
        const std::vector<std::map<std::string, double>> period_returns =
            compound_all_intervals(daily, dates);

        // Coverage diagnostic: held names with no return data in an
        // interval are excluded by fit_contribution; name the worst.
        {
            std::map<std::string, std::size_t> uncovered_by_ticker;
            std::size_t uncovered_total = 0;
            for (std::size_t t = 0; t < n_periods; ++t)
                for (const auto& [id, w] : period_weights[t]) {
                    (void)w;
                    if (!period_returns[t].count(id)) {
                        ++uncovered_by_ticker[id];
                        ++uncovered_total;
                    }
                }
            if (uncovered_total > 0) {
                std::vector<std::pair<std::string, std::size_t>> worst(
                    uncovered_by_ticker.begin(), uncovered_by_ticker.end());
                std::sort(worst.begin(), worst.end(),
                          [](const auto& a, const auto& b) {
                              return a.second > b.second;
                          });
                std::printf("coverage: %zu held position-interval(s) had "
                            "no return data; worst:",
                            uncovered_total);
                for (std::size_t i = 0;
                     i < worst.size() && i < 5; ++i)
                    std::printf(" %s x%zu", worst[i].first.c_str(),
                                worst[i].second);
                std::printf("\n");
            }
        }

        // ---- Statistical model(s). ----
        // Static mode: one model estimated ex-post on the whole window.
        // Walk-forward mode (--walk-forward DAYS): one model per
        // interval, estimated on the trailing DAYS trading days of
        // returns dated on or before the interval's start snapshot
        // (the return ON that date belongs to the previous interval,
        // so nothing from the attributed interval itself is used).
        // The factor count is fixed by the first interval's fit so
        // PC names aggregate across intervals; consecutive models are
        // sign-aligned, and a PC ordering swap is reported, not hidden.
        AttributionResults attr;
        if (args.walk_forward <= 0) {
            auto [cov, kept] =
                pairwise_covariance(daily, ticker_vec, args.min_obs);
            if (kept.size() < 3)
                throw std::runtime_error(
                    "fewer than 3 tickers have enough return history");
            if (kept.size() < ticker_vec.size())
                std::printf("model universe: %zu of %zu ticker(s) kept "
                            "(%zu dropped: < %zu daily returns)\n",
                            kept.size(), ticker_vec.size(),
                            ticker_vec.size() - kept.size(), args.min_obs);
            StatisticalRiskModel model =
                fit_statistical_from_covariance(cov, kept, args.method, false);
            double trace = 0.0;
            for (std::size_t i = 0; i < cov.size(); ++i) trace += cov[i][i];
            double explained = 0.0;
            for (const auto& row : model.factor_covariance)
                for (double v : row) explained += v;
            std::printf("statistical model: %zu factor(s) by %s, %.1f%% of "
                        "variance explained\n",
                        model.num_factors, args.method.c_str(),
                        trace > 0.0 ? 100.0 * explained / trace : 0.0);
            if (args.max_factors > 0 &&
                model.num_factors > static_cast<std::size_t>(args.max_factors)) {
                const std::size_t k =
                    static_cast<std::size_t>(args.max_factors);
                std::printf("capping factors at %zu for attribution\n", k);
                std::vector<double> diag(k);
                for (std::size_t i = 0; i < k; ++i)
                    diag[i] = model.factor_covariance[i][i];
                model.num_factors = k;
                for (auto& row : model.factor_loadings) row.resize(k);
                model.factor_covariance.assign(k, std::vector<double>(k, 0.0));
                for (std::size_t i = 0; i < k; ++i)
                    model.factor_covariance[i][i] = diag[i];
            }
            attr = build_statistical_attribution(model, labels, period_returns);
        } else {
            std::vector<std::string> trading_dates;
            for (const auto& [date, m] : daily) {
                (void)m;
                trading_dates.push_back(date);
            }
            std::vector<StatisticalRiskModel> models;
            std::size_t k_target = 0;
            std::size_t swap_warnings = 0;
            const std::size_t step =
                args.wf_step > 0 ? static_cast<std::size_t>(args.wf_step)
                                 : 1;
            for (std::size_t t = 0; t < n_periods; ++t) {
                if (t % step != 0) {
                    models.push_back(models.back());
                    continue;
                }
                if (t > 0 && t % 500 == 0)
                    std::printf("walk-forward: %zu of %zu intervals\n", t,
                                n_periods);
                const std::string& start_date = dates[t];
                // Trailing window: the last walk_forward trading dates
                // on or before the interval's start snapshot.
                std::size_t upto = 0;  // count of trading dates <= start
                while (upto < trading_dates.size() &&
                       trading_dates[upto] <= start_date)
                    ++upto;
                const std::size_t from =
                    upto > static_cast<std::size_t>(args.walk_forward)
                        ? upto - static_cast<std::size_t>(args.walk_forward)
                        : 0;
                std::map<std::string, std::map<std::string, double>> window;
                for (std::size_t i = from; i < upto; ++i)
                    window[trading_dates[i]] = daily.at(trading_dates[i]);
                auto [cov, kept] =
                    pairwise_covariance(window, ticker_vec, args.min_obs);
                if (kept.size() < 3)
                    throw std::runtime_error(
                        "walk-forward: fewer than 3 tickers have enough "
                        "history before " +
                        start_date);
                StatisticalRiskModel m = fit_statistical_from_covariance(
                    cov, kept, args.method, false);
                if (t == 0) {
                    k_target = m.num_factors;
                    if (args.max_factors > 0 &&
                        k_target > static_cast<std::size_t>(args.max_factors))
                        k_target = static_cast<std::size_t>(args.max_factors);
                    std::printf("walk-forward: trailing %d trading days, "
                                "%zu factor(s) (fixed by the first "
                                "interval), %zu window day(s) before the "
                                "first interval\n",
                                args.walk_forward, k_target, upto - from);
                }
                if (m.num_factors > k_target) {
                    m.num_factors = k_target;
                    for (auto& row : m.factor_loadings) row.resize(k_target);
                    m.factor_covariance.assign(
                        k_target, std::vector<double>(k_target, 0.0));
                }
                if (!models.empty()) {
                    const std::vector<int> best =
                        align_statistical_model(models.back(), m);
                    for (std::size_t k = 0; k < best.size(); ++k)
                        if (best[k] != static_cast<int>(k)) {
                            if (swap_warnings < 5)
                                std::printf("walk-forward warning: before "
                                            "%s, PC%zu best-matches the "
                                            "previous window's PC%d "
                                            "(ordering swap?)\n",
                                            start_date.c_str(), k + 1,
                                            best[k] + 1);
                            ++swap_warnings;
                        }
                }
                models.push_back(std::move(m));
            }
            if (swap_warnings > 5)
                std::printf("walk-forward: %zu PC ordering-swap "
                            "warning(s) in total\n",
                            swap_warnings);
            attr = build_statistical_attribution_wf(models, labels,
                                                    period_returns);
        }
        const ContributionResults contrib =
            fit_contribution(attr, period_weights, {});
        double mean_r2 = 0.0;
        for (double v : attr.r_squared) mean_r2 += v;
        mean_r2 /= static_cast<double>(attr.r_squared.size());

        // ---- Outputs. ----
        std::filesystem::create_directories(args.out);
        {
            std::ofstream out(args.out + "/attribution_summary.csv");
            out << "factor,contribution\n";
            for (const std::string& name : attr.factor_names)
                out << name << "," << fmt(contrib.aggregated_returns.at(name))
                    << "\n";
            out << "residual," << fmt(contrib.residual_contribution) << "\n";
            out << "total," << fmt(contrib.total_return) << "\n";
        }
        {
            std::ofstream out(args.out + "/attribution_periodic.csv");
            out << "end_date,total";
            for (const std::string& name : attr.factor_names)
                out << "," << name;
            out << ",residual\n";
            for (std::size_t t = 0; t < n_periods; ++t) {
                out << labels[t] << "," << fmt(contrib.periodic_totals[t]);
                for (const std::string& name : attr.factor_names)
                    out << "," << fmt(contrib.periodic_returns[t].at(name));
                out << "," << fmt(contrib.periodic_residuals[t]) << "\n";
            }
        }

        std::printf("\nattribution (Carino-linked, %zu period(s), mean "
                    "cross-sectional R2 %.3f):\n",
                    n_periods, mean_r2);
        for (const std::string& name : attr.factor_names)
            std::printf("  %-10s %+9.2f%%\n", name.c_str(),
                        100.0 * contrib.aggregated_returns.at(name));
        std::printf("  %-10s %+9.2f%%\n", "residual",
                    100.0 * contrib.residual_contribution);
        std::printf("  %-10s %+9.2f%%\n", "total",
                    100.0 * contrib.total_return);

        const double actual =
            total_by_date[last_date] / total_by_date[first_date] - 1.0;
        std::printf("\nreconciliation: attributed %+.2f%% vs snapshots "
                    "%+.2f%%, gap %+.2f%% (commissions, trading timing, "
                    "uncovered names)\n",
                    100.0 * contrib.total_return, 100.0 * actual,
                    100.0 * (actual - contrib.total_return));
        std::printf("wrote %s/attribution_summary.csv and "
                    "attribution_periodic.csv\n",
                    args.out.c_str());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "portfolio_attribution failed: %s\n", e.what());
        return 1;
    }
}
