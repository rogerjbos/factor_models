// ============================================================================
//  main.cpp — the risk_model driver, mirroring the Rust src/main.rs flow:
//  load the returns CSV, build the T x N matrix, fit the risk model,
//  then compute and print the portfolio risk metrics.
//
//  Deliberate deviations from main.rs (defaults behave identically on
//  the statistical path):
//   * Input paths are used as given. main.rs resolves them against
//     CARGO_MANIFEST_DIR, a cargo-run convenience with no meaning here.
//   * --periods-per-year and --calc-inverse are honored. main.rs parses
//     both but then hardcodes 12.0 and false.
//   * --model-type fundamental is wired: main.rs parses the flag but
//     always fits the statistical model. The C++ driver fits the
//     fundamental model from the --exposures file, building the
//     exposures matrix from each security's first-period row and the
//     file's numeric columns — the construction the Rust
//     tests/fundamental_test.rs uses.
// ============================================================================

#include <cmath>
#include <cstdio>
#include <iostream>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "data_structures.h"
#include "reporting.h"
#include "risk_models.h"
#include "utilities.h"

namespace {

struct Args {
    std::string returns;
    std::string exposures;
    bool has_exposures = false;
    std::string portfolio;
    std::string benchmark;
    bool has_benchmark = false;
    std::string model_type = "statistical";
    double periods_per_year = 12.0;
    std::string method = "effective_rank";
    bool calc_inverse = false;
    std::string output = "output";
    int verbose = 0;
};

[[noreturn]] void usage_error(const std::string& msg) {
    std::cerr << "error: " << msg << "\n"
              << "usage: risk_model --returns FILE --portfolio FILE [options]\n"
              << "  -e, --exposures FILE     factor exposures CSV (fundamental model)\n"
              << "  -b, --benchmark FILE     benchmark weights CSV\n"
              << "  -m, --model-type TYPE    statistical | fundamental (default statistical)\n"
              << "      --periods-per-year N annualization periods (default 12)\n"
              << "      --method METHOD      effective_rank | minimize (default effective_rank)\n"
              << "      --calc-inverse       also compute the inverse covariance\n"
              << "  -o, --output DIR         output directory (default output)\n"
              << "  -v                       verbose (repeatable)\n";
    std::exit(2);
}

Args parse_args(int argc, char** argv) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) usage_error("missing value for " + flag);
            return argv[++i];
        };
        if (a == "--returns" || a == "-r") args.returns = value(a);
        else if (a == "--exposures" || a == "-e") { args.exposures = value(a); args.has_exposures = true; }
        else if (a == "--portfolio" || a == "-p") args.portfolio = value(a);
        else if (a == "--benchmark" || a == "-b") { args.benchmark = value(a); args.has_benchmark = true; }
        else if (a == "--model-type" || a == "-m") args.model_type = value(a);
        else if (a == "--periods-per-year") args.periods_per_year = std::stod(value(a));
        else if (a == "--method") args.method = value(a);
        else if (a == "--calc-inverse") args.calc_inverse = true;
        else if (a == "--output" || a == "-o") args.output = value(a);
        else if (a == "--verbose" || a == "-v") ++args.verbose;
        else if (a == "--help" || a == "-h") usage_error("risk_model: factor-based risk model and attribution analysis");
        else usage_error("unknown argument: " + a);
    }
    if (args.returns.empty()) usage_error("--returns is required");
    if (args.portfolio.empty()) usage_error("--portfolio is required");
    return args;
}

std::string fmt(double v, int prec = 4) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", prec, v);
    return buf;
}

bool parses_as_double(const std::string& s) {
    const std::size_t b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return false;
    const std::string t = s.substr(b, s.find_last_not_of(" \t\r\n") - b + 1);
    try {
        std::size_t used = 0;
        std::stod(t, &used);
        return used == t.size();
    } catch (const std::exception&) {
        return false;
    }
}

}  // namespace

int main(int argc, char** argv) {
    const Args args = parse_args(argc, argv);

    std::cout << "\n=== Risk Model Analysis ===\n"
              << "Model Type: " << args.model_type << "\n"
              << "Method: " << args.method << "\n"
              << "Periods per year: " << args.periods_per_year << "\n"
              << "Calculate inverse: " << (args.calc_inverse ? "true" : "false")
              << "\n\nOutput will be saved to: " << args.output << "\n";

    try {
        // 1. Load returns data.
        const ReturnsData returns = load_returns_csv(args.returns);
        std::cout << "Loaded returns: " << returns.size() << " rows x 3 columns\n";

        std::optional<CsvTable> exposures_table;
        if (args.has_exposures) {
            exposures_table = load_exposures_csv(args.exposures);
            std::cout << "Loaded exposures: " << exposures_table->rows.size()
                      << " rows x " << exposures_table->header.size()
                      << " columns\n";
        }

        // 2. Load portfolio and benchmark weights.
        const std::map<std::string, double> portfolio =
            load_weights_csv(args.portfolio);
        double total_port = 0.0;
        for (const auto& [id, w] : portfolio) total_port += w;
        std::cout << "Portfolio weights sum: " << fmt(total_port) << "\n";

        std::map<std::string, double> benchmark;
        bool have_benchmark = false;
        if (args.has_benchmark) {
            benchmark = load_weights_csv(args.benchmark);
            double total_bm = 0.0;
            for (const auto& [id, w] : benchmark) total_bm += w;
            std::cout << "Benchmark weights sum: " << fmt(total_bm) << "\n";
            normalize_weights(benchmark);
            double norm_bm = 0.0;
            for (const auto& [id, w] : benchmark) norm_bm += w;
            std::cout << "Normalized benchmark sum: " << fmt(norm_bm) << "\n";
            have_benchmark = true;
        } else {
            std::cout << "No benchmark provided\n";
        }

        // Build the T x N returns matrix.
        auto [returns_matrix, securities] = returns_matrix_from_long(returns);
        const std::size_t n_periods = returns_matrix.size();
        const std::size_t n_securities = securities.size();
        std::cout << "Found " << n_securities << " unique securities\n"
                  << "Returns matrix shape: " << n_periods << " x " << n_securities
                  << "\n";

        double mn = 0.0, mx = 0.0;
        bool first = true;
        for (const auto& row : returns_matrix)
            for (double v : row) {
                if (first) { mn = mx = v; first = false; }
                mn = std::min(mn, v);
                mx = std::max(mx, v);
            }
        std::cout << "Returns matrix min: " << mn << ", max: " << mx << "\n";

        // Weights as vectors in securities order (shared by both models).
        auto weights_vec = [&securities](const std::map<std::string, double>& w) {
            std::vector<double> out;
            for (const auto& sec : securities) {
                const auto it = w.find(sec);
                if (it == w.end())
                    std::cout << "Warning: No weight found for security '" << sec
                              << "'\n";
                out.push_back(it == w.end() ? 0.0 : it->second);
            }
            return out;
        };
        const std::vector<double> portfolio_vec = weights_vec(portfolio);
        std::vector<double> benchmark_vec;
        if (have_benchmark) benchmark_vec = weights_vec(benchmark);

        // Risk metrics + printout for a fitted model (shared).
        auto print_metrics = [&](const Matrix& loadings, const Matrix& factor_cov,
                                 const std::vector<double>& specific,
                                 const std::vector<std::string>& factor_names) {
            const RiskMetrics metrics = risk_summary_report(
                loadings, factor_cov, specific, portfolio_vec,
                have_benchmark ? &benchmark_vec : nullptr, securities,
                factor_names, args.periods_per_year);
            std::cout << "\nPortfolio Risk Metrics:\n"
                      << "Total Risk (annualized): "
                      << fmt(metrics.total_risk * 100.0) << "%\n"
                      << "Tracking Error: " << fmt(metrics.tracking_error * 100.0)
                      << "%\n"
                      << "R-squared: " << fmt(metrics.r_squared) << "\n"
                      << "Predicted Beta: " << fmt(metrics.predicted_beta) << "\n"
                      << "\nFactor Contributions to Risk:\n";
            double total_contrib = 0.0;
            for (const auto& [factor, contrib] : metrics.factor_contributions) {
                std::cout << "  " << factor << ": " << fmt(contrib, 6) << "\n";
                total_contrib += contrib;
            }
            std::cout << "Total factor contributions: " << fmt(total_contrib, 6)
                      << "\n";
        };

        if (args.model_type == "fundamental") {
            // 3a. Fundamental model: cross-sectional regressions on the
            //     exposures (first-period rows, numeric columns).
            if (!exposures_table)
                throw std::runtime_error(
                    "--model-type fundamental requires --exposures");

            std::vector<std::string> factor_names;
            for (const auto& col : exposures_table->header) {
                if (col == "date" || col == "security_id") continue;
                const int idx = exposures_table->column_index(col);
                bool numeric = !exposures_table->rows.empty();
                for (const auto& row : exposures_table->rows)
                    if (!parses_as_double(row[idx])) { numeric = false; break; }
                if (numeric) factor_names.push_back(col);
            }
            if (factor_names.empty())
                throw std::runtime_error("No numeric factor columns in exposures file");

            const Matrix exp_matrix = exposures_matrix_from_table(
                *exposures_table, securities, factor_names);
            const FundamentalRiskModel model = fit_fundamental(
                returns_matrix, exp_matrix, securities, factor_names, false,
                args.calc_inverse);

            std::cout << "\nFundamental Risk Model Results:\n"
                      << "Number of factors: " << model.factor_names.size()
                      << "\nNumber of securities: " << model.security_ids.size()
                      << "\n\nSpecific risk values:\n";
            for (std::size_t i = 0; i < model.security_ids.size(); ++i)
                std::cout << "  " << model.security_ids[i] << ": "
                          << fmt(model.specific_risk[i], 6) << "\n";
            std::cout << "\nFactor covariance matrix:\n";
            for (std::size_t i = 0; i < model.factor_covariance.size(); ++i) {
                std::cout << "  ";
                for (std::size_t j = 0; j < model.factor_covariance[i].size(); ++j)
                    std::cout << fmt(model.factor_covariance[i][j], 6) << " ";
                std::cout << "\n";
            }

            print_metrics(model.factor_exposures, model.factor_covariance,
                          model.specific_risk, model.factor_names);
            return 0;
        }

        // 3b. Statistical model (effective_rank headline, minimize for
        //     comparison — as in main.rs).
        const StatisticalRiskModel model = fit_statistical(
            returns_matrix, securities, "effective_rank", args.calc_inverse);
        std::cout << "\nStatistical Risk Model Results:\n"
                  << "Number of factors selected: " << model.num_factors << "\n"
                  << "Number of securities: " << model.security_ids.size() << "\n"
                  << "\nSpecific risk values:\n";
        for (std::size_t i = 0; i < model.security_ids.size(); ++i)
            std::cout << "  " << model.security_ids[i] << ": "
                      << fmt(model.specific_risk[i], 6) << "\n";

        const StatisticalRiskModel model_min = fit_statistical(
            returns_matrix, securities, "minimize", false);
        std::cout << "\nMinimize method selected " << model_min.num_factors
                  << " factors\n";

        std::vector<std::string> factor_names;
        for (std::size_t i = 0; i < model.num_factors; ++i)
            factor_names.push_back("Factor" + std::to_string(i + 1));

        // 4. Risk metrics.
        print_metrics(model.factor_loadings, model.factor_covariance,
                      model.specific_risk, factor_names);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
