// ============================================================================
//  factor_tests.cpp — the Rust test suite, ported. Stage 1 covers:
//    tests/risk_model_test.rs   (4 tests, sample data + synthetic)
//    src/risk_models.rs tests   (effective rank, synthetic fit)
//    src/reporting.rs tests     (portfolio risk, per-security report)
//    src/utilities.rs tests     (correlation, weights, CSV loaders)
//    tests/integration_test.rs  (load all sample data, CSV roundtrip)
//
//  Usage: factor_tests [data_dir]     (default "data")
//  Prints one line per test and a summary; exit code 0 iff all pass.
// ============================================================================

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "../attribution.h"
#include "../correlation.h"
#include "../fundamental_factors.h"
#include "../clickhouse_fetch.h"
#include "../data_structures.h"
#include "../reporting.h"
#include "../risk_models.h"
#include "../statistical_attribution.h"
#include "../utilities.h"

namespace {

int g_checks = 0;
int g_failures = 0;
std::string g_data_dir = "data";

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::cout << "    FAIL: " << what << "\n";
    }
}

bool near(double a, double b, double tol) { return std::abs(a - b) < tol; }

std::string path(const std::string& file) { return g_data_dir + "/" + file; }

// ---- tests/risk_model_test.rs -------------------------------------------

void test_fit_statistical_sample_data() {
    std::cout << "test_fit_statistical_model_with_sample_data\n";
    const ReturnsData returns = load_returns_csv(path("sample_returns.csv"));
    auto [matrix, securities] = returns_matrix_from_long(returns);
    const std::size_t n_securities = securities.size();

    const StatisticalRiskModel model =
        fit_statistical(matrix, securities, "effective_rank", false);
    check(model.num_factors > 0, "at least 1 factor");
    check(model.num_factors < n_securities, "factors < securities");
    check(model.security_ids.size() == n_securities, "security_ids size");
    check(model.specific_risk.size() == n_securities, "specific_risk size");
    check(model.factor_loadings.size() == n_securities, "loadings rows");
    check(model.factor_covariance.size() == model.num_factors, "factor_cov rows");
    for (double r : model.specific_risk)
        check(r >= 0.0, "specific risk non-negative");

    const StatisticalRiskModel model_min =
        fit_statistical(matrix, securities, "minimize", false);
    check(model_min.num_factors > 0, "minimize selects at least 1 factor");
    std::cout << "    effective_rank: " << model.num_factors
              << " factors, minimize: " << model_min.num_factors << "\n";
}

void test_covariance_reconstruction() {
    std::cout << "test_statistical_model_with_covariance_reconstruction\n";
    const std::size_t n_periods = 60, n_securities = 8;
    Matrix returns(n_periods, std::vector<double>(n_securities));
    for (std::size_t t = 0; t < n_periods; ++t) {
        const double f1 = std::sin(static_cast<double>(t) / 10.0) * 0.05;
        const double f2 = std::cos(static_cast<double>(t) / 20.0) * 0.03;
        for (std::size_t s = 0; s < n_securities; ++s) {
            const double loading1 = s < 4 ? 1.0 : 0.5;
            const double loading2 = s % 2 == 0 ? 0.8 : 0.3;
            const double noise =
                std::fmod(static_cast<double>(t * s + 1) * 0.01, 0.02) - 0.01;
            returns[t][s] = loading1 * f1 + loading2 * f2 + noise;
        }
    }
    std::vector<std::string> ids;
    for (std::size_t i = 0; i < n_securities; ++i)
        ids.push_back("STK" + std::to_string(i));

    const StatisticalRiskModel model =
        fit_statistical(returns, ids, "effective_rank", true);
    check(model.covariance_matrix.has_value(), "covariance present");
    check(model.inverse_covariance.has_value(), "inverse present");
    if (model.covariance_matrix) {
        const Matrix& cov = *model.covariance_matrix;
        check(cov.size() == n_securities, "covariance rows");
        check(cov[0].size() == n_securities, "covariance cols");
        for (std::size_t i = 0; i < n_securities; ++i) {
            check(cov[i][i] > 0.0, "positive diagonal");
            for (std::size_t j = 0; j < n_securities; ++j)
                check(near(cov[i][j], cov[j][i], 1e-10), "covariance symmetric");
        }
    }
    if (model.inverse_covariance)
        check(model.inverse_covariance->size() == n_securities, "inverse rows");
}

void test_portfolio_risk_calculation_sample() {
    std::cout << "test_portfolio_risk_calculation (sample data)\n";
    const ReturnsData returns = load_returns_csv(path("sample_returns.csv"));
    const auto portfolio = load_weights_csv(path("sample_portfolio.csv"));
    const auto benchmark = load_weights_csv(path("sample_benchmark.csv"));
    auto [matrix, securities] = returns_matrix_from_long(returns);

    const StatisticalRiskModel model =
        fit_statistical(matrix, securities, "effective_rank", true);

    auto vec_of = [&securities](const std::map<std::string, double>& w) {
        std::vector<double> out;
        for (const auto& sec : securities) {
            const auto it = w.find(sec);
            out.push_back(it == w.end() ? 0.0 : it->second);
        }
        return out;
    };
    const std::vector<double> port_vec = vec_of(portfolio);
    const std::vector<double> bench_vec = vec_of(benchmark);

    std::vector<std::string> factor_names;
    for (std::size_t i = 0; i < model.num_factors; ++i)
        factor_names.push_back("Factor" + std::to_string(i + 1));

    const RiskMetrics metrics = risk_summary_report(
        model.factor_loadings, model.factor_covariance, model.specific_risk,
        port_vec, &bench_vec, model.security_ids, factor_names, 252.0);

    check(metrics.total_risk >= 0.0, "total risk non-negative");
    if (metrics.total_risk > 0.0)
        check(metrics.total_risk < 2.0, "total risk < 200%");
    check(metrics.tracking_error >= 0.0, "tracking error non-negative");
    check(metrics.r_squared >= 0.0 && metrics.r_squared <= 1.0, "R2 in [0,1]");
    check(metrics.predicted_beta >= 0.0, "beta non-negative");
    check(!metrics.factor_contributions.empty(), "factor contributions present");
    std::cout << "    total risk " << metrics.total_risk * 100.0
              << "%, TE " << metrics.tracking_error * 100.0 << "%, R2 "
              << metrics.r_squared << ", beta " << metrics.predicted_beta << "\n";
}

void test_factor_selection_methods() {
    std::cout << "test_factor_selection_methods\n";
    const std::size_t n_periods = 50, n_securities = 6;
    Matrix returns(n_periods, std::vector<double>(n_securities));
    for (std::size_t i = 0; i < n_periods; ++i)
        for (std::size_t j = 0; j < n_securities; ++j) {
            const double t = static_cast<double>(i), s = static_cast<double>(j);
            returns[i][j] =
                std::fmod(t * 0.01 * std::cos(s) + s * 0.02 * std::sin(t), 0.05) -
                0.025;
        }
    std::vector<std::string> ids;
    for (std::size_t i = 0; i < n_securities; ++i)
        ids.push_back("SEC" + std::to_string(i));

    const StatisticalRiskModel er =
        fit_statistical(returns, ids, "effective_rank", false);
    const StatisticalRiskModel mn = fit_statistical(returns, ids, "minimize", false);
    check(er.num_factors >= 1 && er.num_factors < n_securities,
          "effective_rank in range");
    check(mn.num_factors >= 1 && mn.num_factors < n_securities,
          "minimize in range");
    std::cout << "    effective_rank: " << er.num_factors
              << ", minimize: " << mn.num_factors << "\n";
}

// ---- src/risk_models.rs unit tests ---------------------------------------

void test_effective_rank_unit() {
    std::cout << "test_effective_rank (unit)\n";
    const std::size_t k =
        calculate_effective_rank({10.0, 5.0, 2.0, 1.0, 0.5, 0.2});
    check(k < 6, "fewer factors than eigenvalues");
    check(k >= 1, "at least 1 factor");
}

void test_statistical_synthetic_unit() {
    std::cout << "test_statistical_risk_model (unit, synthetic 50x10)\n";
    Matrix returns(50, std::vector<double>(10));
    for (std::size_t i = 0; i < 50; ++i)
        for (std::size_t j = 0; j < 10; ++j)
            returns[i][j] =
                std::fmod(static_cast<double>(i) * 0.1 + static_cast<double>(j) * 0.2,
                          1.0) -
                0.5;
    std::vector<std::string> ids;
    for (int i = 0; i < 10; ++i) ids.push_back("SEC" + std::to_string(i));
    const StatisticalRiskModel model =
        fit_statistical(returns, ids, "effective_rank", false);
    check(model.num_factors > 0, "at least 1 factor");
    check(model.specific_risk.size() == 10, "specific_risk length 10");
}

// ---- src/reporting.rs unit tests -----------------------------------------

void test_portfolio_risk_unit() {
    std::cout << "test_portfolio_risk_calculation (unit, 2 securities)\n";
    const Matrix loadings = {{1.0}, {0.5}};
    const Matrix factor_cov = {{0.04}};
    const std::vector<double> specific = {0.10, 0.15};
    const std::vector<double> weights = {0.6, 0.4};
    const double risk =
        calculate_portfolio_risk(loadings, factor_cov, specific, weights, 12.0);
    check(risk > 0.0, "risk positive");
    check(risk < 1.0, "risk < 100% annualized");
}

void test_per_security_report_unit() {
    std::cout << "test_per_security_risk_report (unit)\n";
    const Matrix loadings = {{0.8, 0.3}, {0.5, -0.2}, {1.2, 0.6}};
    const Matrix factor_cov = {{0.0004, 0.0}, {0.0, 0.0001}};
    const std::vector<double> specific = {0.01, 0.015, 0.02};
    const std::vector<std::string> ids = {"A", "B", "C"};
    const std::vector<double> bm = {0.4, 0.3, 0.3};

    const auto result =
        per_security_risk_report(loadings, factor_cov, specific, ids, bm);
    check(result.size() == 3, "3 rows");
    check(result[0].security_id == "A", "first id A");
    check(near(result[0].ivol, 1.0, 0.01), "ivol A = 1.0");
    check(near(result[1].ivol, 1.5, 0.01), "ivol B = 1.5");
    for (const auto& m : result) {
        check(std::isfinite(m.predicted_beta), "beta finite");
        check(m.factor_exposures.size() == 2, "2 factor exposures");
    }
}

// ---- src/utilities.rs unit tests -----------------------------------------

void test_correlation_matrix_unit() {
    std::cout << "test_calculate_correlation_matrix (unit)\n";
    const Matrix returns = {
        {0.01, 0.02, -0.01},
        {-0.02, -0.04, 0.02},
        {0.03, 0.06, -0.03},
        {0.005, 0.010, -0.005},
    };
    const Matrix corr = calculate_correlation_matrix(returns);
    for (std::size_t i = 0; i < 3; ++i)
        check(near(corr[i][i], 1.0, 1e-10), "diagonal 1");
    check(near(corr[0][1], corr[1][0], 1e-12), "symmetric");
    check(near(corr[0][1], 1.0, 1e-10), "perfect positive correlation");
    check(near(corr[0][2], -1.0, 1e-10), "perfect negative correlation");
}

void test_correlation_constant_column_unit() {
    std::cout << "test_correlation_constant_column (unit)\n";
    const Matrix returns = {{0.01, 0.5}, {-0.02, 0.5}, {0.03, 0.5}};
    const Matrix corr = calculate_correlation_matrix(returns);
    check(near(corr[1][1], 1.0, 1e-10), "constant column diagonal 1");
    check(std::abs(corr[0][1]) < 1e-10, "constant column off-diagonal 0");
}

void test_normalize_weights_unit() {
    std::cout << "test_normalize_weights (unit)\n";
    std::map<std::string, double> w = {{"AAPL", 10.0}, {"MSFT", 20.0}, {"GOOGL", 30.0}};
    normalize_weights(w);
    double total = 0.0;
    for (const auto& [id, v] : w) total += v;
    check(near(total, 1.0, 1e-10), "sums to 1");
    check(near(w["AAPL"], 1.0 / 6.0, 1e-10), "AAPL 1/6");
    check(near(w["MSFT"], 2.0 / 6.0, 1e-10), "MSFT 2/6");
    check(near(w["GOOGL"], 3.0 / 6.0, 1e-10), "GOOGL 3/6");
}

void test_csv_loaders_unit() {
    std::cout << "test_load_returns_csv / test_load_weights_csv (unit)\n";
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "factor_models_test";
    fs::create_directories(dir);

    const std::string returns_path = (dir / "returns.csv").string();
    {
        std::ofstream out(returns_path);
        out << "date,security_id,return\n"
            << "2020-01-31,AAPL,0.0245\n"
            << "2020-01-31,MSFT,0.0312\n"
            << "2020-02-28,AAPL,-0.0156\n";
    }
    const ReturnsData data = load_returns_csv(returns_path);
    check(data.size() == 3, "3 return rows");
    check(data.security_ids[0] == "AAPL", "first id AAPL");
    check(near(data.values[1], 0.0312, 1e-12), "second value 0.0312");

    const std::string weights_path = (dir / "weights.csv").string();
    {
        std::ofstream out(weights_path);
        out << "security_id,weight\nAAPL,0.25\nMSFT,0.30\nGOOGL,0.45\n";
    }
    const auto weights = load_weights_csv(weights_path);
    check(weights.size() == 3, "3 weights");
    check(near(weights.at("AAPL"), 0.25, 1e-12), "AAPL 0.25");
    check(near(weights.at("MSFT"), 0.30, 1e-12), "MSFT 0.30");
    check(near(weights.at("GOOGL"), 0.45, 1e-12), "GOOGL 0.45");
}

// ---- tests/integration_test.rs -------------------------------------------

void test_load_all_sample_data() {
    std::cout << "test_load_all_sample_data (integration)\n";
    const ReturnsData returns = load_returns_csv(path("sample_returns.csv"));
    check(returns.size() == 60, "60 return rows (12 periods x 5 securities)");
    const CsvTable exposures = load_exposures_csv(path("sample_factor_exposures.csv"));
    check(exposures.rows.size() == 60, "60 exposure rows");
    const auto portfolio = load_weights_csv(path("sample_portfolio.csv"));
    const auto benchmark = load_weights_csv(path("sample_benchmark.csv"));
    check(portfolio.size() == 5, "5 portfolio weights");
    check(benchmark.size() == 5, "5 benchmark weights");
}

void test_csv_roundtrip() {
    std::cout << "test_save_and_load_roundtrip (integration)\n";
    namespace fs = std::filesystem;
    const fs::path file = fs::temp_directory_path() / "factor_models_test" / "roundtrip.csv";
    fs::create_directories(file.parent_path());

    CsvTable table;
    table.header = {"security_id", "weight"};
    table.rows = {{"AAPL", "0.25"}, {"MSFT", "0.30"}, {"GOOGL", "0.45"}};
    write_csv(file.string(), table);

    const auto weights = load_weights_csv(file.string());
    check(weights.size() == 3, "roundtrip 3 weights");
    check(near(weights.at("MSFT"), 0.30, 1e-12), "roundtrip MSFT 0.30");
}

// ---- tests/fundamental_test.rs (stage 2) ---------------------------------

// Solve A x = b by Gaussian elimination with partial pivoting. Used as
// an independent (non-SVD) cross-check of the fundamental fit.
std::vector<double> solve_linear(Matrix a, std::vector<double> b) {
    const std::size_t n = b.size();
    for (std::size_t col = 0; col < n; ++col) {
        std::size_t piv = col;
        for (std::size_t r = col + 1; r < n; ++r)
            if (std::abs(a[r][col]) > std::abs(a[piv][col])) piv = r;
        std::swap(a[piv], a[col]);
        std::swap(b[piv], b[col]);
        for (std::size_t r = col + 1; r < n; ++r) {
            const double f = a[r][col] / a[col][col];
            for (std::size_t c = col; c < n; ++c) a[r][c] -= f * a[col][c];
            b[r] -= f * b[col];
        }
    }
    std::vector<double> x(n, 0.0);
    for (std::size_t i = n; i-- > 0;) {
        double s = b[i];
        for (std::size_t c = i + 1; c < n; ++c) s -= a[i][c] * x[c];
        x[i] = s / a[i][i];
    }
    return x;
}

void test_fit_fundamental_sample_data() {
    std::cout << "test_fit_fundamental_with_sample_data\n";
    const ReturnsData returns = load_returns_csv(path("sample_returns.csv"));
    const CsvTable exp_table = load_exposures_csv(path("sample_factor_exposures.csv"));
    auto [matrix, securities] = returns_matrix_from_long(returns);
    const std::vector<std::string> factor_names = {"value", "momentum", "size"};
    const Matrix exposures =
        exposures_matrix_from_table(exp_table, securities, factor_names);
    const std::size_t n_securities = securities.size();

    const FundamentalRiskModel model = fit_fundamental(
        matrix, exposures, securities, factor_names, false, false);
    check(model.factor_names.size() == 3, "3 factors");
    check(model.security_ids.size() == n_securities, "security count");
    check(model.specific_risk.size() == n_securities, "specific_risk size");
    check(model.factor_covariance.size() == 3, "factor_cov 3 rows");
    for (double r : model.specific_risk)
        check(r >= 0.0, "specific risk non-negative");

    // Independent cross-check (added for the port): per-period factor
    // returns from the normal equations by Gaussian elimination, then
    // the factor covariance and specific risks derived from them must
    // match the SVD-based fit.
    const std::size_t t_periods = matrix.size(), k_factors = 3;
    Matrix xtx(k_factors, std::vector<double>(k_factors, 0.0));
    for (std::size_t i = 0; i < n_securities; ++i)
        for (std::size_t a = 0; a < k_factors; ++a)
            for (std::size_t b = 0; b < k_factors; ++b)
                xtx[a][b] += exposures[i][a] * exposures[i][b];

    Matrix factor_returns(t_periods, std::vector<double>(k_factors, 0.0));
    Matrix residuals(t_periods, std::vector<double>(n_securities, 0.0));
    for (std::size_t t = 0; t < t_periods; ++t) {
        std::vector<double> xtr(k_factors, 0.0);
        for (std::size_t i = 0; i < n_securities; ++i)
            for (std::size_t a = 0; a < k_factors; ++a)
                xtr[a] += exposures[i][a] * matrix[t][i];
        factor_returns[t] = solve_linear(xtx, xtr);
        for (std::size_t i = 0; i < n_securities; ++i) {
            double pred = 0.0;
            for (std::size_t a = 0; a < k_factors; ++a)
                pred += exposures[i][a] * factor_returns[t][a];
            residuals[t][i] = matrix[t][i] - pred;
        }
    }
    const Matrix cov_check = calculate_covariance_matrix(factor_returns);
    for (std::size_t a = 0; a < k_factors; ++a)
        for (std::size_t b = 0; b < k_factors; ++b)
            check(near(model.factor_covariance[a][b], cov_check[a][b], 1e-9),
                  "factor covariance matches normal-equations check");
    for (std::size_t i = 0; i < n_securities; ++i) {
        double ss = 0.0;
        for (std::size_t t = 0; t < t_periods; ++t)
            ss += residuals[t][i] * residuals[t][i];
        check(near(model.specific_risk[i],
                   std::sqrt(ss / static_cast<double>(t_periods - 1)), 1e-9),
              "specific risk matches normal-equations check");
    }
}

void test_fundamental_vs_statistical() {
    std::cout << "test_fundamental_vs_statistical_models\n";
    const std::size_t n_periods = 60, n_securities = 8, n_factors = 3;
    Matrix returns(n_periods, std::vector<double>(n_securities));
    Matrix exposures(n_securities, std::vector<double>(n_factors));
    for (std::size_t i = 0; i < n_securities; ++i) {
        exposures[i][0] = static_cast<double>(i) / n_securities - 0.5;
        exposures[i][1] = (static_cast<double>(i % 3) - 1.0) * 0.5;
        exposures[i][2] = static_cast<double>(i) / n_securities * 2.0 - 1.0;
    }
    for (std::size_t t = 0; t < n_periods; ++t) {
        const double f1 = std::sin(static_cast<double>(t) / 10.0) * 0.03;
        const double f2 = std::cos(static_cast<double>(t) / 20.0) * 0.02;
        const double f3 = std::sin(static_cast<double>(t) / 15.0) * 0.025;
        for (std::size_t s = 0; s < n_securities; ++s) {
            const double factor_ret = exposures[s][0] * f1 + exposures[s][1] * f2 +
                                      exposures[s][2] * f3;
            const double noise =
                std::fmod(static_cast<double>(t * s + 1) * 0.01, 0.01) - 0.005;
            returns[t][s] = factor_ret + noise;
        }
    }
    std::vector<std::string> ids, names = {"Value", "Momentum", "Size"};
    for (std::size_t i = 0; i < n_securities; ++i)
        ids.push_back("STK" + std::to_string(i));

    const FundamentalRiskModel fund =
        fit_fundamental(returns, exposures, ids, names, false, false);
    const StatisticalRiskModel stat =
        fit_statistical(returns, ids, "effective_rank", false);
    check(fund.specific_risk.size() == stat.specific_risk.size(),
          "both models cover the same securities");
    double fund_mean = 0.0, stat_mean = 0.0;
    for (double v : fund.specific_risk) fund_mean += v;
    for (double v : stat.specific_risk) stat_mean += v;
    std::cout << "    mean specific risk: fundamental "
              << fund_mean / fund.specific_risk.size() << ", statistical "
              << stat_mean / stat.specific_risk.size() << "\n";
}

SecurityData make_sec(const std::string& id, const std::string& date, double ret,
                      std::map<std::string, double> exposures) {
    SecurityData d;
    d.id = id;
    d.date = date;
    d.return_val = ret;
    d.exposures = std::move(exposures);
    return d;
}

void test_fit_attribution_basic() {
    std::cout << "test_fit_attribution_basic\n";
    const std::vector<SecurityData> returns = {
        make_sec("SEC1", "2020-01-31", 0.02, {{"value", 0.5}, {"momentum", -0.3}}),
        make_sec("SEC2", "2020-01-31", 0.03, {{"value", 0.8}, {"momentum", 0.2}}),
        make_sec("SEC1", "2020-02-28", -0.01, {{"value", 0.6}, {"momentum", -0.1}}),
        make_sec("SEC2", "2020-02-28", 0.02, {{"value", 0.7}, {"momentum", 0.3}}),
    };
    const AttributionResults attribution = fit_attribution(returns, false);
    check(attribution.factor_returns.size() == 2, "2 periods of factor returns");
    check(attribution.residuals.size() == 2, "2 periods of residuals");
    for (const auto& period : attribution.residuals) {
        check(period.count("SEC1") == 1, "SEC1 residual present");
        check(period.count("SEC2") == 1, "SEC2 residual present");
    }
    check(attribution.r_squared.size() == 2, "2 R-squared values");
    check(attribution.factor_names[0] == "market", "market factor first");
    check(attribution.factor_names ==
              std::vector<std::string>({"market", "momentum", "value"}),
          "factor order: market, then sorted names");
}

void test_fit_contribution_basic() {
    std::cout << "test_fit_contribution_basic\n";
    AttributionResults attribution;
    attribution.dates = {"2020-01-31", "2020-02-28"};
    attribution.factor_names = {"Value", "Momentum"};
    attribution.factor_returns = {
        {{"Value", 0.01}, {"Momentum", 0.02}},
        {{"Value", -0.005}, {"Momentum", 0.015}},
    };
    attribution.residuals = {
        {{"SEC1", 0.001}, {"SEC2", 0.003}},
        {{"SEC1", -0.002}, {"SEC2", 0.001}},
    };
    attribution.exposures = {
        {{"SEC1", {0.5, -0.3}}, {"SEC2", {0.8, 0.2}}},
        {{"SEC1", {0.6, -0.1}}, {"SEC2", {0.7, 0.3}}},
    };
    attribution.r_squared = {0.85, 0.90};

    const std::vector<std::map<std::string, double>> portfolio = {
        {{"SEC1", 0.6}, {"SEC2", 0.4}},
        {{"SEC1", 0.55}, {"SEC2", 0.45}},
    };
    const std::map<std::string, double> bench1 = {{"SEC1", 0.5}, {"SEC2", 0.5}};
    const std::vector<std::map<std::string, double>> benchmark = {bench1, bench1};

    const ContributionResults contribution =
        fit_contribution(attribution, portfolio, benchmark);
    check(contribution.periodic_returns.size() == 2, "2 periods");
    check(!contribution.aggregated_returns.empty(), "aggregated returns present");

    // Exact values, hand-derived from the Rust semantics (added for the
    // port): active weights are (0.1, -0.1) in period 1 and
    // (0.05, -0.05) in period 2.
    check(near(contribution.periodic_residuals[0], -0.0002, 1e-12),
          "period 1 residual -0.0002");
    check(near(contribution.periodic_residuals[1], -0.00015, 1e-12),
          "period 2 residual -0.00015");
    check(near(contribution.periodic_totals[0], -0.0015, 1e-12),
          "period 1 total -0.0015");
    check(near(contribution.periodic_totals[1], -0.000425, 1e-12),
          "period 2 total -0.000425");
    const double expected_total = (1.0 - 0.0015) * (1.0 - 0.000425) - 1.0;
    check(near(contribution.total_return, expected_total, 1e-12),
          "geometric total return");
    double linked = contribution.residual_contribution;
    for (const auto& [name, v] : contribution.aggregated_returns) linked += v;
    check(near(linked, contribution.total_return, 1e-12),
          "Carino-linked contributions sum to the total");
}

void test_fundamental_covariance_reconstruction() {
    std::cout << "test_fundamental_model_covariance_reconstruction\n";
    const std::size_t n_periods = 50, n_securities = 6, n_factors = 2;
    Matrix returns(n_periods, std::vector<double>(n_securities));
    Matrix exposures(n_securities, std::vector<double>(n_factors));
    for (std::size_t i = 0; i < n_securities; ++i) {
        exposures[i][0] = i < 3 ? 1.0 : -1.0;
        exposures[i][1] = i % 2 == 0 ? 0.5 : -0.5;
    }
    for (std::size_t t = 0; t < n_periods; ++t) {
        const double f1 = std::sin(static_cast<double>(t) / 10.0) * 0.02;
        const double f2 = std::cos(static_cast<double>(t) / 15.0) * 0.01;
        for (std::size_t s = 0; s < n_securities; ++s) {
            const double noise = std::fmod(static_cast<double>(t * s) * 0.01, 0.005);
            returns[t][s] = exposures[s][0] * f1 + exposures[s][1] * f2 + noise;
        }
    }
    std::vector<std::string> ids, names = {"Factor1", "Factor2"};
    for (std::size_t i = 0; i < n_securities; ++i)
        ids.push_back("SEC" + std::to_string(i));

    const FundamentalRiskModel model =
        fit_fundamental(returns, exposures, ids, names, false, true);
    check(model.covariance_matrix.has_value(), "covariance present");
    check(model.inverse_covariance.has_value(), "inverse present");
    if (model.covariance_matrix) {
        const Matrix& cov = *model.covariance_matrix;
        check(cov.size() == n_securities, "covariance rows");
        for (std::size_t i = 0; i < n_securities; ++i)
            for (std::size_t j = i + 1; j < n_securities; ++j)
                check(near(cov[i][j], cov[j][i], 1e-10), "covariance symmetric");
    }
    if (model.inverse_covariance)
        check(model.inverse_covariance->size() == n_securities, "inverse rows");
}

// ---- src/attribution.rs unit tests (exact values) -------------------------

void test_single_period_exact_decomposition() {
    std::cout << "test_single_period_exact_decomposition (attribution unit)\n";
    // X = [[1, 1], [1, -1]] is square and invertible, so the regression
    // is exact: market = 0.06, f = 0.04, residuals = 0.
    const std::vector<SecurityData> data = {
        make_sec("A", "2024-01-01", 0.10, {{"f", 1.0}}),
        make_sec("B", "2024-01-01", 0.02, {{"f", -1.0}}),
    };
    const AttributionResults attribution = fit_attribution(data, false);
    const std::vector<std::map<std::string, double>> weights = {
        {{"A", 0.5}, {"B", 0.5}}};
    const std::vector<std::map<std::string, double>> bench = {
        std::map<std::string, double>{}};
    const ContributionResults result = fit_contribution(attribution, weights, bench);
    check(near(result.total_return, 0.06, 1e-12), "total return 0.06");
    check(near(result.aggregated_returns.at("market"), 0.06, 1e-12),
          "market contribution 0.06");
    check(std::abs(result.aggregated_returns.at("f")) < 1e-12, "f contribution 0");
    check(std::abs(result.residual_contribution) < 1e-12, "residual 0");
}

void test_residuals_aligned_when_holdings_change() {
    std::cout << "test_residuals_stay_aligned_when_holdings_change (attribution unit)\n";
    // Period 2 adds security C (exposure 0). Period 2 LSQ: market =
    // 0.04, f = -0.03; C's residual = 0.06.
    const std::vector<SecurityData> data = {
        make_sec("A", "2024-01-01", 0.10, {{"f", 1.0}}),
        make_sec("B", "2024-01-01", 0.02, {{"f", -1.0}}),
        make_sec("A", "2024-01-02", -0.02, {{"f", 1.0}}),
        make_sec("B", "2024-01-02", 0.04, {{"f", -1.0}}),
        make_sec("C", "2024-01-02", 0.10, {{"f", 0.0}}),
    };
    const AttributionResults attribution = fit_attribution(data, false);
    const std::vector<std::map<std::string, double>> weights = {
        {{"A", 0.5}, {"B", 0.5}},
        {{"C", 1.0}},
    };
    const std::vector<std::map<std::string, double>> bench = {
        std::map<std::string, double>{}, std::map<std::string, double>{}};
    const ContributionResults result = fit_contribution(attribution, weights, bench);
    check(near(result.periodic_totals[1], 0.10, 1e-12), "period 2 total 0.10");
    check(near(result.periodic_returns[1].at("market"), 0.04, 1e-12),
          "period 2 market 0.04");
    check(std::abs(result.periodic_returns[1].at("f")) < 1e-12, "period 2 f 0");
    check(near(result.periodic_residuals[1], 0.06, 1e-12),
          "period 2 residual 0.06");
}

void test_carino_linked_geometric_total() {
    std::cout << "test_carino_linked_contributions_sum_to_geometric_total (attribution unit)\n";
    const std::vector<SecurityData> data = {
        make_sec("A", "2024-01-01", 0.10, {{"f", 1.0}}),
        make_sec("B", "2024-01-01", 0.02, {{"f", -1.0}}),
        make_sec("A", "2024-01-02", -0.02, {{"f", 1.0}}),
        make_sec("B", "2024-01-02", 0.04, {{"f", -1.0}}),
    };
    const AttributionResults attribution = fit_attribution(data, false);
    // Period returns: 0.06 (equal weight) and -0.02 (all in A).
    const std::vector<std::map<std::string, double>> weights = {
        {{"A", 0.5}, {"B", 0.5}},
        {{"A", 1.0}},
    };
    const std::vector<std::map<std::string, double>> bench = {
        std::map<std::string, double>{}, std::map<std::string, double>{}};
    const ContributionResults result = fit_contribution(attribution, weights, bench);
    const double expected_total = 1.06 * 0.98 - 1.0;
    check(near(result.total_return, expected_total, 1e-12),
          "geometric total 1.06*0.98-1");
    double linked = result.residual_contribution;
    for (const auto& [name, v] : result.aggregated_returns) linked += v;
    check(near(linked, result.total_return, 1e-12),
          "linked sum equals the geometric total");
}

// ---- src/correlation.rs unit tests (stage 3) -------------------------------

ReturnRow make_row(const std::string& symbol, const std::string& date, double ret) {
    ReturnRow r;
    r.symbol = symbol;
    r.date = date;
    r.ret = ret;
    return r;
}

void test_build_aligned_matrix_listwise() {
    std::cout << "test_build_aligned_matrix_listwise (correlation unit)\n";
    // AAPL has 3 dates, BTC has 3 dates, but they only share 2 dates
    // (AAPL misses the weekend 01-04, BTC misses 01-02).
    const std::vector<ReturnRow> rows = {
        make_row("AAPL", "2025-01-02", 0.01), make_row("AAPL", "2025-01-03", -0.02),
        make_row("AAPL", "2025-01-05", 0.03), make_row("btc", "2025-01-03", 0.05),
        make_row("btc", "2025-01-04", -0.01), make_row("btc", "2025-01-05", 0.02),
    };
    const auto [matrix, symbols, t] =
        build_aligned_matrix(rows, {"AAPL", "btc"});
    // Common dates: 01-03 and 01-05 -> 2 rows, 2 symbols.
    check(t == 2, "2 common dates");
    check(symbols == std::vector<std::string>({"AAPL", "btc"}), "symbols in order");
    check(matrix.size() == 2 && matrix[0].size() == 2, "matrix 2x2");
    check(near(matrix[0][0], -0.02, 1e-12), "AAPL 01-03");
    check(near(matrix[1][0], 0.03, 1e-12), "AAPL 01-05");
    check(near(matrix[0][1], 0.05, 1e-12), "btc 01-03");
    check(near(matrix[1][1], 0.02, 1e-12), "btc 01-05");
}

void test_build_aligned_matrix_drops_missing() {
    std::cout << "test_build_aligned_matrix_drops_missing_symbol (correlation unit)\n";
    const std::vector<ReturnRow> rows = {
        make_row("AAPL", "2025-01-02", 0.01),
        make_row("AAPL", "2025-01-03", -0.02),
    };
    // MSFT requested but has no data -> dropped.
    const auto [matrix, symbols, t] =
        build_aligned_matrix(rows, {"AAPL", "MSFT"});
    check(symbols == std::vector<std::string>({"AAPL"}), "only AAPL survives");
    check(t == 2, "2 dates");
    check(matrix.size() == 2 && matrix[0].size() == 1, "matrix 2x1");
}

void test_build_aligned_matrix_insufficient_overlap() {
    std::cout << "test_build_aligned_matrix_insufficient_overlap (correlation unit)\n";
    // Only one common date -> error.
    const std::vector<ReturnRow> rows = {
        make_row("AAPL", "2025-01-02", 0.01),
        make_row("btc", "2025-01-02", 0.05),
    };
    bool threw = false;
    try {
        build_aligned_matrix(rows, {"AAPL", "btc"});
    } catch (const std::runtime_error&) {
        threw = true;
    }
    check(threw, "single common date throws");
}

// n x n matrix with rho on the diagonal and zero off-diagonal — exactly
// what R's diag(rho, n) builds in the ERC examples.
Matrix diag_rho(double rho, std::size_t n) {
    Matrix m(n, std::vector<double>(n, 0.0));
    for (std::size_t i = 0; i < n; ++i) m[i][i] = rho;
    return m;
}

// At an ERC solution every risk contribution must be equal and every
// relative contribution must equal 1/n.
void check_equal_risk_contributions(const ErcResult& res) {
    const std::size_t n = res.weights.size();
    double wsum = 0.0;
    for (double w : res.weights) wsum += w;
    check(near(wsum, 1.0, 1e-9), "weights sum to 1");
    bool nonneg = true;
    for (double w : res.weights) nonneg = nonneg && w >= 0.0;
    check(nonneg, "weights non-negative");
    double mx = res.risk_contrib[0], mn = res.risk_contrib[0];
    for (double v : res.risk_contrib) {
        mx = std::max(mx, v);
        mn = std::min(mn, v);
    }
    check((mx - mn) * 1e6 < 1e-4, "risk contributions equal");
    double relsum = 0.0, rcsum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        relsum += res.relative_contrib[i];
        rcsum += res.risk_contrib[i];
        check(near(res.relative_contrib[i], 1.0 / static_cast<double>(n), 1e-6),
              "relative contribution 1/n");
    }
    check(near(relsum, 1.0, 1e-9), "relative contributions sum to 1");
    check(near(rcsum, res.risk, 1e-9), "risk contributions sum to risk (Euler)");
}

void check_weights_close(const ErcResult& res, const std::vector<double>& expected,
                         double tol) {
    check(res.weights.size() == expected.size(), "weight count");
    for (std::size_t i = 0; i < expected.size(); ++i)
        check(near(res.weights[i], expected[i], tol), "weight close");
}

void test_erc_diagonal_5asset() {
    std::cout << "test_erc_example_diagonal_5asset (correlation unit)\n";
    // Diagonal covariance => inverse-volatility weights. R example:
    // stdev=(.12,.1,.11,.13,.12), diag(0.6,5).
    const std::vector<double> stdev = {0.12, 0.10, 0.11, 0.13, 0.12};
    const Matrix cov = cor_to_cov(diag_rho(0.6, 5), stdev);
    const ErcResult res = equal_risk_contribution(cov);
    check(res.converged, "converged");
    check_equal_risk_contributions(res);
    double z = 0.0;
    for (double s : stdev) z += 1.0 / s;
    std::vector<double> expected;
    for (double s : stdev) expected.push_back((1.0 / s) / z);
    check_weights_close(res, expected, 1e-6);
}

void test_erc_inverse_vol_4asset() {
    std::cout << "test_erc_example_inverse_vol_4asset (correlation unit)\n";
    // Classic ERC answer (48%, 24%, 16%, 12%).
    const std::vector<double> stdev = {0.1, 0.2, 0.3, 0.4};
    const Matrix cov = cor_to_cov(diag_rho(0.5, 4), stdev);
    const ErcResult res = equal_risk_contribution(cov);
    check(res.converged, "converged");
    check_equal_risk_contributions(res);
    check_weights_close(res, {0.48, 0.24, 0.16, 0.12}, 1e-6);
}

void test_erc_block_correlation() {
    std::cout << "test_erc_example_block_correlation (correlation unit)\n";
    // Block correlations rho12=0.8, rho34=-0.5. Roncalli reference
    // weights ~ (38.4%, 19.2%, 24.3%, 18.2%).
    const std::vector<double> stdev = {0.1, 0.2, 0.3, 0.4};
    const Matrix corr = {
        {1.0, 0.8, 0.0, 0.0},
        {0.8, 1.0, 0.0, 0.0},
        {0.0, 0.0, 1.0, -0.5},
        {0.0, 0.0, -0.5, 1.0},
    };
    const Matrix cov = cor_to_cov(corr, stdev);
    const ErcResult res = equal_risk_contribution(cov);
    check(res.converged, "converged");
    check_equal_risk_contributions(res);
    check_weights_close(res, {0.38361, 0.19181, 0.24262, 0.18196}, 1e-4);
}

void test_erc_full_correlation() {
    std::cout << "test_erc_example_full_correlation (correlation unit)\n";
    // Roncalli reference weights ~ (10.6%, 39.0%, 26.0%, 24.5%).
    const std::vector<double> stdev = {0.1, 0.2, 0.3, 0.4};
    const Matrix corr = {
        {1.0, 0.2, 0.2, 0.0},
        {0.2, 1.0, -0.2, -0.6},
        {0.2, -0.2, 1.0, -0.6},
        {0.0, -0.6, -0.6, 1.0},
    };
    const Matrix cov = cor_to_cov(corr, stdev);
    const ErcResult res = equal_risk_contribution(cov);
    check(res.converged, "converged");
    check_equal_risk_contributions(res);
    check_weights_close(res, {0.10552, 0.38967, 0.25978, 0.24503}, 1e-4);
}

void test_risk_budget_custom() {
    std::cout << "test_risk_budget_custom (correlation unit)\n";
    const std::vector<double> stdev = {0.1, 0.2, 0.3, 0.4};
    const Matrix cov = cor_to_cov(diag_rho(0.5, 4), stdev);
    const std::vector<double> budget = {0.4, 0.3, 0.2, 0.1};
    const ErcResult res = risk_budget_portfolio(cov, budget);
    check(res.converged, "converged");
    for (std::size_t i = 0; i < budget.size(); ++i)
        check(near(res.relative_contrib[i], budget[i], 1e-6),
              "relative contribution matches budget");
}

// ---- statistical attribution bridge (2026-11-19) -------------------------

void test_statistical_from_covariance_matches() {
    std::cout << "test_statistical_from_covariance_matches\n";
    const ReturnsData returns = load_returns_csv(path("sample_returns.csv"));
    auto [matrix, securities] = returns_matrix_from_long(returns);
    const Matrix cov = calculate_covariance_matrix(matrix);
    const StatisticalRiskModel a =
        fit_statistical(matrix, securities, "effective_rank", false);
    const StatisticalRiskModel b =
        fit_statistical_from_covariance(cov, securities, "effective_rank",
                                        false);
    check(a.num_factors == b.num_factors, "same factor count");
    for (std::size_t k = 0; k < a.num_factors; ++k)
        check(near(a.factor_covariance[k][k], b.factor_covariance[k][k],
                   1e-12),
              "factor covariance matches");
    for (std::size_t i = 0; i < securities.size(); ++i) {
        check(near(a.specific_risk[i], b.specific_risk[i], 1e-9),
              "specific risk matches (diagonal formula = time domain)");
        double dot = 0.0;
        for (std::size_t k = 0; k < a.num_factors; ++k)
            dot += a.factor_loadings[i][k] * b.factor_loadings[i][k];
        (void)dot;
    }
    // Loadings equal up to per-column sign: |sum_i a_i b_i| == 1 per column.
    for (std::size_t k = 0; k < a.num_factors; ++k) {
        double dot = 0.0;
        for (std::size_t i = 0; i < securities.size(); ++i)
            dot += a.factor_loadings[i][k] * b.factor_loadings[i][k];
        check(near(std::abs(dot), 1.0, 1e-9), "loadings match up to sign");
    }
}

void test_pairwise_covariance_balanced() {
    std::cout << "test_pairwise_covariance_balanced\n";
    const ReturnsData returns = load_returns_csv(path("sample_returns.csv"));
    auto [matrix, securities] = returns_matrix_from_long(returns);
    // Rebuild the daily map the driver builds: the sample file is a
    // balanced panel in file order, T = rows / N per security.
    const std::size_t n = securities.size();
    const std::size_t t_periods = matrix.size();
    std::map<std::string, std::map<std::string, double>> daily;
    for (std::size_t t = 0; t < t_periods; ++t) {
        const std::string date = "d" + std::to_string(t);
        for (std::size_t i = 0; i < n; ++i)
            daily[date][securities[i]] = matrix[t][i];
    }
    auto [cov, kept] = pairwise_covariance(daily, securities, 2);
    check(kept == securities, "all tickers kept");
    const Matrix direct = calculate_covariance_matrix(matrix);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            check(near(cov[i][j], direct[i][j], 1e-12),
                  "pairwise = direct on a balanced panel");
}

void test_compound_interval_returns() {
    std::cout << "test_compound_interval_returns\n";
    std::map<std::string, std::map<std::string, double>> daily;
    daily["2024-01-01"]["A"] = 0.10;
    daily["2024-01-02"]["A"] = 0.10;
    daily["2024-01-03"]["A"] = -0.05;
    const auto r = compound_interval_returns(daily, "2024-01-01",
                                             "2024-01-03");
    check(near(r.at("A"), 1.1 * 0.95 - 1.0, 1e-12),
          "(start, end] compounding excludes the start date");
    const auto r2 = compound_interval_returns(daily, "2023-12-31",
                                              "2024-01-01");
    check(near(r2.at("A"), 0.10, 1e-12), "first day included from before");
}

void test_compound_all_intervals_matches() {
    std::cout << "test_compound_all_intervals_matches\n";
    std::map<std::string, std::map<std::string, double>> daily;
    daily["2024-01-01"]["A"] = 0.10;
    daily["2024-01-01"]["B"] = 0.01;
    daily["2024-01-02"]["A"] = 0.10;
    daily["2024-01-03"]["A"] = -0.05;
    daily["2024-01-03"]["B"] = 0.02;
    daily["2024-01-05"]["A"] = 0.03;
    const std::vector<std::string> bounds = {"2024-01-01", "2024-01-03",
                                             "2024-01-05"};
    const auto all = compound_all_intervals(daily, bounds);
    check(all.size() == 2, "two intervals");
    for (std::size_t t = 0; t < 2; ++t) {
        const auto one =
            compound_interval_returns(daily, bounds[t], bounds[t + 1]);
        check(all[t] == one, "interval matches the one-at-a-time helper");
    }
}

void test_statistical_attribution_exact() {
    std::cout << "test_statistical_attribution_exact\n";
    // One factor, loadings (0.6, 0.8, 0). Residuals chosen orthogonal
    // to the loadings (0.6*0.01 + 0.8*(-0.0075) = 0), so the LSQ solve
    // recovers the true factor return 0.05 exactly.
    StatisticalRiskModel model;
    model.num_factors = 1;
    model.security_ids = {"A", "B", "C"};
    model.factor_loadings = {{0.6}, {0.8}, {0.0}};
    const std::vector<std::map<std::string, double>> rets = {
        {{"A", 0.6 * 0.05 + 0.01}, {"B", 0.8 * 0.05 - 0.0075}, {"C", 0.02}}};
    const AttributionResults attr =
        build_statistical_attribution(model, {"2024-01-02"}, rets);
    check(near(attr.factor_returns[0].at("PC1"), 0.05, 1e-12),
          "factor return recovered");
    check(near(attr.residuals[0].at("C"), 0.02, 1e-12),
          "zero-loading name keeps full residual");

    const std::vector<std::map<std::string, double>> weights = {
        {{"A", 0.5}, {"B", 0.3}, {"C", 0.2}}};
    const ContributionResults contrib = fit_contribution(attr, weights, {});
    // B_PC1 = 0.5*0.6 + 0.3*0.8 = 0.54; contribution 0.54 * 0.05.
    check(near(contrib.periodic_returns[0].at("PC1"), 0.027, 1e-12),
          "PC1 contribution exact");
    check(near(contrib.periodic_residuals[0], 0.00675, 1e-12),
          "residual contribution exact");
    check(near(contrib.periodic_totals[0], 0.03375, 1e-12),
          "period total = weighted return");
    check(near(contrib.total_return, 0.03375, 1e-12),
          "single-period Carino total is the period return");
}


void test_statistical_attribution_wf() {
    std::cout << "test_statistical_attribution_wf\n";
    StatisticalRiskModel model;
    model.num_factors = 1;
    model.security_ids = {"A", "B", "C"};
    model.factor_loadings = {{0.6}, {0.8}, {0.0}};
    const std::vector<std::map<std::string, double>> rets = {
        {{"A", 0.6 * 0.05 + 0.01}, {"B", 0.8 * 0.05 - 0.0075}, {"C", 0.02}},
        {{"A", 0.6 * -0.03}, {"B", 0.8 * -0.03}, {"C", 0.01}}};
    const std::vector<std::string> labels = {"2024-01-02", "2024-02-01"};

    // Identical models per period == the static builder, exactly.
    const AttributionResults stat =
        build_statistical_attribution(model, labels, rets);
    const AttributionResults wf =
        build_statistical_attribution_wf({model, model}, labels, rets);
    check(wf.factor_returns == stat.factor_returns,
          "wf with identical models reproduces static factor returns");
    check(wf.residuals == stat.residuals,
          "wf with identical models reproduces static residuals");
    check(wf.r_squared == stat.r_squared,
          "wf with identical models reproduces static R2");

    // A sign-flipped second model, once aligned, attributes identically
    // (the flip moves into the factor return, contributions unchanged).
    StatisticalRiskModel flipped = model;
    flipped.factor_loadings = {{-0.6}, {-0.8}, {0.0}};
    const std::vector<int> best = align_statistical_model(model, flipped);
    check(best == std::vector<int>({0}), "flipped PC best-matches PC1");
    check(near(flipped.factor_loadings[0][0], 0.6, 1e-12),
          "alignment flips the column sign back");
    const AttributionResults wf2 =
        build_statistical_attribution_wf({model, flipped}, labels, rets);
    check(wf2.factor_returns == stat.factor_returns,
          "aligned flipped model attributes identically");

    // A genuinely different second model is actually used for period 2:
    // loadings (0, 0, 1) put C's return into PC1 and A/B into residual.
    StatisticalRiskModel other;
    other.num_factors = 1;
    other.security_ids = {"A", "B", "C"};
    other.factor_loadings = {{0.0}, {0.0}, {1.0}};
    const AttributionResults wf3 =
        build_statistical_attribution_wf({model, other}, labels, rets);
    check(near(wf3.factor_returns[1].at("PC1"), 0.01, 1e-12),
          "period 2 uses period 2's model");
    check(near(wf3.factor_returns[0].at("PC1"), 0.05, 1e-12),
          "period 1 still uses period 1's model");

    // Swap detection: a two-factor model whose columns are exchanged
    // best-matches the reference in swapped order.
    StatisticalRiskModel ref2;
    ref2.num_factors = 2;
    ref2.security_ids = {"A", "B"};
    ref2.factor_loadings = {{1.0, 0.0}, {0.0, 1.0}};
    StatisticalRiskModel swapped = ref2;
    swapped.factor_loadings = {{0.0, 1.0}, {1.0, 0.0}};
    const std::vector<int> best2 = align_statistical_model(ref2, swapped);
    check(best2 == std::vector<int>({1, 0}), "swap detected by best-match");
}

void test_cor_to_cov_dimension_mismatch() {
    std::cout << "test_cor_to_cov_dimension_mismatch (correlation unit)\n";
    bool threw = false;
    try {
        cor_to_cov(diag_rho(0.5, 3), {0.1, 0.2});
    } catch (const std::runtime_error&) {
        threw = true;
    }
    check(threw, "stdev length mismatch throws");
}

}  // namespace


// ---- fundamental v1: standardized exposures + time-varying fit ----------

void test_build_standardized_exposures() {
    std::cout << "test_build_standardized_exposures\n";
    // 6 names, 2 sectors. AAA is big + cheap + profitable; FFF is the
    // opposite on every trait.
    auto row = [](const std::string& sym, const std::string& sector,
                  double mcap, double beta, double ep, double roic) {
        RawFactorRow r;
        r.symbol = sym;
        r.sector = sector;
        r.values["mcap"] = mcap;
        r.values["Predicted.Beta"] = beta;
        r.values["val_EP_q"] = ep;
        r.values["val_ROIC"] = roic;
        return r;
    };
    const std::vector<RawFactorRow> rows = {
        row("AAA", "Technology", 1.0e6, 1.5, 0.20, 0.40),
        row("BBB", "Technology", 1.0e5, 1.2, 0.10, 0.20),
        row("CCC", "Technology", 1.0e4, 1.0, 0.05, 0.10),
        row("DDD", "Energy", 5.0e4, 0.9, 0.04, 0.05),
        row("EEE", "Energy", 5.0e3, 0.7, 0.02, 0.02),
        row("FFF", "Energy", 5.0e2, 0.5, 0.01, 0.01),
    };
    std::vector<std::string> names;
    const Matrix x = build_standardized_exposures(rows, ExposureOptions{},
                                                  &names);
    check(names.size() == 8, "6 continuous + 2 sector factors");
    check(names[0] == "size" && names[2] == "value", "factor order");
    check(names[6] == "sector:Energy" && names[7] == "sector:Technology",
          "sector dummies sorted");
    check(x.size() == 6 && x[0].size() == 8, "exposure shape");
    // Continuous factors are cross-sectionally mean-0.
    for (std::size_t k = 0; k < 6; ++k) {
        double mean = 0.0;
        for (const auto& r : x) mean += r[k];
        check(near(mean / 6.0, 0.0, 1e-9), "continuous factor mean 0");
    }
    check(x[0][0] > 0 && x[5][0] < 0, "size: AAA largest, FFF smallest");
    check(x[0][2] > 0 && x[5][2] < 0, "value: AAA cheapest, FFF dearest");
    check(x[0][4] > 0 && x[5][4] < 0, "profitability follows ROIC");
    check(x[0][7] == 1.0 && x[0][6] == 0.0, "AAA is Technology dummy");
    check(x[5][6] == 1.0 && x[5][7] == 0.0, "FFF is Energy dummy");

    // With drop_first_sector, the Energy dummy goes (attribution mode).
    std::vector<std::string> names_attr;
    const Matrix xa = build_standardized_exposures(
        rows, ExposureOptions{true}, &names_attr);
    check(names_attr.size() == 7, "attr: one sector dropped");
    check(xa[0].size() == 7, "attr: exposure width 7");
}

void test_fit_fundamental_tv_matches_static() {
    std::cout << "test_fit_fundamental_tv_matches_static\n";
    // Same synthetic panel as test_fundamental_vs_statistical.
    const std::size_t n_periods = 60, n_securities = 8, n_factors = 3;
    Matrix returns(n_periods, std::vector<double>(n_securities));
    Matrix exposures(n_securities, std::vector<double>(n_factors));
    for (std::size_t i = 0; i < n_securities; ++i) {
        exposures[i][0] = static_cast<double>(i) / n_securities - 0.5;
        exposures[i][1] = (static_cast<double>(i % 3) - 1.0) * 0.5;
        exposures[i][2] = static_cast<double>(i) / n_securities * 2.0 - 1.0;
    }
    for (std::size_t t = 0; t < n_periods; ++t) {
        const double f1 = std::sin(static_cast<double>(t) / 10.0) * 0.03;
        const double f2 = std::cos(static_cast<double>(t) / 20.0) * 0.02;
        const double f3 = std::sin(static_cast<double>(t) / 15.0) * 0.025;
        for (std::size_t s = 0; s < n_securities; ++s) {
            const double factor_ret = exposures[s][0] * f1 +
                                      exposures[s][1] * f2 +
                                      exposures[s][2] * f3;
            const double noise =
                std::fmod(static_cast<double>(t * s + 1) * 0.01, 0.01) - 0.005;
            returns[t][s] = factor_ret + noise;
        }
    }
    std::vector<std::string> ids, names = {"Value", "Momentum", "Size"};
    for (std::size_t i = 0; i < n_securities; ++i)
        ids.push_back("STK" + std::to_string(i));

    const FundamentalRiskModel stat =
        fit_fundamental(returns, exposures, ids, names, false, false);
    const std::vector<Matrix> by_period(n_periods, exposures);
    const FundamentalTvResult tv =
        fit_fundamental_tv(returns, by_period, ids, names, false);
    for (std::size_t a = 0; a < n_factors; ++a)
        for (std::size_t b = 0; b < n_factors; ++b)
            check(near(tv.model.factor_covariance[a][b],
                       stat.factor_covariance[a][b], 1e-12),
                  "tv covariance == static covariance");
    for (std::size_t i = 0; i < n_securities; ++i)
        check(near(tv.model.specific_risk[i], stat.specific_risk[i], 1e-12),
              "tv specific risk == static");
    check(tv.factor_returns.size() == n_periods, "tv factor returns T rows");

    // Time-varying: swap the exposure matrix halfway; the second half's
    // factor returns must follow the SECOND matrix. Build returns from
    // known factor returns under each regime and check recovery.
    // A full-rank base for the regime panel (the panel above has
    // col2 = 2*col0 by construction, so factor returns are not
    // separately identifiable there).
    Matrix base(n_securities, std::vector<double>(n_factors));
    for (std::size_t i = 0; i < n_securities; ++i) {
        base[i][0] = static_cast<double>(i) / n_securities - 0.5;
        base[i][1] = (static_cast<double>(i % 3) - 1.0) * 0.5;
        base[i][2] = static_cast<double>((i * 3) % 5) / 5.0 - 0.4;
    }
    Matrix exposures2 = base;
    for (auto& r : exposures2) std::swap(r[0], r[2]);
    Matrix rets2(n_periods, std::vector<double>(n_securities, 0.0));
    std::vector<std::vector<double>> truth(n_periods,
                                           std::vector<double>(n_factors));
    std::vector<Matrix> by_period2;
    for (std::size_t t = 0; t < n_periods; ++t) {
        const Matrix& xt = t < n_periods / 2 ? base : exposures2;
        by_period2.push_back(xt);
        truth[t] = {0.01 * std::sin(static_cast<double>(t)),
                    0.005 * std::cos(static_cast<double>(t) / 3.0), -0.002};
        for (std::size_t s = 0; s < n_securities; ++s)
            for (std::size_t k = 0; k < n_factors; ++k)
                rets2[t][s] += xt[s][k] * truth[t][k];
    }
    const FundamentalTvResult tv2 =
        fit_fundamental_tv(rets2, by_period2, ids, names, false);
    for (std::size_t t = 0; t < n_periods; ++t)
        for (std::size_t k = 0; k < n_factors; ++k)
            check(near(tv2.factor_returns[t][k], truth[t][k], 1e-9),
                  "tv recovers factor returns under both regimes");
    for (double v : tv2.model.specific_risk)
        check(near(v, 0.0, 1e-9), "tv specific risk 0 for exact panel");
}


void test_universe_expansion_and_cap_weights() {
    std::cout << "test_universe_expansion_and_cap_weights\n";
    check(expand_universe_batches("LC") ==
              std::vector<std::string>({"LC1", "LC2"}),
          "LC expands to LC1+LC2");
    check(expand_universe_batches("Micro").size() == 6,
          "Micro expands to all 6 batches");
    check(expand_universe_batches("SC").size() == 4, "SC expands to 4");
    check(expand_universe_batches("Stocks").size() == 14,
          "Stocks expands to 14");
    check(expand_universe_batches("LC1") ==
              std::vector<std::string>({"LC1"}),
          "single batch expands to itself");
    check(expand_universe_batches("ETF") ==
              std::vector<std::string>({"ETF"}),
          "ETF expands to itself");

    auto row = [](const std::string& sym, double mcap) {
        RawFactorRow r;
        r.symbol = sym;
        r.values["mcap"] = mcap;
        return r;
    };
    const std::vector<RawFactorRow> rows = {row("A", 300.0), row("B", 100.0),
                                            row("C", 0.0),   row("D", -5.0),
                                            row("A", 200.0)};
    const std::map<std::string, double> w = cap_weights(rows);
    check(w.size() == 2, "cap weights: only positive-mcap names");
    check(near(w.at("A"), 0.75, 1e-12), "cap weight A = 300/400 (dup keeps larger)");
    check(near(w.at("B"), 0.25, 1e-12), "cap weight B = 100/400");
}

int main(int argc, char** argv) {
    if (argc > 1) g_data_dir = argv[1];

    test_fit_statistical_sample_data();
    test_covariance_reconstruction();
    test_portfolio_risk_calculation_sample();
    test_factor_selection_methods();
    test_effective_rank_unit();
    test_statistical_synthetic_unit();
    test_portfolio_risk_unit();
    test_per_security_report_unit();
    test_correlation_matrix_unit();
    test_correlation_constant_column_unit();
    test_normalize_weights_unit();
    test_csv_loaders_unit();
    test_load_all_sample_data();
    test_csv_roundtrip();
    test_fit_fundamental_sample_data();
    test_fundamental_vs_statistical();
    test_fit_attribution_basic();
    test_fit_contribution_basic();
    test_fundamental_covariance_reconstruction();
    test_single_period_exact_decomposition();
    test_residuals_aligned_when_holdings_change();
    test_carino_linked_geometric_total();
    test_build_aligned_matrix_listwise();
    test_build_aligned_matrix_drops_missing();
    test_build_aligned_matrix_insufficient_overlap();
    test_erc_diagonal_5asset();
    test_erc_inverse_vol_4asset();
    test_erc_block_correlation();
    test_erc_full_correlation();
    test_risk_budget_custom();
    test_cor_to_cov_dimension_mismatch();
    test_statistical_from_covariance_matches();
    test_pairwise_covariance_balanced();
    test_compound_interval_returns();
    test_compound_all_intervals_matches();
    test_statistical_attribution_exact();
    test_statistical_attribution_wf();
    test_build_standardized_exposures();
    test_fit_fundamental_tv_matches_static();
    test_universe_expansion_and_cap_weights();

    std::cout << "\n" << (g_checks - g_failures) << " of " << g_checks
              << " checks passed\n";
    if (g_failures == 0) {
        std::cout << "ALL OK\n";
        return 0;
    }
    std::cout << g_failures << " FAILURES\n";
    return 1;
}
