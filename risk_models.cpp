// ============================================================================
//  risk_models.cpp — see risk_models.h. Mirrors the Rust
//  src/risk_models.rs (statistical model; the fundamental model is
//  stage 2). Eigen is used for the eigendecomposition and the SVD
//  pseudo-inverse, as ndarray-linalg is in the Rust.
//
//  Note: eigenvector signs are arbitrary and can differ from LAPACK's
//  choices in the Rust build. Everything derived from the loadings that
//  the reports use (specific risk, reconstructed covariance, portfolio
//  risk) is invariant to those signs; the loadings themselves are not.
// ============================================================================

#include "risk_models.h"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "utilities.h"

namespace {

using Eigen::MatrixXd;
using Eigen::VectorXd;

MatrixXd to_eigen(const Matrix& m) {
    const std::size_t rows = m.size();
    const std::size_t cols = rows > 0 ? m[0].size() : 0;
    MatrixXd out(static_cast<Eigen::Index>(rows), static_cast<Eigen::Index>(cols));
    for (std::size_t i = 0; i < rows; ++i)
        for (std::size_t j = 0; j < cols; ++j)
            out(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = m[i][j];
    return out;
}

Matrix from_eigen(const MatrixXd& m) {
    Matrix out(static_cast<std::size_t>(m.rows()),
               std::vector<double>(static_cast<std::size_t>(m.cols())));
    for (Eigen::Index i = 0; i < m.rows(); ++i)
        for (Eigen::Index j = 0; j < m.cols(); ++j)
            out[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = m(i, j);
    return out;
}

// Column-mean-center a T x N matrix.
MatrixXd center_matrix(const MatrixXd& m) {
    MatrixXd out = m;
    const VectorXd means = m.colwise().mean();
    for (Eigen::Index j = 0; j < m.cols(); ++j) out.col(j).array() -= means[j];
    return out;
}

// Minimize: |sqrt(min(z)) + sqrt(max(z)) - 1| with z the share of
// variance left unexplained (the Rust uses this uniform approximation).
// `eigenvalues_desc` in descending order.
std::size_t minimize_zscore(const std::vector<double>& eigenvalues_desc) {
    const std::size_t n = eigenvalues_desc.size();
    double total_variance = 0.0;
    for (double v : eigenvalues_desc) total_variance += v;

    std::size_t best_k = 1;
    double best_score = std::numeric_limits<double>::infinity();
    const std::size_t k_max = std::min(n, std::size_t{20});
    for (std::size_t k = 1; k < k_max; ++k) {
        double explained = 0.0;
        for (std::size_t i = 0; i < k; ++i) explained += eigenvalues_desc[i];
        const double specific_variance = total_variance - explained;
        if (specific_variance <= 0.0) break;

        const double z = specific_variance / total_variance;
        const double score = std::abs(2.0 * std::sqrt(z) - 1.0);
        if (score < best_score) {
            best_score = score;
            best_k = k;
        }
    }

    const std::size_t hi = n >= 2 ? n - 2 : 0;
    return std::max<std::size_t>(1, std::min(best_k, hi));
}

// Specific risk: per-security std of the residuals from projecting the
// centered returns onto the factor loadings and reconstructing.
std::vector<double> calculate_specific_risk(const MatrixXd& returns,
                                            const MatrixXd& factor_loadings) {
    const std::size_t t = static_cast<std::size_t>(returns.rows());
    const std::size_t n = static_cast<std::size_t>(returns.cols());

    const MatrixXd centered = center_matrix(returns);
    const MatrixXd factor_returns = centered * factor_loadings;
    const MatrixXd reconstructed = factor_returns * factor_loadings.transpose();
    const MatrixXd residuals = centered - reconstructed;

    std::vector<double> specific(n, 0.0);
    const double denom = static_cast<double>(t - 1);
    for (std::size_t i = 0; i < n; ++i) {
        double ss = 0.0;
        for (std::size_t k = 0; k < t; ++k) {
            const double r = residuals(static_cast<Eigen::Index>(k),
                                       static_cast<Eigen::Index>(i));
            ss += r * r;
        }
        specific[i] = std::sqrt(ss / denom);
    }
    return specific;
}

// Sigma = L * Sigma_f * L' + diag(specific^2)
MatrixXd reconstruct_covariance(const MatrixXd& factor_loadings,
                                const MatrixXd& factor_cov,
                                const std::vector<double>& specific_risk) {
    MatrixXd cov = factor_loadings * factor_cov * factor_loadings.transpose();
    for (std::size_t i = 0; i < specific_risk.size(); ++i)
        cov(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(i)) +=
            specific_risk[i] * specific_risk[i];
    return cov;
}

// SVD pseudo-inverse, as in the Rust: singular values at or below
// 1e-10 * (largest) are treated as zero.
MatrixXd invert_matrix(const MatrixXd& m) {
    const Eigen::JacobiSVD<MatrixXd> svd(m, Eigen::ComputeFullU | Eigen::ComputeFullV);
    const VectorXd s = svd.singularValues();
    const double threshold = 1e-10 * s[0];

    VectorXd s_inv = s;
    for (Eigen::Index i = 0; i < s.size(); ++i)
        s_inv[i] = s[i] > threshold ? 1.0 / s[i] : 0.0;

    // A^-1 = V * S^-1 * U'
    return svd.matrixV() * s_inv.asDiagonal() * svd.matrixU().transpose();
}

}  // namespace

std::size_t calculate_effective_rank(const std::vector<double>& eigenvalues_desc) {
    double sum = 0.0;
    for (double v : eigenvalues_desc) sum += v;

    double entropy = 0.0;
    for (double v : eigenvalues_desc) {
        const double p = v / sum;
        if (p > 0.0) entropy -= p * std::log(p);
    }

    const auto k = static_cast<std::size_t>(std::round(std::exp(entropy)));
    const std::size_t n = eigenvalues_desc.size();
    const std::size_t hi = n >= 2 ? n - 2 : 0;
    return std::max<std::size_t>(1, std::min(k, hi));
}

StatisticalRiskModel fit_statistical(const Matrix& returns,
                                     std::vector<std::string> security_ids,
                                     const std::string& method,
                                     bool calc_inverse) {
    const MatrixXd rets = to_eigen(returns);
    const std::size_t n_periods = static_cast<std::size_t>(rets.rows());

    // Covariance matrix of the mean-centered returns.
    const MatrixXd centered = center_matrix(rets);
    const MatrixXd cov = (centered.transpose() * centered) /
                         static_cast<double>(n_periods - 1);

    // Symmetric eigendecomposition (Eigen returns ascending order);
    // reverse to descending so the principal factors come first.
    const Eigen::SelfAdjointEigenSolver<MatrixXd> solver(cov);
    const VectorXd eigenvalues_asc = solver.eigenvalues();
    const MatrixXd eigenvectors_asc = solver.eigenvectors();

    const std::size_t n_eig = static_cast<std::size_t>(eigenvalues_asc.size());
    std::vector<double> eigenvalues(n_eig);
    MatrixXd eigenvectors(cov.rows(), cov.cols());
    for (std::size_t j = 0; j < n_eig; ++j) {
        eigenvalues[j] = eigenvalues_asc[static_cast<Eigen::Index>(n_eig - 1 - j)];
        eigenvectors.col(static_cast<Eigen::Index>(j)) =
            eigenvectors_asc.col(static_cast<Eigen::Index>(n_eig - 1 - j));
    }

    // Number of factors.
    std::size_t num_factors = 0;
    if (method == "effective_rank") {
        num_factors = calculate_effective_rank(eigenvalues);
    } else if (method == "minimize") {
        num_factors = minimize_zscore(eigenvalues);
    } else {
        throw std::runtime_error("Unknown method: " + method);
    }

    // Factor loadings: the first k eigenvector columns.
    const MatrixXd factor_loadings =
        eigenvectors.leftCols(static_cast<Eigen::Index>(num_factors));

    // Specific risk and factor covariance (diagonal of top eigenvalues).
    const std::vector<double> specific_risk =
        calculate_specific_risk(rets, factor_loadings);
    MatrixXd factor_cov = MatrixXd::Zero(static_cast<Eigen::Index>(num_factors),
                                         static_cast<Eigen::Index>(num_factors));
    for (std::size_t i = 0; i < num_factors; ++i)
        factor_cov(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(i)) =
            eigenvalues[i];

    StatisticalRiskModel model;
    model.num_factors = num_factors;
    model.factor_loadings = from_eigen(factor_loadings);
    model.factor_covariance = from_eigen(factor_cov);
    model.specific_risk = specific_risk;
    model.security_ids = std::move(security_ids);

    if (calc_inverse) {
        const MatrixXd cov_full =
            reconstruct_covariance(factor_loadings, factor_cov, specific_risk);
        model.covariance_matrix = from_eigen(cov_full);
        model.inverse_covariance = from_eigen(invert_matrix(cov_full));
    }
    return model;
}

StatisticalRiskModel fit_statistical_from_covariance(
    const Matrix& covariance, std::vector<std::string> security_ids,
    const std::string& method, bool calc_inverse) {
    const MatrixXd cov_in = to_eigen(covariance);
    if (cov_in.rows() != cov_in.cols())
        throw std::runtime_error("Covariance matrix must be square");
    if (static_cast<std::size_t>(cov_in.rows()) != security_ids.size())
        throw std::runtime_error("security_ids must match covariance size");
    // Pairwise estimates are symmetric by construction; symmetrize anyway
    // so a caller's rounding cannot break the symmetric solver.
    const MatrixXd cov = 0.5 * (cov_in + cov_in.transpose());

    const Eigen::SelfAdjointEigenSolver<MatrixXd> solver(cov);
    const VectorXd eigenvalues_asc = solver.eigenvalues();
    const MatrixXd eigenvectors_asc = solver.eigenvectors();

    const std::size_t n_eig = static_cast<std::size_t>(eigenvalues_asc.size());
    std::vector<double> eigenvalues(n_eig);
    MatrixXd eigenvectors(cov.rows(), cov.cols());
    for (std::size_t j = 0; j < n_eig; ++j) {
        // A pairwise covariance need not be PSD: clamp at zero.
        eigenvalues[j] = std::max(
            0.0, eigenvalues_asc[static_cast<Eigen::Index>(n_eig - 1 - j)]);
        eigenvectors.col(static_cast<Eigen::Index>(j)) =
            eigenvectors_asc.col(static_cast<Eigen::Index>(n_eig - 1 - j));
    }

    std::size_t num_factors = 0;
    if (method == "effective_rank") {
        num_factors = calculate_effective_rank(eigenvalues);
    } else if (method == "minimize") {
        num_factors = minimize_zscore(eigenvalues);
    } else {
        throw std::runtime_error("Unknown method: " + method);
    }

    const MatrixXd factor_loadings =
        eigenvectors.leftCols(static_cast<Eigen::Index>(num_factors));
    MatrixXd factor_cov = MatrixXd::Zero(static_cast<Eigen::Index>(num_factors),
                                         static_cast<Eigen::Index>(num_factors));
    for (std::size_t i = 0; i < num_factors; ++i)
        factor_cov(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(i)) =
            eigenvalues[i];

    // Specific risk from the diagonal: the variance the factors do not
    // explain. Equals fit_statistical's time-domain residual std when
    // the covariance is a returns sample covariance.
    std::vector<double> specific_risk(n_eig, 0.0);
    for (std::size_t i = 0; i < n_eig; ++i) {
        double explained = 0.0;
        for (std::size_t k = 0; k < num_factors; ++k) {
            const double l = factor_loadings(static_cast<Eigen::Index>(i),
                                             static_cast<Eigen::Index>(k));
            explained += eigenvalues[k] * l * l;
        }
        const double var =
            cov(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(i)) -
            explained;
        specific_risk[i] = std::sqrt(std::max(var, 0.0));
    }

    StatisticalRiskModel model;
    model.num_factors = num_factors;
    model.factor_loadings = from_eigen(factor_loadings);
    model.factor_covariance = from_eigen(factor_cov);
    model.specific_risk = specific_risk;
    model.security_ids = std::move(security_ids);

    if (calc_inverse) {
        const MatrixXd cov_full =
            reconstruct_covariance(factor_loadings, factor_cov, specific_risk);
        model.covariance_matrix = from_eigen(cov_full);
        model.inverse_covariance = from_eigen(invert_matrix(cov_full));
    }
    return model;
}

FundamentalRiskModel fit_fundamental(const Matrix& returns,
                                     const Matrix& exposures,
                                     std::vector<std::string> security_ids,
                                     std::vector<std::string> factor_names,
                                     bool /*use_parkinson*/,
                                     bool calc_inverse) {
    // Cross-sectional regression at each time period:
    //   r_i,t = sum_k (f_k,t * X_i,k) + eps_i,t
    // solved as f_t = (X'X)^-1 X' r_t via an SVD pseudo-inverse, as the
    // Rust does with ndarray-linalg's LeastSquaresSvd on X'X.
    const MatrixXd rets = to_eigen(returns);
    const MatrixXd X = to_eigen(exposures);
    const std::size_t n_periods = static_cast<std::size_t>(rets.rows());
    const std::size_t n_securities = static_cast<std::size_t>(rets.cols());
    const std::size_t n_factors = static_cast<std::size_t>(X.cols());

    if (static_cast<std::size_t>(X.rows()) != n_securities) {
        throw std::runtime_error("Exposures rows (" +
                                 std::to_string(X.rows()) +
                                 ") must match securities (" +
                                 std::to_string(n_securities) + ")");
    }

    const MatrixXd xtx = X.transpose() * X;
    const Eigen::JacobiSVD<MatrixXd> svd(xtx, Eigen::ComputeFullU |
                                                  Eigen::ComputeFullV);

    MatrixXd factor_returns(static_cast<Eigen::Index>(n_periods),
                            static_cast<Eigen::Index>(n_factors));
    MatrixXd residuals(static_cast<Eigen::Index>(n_periods),
                       static_cast<Eigen::Index>(n_securities));
    for (std::size_t t = 0; t < n_periods; ++t) {
        const Eigen::Index ti = static_cast<Eigen::Index>(t);
        const VectorXd period_returns = rets.row(ti).transpose();
        const VectorXd factor_ret = svd.solve(X.transpose() * period_returns);
        factor_returns.row(ti) = factor_ret.transpose();
        residuals.row(ti) = (period_returns - X * factor_ret).transpose();
    }

    // Factor covariance from the factor-return time series.
    const Matrix factor_cov =
        calculate_covariance_matrix(from_eigen(factor_returns));

    // Specific risk: per-security residual std (raw squares, T - 1).
    std::vector<double> specific_risk(n_securities, 0.0);
    const double denom = static_cast<double>(n_periods - 1);
    for (std::size_t i = 0; i < n_securities; ++i) {
        const double ss =
            residuals.col(static_cast<Eigen::Index>(i)).array().square().sum();
        specific_risk[i] = std::sqrt(ss / denom);
    }

    FundamentalRiskModel model;
    model.factor_names = std::move(factor_names);
    model.factor_exposures = exposures;
    model.factor_covariance = factor_cov;
    model.specific_risk = specific_risk;
    model.security_ids = std::move(security_ids);

    if (calc_inverse) {
        const MatrixXd cov_full =
            reconstruct_covariance(X, to_eigen(factor_cov), specific_risk);
        model.covariance_matrix = from_eigen(cov_full);
        model.inverse_covariance = from_eigen(invert_matrix(cov_full));
    }
    return model;
}

FundamentalTvResult fit_fundamental_tv(
    const Matrix& returns, const std::vector<Matrix>& exposures_by_period,
    std::vector<std::string> security_ids,
    std::vector<std::string> factor_names, bool calc_inverse) {
    const std::size_t n_periods = returns.size();
    const std::size_t n_securities = n_periods > 0 ? returns[0].size() : 0;
    if (exposures_by_period.size() != n_periods)
        throw std::runtime_error(
            "fit_fundamental_tv: exposures_by_period must have one matrix "
            "per return period");
    if (n_periods < 2)
        throw std::runtime_error("fit_fundamental_tv: need at least 2 periods");
    const std::size_t n_factors = factor_names.size();

    const MatrixXd rets = to_eigen(returns);
    MatrixXd factor_returns(static_cast<Eigen::Index>(n_periods),
                            static_cast<Eigen::Index>(n_factors));
    MatrixXd residuals(static_cast<Eigen::Index>(n_periods),
                       static_cast<Eigen::Index>(n_securities));

    // Consecutive periods usually share one monthly cross-section;
    // cache the SVD of X'X and reuse it while the matrix is unchanged.
    MatrixXd cached_xtx;
    Eigen::JacobiSVD<MatrixXd> cached_svd;
    bool have_cache = false;

    for (std::size_t t = 0; t < n_periods; ++t) {
        const MatrixXd X = to_eigen(exposures_by_period[t]);
        if (static_cast<std::size_t>(X.rows()) != n_securities ||
            static_cast<std::size_t>(X.cols()) != n_factors)
            throw std::runtime_error(
                "fit_fundamental_tv: exposures shape mismatch at period " +
                std::to_string(t));
        const MatrixXd xtx = X.transpose() * X;
        if (!have_cache || xtx.rows() != cached_xtx.rows() ||
            (xtx - cached_xtx).norm() > 0.0) {
            cached_xtx = xtx;
            cached_svd.compute(cached_xtx,
                               Eigen::ComputeFullU | Eigen::ComputeFullV);
            have_cache = true;
        }
        const Eigen::Index ti = static_cast<Eigen::Index>(t);
        const VectorXd period_returns = rets.row(ti).transpose();
        const VectorXd factor_ret =
            cached_svd.solve(X.transpose() * period_returns);
        factor_returns.row(ti) = factor_ret.transpose();
        residuals.row(ti) = (period_returns - X * factor_ret).transpose();
    }

    const Matrix factor_ret_mat = from_eigen(factor_returns);
    const Matrix factor_cov = calculate_covariance_matrix(factor_ret_mat);

    std::vector<double> specific_risk(n_securities, 0.0);
    const double denom = static_cast<double>(n_periods - 1);
    for (std::size_t i = 0; i < n_securities; ++i) {
        const double ss =
            residuals.col(static_cast<Eigen::Index>(i)).array().square().sum();
        specific_risk[i] = std::sqrt(ss / denom);
    }

    FundamentalTvResult result;
    result.factor_returns = factor_ret_mat;
    FundamentalRiskModel& model = result.model;
    model.factor_names = factor_names;
    model.factor_exposures = exposures_by_period.back();
    model.factor_covariance = factor_cov;
    model.specific_risk = specific_risk;
    model.security_ids = security_ids;

    if (calc_inverse) {
        const MatrixXd cov_full = reconstruct_covariance(
            to_eigen(exposures_by_period.back()), to_eigen(factor_cov),
            specific_risk);
        model.covariance_matrix = from_eigen(cov_full);
        model.inverse_covariance = from_eigen(invert_matrix(cov_full));
    }
    return result;
}
