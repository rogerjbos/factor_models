// ============================================================================
//  attribution.h — factor attribution and contribution analysis,
//  mirroring the Rust src/attribution.rs.
// ============================================================================

#pragma once

#include <map>
#include <string>
#include <vector>

#include "data_structures.h"

// Name of the intercept factor added to every cross-sectional
// regression. It absorbs the cross-sectional mean return, so the named
// factors explain deviations from the market move instead of leaving
// it in the residual.
inline const std::string MARKET_FACTOR = "market";

// Fit the factor attribution model using cross-sectional regression.
//
// For each date t, estimates factor returns f from
//   r_i,t = sum_k X_i,k,t * f_k,t + eps_i,t
// where X includes an intercept column (the "market" factor) followed
// by the caller-supplied exposures. Exposures should be lagged one
// period by the caller to avoid look-ahead. The factor order is
// deterministic: "market" first, then the exposure names of the FIRST
// record, sorted (std::map order). Throws std::runtime_error when no
// data is provided. `robust` is accepted for parity and ignored, as in
// the Rust.
AttributionResults fit_attribution(std::vector<SecurityData> returns,
                                   bool robust);

// Calculate portfolio factor contributions with Carino linking.
//
// Per period t, using the regression identity r_i = sum_k X_i,k f_k +
// eps_i: exposure B_k,t = sum_i w_i,t X_i,k,t, factor contribution
// C_k,t = B_k,t f_k,t, residual S_t = sum_i w_i,t eps_i,t, so the
// period contributions plus residual equal the period portfolio return
// exactly (over the securities covered by the regression). When
// benchmark weights are present for a period, active weights
// (w_p - w_b) are used and the decomposition explains the active
// return. Across periods the contributions are Carino-scaled so they
// sum exactly to the geometric total return.
//
// Throws std::runtime_error when the attribution has no factor
// returns or the portfolio weights do not match the period count.
ContributionResults fit_contribution(
    const AttributionResults& attribution,
    const std::vector<std::map<std::string, double>>& portfolio_weights,
    const std::vector<std::map<std::string, double>>& benchmark_weights);
