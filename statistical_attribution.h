// ============================================================================
//  statistical_attribution.h — bridge from the statistical (PCA) risk
//  model to the attribution machinery, for decomposing the portfolio
//  backtester's returns by principal-component factor.
//
//  The existing fit_attribution() estimates factor returns by
//  cross-sectional regression on caller-supplied exposures WITH a
//  "market" intercept. That does not fit a statistical model: the PCA
//  loadings are the exposures, they are constant over time, and PC1
//  already carries the market move, so an intercept would fight it.
//  This module instead builds an AttributionResults directly:
//
//    * exposures   = the model's factor loadings (N x K), every period
//    * factor returns per period = least-squares solve of r = L f over
//      that period's cross-section (no intercept; L's columns are
//      orthonormal over the estimation window, so this is the PCA
//      projection, generalized to a varying cross-section)
//    * residuals   = r - L f per security
//
//  Feeding the result to the existing fit_contribution() then gives the
//  exact per-period decomposition B_k f_k + residual and its Carino-
//  linked totals, reusing the tested contribution code unchanged.
// ============================================================================

#pragma once

#include <map>
#include <string>
#include <utility>
#include <vector>

#include "data_structures.h"

// Compound daily returns into per-ticker returns over (start, end]:
// the return ON `start` belongs to the previous interval and is
// excluded; the return on `end` is included. `daily` maps
// date -> ticker -> daily return. Tickers with no daily return in the
// window are omitted from the result.
std::map<std::string, double> compound_interval_returns(
    const std::map<std::string, std::map<std::string, double>>& daily,
    const std::string& start_exclusive, const std::string& end_inclusive);

// Compound daily returns into per-ticker returns for EVERY interval
// between consecutive boundaries: result[t] covers (boundaries[t],
// boundaries[t + 1]], so the result has boundaries.size() - 1 entries.
// One pass over the daily map — the per-interval helper above is for
// tests and small inputs.
std::vector<std::map<std::string, double>> compound_all_intervals(
    const std::map<std::string, std::map<std::string, double>>& daily,
    const std::vector<std::string>& boundaries);

// Pairwise-complete sample covariance of daily returns: each pair uses
// the dates both tickers traded (pair-specific means), because the
// ever-held tickers of a portfolio run do not form a balanced panel.
// A ticker needs at least `min_obs` daily returns to survive; a pair
// with fewer than `min_obs` common dates gets a 0 covariance (its
// variance still comes from its own series). Returns the covariance
// matrix and the surviving tickers, in the input order.
std::pair<Matrix, std::vector<std::string>> pairwise_covariance(
    const std::map<std::string, std::map<std::string, double>>& daily,
    const std::vector<std::string>& tickers, std::size_t min_obs);

// Build the AttributionResults for a statistical model over the given
// periods. `period_returns[t]` maps ticker -> period (compounded)
// return; `period_labels[t]` is the period's end date. Securities in a
// period's returns but absent from the model get a zero exposure row
// and keep their full return as residual, so the contribution identity
// still covers them; securities in the model but missing a period
// return simply do not enter that period's regression.
AttributionResults build_statistical_attribution(
    const StatisticalRiskModel& model,
    const std::vector<std::string>& period_labels,
    const std::vector<std::map<std::string, double>>& period_returns);

// Walk-forward variant: period t is attributed with models[t], a model
// estimated only on data before period t (the caller fits the trailing
// windows). The factor count is fixed at models[0].num_factors for
// every period so factor names (PC1..PCk) aggregate across periods; a
// later model with fewer factors contributes zero loadings for the
// missing columns, one with more is truncated. Callers should run
// align_statistical_model on consecutive models first so a PC keeps
// its identity (and sign) across re-estimations.
AttributionResults build_statistical_attribution_wf(
    const std::vector<StatisticalRiskModel>& models,
    const std::vector<std::string>& period_labels,
    const std::vector<std::map<std::string, double>>& period_returns);

// Align a re-estimated model to a reference model over their common
// securities: flip the sign of each loadings column whose dot product
// with the same-index reference column is negative (PC signs are
// arbitrary; flipping the column here flips the projected factor
// return with it, leaving contributions unchanged). Returns, per
// model column, the index of the reference column it matches best by
// |dot| — a result other than the identity flags a possible PC
// ordering swap, which the caller should surface rather than hide.
std::vector<int> align_statistical_model(const StatisticalRiskModel& reference,
                                         StatisticalRiskModel& model);
