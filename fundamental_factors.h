// ============================================================================
//  fundamental_factors.h — turning the raw Sharadar factor cross-sections
//  (master_backtesting's monthly files, loaded into ClickHouse as
//  equity.factors) into standardized exposures for the fundamental risk
//  model and for fundamental attribution.
//
//  Why composites instead of the ~47 raw val_*/qua_* columns:
//    * many raw columns are near-duplicates (val_cashflow1..5ToPrice,
//      the EVA trio, ...), so X'X is near-singular and per-factor
//      returns are unstable;
//    * the raw set has no size / beta / industry dimension, so sector
//      moves would land in the residuals and inflate specific risk.
//  The v1 factor set is therefore:
//    * size            log(mcap), standardized
//    * beta            Predicted.Beta, standardized
//    * value           composite (see .cpp for the member list)
//    * quality         composite
//    * profitability   composite
//    * growth          composite
//    * sector:<name>   one 0/1 dummy per sector in the cross-section
//  Every raw column is winsorized cross-sectionally (1st/99th
//  percentile), then z-scored; missing / non-finite values are neutral
//  (0 after z-scoring). A composite is the mean of its members'
//  z-scores (over the members a security actually has), re-z-scored.
//  Continuous exposures are therefore cross-sectionally mean-0, which
//  keeps them identifiable alongside the full set of sector dummies in
//  the no-intercept fit_fundamental regression. For fit_attribution
//  (which adds a "market" intercept), build with
//  ExposureOptions::drop_first_sector = true so the dummies do not span
//  the intercept.
// ============================================================================

#pragma once

#include <map>
#include <string>
#include <vector>

#include "data_structures.h"

// One security's raw factor values for one cross-section. `values`
// holds the raw columns by ClickHouse column name (e.g. "val_EP_q");
// a missing key or a NaN/inf value means "not available".
struct RawFactorRow {
    std::string symbol;  // trading symbol (permaTicker already mapped)
    std::string sector;  // e.g. "Technology"; empty = unknown
    std::map<std::string, double> values;
};

struct ExposureOptions {
    // Drop the alphabetically-first sector dummy (needed when the
    // consumer adds its own intercept, as fit_attribution does).
    bool drop_first_sector = false;
};

// The raw ClickHouse columns the composites are built from, including
// "mcap" and "Predicted.Beta". The ClickHouse loader selects exactly
// these (plus period / ticker / sector).
const std::vector<std::string>& fundamental_raw_columns();

// The continuous factor names, in exposure order (sector dummies
// follow, named "sector:<sector>").
const std::vector<std::string>& fundamental_continuous_factors();

// Build the N x K standardized exposures matrix for one cross-section.
// Rows align to `rows`; *factor_names_out receives the K column names
// (continuous factors, then sector dummies sorted by sector name).
Matrix build_standardized_exposures(const std::vector<RawFactorRow>& rows,
                                    const ExposureOptions& options,
                                    std::vector<std::string>* factor_names_out);

// Capitalization weights from one cross-section's raw rows:
// symbol -> mcap / sum(mcap) over rows with a finite mcap > 0.
// Duplicate symbols keep the larger-mcap row. Used to build the
// cap-weighted universe benchmark.
std::map<std::string, double> cap_weights(
    const std::vector<RawFactorRow>& rows);
