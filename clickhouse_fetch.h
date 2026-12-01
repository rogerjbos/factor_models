// ============================================================================
//  clickhouse_fetch.h — the ClickHouse read path for the correlation
//  module, mirroring the fetch half of the Rust src/correlation.rs.
//  This is the only module whose implementation includes the
//  clickhouse-cpp headers.
//
//  Protocol note: the Rust client speaks HTTP on port 8123; this port
//  uses the clickhouse-cpp native protocol on port 9000 (the pattern
//  established by the backtester port). The SQL is identical, the
//  servers, user, database, and PG password convention are the same.
// ============================================================================

#pragma once

#include <map>
#include <string>
#include <vector>

#include "correlation.h"
#include "fundamental_factors.h"

// Connect to the `equity` database on the given server and verify
// connectivity with SELECT version(). The password comes from the PG
// environment variable. Throws std::runtime_error when PG is unset or
// the server cannot be reached.
std::vector<ReturnRow> query_stock_returns(
    ChServer server, const std::vector<std::string>& tickers,
    const std::string& start_date, const std::string& end_date);

// Query daily total returns for crypto base currencies (vs USD) from
// equity.crypto_returns. Symbols are matched case-insensitively.
std::vector<ReturnRow> query_crypto_returns(
    ChServer server, const std::vector<std::string>& base_currencies,
    const std::string& start_date, const std::string& end_date);

// Compute the correlation matrix for a mix of stocks and crypto over
// a date range: fetch both return sets from the server, align with
// listwise deletion, and compute correlation + covariance. Throws
// std::runtime_error when no symbols are provided.
CorrelationResult correlation_matrix(ChServer server,
                                     const std::vector<std::string>& stocks,
                                     const std::vector<std::string>& cryptos,
                                     const std::string& start_date,
                                     const std::string& end_date);

// permaTicker -> trading symbol, from equity.fundamentals_list
// (any(Ticker) per permaTicker, the mapping master_backtesting uses).
std::map<std::string, std::string> query_ticker_map(ChServer server);

// One monthly factor cross-section from equity.factors: `period` is
// the month-end date (ISO), rows carry trading symbols (permaTickers
// with no symbol mapping are dropped) and the raw columns named by
// fundamental_raw_columns().
struct FactorCrossSection {
    std::string period;
    std::vector<RawFactorRow> rows;
};

// All monthly cross-sections with period in [start_period, end_period]
// (ISO dates), ascending by period.
std::vector<FactorCrossSection> query_factor_cross_sections(
    ChServer server, const std::string& start_period,
    const std::string& end_period);

// The sub-batches a backtester universe name expands to (the Rust
// UniverseConfig definitions the C++ backtester also uses): LC ->
// {LC1, LC2}, SC -> {SC1..SC4}, MC -> {MC1, MC2}, Micro ->
// {Micro1..Micro6}, Stocks -> all fourteen equity batches. The
// batches are the old R job's RANDOM splits of each universe (Micro
// was split six ways), so a combined universe must take all of them
// (fixed 2026-11-30 at Roger's direction; before that Micro used
// only Micro1..4 and silently dropped a random third of the names).
// A name that is not combined expands to itself.
std::vector<std::string> expand_universe_batches(const std::string& universe);

// Member tickers of a backtester universe, from equity.univ
// (SELECT DISTINCT Ticker WHERE batch IN (expanded batches)).
// Current-snapshot membership: the table carries no dates.
std::vector<std::string> query_universe_tickers(
    ChServer server, const std::string& universe);

// Point-in-time investability stats from equity.usd: for each period
// (ISO date), per symbol, the last close on or before the period and
// the mean daily dollar volume (close * volume) over the trailing
// `adv_days` trading days ending at the period. Symbols with no bars
// in the window are absent from that period's map.
struct InvestStats {
    double last_close = 0.0;
    double adv = 0.0;  // mean daily dollar volume over the window
};
std::map<std::string, std::map<std::string, InvestStats>>
query_investability(ChServer server,
                    const std::vector<std::string>& symbols,
                    const std::vector<std::string>& periods,
                    int adv_days = 60);
