// ============================================================================
//  clickhouse_fetch.cpp — see clickhouse_fetch.h. The SQL strings are
//  the Rust's, character for character (only the transport differs).
// ============================================================================

#include "clickhouse_fetch.h"

#include <clickhouse/client.h>
#include <clickhouse/columns/nullable.h>
#include <clickhouse/columns/numeric.h>
#include <clickhouse/columns/string.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <memory>
#include <stdexcept>

namespace {

// Read a string-ish column at `row`. The server can keep the
// LowCardinality wrapper around a toString() of a LowCardinality
// column, so As<ColumnString>() alone is not enough; these helpers
// accept the string flavours the queries can actually return (the
// same helpers as the backtester port's loader).
std::string column_string(const clickhouse::ColumnRef& col, std::size_t row,
                          const char* what) {
    if (auto s = col->As<clickhouse::ColumnString>())
        return std::string(s->At(row));
    if (auto lc = col->As<clickhouse::ColumnLowCardinality>())
        return std::string(lc->GetItem(row).get<std::string_view>());
    if (auto fs = col->As<clickhouse::ColumnFixedString>())
        return std::string(fs->At(row));
    if (auto n = col->As<clickhouse::ColumnNullable>()) {
        if (n->IsNull(row)) return "";
        return column_string(n->Nested(), row, what);
    }
    throw std::runtime_error(std::string("column ") + what +
                             " has unexpected type " + col->GetType().GetName());
}

// Read a float-ish column (Float64/Float32 or Nullable wrappers); a
// NULL maps to NaN, which the alignment step then skips as non-finite.
double column_float(const clickhouse::ColumnRef& col, std::size_t row,
                    const char* what) {
    if (auto f = col->As<clickhouse::ColumnFloat64>()) return f->At(row);
    if (auto f = col->As<clickhouse::ColumnFloat32>()) return f->At(row);
    if (auto n = col->As<clickhouse::ColumnNullable>()) {
        if (n->IsNull(row)) return std::numeric_limits<double>::quiet_NaN();
        return column_float(n->Nested(), row, what);
    }
    throw std::runtime_error(std::string("column ") + what +
                             " has unexpected type " + col->GetType().GetName());
}

// Client options for a server (PG env password, as in the Rust).
clickhouse::ClientOptions client_options(ChServer server) {
    const char* password = std::getenv("PG");
    if (!password) throw std::runtime_error("PG env variable must be set");

    clickhouse::ClientOptions opts;
    opts.SetHost(ch_server_host(server))
        .SetPort(9000)  // native protocol — the Rust client uses HTTP :8123
        .SetUser("roger")
        .SetPassword(password)
        .SetDefaultDatabase("equity");
    return opts;
}

std::string escape_sql_string(std::string s) {
    std::string out;
    for (char c : s) {
        if (c == '\'') out += "''";
        else out += c;
    }
    return out;
}

std::string quoted_list(const std::vector<std::string>& items, bool lowercase) {
    std::string out;
    for (std::size_t i = 0; i < items.size(); ++i) {
        std::string v = items[i];
        if (lowercase)
            std::transform(v.begin(), v.end(), v.begin(),
                           [](unsigned char c) { return std::tolower(c); });
        if (i) out += ",";
        out += "'" + escape_sql_string(v) + "'";
    }
    return out;
}

std::vector<ReturnRow> run_query(ChServer server, const std::string& query,
                                 const char* context) {
    // Connect and verify with SELECT version() first, mirroring the
    // Rust get_client(): connection failures surface there, with that
    // message, rather than mid-query.
    std::unique_ptr<clickhouse::Client> client;
    try {
        client = std::make_unique<clickhouse::Client>(client_options(server));
        client->Select("SELECT version()", [](const clickhouse::Block&) {});
    } catch (const std::exception& e) {
        throw std::runtime_error("Failed to connect to ClickHouse " +
                                 ch_server_name(server) + ": " + e.what());
    }

    std::vector<ReturnRow> rows;
    try {
        client->Select(query, [&rows](const clickhouse::Block& block) {
            for (std::size_t r = 0; r < block.GetRowCount(); ++r) {
                rows.push_back(ReturnRow{column_string(block[0], r, "symbol"),
                                         column_string(block[1], r, "date"),
                                         column_float(block[2], r, "ret")});
            }
        });
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string(context) + " failed: " + e.what());
    }
    return rows;
}

}  // namespace

std::vector<ReturnRow> query_stock_returns(ChServer server,
                                           const std::vector<std::string>& tickers,
                                           const std::string& start_date,
                                           const std::string& end_date) {
    if (tickers.empty()) return {};
    const std::string query =
        "SELECT symbol, toString(date) AS date, assumeNotNull(avg(trt1d)/100) AS ret "
        "FROM equity.stock_returns "
        "WHERE symbol IN (" + quoted_list(tickers, false) + ") AND date BETWEEN '" +
        start_date + "' AND '" + end_date + "' "
        "AND trt1d IS NOT NULL AND isFinite(trt1d) AND abs(trt1d) < 50 "
        "GROUP BY symbol, date "
        "ORDER BY symbol, date";
    return run_query(server, query, "query_stock_returns");
}

std::vector<ReturnRow> query_crypto_returns(
    ChServer server, const std::vector<std::string>& base_currencies,
    const std::string& start_date, const std::string& end_date) {
    if (base_currencies.empty()) return {};
    const std::string query =
        "SELECT baseCurrency AS symbol, toString(date) AS date, assumeNotNull(avg(trt1d)/100) AS ret "
        "FROM equity.crypto_returns "
        "WHERE quoteCurrency = 'usd' AND lower(baseCurrency) IN (" +
        quoted_list(base_currencies, true) + ") AND date BETWEEN '" + start_date +
        "' AND '" + end_date + "' "
        "AND trt1d IS NOT NULL AND isFinite(trt1d) AND abs(trt1d) < 50 "
        "GROUP BY baseCurrency, date "
        "ORDER BY baseCurrency, date";
    return run_query(server, query, "query_crypto_returns");
}

CorrelationResult correlation_matrix(ChServer server,
                                     const std::vector<std::string>& stocks,
                                     const std::vector<std::string>& cryptos,
                                     const std::string& start_date,
                                     const std::string& end_date) {
    if (stocks.empty() && cryptos.empty())
        throw std::runtime_error("Provide at least one stock or crypto symbol");

    std::vector<ReturnRow> rows =
        query_stock_returns(server, stocks, start_date, end_date);
    const std::vector<ReturnRow> crypto_rows =
        query_crypto_returns(server, cryptos, start_date, end_date);
    rows.insert(rows.end(), crypto_rows.begin(), crypto_rows.end());

    // Column order = stocks (as requested) then crypto.
    std::vector<std::string> symbol_order = stocks;
    symbol_order.insert(symbol_order.end(), cryptos.begin(), cryptos.end());
    return correlation_result_from_rows(rows, symbol_order);
}

std::map<std::string, std::string> query_ticker_map(ChServer server) {
    std::unique_ptr<clickhouse::Client> client;
    try {
        client = std::make_unique<clickhouse::Client>(client_options(server));
        client->Select("SELECT version()", [](const clickhouse::Block&) {});
    } catch (const std::exception& e) {
        throw std::runtime_error("Failed to connect to ClickHouse " +
                                 ch_server_name(server) + ": " + e.what());
    }
    std::map<std::string, std::string> out;
    try {
        client->Select(
            "SELECT permaTicker, any(Ticker) AS symbol "
            "FROM equity.fundamentals_list GROUP BY permaTicker",
            [&out](const clickhouse::Block& block) {
                for (std::size_t r = 0; r < block.GetRowCount(); ++r) {
                    const std::string perma =
                        column_string(block[0], r, "permaTicker");
                    const std::string sym =
                        column_string(block[1], r, "symbol");
                    if (!perma.empty() && !sym.empty()) out[perma] = sym;
                }
            });
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("query_ticker_map failed: ") +
                                 e.what());
    }
    return out;
}

std::vector<FactorCrossSection> query_factor_cross_sections(
    ChServer server, const std::string& start_period,
    const std::string& end_period) {
    const std::map<std::string, std::string> ticker_map =
        query_ticker_map(server);

    const std::vector<std::string>& cols = fundamental_raw_columns();
    std::string query =
        "SELECT toString(period) AS period, ticker, sector";
    for (const std::string& c : cols) query += ", `" + c + "`";
    query +=
        " FROM equity.factors WHERE period BETWEEN '" + start_period +
        "' AND '" + end_period + "' ORDER BY period, ticker";

    std::unique_ptr<clickhouse::Client> client;
    try {
        client = std::make_unique<clickhouse::Client>(client_options(server));
        client->Select("SELECT version()", [](const clickhouse::Block&) {});
    } catch (const std::exception& e) {
        throw std::runtime_error("Failed to connect to ClickHouse " +
                                 ch_server_name(server) + ": " + e.what());
    }

    std::vector<FactorCrossSection> out;
    try {
        client->Select(query, [&](const clickhouse::Block& block) {
            for (std::size_t r = 0; r < block.GetRowCount(); ++r) {
                const std::string period =
                    column_string(block[0], r, "period");
                const std::string perma =
                    column_string(block[1], r, "ticker");
                const auto it = ticker_map.find(perma);
                if (it == ticker_map.end()) continue;  // no trading symbol
                if (out.empty() || out.back().period != period)
                    out.push_back(FactorCrossSection{period, {}});
                RawFactorRow row;
                row.symbol = it->second;
                row.sector = column_string(block[2], r, "sector");
                for (std::size_t c = 0; c < cols.size(); ++c) {
                    const double v =
                        column_float(block[3 + c], r, cols[c].c_str());
                    if (std::isfinite(v)) row.values[cols[c]] = v;
                }
                out.back().rows.push_back(std::move(row));
            }
        });
    } catch (const std::exception& e) {
        throw std::runtime_error(
            std::string("query_factor_cross_sections failed: ") + e.what());
    }
    return out;
}

std::vector<std::string> expand_universe_batches(
    const std::string& universe) {
    static const std::map<std::string, std::vector<std::string>>
        kDefinitions = {
            {"SC", {"SC1", "SC2", "SC3", "SC4"}},
            {"MC", {"MC1", "MC2"}},
            {"LC", {"LC1", "LC2"}},
            {"Micro",
             {"Micro1", "Micro2", "Micro3", "Micro4", "Micro5", "Micro6"}},
            {"Stocks",
             {"SC1", "SC2", "SC3", "SC4", "MC1", "MC2", "LC1", "LC2",
              "Micro1", "Micro2", "Micro3", "Micro4", "Micro5", "Micro6"}},
            {"Crypto", {"Crypto"}},
        };
    const auto it = kDefinitions.find(universe);
    if (it != kDefinitions.end()) return it->second;
    return {universe};
}

std::vector<std::string> query_universe_tickers(
    ChServer server, const std::string& universe) {
    const std::vector<std::string> batches =
        expand_universe_batches(universe);
    const std::string query =
        "SELECT DISTINCT Ticker FROM equity.univ WHERE batch IN (" +
        quoted_list(batches, false) + ")";
    std::unique_ptr<clickhouse::Client> client;
    try {
        client = std::make_unique<clickhouse::Client>(client_options(server));
        client->Select("SELECT version()", [](const clickhouse::Block&) {});
    } catch (const std::exception& e) {
        throw std::runtime_error("Failed to connect to ClickHouse " +
                                 ch_server_name(server) + ": " + e.what());
    }
    std::vector<std::string> out;
    try {
        client->Select(query, [&out](const clickhouse::Block& block) {
            for (std::size_t r = 0; r < block.GetRowCount(); ++r)
                out.push_back(column_string(block[0], r, "Ticker"));
        });
    } catch (const std::exception& e) {
        throw std::runtime_error(
            std::string("query_universe_tickers failed: ") + e.what());
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

std::map<std::string, std::map<std::string, InvestStats>>
query_investability(ChServer server,
                    const std::vector<std::string>& symbols,
                    const std::vector<std::string>& periods, int adv_days) {
    std::map<std::string, std::map<std::string, InvestStats>> out;
    if (symbols.empty() || periods.empty()) return out;
    std::unique_ptr<clickhouse::Client> client;
    try {
        client = std::make_unique<clickhouse::Client>(client_options(server));
        client->Select("SELECT version()", [](const clickhouse::Block&) {});
    } catch (const std::exception& e) {
        throw std::runtime_error("Failed to connect to ClickHouse " +
                                 ch_server_name(server) + ": " + e.what());
    }
    const std::string in_list = quoted_list(symbols, false);
    for (const std::string& period : periods) {
        // Trailing adv_days trading days ending at the period date:
        // calendar lookback is generous (adv_days * 3) and the
        // LIMIT n BY keeps only each symbol's most recent adv_days bars.
        const std::string query =
            "SELECT symbol, toString(argMax(close, date)) AS lc, "
            "toString(avg(close * volume)) AS adv FROM ("
            "SELECT symbol, date, close, volume FROM equity.usd FINAL "
            "WHERE symbol IN (" + in_list + ") AND date <= '" + period +
            "' AND date >= toDate('" + period + "') - INTERVAL " +
            std::to_string(adv_days * 3) +
            " DAY ORDER BY date DESC LIMIT " + std::to_string(adv_days) +
            " BY symbol) GROUP BY symbol";
        std::map<std::string, InvestStats> by_symbol;
        try {
            client->Select(query, [&by_symbol](const clickhouse::Block& block) {
                for (std::size_t r = 0; r < block.GetRowCount(); ++r) {
                    InvestStats st;
                    st.last_close =
                        std::stod(column_string(block[1], r, "last_close"));
                    st.adv = std::stod(column_string(block[2], r, "adv"));
                    by_symbol[column_string(block[0], r, "symbol")] = st;
                }
            });
        } catch (const std::exception& e) {
            throw std::runtime_error(
                std::string("query_investability failed: ") + e.what());
        }
        out[period] = std::move(by_symbol);
    }
    return out;
}
