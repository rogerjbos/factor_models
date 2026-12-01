// ============================================================================
//  correlation_main.cpp — the `correlation` binary, mirroring the Rust
//  src/bin/correlation.rs: correlation matrix for a mix of stocks and
//  crypto from the equity ClickHouse database, with an optional Equal
//  Risk Contribution portfolio, CSV output, and JSON output.
//
//  Examples:
//    ./correlation --stocks AAPL,MSFT,NVDA --crypto btc,eth \
//        --start 2024-01-01 --end 2024-12-31
//    ./correlation --stocks AAPL,MSFT --start 2024-01-01 \
//        --end 2024-12-31 --output corr.csv
//
//  The ClickHouse password is read from the PG environment variable.
// ============================================================================

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

#include <unistd.h>

#include "clickhouse_fetch.h"
#include "correlation.h"

namespace {

struct Args {
    std::vector<std::string> stocks;
    std::vector<std::string> crypto;
    std::optional<std::string> start;
    std::optional<std::string> end;
    std::string server = "ace";
    bool erc = false;
    std::optional<std::string> output;
    std::optional<std::string> output_json;  // "-" means stdout
    int verbose = 0;
};

[[noreturn]] void usage_error(const std::string& msg) {
    std::cerr << "error: " << msg << "\n"
              << "usage: correlation --stocks AAPL,MSFT [--crypto btc,eth] [options]\n"
              << "      --start YYYY-MM-DD   start date [default: 1 year before end]\n"
              << "      --end YYYY-MM-DD     end date [default: today]\n"
              << "      --server ace|mini    ClickHouse server (default ace)\n"
              << "      --erc                also compute the ERC portfolio\n"
              << "  -o, --output FILE        write the matrix as CSV\n"
              << "      --output-json [FILE] write JSON (bare flag = stdout)\n"
              << "  -v                       verbose (repeatable)\n";
    std::exit(2);
}

void split_into(const std::string& csv, std::vector<std::string>& out) {
    std::size_t pos = 0;
    while (pos <= csv.size()) {
        const std::size_t comma = csv.find(',', pos);
        const std::string item =
            csv.substr(pos, comma == std::string::npos ? comma : comma - pos);
        if (!item.empty()) out.push_back(item);
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
}

Args parse_args(int argc, char** argv) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) usage_error("missing value for " + flag);
            return argv[++i];
        };
        if (a == "--stocks") split_into(value(a), args.stocks);
        else if (a == "--crypto") split_into(value(a), args.crypto);
        else if (a == "--start") args.start = value(a);
        else if (a == "--end") args.end = value(a);
        else if (a == "--server") args.server = value(a);
        else if (a == "--erc") args.erc = true;
        else if (a == "--output" || a == "-o") args.output = value(a);
        else if (a == "--output-json") {
            // Optional value: take the next token unless it looks like
            // another flag (clap's num_args 0..=1 with missing = "-").
            if (i + 1 < argc && argv[i + 1][0] != '-') args.output_json = argv[++i];
            else args.output_json = "-";
        } else if (a == "--verbose") {
            ++args.verbose;
        } else if (a.size() >= 2 && a[0] == '-' && a[1] == 'v' &&
                   a.find_first_not_of('v', 1) == std::string::npos) {
            args.verbose += static_cast<int>(a.size()) - 1;  // -v, -vv, ...
        } else if (a == "--help" || a == "-h") {
            usage_error("correlation: correlation matrix for stocks and crypto");
        } else {
            usage_error("unknown argument: " + a);
        }
    }
    return args;
}

// ---- dates -----------------------------------------------------------------

struct Date {
    int y, m, d;
    bool operator<(const Date& o) const {
        if (y != o.y) return y < o.y;
        if (m != o.m) return m < o.m;
        return d < o.d;
    }
    bool operator>=(const Date& o) const { return !(*this < o); }
};

bool is_leap(int y) { return (y % 4 == 0 && y % 100 != 0) || y % 400 == 0; }

int days_in_month(int y, int m) {
    static const int kDays[] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    return kDays[m - 1] + (m == 2 && is_leap(y) ? 1 : 0);
}

std::optional<Date> parse_date(const std::string& s) {
    int y = 0, m = 0, d = 0;
    char extra = 0;
    if (std::sscanf(s.c_str(), "%d-%d-%d%c", &y, &m, &d, &extra) != 3)
        return std::nullopt;
    if (m < 1 || m > 12 || d < 1 || d > days_in_month(y, m)) return std::nullopt;
    return Date{y, m, d};
}

std::string format_date(const Date& dt) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d", dt.y, dt.m, dt.d);
    return buf;
}

Date today_local() {
    const std::time_t now = std::time(nullptr);
    std::tm tm{};
    localtime_r(&now, &tm);
    return Date{tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday};
}

// Subtract whole months, clamping the day to the target month's last
// day (chrono's checked_sub_months semantics).
Date sub_months(Date dt, int months) {
    int total = dt.y * 12 + (dt.m - 1) - months;
    dt.y = total / 12;
    dt.m = total % 12 + 1;
    dt.d = std::min(dt.d, days_in_month(dt.y, dt.m));
    return dt;
}

// Resolve the (start, end) window, defaulting to a trailing 1-year
// window ending today. Mirrors the Rust resolve_dates().
std::pair<std::string, std::string> resolve_dates(
    const std::optional<std::string>& start,
    const std::optional<std::string>& end) {
    Date end_date{};
    if (end) {
        const auto parsed = parse_date(*end);
        if (!parsed)
            throw std::runtime_error("Invalid --end date '" + *end +
                                     "', expected YYYY-MM-DD");
        end_date = *parsed;
    } else {
        end_date = today_local();
    }

    Date start_date{};
    if (start) {
        const auto parsed = parse_date(*start);
        if (!parsed)
            throw std::runtime_error("Invalid --start date '" + *start +
                                     "', expected YYYY-MM-DD");
        start_date = *parsed;
    } else {
        start_date = sub_months(end_date, 12);
    }

    if (start_date >= end_date)
        throw std::runtime_error("Start date (" + format_date(start_date) +
                                 ") must be before end date (" +
                                 format_date(end_date) + ")");
    return {format_date(start_date), format_date(end_date)};
}

// ---- output ----------------------------------------------------------------

std::string fmt_fixed(double v, int prec) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", prec, v);
    return buf;
}

// Shortest round-trip double formatting, serde_json style (which
// prints a trailing .0 for integral values).
std::string fmt_json_double(double v) {
    if (!std::isfinite(v)) return "null";
    char buf[40];
    const auto res = std::to_chars(buf, buf + sizeof(buf), v);
    std::string s(buf, res.ptr);
    if (s.find_first_of(".eE") == std::string::npos) s += ".0";
    return s;
}

void print_matrix(const CorrelationResult& result) {
    const auto& symbols = result.symbols;
    std::size_t w = 7;
    for (const auto& s : symbols) w = std::max(w, s.size());

    std::printf("\nCorrelation matrix — %zu symbol(s) over %zu common date(s):\n\n",
                symbols.size(), result.num_observations);
    std::printf("%*s ", static_cast<int>(w), "");
    for (const auto& s : symbols) std::printf("%*s ", static_cast<int>(w), s.c_str());
    std::printf("\n");
    for (std::size_t i = 0; i < symbols.size(); ++i) {
        std::printf("%*s ", static_cast<int>(w), symbols[i].c_str());
        for (std::size_t j = 0; j < symbols.size(); ++j)
            std::printf("%*.*f ", static_cast<int>(w), 4, result.matrix[i][j]);
        std::printf("\n");
    }
}

void print_erc(const CorrelationResult& result, const ErcResult& erc) {
    std::printf("\nEqual Risk Contribution portfolio — portfolio risk = %.6f "
                "(converged in %zu iterations)\n\n",
                erc.risk, erc.iterations);

    std::vector<std::size_t> idx(result.symbols.size());
    for (std::size_t i = 0; i < idx.size(); ++i) idx[i] = i;
    std::sort(idx.begin(), idx.end(),
              [&](std::size_t a, std::size_t b) { return erc.weights[b] < erc.weights[a]; });

    std::size_t w = 8;
    for (const auto& s : result.symbols) w = std::max(w, s.size());
    std::printf("%*s %12s %12s %14s %12s\n", static_cast<int>(w), "symbol",
                "weight", "MCTR", "risk_contrib", "rel_contrib");
    for (std::size_t i : idx) {
        std::printf("%*s %12.6f %12.6f %14.8f %11.4f%%\n", static_cast<int>(w),
                    result.symbols[i].c_str(), erc.weights[i], erc.mctr[i],
                    erc.risk_contrib[i], erc.relative_contrib[i] * 100.0);
    }
}

void write_csv(const CorrelationResult& result, const std::string& path) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Failed to create " + path);
    out << "symbol";
    for (const auto& s : result.symbols) out << "," << s;
    out << "\n";
    for (std::size_t i = 0; i < result.symbols.size(); ++i) {
        out << result.symbols[i];
        for (std::size_t j = 0; j < result.symbols.size(); ++j)
            out << "," << fmt_fixed(result.matrix[i][j], 6);
        out << "\n";
    }
}

// Pretty JSON with 2-space indent and alphabetically sorted keys,
// matching serde_json's default Map ordering and to_writer_pretty.
std::string to_json(const CorrelationResult& result, const std::string& start,
                    const std::string& end, const ErcResult* erc) {
    auto indent = [](int level) { return std::string(level * 2, ' '); };
    auto num_array = [&](const std::vector<double>& vals, int level) {
        std::string s = "[\n";
        for (std::size_t i = 0; i < vals.size(); ++i) {
            s += indent(level + 1) + fmt_json_double(vals[i]);
            if (i + 1 < vals.size()) s += ",";
            s += "\n";
        }
        return s + indent(level) + "]";
    };
    auto str_array = [&](const std::vector<std::string>& vals, int level) {
        std::string s = "[\n";
        for (std::size_t i = 0; i < vals.size(); ++i) {
            s += indent(level + 1) + "\"" + vals[i] + "\"";
            if (i + 1 < vals.size()) s += ",";
            s += "\n";
        }
        return s + indent(level) + "]";
    };

    std::string s = "{\n";
    s += indent(1) + "\"end_date\": \"" + end + "\",\n";
    if (erc) {
        s += indent(1) + "\"erc\": {\n";
        s += indent(2) + "\"converged\": " + (erc->converged ? "true" : "false") + ",\n";
        s += indent(2) + "\"iterations\": " + std::to_string(erc->iterations) + ",\n";
        s += indent(2) + "\"mctr\": " + num_array(erc->mctr, 2) + ",\n";
        s += indent(2) + "\"relative_contrib\": " + num_array(erc->relative_contrib, 2) + ",\n";
        s += indent(2) + "\"risk\": " + fmt_json_double(erc->risk) + ",\n";
        s += indent(2) + "\"risk_contrib\": " + num_array(erc->risk_contrib, 2) + ",\n";
        s += indent(2) + "\"weights\": " + num_array(erc->weights, 2) + "\n";
        s += indent(1) + "},\n";
    }
    s += indent(1) + "\"matrix\": [\n";
    for (std::size_t i = 0; i < result.matrix.size(); ++i) {
        s += indent(2) + num_array(result.matrix[i], 2);
        if (i + 1 < result.matrix.size()) s += ",";
        s += "\n";
    }
    s += indent(1) + "],\n";
    s += indent(1) + "\"num_observations\": " +
         std::to_string(result.num_observations) + ",\n";
    s += indent(1) + "\"start_date\": \"" + start + "\",\n";
    s += indent(1) + "\"symbols\": " + str_array(result.symbols, 1) + "\n";
    s += "}";
    return s;
}

void write_json(const CorrelationResult& result, const std::string& start,
                const std::string& end, const ErcResult* erc,
                const std::string& path) {
    const std::string json = to_json(result, start, end, erc);
    if (path == "-") {
        std::cout << json << "\n";
    } else {
        std::ofstream out(path);
        if (!out) throw std::runtime_error("Failed to create " + path);
        out << json;
    }
}

}  // namespace

int main(int argc, char** argv) {
    const Args args = parse_args(argc, argv);
    try {
        if (args.stocks.empty() && args.crypto.empty())
            throw std::runtime_error(
                "Provide at least one symbol via --stocks and/or --crypto");

        std::string server_lower = args.server;
        std::transform(server_lower.begin(), server_lower.end(),
                       server_lower.begin(),
                       [](unsigned char c) { return std::tolower(c); });
        ChServer server;
        if (server_lower == "ace") server = ChServer::Ace;
        else if (server_lower == "mini") server = ChServer::Mini;
        else
            throw std::runtime_error("Unknown --server '" + server_lower +
                                     "' (expected 'ace' or 'mini')");

        const auto [start, end] = resolve_dates(args.start, args.end);
        if (args.verbose >= 1)
            std::cerr << "Date window: " << start << " to " << end << "\n";

        const CorrelationResult result =
            correlation_matrix(server, args.stocks, args.crypto, start, end);

        std::optional<ErcResult> erc;
        if (args.erc) {
            erc = equal_risk_contribution(result.covariance);
            if (!erc->converged)
                std::cerr << "Warning: ERC optimization did not fully converge "
                             "after "
                          << erc->iterations << " iterations\n";
        }

        // JSON goes to stdout when explicitly requested ("-") or when
        // stdout is piped/redirected and no JSON file was requested —
        // in that mode the pretty table is suppressed.
        const bool json_to_stdout =
            (args.output_json && *args.output_json == "-") ||
            (!args.output_json && !isatty(STDOUT_FILENO));

        if (json_to_stdout) {
            write_json(result, start, end, erc ? &*erc : nullptr, "-");
        } else {
            print_matrix(result);
            if (erc) print_erc(result, *erc);
        }

        if (args.output) {
            write_csv(result, *args.output);
            std::cerr << "Wrote correlation matrix to " << *args.output << "\n";
        }
        if (args.output_json && *args.output_json != "-") {
            write_json(result, start, end, erc ? &*erc : nullptr, *args.output_json);
            std::cerr << "Wrote correlation matrix JSON to " << *args.output_json
                      << "\n";
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
