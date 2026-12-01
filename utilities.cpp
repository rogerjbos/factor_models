// ============================================================================
//  utilities.cpp — see utilities.h. Mirrors the Rust src/utilities.rs.
// ============================================================================

#include "utilities.h"

#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace {

std::string trim(const std::string& s) {
    const std::size_t b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return "";
    const std::size_t e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}

// Split one CSV line into fields, honoring double-quoted fields
// (a doubled "" inside quotes is an escaped quote).
std::vector<std::string> split_csv_line(const std::string& line) {
    std::vector<std::string> fields;
    std::string cur;
    bool in_quotes = false;
    for (std::size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        if (in_quotes) {
            if (c == '"') {
                if (i + 1 < line.size() && line[i + 1] == '"') {
                    cur += '"';
                    ++i;
                } else {
                    in_quotes = false;
                }
            } else {
                cur += c;
            }
        } else if (c == '"') {
            in_quotes = true;
        } else if (c == ',') {
            fields.push_back(cur);
            cur.clear();
        } else {
            cur += c;
        }
    }
    fields.push_back(cur);
    return fields;
}

double parse_double(const std::string& s, const std::string& what) {
    const std::string t = trim(s);
    if (t.empty()) throw std::runtime_error("Empty value for " + what);
    std::size_t used = 0;
    const double v = std::stod(t, &used);
    if (used != t.size())
        throw std::runtime_error("Could not parse '" + t + "' as a number for " + what);
    return v;
}

// Non-throwing parse: true and `out` set when the whole field is a
// number.
bool try_parse_double(const std::string& s, double& out) {
    const std::string t = trim(s);
    if (t.empty()) return false;
    try {
        std::size_t used = 0;
        out = std::stod(t, &used);
        return used == t.size();
    } catch (const std::exception&) {
        return false;
    }
}

}  // namespace

int CsvTable::column_index(const std::string& name) const {
    for (std::size_t i = 0; i < header.size(); ++i)
        if (header[i] == name) return static_cast<int>(i);
    return -1;
}

CsvTable read_csv(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Failed to open CSV file: " + path);

    CsvTable table;
    std::string line;
    bool first = true;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (trim(line).empty()) continue;
        std::vector<std::string> fields = split_csv_line(line);
        if (first) {
            for (auto& f : fields) f = trim(f);
            table.header = fields;
            first = false;
        } else {
            if (fields.size() != table.header.size())
                throw std::runtime_error("CSV row has " +
                                         std::to_string(fields.size()) +
                                         " fields, expected " +
                                         std::to_string(table.header.size()) +
                                         ": " + path);
            table.rows.push_back(fields);
        }
    }
    if (first) throw std::runtime_error("CSV file is empty: " + path);
    return table;
}

void write_csv(const std::string& path, const CsvTable& table) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Failed to create CSV file: " + path);
    auto write_row = [&out](const std::vector<std::string>& row) {
        for (std::size_t i = 0; i < row.size(); ++i) {
            if (i) out << ',';
            out << row[i];
        }
        out << '\n';
    };
    write_row(table.header);
    for (const auto& row : table.rows) write_row(row);
}

ReturnsData load_returns_csv(const std::string& path) {
    const CsvTable table = read_csv(path);
    const int d = table.column_index("date");
    const int s = table.column_index("security_id");
    const int r = table.column_index("return");
    if (d < 0) throw std::runtime_error("Missing required column: date");
    if (s < 0) throw std::runtime_error("Missing required column: security_id");
    if (r < 0) throw std::runtime_error("Missing required column: return");

    ReturnsData data;
    for (const auto& row : table.rows) {
        data.dates.push_back(trim(row[d]));
        data.security_ids.push_back(trim(row[s]));
        data.values.push_back(parse_double(row[r], "return"));
    }
    return data;
}

CsvTable load_exposures_csv(const std::string& path) {
    CsvTable table = read_csv(path);
    if (table.column_index("date") < 0 || table.column_index("security_id") < 0)
        throw std::runtime_error(
            "Exposures CSV must have 'date' and 'security_id' columns");
    return table;
}

std::map<std::string, double> load_weights_csv(const std::string& path) {
    const CsvTable table = read_csv(path);
    const int s = table.column_index("security_id");
    const int w = table.column_index("weight");
    if (s < 0 || w < 0)
        throw std::runtime_error(
            "Weights CSV must have 'security_id' and 'weight' columns");

    std::map<std::string, double> weights;
    for (const auto& row : table.rows)
        weights[trim(row[s])] = parse_double(row[w], "weight");

    double total = 0.0;
    for (const auto& [id, weight] : weights) total += weight;
    if (std::abs(total - 1.0) > 0.01)
        std::cerr << "Warning: Portfolio weights sum to " << total
                  << ", not 1.0. Consider normalizing.\n";
    return weights;
}

void normalize_weights(std::map<std::string, double>& weights) {
    double total = 0.0;
    for (const auto& [id, weight] : weights) total += weight;
    if (total > 0.0)
        for (auto& [id, weight] : weights) weight /= total;
}

std::pair<Matrix, std::vector<std::string>> returns_matrix_from_long(
    const ReturnsData& data) {
    // Securities in first-appearance order.
    std::vector<std::string> securities;
    std::map<std::string, std::size_t> index_of;
    for (const auto& id : data.security_ids) {
        if (index_of.emplace(id, securities.size()).second)
            securities.push_back(id);
    }

    const std::size_t n = securities.size();
    const std::size_t t = n > 0 ? data.size() / n : 0;

    Matrix matrix(t, std::vector<double>(n, 0.0));
    std::vector<std::size_t> next_row(n, 0);
    for (std::size_t i = 0; i < data.size(); ++i) {
        const std::size_t col = index_of[data.security_ids[i]];
        std::size_t& row = next_row[col];
        if (row < t) matrix[row][col] = data.values[i];
        ++row;
    }
    return {matrix, securities};
}

Matrix exposures_matrix_from_table(const CsvTable& table,
                                   const std::vector<std::string>& security_ids,
                                   const std::vector<std::string>& factor_names) {
    const int s = table.column_index("security_id");
    if (s < 0)
        throw std::runtime_error(
            "Exposures CSV must have 'date' and 'security_id' columns");

    std::vector<int> cols;
    for (const auto& name : factor_names) cols.push_back(table.column_index(name));

    Matrix out(security_ids.size(),
               std::vector<double>(factor_names.size(), 0.0));
    for (std::size_t i = 0; i < security_ids.size(); ++i) {
        // First row in file order for this security whose factor values
        // all parse; a row with a missing value is skipped, as in the
        // Rust test's construction.
        for (const auto& row : table.rows) {
            if (trim(row[s]) != security_ids[i]) continue;
            std::vector<double> values(factor_names.size(), 0.0);
            bool all = true;
            for (std::size_t k = 0; k < factor_names.size(); ++k) {
                if (cols[k] < 0 ||
                    !try_parse_double(row[cols[k]], values[k])) {
                    all = false;
                    break;
                }
            }
            if (all) {
                out[i] = values;
                break;
            }
        }
    }
    return out;
}

Matrix calculate_covariance_matrix(const Matrix& returns) {
    const std::size_t t = returns.size();
    const std::size_t n = t > 0 ? returns[0].size() : 0;
    if (t < 2)
        throw std::invalid_argument("Need at least 2 periods to compute covariance, got " +
                                    std::to_string(t) + " period(s)");
    if (n == 0)
        throw std::invalid_argument("Returns matrix has no securities (0 columns)");

    // Mean-center each column.
    std::vector<double> means(n, 0.0);
    for (std::size_t i = 0; i < t; ++i)
        for (std::size_t j = 0; j < n; ++j) means[j] += returns[i][j];
    for (std::size_t j = 0; j < n; ++j) means[j] /= static_cast<double>(t);

    Matrix centered = returns;
    for (std::size_t i = 0; i < t; ++i)
        for (std::size_t j = 0; j < n; ++j) centered[i][j] -= means[j];

    const double denom = static_cast<double>(t - 1);
    Matrix cov(n, std::vector<double>(n, 0.0));
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i; j < n; ++j) {
            double c = 0.0;
            for (std::size_t k = 0; k < t; ++k) c += centered[k][i] * centered[k][j];
            cov[i][j] = c / denom;
            cov[j][i] = cov[i][j];
        }
    }
    return cov;
}

Matrix calculate_correlation_matrix(const Matrix& returns) {
    const std::size_t t = returns.size();
    const std::size_t n = t > 0 ? returns[0].size() : 0;
    if (t < 2)
        throw std::invalid_argument("Need at least 2 periods to compute correlation, got " +
                                    std::to_string(t) + " period(s)");
    if (n == 0)
        throw std::invalid_argument("Returns matrix has no securities (0 columns)");

    // Mean-center each column.
    std::vector<double> means(n, 0.0);
    for (std::size_t i = 0; i < t; ++i)
        for (std::size_t j = 0; j < n; ++j) means[j] += returns[i][j];
    for (std::size_t j = 0; j < n; ++j) means[j] /= static_cast<double>(t);

    Matrix centered = returns;
    for (std::size_t i = 0; i < t; ++i)
        for (std::size_t j = 0; j < n; ++j) centered[i][j] -= means[j];

    const double denom = static_cast<double>(t - 1);
    std::vector<double> stds(n, 0.0);
    for (std::size_t j = 0; j < n; ++j) {
        double ss = 0.0;
        for (std::size_t i = 0; i < t; ++i) ss += centered[i][j] * centered[i][j];
        stds[j] = std::sqrt(ss / denom);
    }

    Matrix corr(n, std::vector<double>(n, 0.0));
    for (std::size_t i = 0; i < n; ++i) {
        corr[i][i] = 1.0;
        for (std::size_t j = i + 1; j < n; ++j) {
            double cov = 0.0;
            for (std::size_t k = 0; k < t; ++k) cov += centered[k][i] * centered[k][j];
            cov /= denom;
            const double scale = stds[i] * stds[j];
            const double rho = scale > 0.0 ? cov / scale : 0.0;
            corr[i][j] = rho;
            corr[j][i] = rho;
        }
    }
    return corr;
}
