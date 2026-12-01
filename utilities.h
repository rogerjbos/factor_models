// ============================================================================
//  utilities.h — CSV I/O and matrix statistics, mirroring the Rust
//  src/utilities.rs.
//
//  The Rust version is built on polars DataFrames. The port replaces the
//  DataFrame with two small types: CsvTable (a generic header + string
//  rows) and ReturnsData (the parsed long-format returns file). The Rust
//  DataFrame-shaped helpers that are stubs there (balanced_panel, zscore,
//  data_cast — all no-ops) or unimplemented (rolling_correlation, the
//  DataFrame calculate_covariance) are not ported; see README.md.
// ============================================================================

#pragma once

#include <map>
#include <string>
#include <utility>
#include <vector>

#include "data_structures.h"

// A parsed CSV file: header names plus one string vector per data row.
struct CsvTable {
    std::vector<std::string> header;
    std::vector<std::vector<std::string>> rows;

    // Index of a column by name, or -1 when absent.
    int column_index(const std::string& name) const;
};

// Read a CSV file (header row required). Handles quoted fields.
// Throws std::runtime_error on I/O or shape errors.
CsvTable read_csv(const std::string& path);

// Write a CSV file (header + rows). Counterpart of the Rust
// save_dataframe_csv.
void write_csv(const std::string& path, const CsvTable& table);

// Long-format returns data: three parallel columns.
struct ReturnsData {
    std::vector<std::string> dates;
    std::vector<std::string> security_ids;
    std::vector<double> values;  // the "return" column
    std::size_t size() const { return values.size(); }
};

// Load returns data from a CSV file with date, security_id, return
// columns. Throws when a required column is missing.
ReturnsData load_returns_csv(const std::string& path);

// Load factor exposures from a CSV file; validates that date and
// security_id columns exist. (Parsed in full in stage 2.)
CsvTable load_exposures_csv(const std::string& path);

// Load portfolio or benchmark weights (security_id, weight) into a map.
// Warns on stderr when the weights do not sum to 1.0 (within 0.01).
std::map<std::string, double> load_weights_csv(const std::string& path);

// Normalize weights in place to sum to 1.0 (no-op when the sum is 0).
void normalize_weights(std::map<std::string, double>& weights);

// Convert long-format returns to a T x N matrix, mirroring the
// conversion in the Rust main.rs and tests: securities are ordered by
// first appearance, T = rows / N, and each security's column is filled
// with its returns in file order (a balanced panel is assumed).
// Returns {matrix, security_ids}.
std::pair<Matrix, std::vector<std::string>> returns_matrix_from_long(
    const ReturnsData& data);

// Build an N x K exposures matrix from a loaded exposures table: for
// each security (in the given order) the FIRST row in file order with
// that security_id supplies the named factor columns' values; a
// security or value not found contributes 0.0. Mirrors the construction
// in the Rust tests/fundamental_test.rs.
Matrix exposures_matrix_from_table(const CsvTable& table,
                                   const std::vector<std::string>& security_ids,
                                   const std::vector<std::string>& factor_names);

// Sample covariance matrix of a T x N returns matrix (T - 1 denominator;
// mirrors R's cov()). Throws std::invalid_argument with the Rust
// messages when T < 2 or N == 0.
Matrix calculate_covariance_matrix(const Matrix& returns);

// Pearson correlation matrix of a T x N returns matrix. Diagonal is
// exactly 1.0; columns with zero variance yield 0.0 off-diagonals.
Matrix calculate_correlation_matrix(const Matrix& returns);
