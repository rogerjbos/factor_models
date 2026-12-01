# factor_models — C++ port of Roger's Rust factor_models repo
# (factor-based risk models and portfolio attribution).
#
# Stages 1-3: core types, utilities, statistical (PCA) and fundamental
# risk models, attribution, reporting, the risk_model driver, and the
# correlation binary (ClickHouse fetch, ERC / risk-budget portfolios).
#
# Build:
#   cmake -B build -S .
#   cmake --build build -j
# Run the tests:
#   ./build/factor_tests            (or: ctest --test-dir build)

cmake_minimum_required(VERSION 3.16)
project(factor_models CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Eigen (header-only linear algebra) via FetchContent. Only the headers
# are used: SOURCE_SUBDIR points at a folder with no CMakeLists.txt, so
# MakeAvailable fetches the sources but never runs Eigen's own CMake
# project (its 3.5.0 policy minimum is deprecated under CMake 4).
include(FetchContent)
FetchContent_Declare(eigen
    URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    SOURCE_SUBDIR cmake
)
FetchContent_MakeAvailable(eigen)
add_library(eigen_headers INTERFACE)
target_include_directories(eigen_headers SYSTEM INTERFACE ${eigen_SOURCE_DIR})

# clickhouse-cpp: native-protocol ClickHouse client (port 9000) for
# the correlation binary's return fetch — the same library, version,
# and no-TLS setting as the backtester port; the home servers are
# plain LAN connections.
set(WITH_OPENSSL OFF CACHE BOOL "clickhouse-cpp: no TLS for LAN servers" FORCE)
FetchContent_Declare(
  clickhouse-cpp
  GIT_REPOSITORY https://github.com/ClickHouse/clickhouse-cpp.git
  GIT_TAG v2.6.2
)
FetchContent_MakeAvailable(clickhouse-cpp)

add_library(factor_models_lib
    utilities.cpp
    risk_models.cpp
    attribution.cpp
    reporting.cpp
    correlation.cpp
    clickhouse_fetch.cpp
    statistical_attribution.cpp
    fundamental_factors.cpp
)
target_link_libraries(factor_models_lib PUBLIC eigen_headers)
# Only clickhouse_fetch.cpp includes the clickhouse headers.
target_link_libraries(factor_models_lib PRIVATE clickhouse-cpp-lib)
target_compile_options(factor_models_lib PRIVATE -Wall -Wextra)

add_executable(risk_model main.cpp)
target_link_libraries(risk_model PRIVATE factor_models_lib)

add_executable(correlation correlation_main.cpp)
target_link_libraries(correlation PRIVATE factor_models_lib)

add_executable(portfolio_attribution portfolio_attribution_main.cpp)
target_link_libraries(portfolio_attribution PRIVATE factor_models_lib)

add_executable(fundamental_model fundamental_model_main.cpp)
target_link_libraries(fundamental_model PRIVATE factor_models_lib)
target_compile_options(fundamental_model PRIVATE -Wall -Wextra)
target_compile_options(portfolio_attribution PRIVATE -Wall -Wextra)
target_compile_options(risk_model PRIVATE -Wall -Wextra)

add_executable(factor_tests tests/factor_tests.cpp)
target_link_libraries(factor_tests PRIVATE factor_models_lib)
target_compile_options(factor_tests PRIVATE -Wall -Wextra)

enable_testing()
add_test(NAME factor_tests
         COMMAND factor_tests ${CMAKE_CURRENT_SOURCE_DIR}/data)
