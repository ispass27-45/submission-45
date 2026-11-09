#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

BUILD_DIR="${BUILD_DIR:-build-coverage}"
REPORT_DIR="${REPORT_DIR:-coverage}"
GCOVR_CONFIG="scripts/coverage.gcovr.cfg"
COVERAGE_MIN_LINE="${COVERAGE_MIN_LINE:-0}"
JOBS="${JOBS:-$(nproc)}"
TEST_FILTER="${TEST_FILTER:-}"

OPENFHE_FLAGS=()
if [[ -n "${OPENFHE_INSTALL_PREFIX:-}" ]]; then
    OPENFHE_FLAGS+=("-DOPENFHE_INSTALL_PREFIX=${OPENFHE_INSTALL_PREFIX}")
fi

ARCH_FLAGS=()
if [[ -n "${FIDESLIB_ARCH:-}" ]]; then
    ARCH_FLAGS+=("-DFIDESLIB_ARCH=${FIDESLIB_ARCH}")
fi

echo "==> Configuring coverage build (${BUILD_DIR})"
cmake -S . -B "${BUILD_DIR}" -G Ninja \
    -DFIDESLIB_ENABLE_COVERAGE=ON \
    -DFIDESLIB_COMPILE_BENCHMARKS=OFF \
    "${OPENFHE_FLAGS[@]}" \
    "${ARCH_FLAGS[@]}"

echo "==> Building fideslib-test"
cmake --build "${BUILD_DIR}" --target fideslib-test -j "${JOBS}"

echo "==> Clearing stale coverage counters"
find "${BUILD_DIR}" -name '*.gcda' -delete

echo "==> Running the test suite"
set +e
if [[ -n "${TEST_FILTER}" ]]; then
    echo "    (filter: ${TEST_FILTER})"
    "${BUILD_DIR}/fideslib-test" --gtest_filter="${TEST_FILTER}"
else
    "${BUILD_DIR}/fideslib-test"
fi
TESTS_RC=$?
set -e

echo "==> Generating coverage reports (${REPORT_DIR}/)"
mkdir -p "${REPORT_DIR}"
gcovr --root "${PROJECT_ROOT}" --object-directory "${BUILD_DIR}" \
    --config "${GCOVR_CONFIG}" \
    --gcov-ignore-errors=source_not_found \
    --html "${REPORT_DIR}/index.html" --html-details \
    --cobertura "${REPORT_DIR}/coverage.xml" \
    --print-summary
GCOVR_RC=$?

echo "==> Static kernel-usage report"
if command -v python3 >/dev/null 2>&1; then
    python3 scripts/kernel_usage.py --root "${PROJECT_ROOT}" \
        --coverage-xml "${REPORT_DIR}/coverage.xml" \
        --output "${KERNEL_REPORT:-KERNEL_USAGE.md}" \
        || echo "    (kernel-usage report failed; continuing)"
else
    echo "    (python3 not found; skipping)"
fi

echo "==> Checking coverage threshold (${COVERAGE_MIN_LINE}% lines)"
set +e
gcovr --root "${PROJECT_ROOT}" --object-directory "${BUILD_DIR}" \
    --config "${GCOVR_CONFIG}" \
    --gcov-ignore-errors=source_not_found \
    --fail-under-line "${COVERAGE_MIN_LINE}"
THRESHOLD_RC=$?
set -e

if [[ -n "${CODECOV_TOKEN:-}" && -f "${REPORT_DIR}/coverage.xml" ]]; then
    echo "==> Uploading coverage to Codecov"
    codecov-cli upload-process \
        --token "${CODECOV_TOKEN}" \
        -f "${REPORT_DIR}/coverage.xml" \
        -n "coverage-$(date +%Y%m%d-%H%M%S)"
fi

echo
if [[ ${TESTS_RC} -ne 0 ]]; then
    echo "ERROR: test suite failed (exit code ${TESTS_RC}); coverage report may be incomplete."
    echo "       See ${REPORT_DIR}/index.html"
    exit 3
fi
if [[ ${GCOVR_RC} -ne 0 ]]; then
    echo "ERROR: gcovr could not produce a report (exit code ${GCOVR_RC})."
    exit 4
fi
if [[ ${THRESHOLD_RC} -ne 0 ]]; then
    echo "ERROR: line coverage is below the ${COVERAGE_MIN_LINE}% threshold."
    exit 5
fi

echo "OK: tests passed and line coverage >= ${COVERAGE_MIN_LINE}%"
echo "    Browse the report at ${REPORT_DIR}/index.html"
