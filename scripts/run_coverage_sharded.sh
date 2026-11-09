#!/usr/bin/env bash
set -uo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

BUILD_DIR="${BUILD_DIR:-build-coverage}"
REPORT_DIR="${REPORT_DIR:-coverage}"
BIN="${BUILD_DIR}/fideslib-test"
STATS_DIR="${REPORT_DIR}/.stats"
DONE_FILE="${STATS_DIR}/done.log"
CASES_FILE="${STATS_DIR}/cases.txt"
CASE_FILE="${CASE_FILE:-}"
FULL_RESTART="${FULL_RESTART:-0}"
CASE_LOG_DIR="${STATS_DIR}/cases"
SUMMARY_FILE="${STATS_DIR}/sharded-summary.log"
TEST_FILTER="${TEST_FILTER:-}"

if [[ ! -x "${BIN}" ]]; then
    echo "ERROR: ${BIN} not found. Configure and build the coverage build first" >&2
    echo "       (e.g. BUILD_DIR=build-coverage ./scripts/run_coverage.sh)." >&2
    exit 2
fi

mkdir -p "${STATS_DIR}" "${CASE_LOG_DIR}"
: > "${SUMMARY_FILE}"
trap 'echo "trap $(date -u +%FT%T)" >> "${SUMMARY_FILE}"' TERM HUP INT

if [[ -n "${CASE_FILE}" ]]; then
    cp "${CASE_FILE}" "${CASES_FILE}"
    echo "using CASE_FILE: ${CASE_FILE} ($(wc -l < "${CASES_FILE}") cases)" | tee -a "${SUMMARY_FILE}"
else
    echo "    filter: ${TEST_FILTER:-<all unit tests>}" | tee -a "${SUMMARY_FILE}"
    python3 - "$CASES_FILE" "$TEST_FILTER" <<'PY'
import os, re, subprocess, sys
out = subprocess.run(['build-coverage/fideslib-test', '--gtest_list_tests'],
                     capture_output=True, text=True).stdout
names, suite = [], None
for line in out.splitlines():
    if line.startswith('  '):
        t = line.strip().split()[0]
        if suite:
            names.append(suite + '.' + t)
    else:
        suite = line.rstrip().rstrip('.')
skip = ('P2PBenchmark.', 'APIbench.', 'LLMTests/', 'Microbench.', 'BtsTiming')
names = [n for n in names if not n.startswith(skip) and 'DISABLED' not in n]
flt = sys.argv[2]
if flt:
    tokens = [t for t in flt.split(':') if t]
    names = [n for n in names if any(tok in n for tok in tokens)]
with open(sys.argv[1], 'w') as f:
    f.write('\n'.join(names) + '\n')
print(f"enumerated {len(names)} cases")
PY
fi

ALL_CASES="$(paste -sd: "${CASES_FILE}")"
NMATCH="$("${BIN}" --gtest_list_tests --gtest_filter="${ALL_CASES}" 2>/dev/null | grep -cE '^  [A-Za-z]')"
NCASES="$(wc -l < "${CASES_FILE}")"
echo "validation: ${NCASES} cases, gtest matched ${NMATCH}" | tee -a "${SUMMARY_FILE}"
if [[ "${NMATCH}" -ne "${NCASES}" ]]; then
    echo "ERROR: enumeration validation failed (${NMATCH} != ${NCASES})." | tee -a "${SUMMARY_FILE}"
    exit 96
fi

if [[ "${FULL_RESTART}" == "1" || ! -f "${DONE_FILE}" ]]; then
    : > "${DONE_FILE}"
fi

PASSED=0; FAILED=0; SKIPPED=0; CRASHED=0
while IFS= read -r name; do
    [[ -z "${name}" ]] && continue
    if grep -qxF "${name}" "${DONE_FILE}" 2>/dev/null; then continue; fi
    safe="$(printf '%s' "${name}" | tr '/.' '__')"
    LOG="${CASE_LOG_DIR}/${safe}.log"

    echo "RUN $(date +%s) ${name}" >> "${STATS_DIR}/timeline.csv"
    set +e
    "${BIN}" --gtest_filter="${name}" > "${LOG}" 2>&1
    RC=$?
    set -e
    echo "END $(date +%s) rc=${RC} ${name}" >> "${STATS_DIR}/timeline.csv"

    if grep -q "0 tests from 0 test suites" "${LOG}"; then
        echo "ERROR: case filter matched nothing: ${name}" | tee -a "${SUMMARY_FILE}"
        exit 97
    fi
    case "${RC}" in
        0) PASSED=$((PASSED+1)) ;;
        *) if grep -q '^\[  SKIPPED \]' "${LOG}"; then SKIPPED=$((SKIPPED+1)); else FAILED=$((FAILED+1)); fi ;;
    esac
    echo "${name}" >> "${DONE_FILE}"
done < "${CASES_FILE}"

echo "passed=${PASSED} failed=${FAILED} skipped=${SKIPPED} at $(date -u +%FT%T)" | tee -a "${SUMMARY_FILE}"

echo "=== generating merged report $(date -u +%FT%T) ===" | tee -a "${SUMMARY_FILE}"
gcovr --root "${PROJECT_ROOT}" \
    --object-directory "${BUILD_DIR}" \
    --config scripts/coverage.gcovr.cfg \
    --gcov-ignore-errors=source_not_found \
    --html "${REPORT_DIR}/index.html" --html-details \
    --cobertura "${REPORT_DIR}/coverage.xml" \
    --print-summary >> "${SUMMARY_FILE}" 2>&1
echo "gcovr rc=$? at $(date -u +%FT%T)" | tee -a "${SUMMARY_FILE}"

if command -v python3 >/dev/null 2>&1; then
    echo "=== kernel-usage report $(date -u +%FT%T) ===" | tee -a "${SUMMARY_FILE}"
    python3 scripts/kernel_usage.py --root "${PROJECT_ROOT}" \
        --coverage-xml "${REPORT_DIR}/coverage.xml" \
        --output "${KERNEL_REPORT:-KERNEL_USAGE.md}" | tee -a "${SUMMARY_FILE}" 2>&1
fi
echo "=== sharded run end $(date -u +%FT%T) ===" | tee -a "${SUMMARY_FILE}"
