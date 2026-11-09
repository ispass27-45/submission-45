#!/usr/bin/env bash

set -e
set -x

if [ -z "$1" ]; then
    echo "Usage: $0 <openfhe-install-prefix>" >&2
    exit 1
fi
INSTALL_PREFIX="$1"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

OPENFHE_SOURCE="${FIDESLIB_OPENFHE_SOURCE:-patch}"
OPENFHE_FORK_URL="${FIDESLIB_OPENFHE_FORK_URL:-<OpenFHE fork URL, removed for review>}"
OPENFHE_RELEASE_URL="${FIDESLIB_OPENFHE_RELEASE_URL:-https://github.com/openfheorg/openfhe-development.git}"
OPENFHE_PORT_BRANCH="${FIDESLIB_OPENFHE_PORT_BRANCH:-1.6.1-fideslib}"
OPENFHE_RELEASE_TAG="${FIDESLIB_OPENFHE_RELEASE_TAG:-v1.6.1}"
OPENFHE_PATCH="${FIDESLIB_OPENFHE_PATCH:-}"
JOBS="${JOBS:-$(nproc)}"

rm -rf openfhe-install
rm -rf openfhe-src

mkdir -p "$INSTALL_PREFIX"
git submodule update --init --recursive --remote

cd openfhe-src

case "$OPENFHE_SOURCE" in
    patch|patch-minimal)
        if [ -z "$OPENFHE_PATCH" ]; then
            if [ "$OPENFHE_SOURCE" = "patch-minimal" ]; then
                OPENFHE_PATCH="${SCRIPT_DIR}/fideslib-1.6.1-compile-minimal.patch"
            else
                OPENFHE_PATCH="${SCRIPT_DIR}/fideslib-1.6.1-compile.patch"
            fi
        fi
        echo "Fetching OpenFHE release ${OPENFHE_RELEASE_TAG} from ${OPENFHE_RELEASE_URL}"
        git fetch "${OPENFHE_RELEASE_URL}" "tag" "${OPENFHE_RELEASE_TAG}"
        git checkout -f FETCH_HEAD
        echo "Applying FIDESlib compile patch ${OPENFHE_PATCH}"
        git apply "${OPENFHE_PATCH}"
        ;;
    port)
        echo "Fetching FIDESlib OpenFHE port ${OPENFHE_PORT_BRANCH} from ${OPENFHE_FORK_URL}"
        git fetch "${OPENFHE_FORK_URL}" "${OPENFHE_PORT_BRANCH}"
        git checkout -f FETCH_HEAD
        ;;
    *)
        echo "Unknown FIDESLIB_OPENFHE_SOURCE='${OPENFHE_SOURCE}' (expected 'patch', 'patch-minimal' or 'port')" >&2
        exit 1
        ;;
esac

mkdir -p build
cd build
echo "Installing into ${INSTALL_PREFIX}"
cmake -DCMAKE_BUILD_TYPE=Release -DBUILD_STATIC=ON -DWITH_NATIVEOPT=OFF -DBUILD_UNITTESTS=OFF -DBUILD_EXAMPLES=OFF \
    -DBUILD_BENCHMARKS=OFF -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_INSTALL_PREFIX="${INSTALL_PREFIX}" ..
make -j"${JOBS}"
make install -j"${JOBS}"
