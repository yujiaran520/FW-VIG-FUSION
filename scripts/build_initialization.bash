#!/usr/bin/env bash
# Isolated initializer build; never overwrites the original install or old results.
set -eo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="${INITIALIZATION_BUILD_DIR:-${ROOT}/build/initialization}"
INSTALL="${INITIALIZATION_INSTALL_DIR:-${ROOT}/install/initialization/vins}"
source "${ROOT}/setup_vins.bash"
cmake -S "${ROOT}/vins" -B "${BUILD}" \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DCMAKE_INSTALL_PREFIX="${INSTALL}" \
  -DCMAKE_PREFIX_PATH="${ROOT}/install/camera_models;${CMAKE_PREFIX_PATH//:/;}" "$@"
cmake --build "${BUILD}" -j "${INITIALIZATION_BUILD_JOBS:-2}"
ctest --test-dir "${BUILD}" --output-on-failure
cmake --install "${BUILD}"
