#!/usr/bin/env bash
# Isolated loop package build; never replaces the original install or frozen experiments.
set -eo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="${LOOP_BUILD_DIR:-${ROOT}/build/loop_fusion}"
INSTALL="${LOOP_INSTALL_DIR:-${ROOT}/install/loop_fusion}"
source "${ROOT}/setup_vins.bash"
cmake -S "${ROOT}/loop_fusion" -B "${BUILD}" \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DCMAKE_INSTALL_PREFIX="${INSTALL}" \
  -DCMAKE_PREFIX_PATH="${ROOT}/install/camera_models;${CMAKE_PREFIX_PATH//:/;}" \
  -DLOOP_ENABLE_CUDA="${LOOP_ENABLE_CUDA:-ON}" "$@"
cmake --build "${BUILD}" -j "${LOOP_BUILD_JOBS:-2}"
ctest --test-dir "${BUILD}" --output-on-failure
cmake --install "${BUILD}"
