#!/usr/bin/env bash
set -eo pipefail
FW_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Limit compiler parallelism on the target platform. This does not tune runtime budgets.
FW_BUILD_JOBS="${FW_BUILD_JOBS:-1}"
if ! [[ "${FW_BUILD_JOBS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "FW_BUILD_JOBS must be a positive integer" >&2
  exit 2
fi
source "${FW_ROOT}/setup_fw_vig_fusion.bash"
export CMAKE_BUILD_PARALLEL_LEVEL="${FW_BUILD_JOBS}"
export MAKEFLAGS="-j${FW_BUILD_JOBS}"
if [ "$#" -eq 0 ]; then
  # Build the localization chain and optional loop closure, plus its camera models.
  set -- --packages-select camera_models fw_vins fw_loop_fusion fw_map fw_vps fw_ukf fw_vig_fusion
fi
colcon --log-base "${FW_ROOT}/log/fw-vig-fusion" build \
  --base-paths "${FW_ROOT}/src" \
  --build-base "${FW_ROOT}/build/fw-vig-fusion" \
  --install-base "${FW_ROOT}/install/fw-vig-fusion" \
  --symlink-install --executor sequential --event-handlers console_cohesion+ \
  "$@" --cmake-args -DCMAKE_BUILD_TYPE=Release \
    -Dcv_bridge_DIR="${cv_bridge_DIR}" -DOpenCV_DIR="${OpenCV_DIR}" -DCeres_DIR="${Ceres_DIR}"
