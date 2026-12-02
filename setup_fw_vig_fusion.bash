#!/usr/bin/env bash
# Source from Bash to load the native ROS/OpenCV dependencies and local overlay.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo "Use: source setup_fw_vig_fusion.bash" >&2
  exit 2
fi
_FW_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_FW_DEPS="${FW_DEPENDENCY_PREFIX:-${_FW_ROOT}/ThirdParty/install}"

if ! source /opt/ros/humble/setup.bash ||
   ! source "${_FW_DEPS}/cv_bridge-humble-opencv4.8-cuda/setup.bash"; then
  unset _FW_ROOT _FW_DEPS
  return 1
fi
export CUDA_HOME="/usr/local/cuda-12.6"
export PATH="${CUDA_HOME}/bin:${PATH}"
export OpenCV_DIR="${_FW_DEPS}/opencv-4.8.0-cuda/lib/cmake/opencv4"
export Ceres_DIR="${_FW_DEPS}/ceres-2.1.0-cuda/lib/cmake/Ceres"
export cv_bridge_DIR="${_FW_DEPS}/cv_bridge-humble-opencv4.8-cuda/cv_bridge/share/cv_bridge/cmake"
export CMAKE_PREFIX_PATH="${_FW_DEPS}/opencv-4.8.0-cuda:${_FW_DEPS}/ceres-2.1.0-cuda:${CMAKE_PREFIX_PATH:-}"
export LD_LIBRARY_PATH="${_FW_DEPS}/opencv-4.8.0-cuda/lib:${_FW_DEPS}/cv_bridge-humble-opencv4.8-cuda/cv_bridge/lib:${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
# This directory is an existing dependency prefix, not an application package.
export PYTHONPATH="${_FW_DEPS}/ngps-python${PYTHONPATH:+:${PYTHONPATH}}"
if [ -f "${_FW_ROOT}/install/fw-vig-fusion/local_setup.bash" ]; then
  if ! source "${_FW_ROOT}/install/fw-vig-fusion/local_setup.bash"; then
    unset _FW_ROOT _FW_DEPS
    return 1
  fi
fi
unset _FW_ROOT _FW_DEPS
