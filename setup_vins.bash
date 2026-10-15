#!/usr/bin/env bash
# Source this file. Optional custom OpenCV/Ceres/cv_bridge prefix, never downloaded.
_VINS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /opt/ros/humble/setup.bash
_VINS_DEPS="${VINS_DEPENDENCY_PREFIX:-${_VINS_ROOT}/ThirdParty/install}"
if [ -f "${_VINS_DEPS}/cv_bridge-humble-opencv4.8-cuda/setup.bash" ]; then
  source "${_VINS_DEPS}/cv_bridge-humble-opencv4.8-cuda/setup.bash"
fi
for _VINS_ENTRY in opencv-4.8.0-cuda ceres-2.1.0-cuda; do
  if [ -d "${_VINS_DEPS}/${_VINS_ENTRY}" ]; then
    export CMAKE_PREFIX_PATH="${_VINS_DEPS}/${_VINS_ENTRY}:${CMAKE_PREFIX_PATH:-}"
    export LD_LIBRARY_PATH="${_VINS_DEPS}/${_VINS_ENTRY}/lib:${LD_LIBRARY_PATH:-}"
  fi
done
if [ -d "${_VINS_DEPS}/opencv-4.8.0-cuda" ]; then
  export OpenCV_DIR="${_VINS_DEPS}/opencv-4.8.0-cuda/lib/cmake/opencv4"
fi
if [ -d "${_VINS_DEPS}/ceres-2.1.0-cuda" ]; then
  export Ceres_DIR="${_VINS_DEPS}/ceres-2.1.0-cuda/lib/cmake/Ceres"
fi
if [ -d "${_VINS_DEPS}/cv_bridge-humble-opencv4.8-cuda/cv_bridge/lib" ]; then
  export LD_LIBRARY_PATH="${_VINS_DEPS}/cv_bridge-humble-opencv4.8-cuda/cv_bridge/lib:${LD_LIBRARY_PATH:-}"
fi
if [ -n "${CUDA_HOME:-}" ]; then
  export PATH="${CUDA_HOME}/bin:${PATH}"
  export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
fi
if [ -f "${_VINS_ROOT}/install/local_setup.bash" ]; then
  source "${_VINS_ROOT}/install/local_setup.bash"
fi
unset _VINS_ROOT _VINS_DEPS _VINS_ENTRY
