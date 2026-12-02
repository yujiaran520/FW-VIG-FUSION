#!/usr/bin/env bash
set -euo pipefail

# Optional driver for live capture. Bag replay does not require a camera driver.
if [[ "${1:-}" == --help ]]; then
  echo "Usage: bash $0 (install the RealSense camera driver from the ROS 2 Humble APT repository)"
  exit 0
fi
if [[ "$#" != 0 || "${ROS_DISTRO:-humble}" != humble ]]; then
  echo "Use this installer without arguments on ROS 2 Humble." >&2
  exit 2
fi

exec sudo apt-get install ros-humble-realsense2-camera
