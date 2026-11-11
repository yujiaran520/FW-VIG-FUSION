#!/usr/bin/env bash
# Headless, success-only shutdown runner. Intended for an independent user service.
set -eo pipefail
FW_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${FW_ROOT}"
source "${FW_ROOT}/setup_fw_vig_fusion.bash"
unset DISPLAY WAYLAND_DISPLAY
export MPLBACKEND=Agg
export TMPDIR=/tmp/opencode
export PYTHONUNBUFFERED=1
exec systemd-inhibit --what=sleep --who="FW-VPS FGI study" \
  --why="Complete authorized headless VPS study and save verified Chinese report" \
  --mode=block python3 "${FW_ROOT}/src/FW-VPS/experiments/run_multisequence.py" "$@"
