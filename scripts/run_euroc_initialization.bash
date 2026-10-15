#!/usr/bin/env bash
set -eo pipefail
ROOT="${VINS_WORKSPACE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export VINS_WORKSPACE_ROOT="${ROOT}"
source "${VINS_SOURCE_ROOT:-${ROOT}}/setup_vins.bash"
OUTPUT="${1:?Provide planned output directory}"
exec python3 "${OUTPUT}/provenance/run_euroc_initialization.py" run --output "${OUTPUT}"
