#!/bin/sh
# Run a MATLAB script headless from the repo root.
#   ./run_matlab.sh                 -> runs matlab/main.m (all five scenarios)
#   ./run_matlab.sh path/to.m       -> runs another script
# MATLAB is not on PATH by default; override with MATLAB_BIN=/path/to/matlab.
MATLAB_BIN="${MATLAB_BIN:-/Applications/MATLAB_R2026b.app/bin/matlab}"
cd "$(dirname "$0")" || exit 1
exec "$MATLAB_BIN" -batch "run('${1:-matlab/main.m}')"
