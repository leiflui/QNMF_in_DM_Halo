#!/usr/bin/env bash
# One-time setup of a Linux VM (Ubuntu 22.04/24.04) for the halo-QNM runs (29 Oct 2026).
# Installs Julia 1.11.6 (the version the solver's Manifest.toml was resolved with) via juliaup, instantiates the solver
# environment, creates a Python virtual environment with the METRICS dependencies, and runs two quick checks:
# METRICS on Kerr (a = 0.6, axial (2,2,0), against Leaver) and the solver's static smoke test.
# usage (from the repository root): bash codes/cloud/setup.sh
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
sudo apt-get update -y
sudo apt-get install -y python3-venv python3-pip build-essential git tmux
if ! command -v juliaup > /dev/null && [ ! -x "$HOME/.juliaup/bin/juliaup" ]; then
  curl -fsSL https://install.julialang.org | sh -s -- --yes --default-channel 1.11.6
fi
export PATH="$HOME/.juliaup/bin:$PATH"
juliaup add 1.11.6 || true
juliaup default 1.11.6
cd "$REPO/codes/solver"
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'
python3 -m venv "$REPO/.venv"
"$REPO/.venv/bin/pip" install --upgrade pip
"$REPO/.venv/bin/pip" install numpy==1.26.4 scipy==1.13.1 mpmath==1.3.0 sympy==1.14.0 matplotlib qnm==0.4.4 cmocean
echo '--- check 1: METRICS on Kerr (expect 0.49404478-0.08376520j)'
cd "$REPO"
"$REPO/.venv/bin/python" -c "
import sys; sys.path[:0] = ['codes', 'codes/metrics']
from metrics_solver import Grid, kerr, newton
import numeric_operator as no
g = Grid(20, 6, 2, 'odd')
w, _, _ = newton(*no.operator(kerr(0.6), g), g, 0.4940 - 0.0838j, lead=5, wtol=1e-12)
print('Kerr a = 0.6 axial (2,2,0):', w)"
echo '--- check 2: solver smoke test (static, a few minutes)'
cd "$REPO/codes/solver" && DMQNM_NX=40 DMQNM_NY=1 DMQNM_RUNS=/tmp/dmqnm_smoke julia --project=. smoke.jl | tail -2
echo 'setup done'
