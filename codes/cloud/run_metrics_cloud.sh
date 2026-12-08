#!/usr/bin/env bash
# METRICS only, for Claude's cloud environment (29 Oct 2026): 4 cores, 16 GB with NO swap, julialang.org blocked,
# PyPI and GitHub reachable.  Runs the METRICS jobs on every background already in data/backgrounds/ (the laptop keeps
# solving the Julia ladders and pushes new backgrounds), then commits the logs to the branch cloud-metrics.
#  - Python 3.11 with the laptop's pinned numpy 1.26.4 / scipy 1.13.1 via uv (the image's Python 3.13 / numpy 2.x is
#    untested with this code; uv fetches the interpreter from GitHub).
#  - Two jobs at a time, fixed: a job takes ~4.5 GB (up to ~6 GB at N_chi = 12), and with no swap an overrun is killed.
#  - The spin-ladder runs first (run_spin_metrics.py, incl. w_E = 0.003 on the heaviest halos), then the polar-closure
#    reruns (run_polar_closure.py).  Both skip jobs whose logs are complete, so the script can be rerun after new
#    backgrounds are pulled.
# usage (repository root):  bash codes/cloud/run_metrics_cloud.sh      (run inside tmux/nohup; ~25 min per job)
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
export PATH="$HOME/.local/bin:$PATH"
command -v uv > /dev/null || python3 -m pip install --user --break-system-packages uv || python3 -m pip install --user uv
VENV="$REPO/.venv311"
if [ ! -x "$VENV/bin/python" ]; then
  uv venv --python 3.11 "$VENV"
  uv pip install --python "$VENV/bin/python" numpy==1.26.4 scipy==1.13.1 mpmath==1.3.0 sympy==1.14.0 matplotlib qnm==0.4.4 cmocean
fi
PY="$VENV/bin/python"
echo '--- check: METRICS on Kerr (expect 0.49404478-0.08376520j)'
"$PY" -c "
import sys; sys.path[:0] = ['codes', 'codes/metrics']
from metrics_solver import Grid, kerr, newton
import numeric_operator as no
g = Grid(20, 6, 2, 'odd')
w, _, _ = newton(*no.operator(kerr(0.6), g), g, 0.4940 - 0.0838j, lead=5, wtol=1e-12)
print('Kerr a = 0.6 axial (2,2,0):', w)"
export DMQNM_BUDGET_GB=100 DMQNM_MAXJOBS_BUSY=2 DMQNM_MAXJOBS_IDLE=2
mkdir -p "$REPO/data/logs"
cd "$REPO/codes/metrics"
"$PY" run_spin_metrics.py >> "$REPO/data/logs/run_spin_metrics_cloud.out" 2>&1
"$PY" run_polar_closure.py >> "$REPO/data/logs/run_polar_closure_cloud.out" 2>&1
echo "METRICS done $(date -u +%FT%TZ)" >> "$REPO/data/logs/run_spin_metrics_cloud.out"
