#!/usr/bin/env bash
# All PRL data on one Linux VM (>= 32 vCPU, >= 128 GB RAM), 29 Oct 2026: the 11 fixed-spin ladders at once
# (chi_BH = 0.1 ... 0.9 at a0 = 100 M_BH, and chi_BH = 0.4, 0.8 at a0 = 300 M_BH), the METRICS pools (run_spin_metrics.py,
# run_polar_closure.py) that pick up each background as it appears, and the chi = 0.9 angular spot check.
# Memory: ~3 GB per ladder and ~4.5 GB per METRICS job; DMQNM_BUDGET_GB (default 100 here), DMQNM_MAXJOBS_BUSY (8 while
# ladders run) and DMQNM_MAXJOBS_IDLE (14 after).  Logs in data/logs/.  Run after setup.sh, inside tmux:
#   bash codes/cloud/run_all.sh
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PATH="$HOME/.juliaup/bin:$PATH"
PY="$REPO/.venv/bin/python"
mkdir -p "$REPO/data/logs"
cd "$REPO/codes/cloud"
for item in 0.9 0.8 0.7 0.6 0.5 0.4 0.3 0.2 0.1 0.4@300 0.8@300; do
  chi=${item%@*}; a=100; [[ $item == *@* ]] && a=${item#*@}
  nohup bash ./run_ladder.sh "$chi" "$a" > /dev/null 2>&1 &
  sleep 10
done
export DMQNM_BUDGET_GB=${DMQNM_BUDGET_GB:-100} DMQNM_MAXJOBS_BUSY=${DMQNM_MAXJOBS_BUSY:-8} DMQNM_MAXJOBS_IDLE=${DMQNM_MAXJOBS_IDLE:-14}
cd "$REPO/codes/metrics"
nohup "$PY" run_spin_metrics.py > "$REPO/data/logs/run_spin_metrics.out" 2>&1 &
nohup "$PY" run_polar_closure.py > "$REPO/data/logs/run_polar_closure.out" 2>&1 &
nohup bash "$REPO/codes/cloud/spot_ny8.sh" > "$REPO/data/logs/spot_ny8.out" 2>&1 &
echo "launched 11 ladders, two METRICS pools and the spot check; progress: tail -f data/logs/queue_spin_ladders.out"
