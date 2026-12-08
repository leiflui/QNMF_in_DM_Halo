#!/usr/bin/env bash
# Angular-resolution spot check at chi = 0.9 (29 Oct 2026): the ladders use Ny = 6; when the chi = 0.9, a0 = 100 M_BH
# ladder is done, refine its M_halo ~ M_BH step to Ny = 8 (gen_refine.jl, same inputs) and run METRICS (N_z = 40,
# N_chi = 12, axial and polar, w_E sweep) on both.  Logs: data/logs/spot_ny8/.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PATH="$HOME/.juliaup/bin:$PATH"
PY="$REPO/.venv/bin/python"
L="$REPO/data/logs"
until grep -q "ladder_a100_chi0.9 exit" "$L/queue_spin_ladders.out" 2>/dev/null; do sleep 300; done
read -r SAVED WBC <<< "$("$PY" - "$L/ladder_a100_chi0.9.log" <<'PY'
import re, sys
s = open(sys.argv[1]).read()
for m in re.finditer(r'  saved (.+)\nstep Mh=([0-9.e+-]+): converged in [0-9.]+ s; WBC=([0-9.]+)', s):
    if abs(float(m[2]) - 2.29416) < 1e-3:
        print(m[1].replace(' ', '\x01'), m[3])
PY
)"
SAVED=${SAVED//$'\x01'/ }
[ -z "${WBC:-}" ] && { echo "no M_h = 2.29416 step found"; exit 1; }
echo "$(date '+%m-%d %H:%M') refine $SAVED to Ny = 8 (WBC=$WBC)"
cd "$REPO/codes/solver"
DMQNM_GUESS="$REPO/data/backgrounds/ladder_a100_chi0.9/$SAVED" DMQNM_WBC=$WBC DMQNM_MH=2.29416 DMQNM_A0=229.416 \
  DMQNM_RCUT=0 DMQNM_NX=200 DMQNM_NY=8 DMQNM_RUNS="$REPO/data/backgrounds/spotcheck_ny8_chi0.9" OPENBLAS_NUM_THREADS=1 \
  JULIA_NUM_THREADS=1 julia --project=. gen_refine.jl > "$L/spot_ny8_refine.log" 2>&1
mkdir -p "$L/spot_ny8"
NY8=$(ls -d "$REPO/data/backgrounds/spotcheck_ny8_chi0.9"/* | head -1)
cd "$REPO/codes/metrics"
for lead in 5 1; do
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 "$PY" diag_weight.py "$REPO/data/backgrounds/ladder_a100_chi0.9/$SAVED" 12 40 $lead cap 0.1 0.03 0.01 > "$L/spot_ny8/ny6_$lead.log" 2>&1 &
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 "$PY" diag_weight.py "$NY8" 12 40 $lead cap 0.1 0.03 0.01 > "$L/spot_ny8/ny8_$lead.log" 2>&1 &
done
wait
echo "$(date '+%m-%d %H:%M') spot check done"
