#!/usr/bin/env bash
# One fixed-spin undepleted ladder with the v3 settings, on Linux (29 Oct 2026):  ./run_ladder.sh <chi> [a0/M_BH = 100]
# Four steps M_halo/M_BH ~ (0.1, 1, 3, 10) x a0/100 (C ~ 1e-3, 0.01, 0.03, 0.1); DMQNM_CHITOL = 1e-2 (each step's exact
# chi_BH is recorded and used); first-step spin input seeded as chi/(1 + q1)^2 (the solver's WBC is J/M_tot^2);
# Nx = 200, Ny = 6; solver inputs scaled by s = 1/sqrt(1 - chi^2) = M_BH in solver units (r_H = 1/2).
# Output: data/backgrounds/ladder_a<a0>_chi<chi>/, log data/logs/ladder_a<a0>_chi<chi>.log.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PATH="$HOME/.juliaup/bin:$PATH"
chi=$1; A0M=${2:-100}
read -r mhs a0 wbc0 <<< "$(python3 -c "
chi, A = $chi, $A0M
s = 1/(1 - chi**2)**0.5
print(','.join(f'{m*s*A/100:.6g}' for m in (0.1, 1, 3, 10)), f'{A*s:.6g}', f'{chi/(1 + 0.1*A/100)**2:.6f}')")"
tag="ladder_a${A0M}_chi${chi}"
mkdir -p "$REPO/data/logs" "$REPO/data/backgrounds"
echo "$(date '+%m-%d %H:%M') $tag a0=$a0 Ny=6 Mh=$mhs WBC0=$wbc0 start" >> "$REPO/data/logs/queue_spin_ladders.out"
cd "$REPO/codes/solver"
DMQNM_CHI=$chi DMQNM_A0=$a0 DMQNM_RCUT=0 DMQNM_NX=200 DMQNM_NY=6 DMQNM_MHS=$mhs DMQNM_CHITOL=1e-2 DMQNM_WBC0=$wbc0 \
  DMQNM_RUNS="$REPO/data/backgrounds/$tag" OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 \
  julia --project=. gen_continuation_spin.jl > "$REPO/data/logs/$tag.log" 2>&1
echo "$(date '+%m-%d %H:%M') $tag exit $?" >> "$REPO/data/logs/queue_spin_ladders.out"
