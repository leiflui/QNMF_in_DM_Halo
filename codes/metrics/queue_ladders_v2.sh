#!/bin/zsh
# Fixed-spin undepleted ladders for the PRL spin figure and the (2,2,0) fitting formula, version 2 (28 Oct 2026).
# One lane per call, items run in order: ./queue_ladders_v2.sh <chi>[@<a0/M_BH>] ...   (default a0 = 100 M_BH)
# v1 (Ny = 8 above chi = 0.65, 8 steps, chi tolerance 1e-3) needed ~4 h per Newton solve at chi = 0.9 and 2-3 solves per
# step.  Here: Ny = 6 at every spin (angular floor ~1e-8, far below the 1e-4..1e-3 remainders), seven steps
# M_halo/M_BH ~ 0.01 ... 10 (C ~ 1e-4 ... 0.1), DMQNM_CHITOL = 5e-3 (the exact chi_BH of each step is recorded and used).
# Solver inputs are scaled by s = 1/sqrt(1 - chi^2) = M_BH in solver units (r_H = 1/2).  Each ladder starts only while
# >= 40% of memory is free.
REPO="${0:A:h:h:h}"
cd "$REPO/codes/solver"
for item in "$@"; do
  chi=${item%@*}; A0M=100; [[ $item == *@* ]] && A0M=${item#*@}
  while [ $(memory_pressure | sed -n 's/.*free percentage: \([0-9]*\)%.*/\1/p') -lt 40 ]; do sleep 120; done
  s=$(~/anaconda3/bin/python3 -c "print(1/(1-$chi**2)**0.5)")
  mhs=$(~/anaconda3/bin/python3 -c "print(','.join(f'{m*$s*$A0M/100:.6g}' for m in (0.01, 0.03, 0.1, 0.3, 1, 3, 10)))")
  a0=$(~/anaconda3/bin/python3 -c "print(f'{$A0M*$s:.6g}')")
  tag="ladder_a${A0M}_chi$chi"
  echo "$(date '+%m-%d %H:%M') $tag a0=$a0 Ny=6 Mh=$mhs start" >> "$REPO/data/logs/queue_spin_ladders.out"
  DMQNM_CHI=$chi DMQNM_A0=$a0 DMQNM_RCUT=0 DMQNM_NX=200 DMQNM_NY=6 DMQNM_MHS=$mhs DMQNM_CHITOL=5e-3 \
    DMQNM_RUNS="$REPO/data/backgrounds/$tag" OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 \
    julia --project=. gen_continuation_spin.jl > "$REPO/data/logs/$tag.log" 2>&1
  echo "$(date '+%m-%d %H:%M') $tag exit $?" >> "$REPO/data/logs/queue_spin_ladders.out"
done
