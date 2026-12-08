#!/bin/zsh
# Fixed-spin undepleted ladders for the PRL spin figure and the (2,2,0) fitting formula, version 3 (28 Oct 2026).
# One lane per call, items run in order: ./queue_ladders_v3.sh <chi>[@<a0/M_BH>] ...   (default a0 = 100 M_BH)
# v2 needed 3.5-4 h per Newton solve under load and 1-2 solves per step.  Here: four steps M_halo/M_BH ~ (0.1, 1, 3, 10)
# x a0/100 (C ~ 1e-3, 0.01, 0.03, 0.1), DMQNM_CHITOL = 1e-2 (each step's exact chi_BH is recorded and used), and the first
# step's spin input seeded as chi/(1 + q1)^2 (the solver's WBC is J/M_tot^2, so chi_BH ~ WBC (1 + M_halo/M_BH)^2; v2's
# first steps came out 0.015-0.017 high).  Ny = 6, Nx = 200; solver inputs scaled by s = 1/sqrt(1 - chi^2) = M_BH in solver
# units (r_H = 1/2).  Each ladder starts only while >= 40% of memory is free.
REPO="${0:A:h:h:h}"
cd "$REPO/codes/solver"
for item in "$@"; do
  chi=${item%@*}; A0M=100; [[ $item == *@* ]] && A0M=${item#*@}
  while [ $(memory_pressure | sed -n 's/.*free percentage: \([0-9]*\)%.*/\1/p') -lt 40 ]; do sleep 120; done
  s=$(~/anaconda3/bin/python3 -c "print(1/(1-$chi**2)**0.5)")
  mhs=$(~/anaconda3/bin/python3 -c "print(','.join(f'{m*$s*$A0M/100:.6g}' for m in (0.1, 1, 3, 10)))")
  a0=$(~/anaconda3/bin/python3 -c "print(f'{$A0M*$s:.6g}')")
  wbc0=$(~/anaconda3/bin/python3 -c "print(f'{$chi/(1 + 0.1*$A0M/100)**2:.6f}')")
  tag="ladder_a${A0M}_chi$chi"
  echo "$(date '+%m-%d %H:%M') $tag a0=$a0 Ny=6 Mh=$mhs WBC0=$wbc0 start" >> "$REPO/data/logs/queue_spin_ladders.out"
  DMQNM_CHI=$chi DMQNM_A0=$a0 DMQNM_RCUT=0 DMQNM_NX=200 DMQNM_NY=6 DMQNM_MHS=$mhs DMQNM_CHITOL=1e-2 DMQNM_WBC0=$wbc0 \
    DMQNM_RUNS="$REPO/data/backgrounds/$tag" OPENBLAS_NUM_THREADS=2 JULIA_NUM_THREADS=1 \
    julia --project=. gen_continuation_spin.jl > "$REPO/data/logs/$tag.log" 2>&1
  echo "$(date '+%m-%d %H:%M') $tag exit $?" >> "$REPO/data/logs/queue_spin_ladders.out"
done
