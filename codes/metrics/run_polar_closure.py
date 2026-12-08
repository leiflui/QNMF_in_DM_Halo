"""Polar-closure systematic (28 Oct 2026): the polar-led (2,2,0) mode with the UNCAPPED closure c_t^2 = p_t/eps ('ratio')
next to the production closure (p_t/eps capped at 1/3, 'cap'), both with the conservation rows down-weighted (w_E = 0.1,
0.03, 0.01) at N_z = 40.  The axial mode does not depend on the closure; for polar modes the two closures differ only where
p_t/eps > 1/3, near the horizon of the undepleted halo.  Targets: the three heaviest steps (M_halo/M_BH >~ 0.5) of every
fixed-spin ladder (existing undepleted ladders and the a0 = 100, 300 M_BH ladders as they appear) and the N_x = 260
library refines; where no 'cap' polar run at N_z = 40 exists (the refines), it is run too.  One job at a time, only while
>= 40% of memory is free; polls every 10 minutes; exits when no ladder is running and nothing is left.
Logs: metrics/logs/polar_closure/<set>__<solution>__<closure>.log.   usage: python run_polar_closure.py"""
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from mem_budget import fits  # true-footprint (macOS) / resident (Linux) budget, DMQNM_BUDGET_GB

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LOGS = REPO/'data'/'logs'/'polar_closure'
REFINES = REPO/'data'/'backgrounds'/'runs_lib_nx260'
WES = ['0.1', '0.03', '0.01']


def ladders_running():
    return bool(subprocess.run(['pgrep', '-f', 'gen_continuation_spin.jl'], capture_output=True, text=True).stdout.strip())


def nchi(chi):
    return 8 if chi <= 0.55 else (10 if chi <= 0.85 else 12)


def mh_of(d):
    return float(d.name.split('Mh=')[1].split(',')[0])


def targets():
    T = []
    for lad in sorted((REPO/'data'/'backgrounds').glob('ladder_*chi*')):
        if lad.name.endswith('_tmp'):
            continue
        chi = float(lad.name.split('_chi')[1])
        steps = sorted((d for d in lad.iterdir() if (d/'qts.dat').exists()), key=mh_of)
        for d in steps:
            if mh_of(d) >= 0.5:
                T.append((lad.name, d, chi, ('ratio',)))
    if REFINES.exists():
        for d in sorted(REFINES.iterdir()):
            if (d/'qts.dat').exists():
                T.append(('lib_nx260', d, float(d.name.split('j=')[1].split(',')[0]), ('ratio', 'cap')))
    return T


def pending():
    J = []
    for name, d, chi, closures in targets():
        for cl in closures:
            log = LOGS/f'{name}__{d.name}__{cl}.log'
            if log.exists() and log.read_text().count('w/w_Kloc') >= 2*len(WES):
                continue
            J.append((log, [sys.executable, str(HERE/'diag_weight.py'), str(d), str(nchi(chi)), '40', '1', cl, *WES]))
    return J


def pool(pending_fn, label):
    """Run pending_fn()'s jobs as a pool: DMQNM_MAXJOBS_BUSY at a time while ladders run (default 1, the laptop),
    DMQNM_MAXJOBS_IDLE once they are done (default 3), each only if a 4.5 GB job fits the memory budget."""
    busy_n = int(os.environ.get('DMQNM_MAXJOBS_BUSY', '1'))
    idle_n = int(os.environ.get('DMQNM_MAXJOBS_IDLE', '3'))
    LOGS.mkdir(parents=True, exist_ok=True)
    running = {}
    while True:
        for log, (pr, fh) in list(running.items()):
            if pr.poll() is not None:
                fh.close()
                print(time.strftime('%m-%d %H:%M'), log.name, 'exit', pr.returncode, flush=True)
                del running[log]
        busy = ladders_running()
        J = [j for j in pending_fn() if j[0] not in running]
        if not J and not running and not busy:
            print(time.strftime('%m-%d %H:%M'), label, 'all done', flush=True)
            break
        if J and len(running) < (busy_n if busy else idle_n) and fits(4.5):
            log, cmd = J[0]
            fh = open(log, 'w')
            running[log] = (subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=HERE,
                                             env={**os.environ, 'OMP_NUM_THREADS': '2', 'VECLIB_MAXIMUM_THREADS': '2',
                                                  'OPENBLAS_NUM_THREADS': '2'}), fh)
            time.sleep(20)
            continue
        time.sleep(60 if (running or J) else 600)


if __name__ == '__main__':
    pool(pending, 'polar closure')
