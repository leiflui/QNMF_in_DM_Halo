"""METRICS on the fixed-spin ladders as their backgrounds appear (28 Oct 2026): the data of the PRL spin figure and of the
(2,2,0) fitting formula.  Polls solver_runs/ladder_a*_chi*/ every 10 minutes; for each new background runs
diag_weight.py (closure p/En capped at 1/3, conservation rows at w_E = 0.1, 0.03, 0.01), axial-led and
polar-led, as a pool (DMQNM_MAXJOBS_BUSY jobs while ladders run, default 1; DMQNM_MAXJOBS_IDLE after, default 3) within the
memory budget of mem_budget.py (DMQNM_BUDGET_GB, default 15 GB).
N_chi = 8 for chi <= 0.5, 10 up to 0.8, 12 above.  N_z = 40 throughout (N_z 40 -> 48 moved the weighted-ladder
remainders by <= 2e-6 axial, 1.1e-5 polar, i.e. about 1% or less for M_halo >= 0.5 M_BH), plus N_z = 48 as a spot check on every
other halo mass of the a0 = 100 ladders at chi = 0.1, 0.5 and 0.9.  The heaviest halo of each ladder (M_halo/M_BH >= 5)
also gets w_E = 0.003, as do the heaviest halos of the two earlier undepleted ladders.  Exits once no ladder is running and nothing is left.
Logs: metrics/logs/spin_metrics/<ladder>__<solution>__<lead>.log.   usage: python run_spin_metrics.py"""
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from mem_budget import fits  # true-footprint (macOS) / resident (Linux) budget, DMQNM_BUDGET_GB

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LOGS = REPO/'data'/'logs'/'spin_metrics'
WES = ['0.1', '0.03', '0.01']
WES_HEAVY = WES + ['0.003']      # heaviest halo of each ladder: tightens the weighting error (28 Oct)
SPOT = {0.1, 0.5, 0.9}
UNDEP_HEAVY = [('ladder_undep_chi0.40', 'j=0.400, Mh=9.494, a0=94.731, Nx=200, Ny=6', 0.4),
               ('ladder_undep_chi0.80', 'j=0.801, Mh=7.662, a0=75.768, Nx=200, Ny=6', 0.8)]


def ladders_running():
    out = subprocess.run(['pgrep', '-f', 'gen_continuation_spin.jl'], capture_output=True, text=True).stdout
    return bool(out.strip())


def nchi(chi):
    return 8 if chi <= 0.55 else (10 if chi <= 0.85 else 12)


def pending():
    J = []
    for lad in sorted((REPO/'data'/'backgrounds').glob('ladder_a*_chi*')):
        if lad.name.endswith('_tmp'):
            continue
        chi = float(lad.name.split('_chi')[1])
        steps = sorted((d for d in lad.iterdir() if (d/'qts.dat').exists()),
                       key=lambda p: float(p.name.split('Mh=')[1].split(',')[0]))
        for rank, d in enumerate(steps):
            nzs = '40 48' if (lad.name.startswith('ladder_a100_') and chi in SPOT and rank % 2 == 0) else '40'
            wes = WES_HEAVY if float(d.name.split('Mh=')[1].split(',')[0]) >= 5 else WES
            for lead in (5, 1):
                log = LOGS/f'{lad.name}__{d.name}__{lead}.log'
                if log.exists() and log.read_text().count('w/w_Kloc') >= 2*len(wes)*len(nzs.split()):
                    continue
                J.append((log, [sys.executable, str(HERE/'diag_weight.py'), str(d), str(nchi(chi)), nzs, str(lead), 'cap',
                                *wes]))
    for lad, name, chi in UNDEP_HEAVY:                 # the existing ladders' heaviest halos, at N_z = 40
        d = REPO/'data'/'backgrounds'/lad/name
        for lead in (5, 1):
            log = LOGS/f'{lad}__{name}__{lead}__wE0.003.log'
            if not log.exists() or log.read_text().count('w/w_Kloc') < 2*len(WES_HEAVY):
                J.append((log, [sys.executable, str(HERE/'diag_weight.py'), str(d), str(nchi(chi)), '40', str(lead), 'cap',
                                *WES_HEAVY]))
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
    pool(pending, 'spin METRICS')
