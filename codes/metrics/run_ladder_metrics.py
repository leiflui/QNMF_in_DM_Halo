"""METRICS on the undepleted fixed-spin mass ladders (21 Oct 2026; the small-M_halo figure of the halo paper).
Backgrounds: solver_runs/ladder_undep_chi{0.40,0.80} (Fernandes' profile, no cutoff, solver a0 = 100, Nx = 200, Ny = 6,
M_halo/M_BH = 1e-3 .. 10, chi_BH held fixed by gen_continuation_spin.jl).
Per background: the axial and the polar (2,2,0) mode, fluid closure p/En capped at 1/3 (check_polar_closure.py; the cap
only touches the superluminal layer inside ~1.2 r_+, and the axial mode does not depend on the closure), profile mask
eta = 1e-6, Nz = 40 and 48, Nchi = 8 (chi = 0.4) or 10 (chi = 0.8).  Each result is relative to the redshifted local Kerr
mode on the same grid, w_ref = (kappa / kappa_Kerr(1, chi_loc)) w_Kerr(chi_loc), which needs only kappa and Omega_H.
Logs: metrics/logs/ladder_metrics/<ladder>__<solution>__<lead>.log.   usage: python run_ladder_metrics.py [maxjobs]"""
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LOGS = REPO/'data'/'logs'/'ladder_metrics'
MAXJ = int(sys.argv[1]) if len(sys.argv) > 1 else 6
NCHI = {'ladder_undep_chi0.40': 8, 'ladder_undep_chi0.80': 10}


def jobs():
    J = []
    for lad, nchi in NCHI.items():
        for d in sorted((REPO/'data'/'backgrounds'/lad).iterdir()):
            if not (d/'qts.dat').exists():
                continue
            for lead in (5, 1):
                log = LOGS/f'{lad}__{d.name}__{lead}.log'
                if log.exists() and log.read_text().count('w/w_Kloc') >= 2:
                    continue
                J.append((log, [sys.executable, str(HERE/'check_polar_closure.py'), str(d), str(nchi), '40 48',
                                '--closure', 'cap:0.3333333333', '--mask', '0', '6', '1e-6', '--lead', str(lead)]))
    return J


def run(job):
    log, cmd = job
    with open(log, 'w') as fh:
        rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=HERE,
                            env={**os.environ, 'OMP_NUM_THREADS': '2', 'VECLIB_MAXIMUM_THREADS': '2'}).returncode
    print(f'{time.strftime("%H:%M:%S")} {log.name} exit {rc}', flush=True)


if __name__ == '__main__':
    LOGS.mkdir(parents=True, exist_ok=True)
    J = jobs()
    print(len(J), 'jobs', flush=True)
    with ThreadPoolExecutor(MAXJ) as ex:
        list(ex.map(run, J))
    print(time.strftime('%H:%M:%S'), 'ladder METRICS done', flush=True)
