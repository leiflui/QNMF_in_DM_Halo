"""METRICS on the undepleted fixed-spin mass ladders with down-weighted conservation rows (27 Oct 2026; supersedes
run_ladder_metrics.py for the small-M_halo figure).
Why: at w_E = 1 the fluid's conservation rows carry an irreducible residual in the superluminal layer next to the horizon
and the least-squares frequency is traded against it, a ~5e-5 error independent of M_halo (diag_weight.py; memory
dm-qnms-euler-row-weight-floor).  The error scales as w_E^2, so each background is solved at w_E = 0.1, 0.03, 0.01
(continuation in w_E) and the figure takes w_E = 0.01, with |w(0.03) - w(0.01)| as the weight error.
Per background: axial and polar (2,2,0), closure p/En capped at 1/3, profile mask eta = 1e-6, Nz = 40 and 48,
Nchi = 8 (chi = 0.4) or 10 (chi = 0.8), relative to the same-grid redshifted local Kerr mode.
Jobs run MAXJ at a time and each starts only while >= 35% of memory is free (the 24 GB machine panicked on 27 Oct).
Logs: metrics/logs/ladder_weighted/<ladder>__<solution>__<lead>.log.   usage: python run_ladder_weighted.py [maxjobs]"""
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LOGS = REPO/'data'/'logs'/'ladder_weighted'
MAXJ = int(sys.argv[1]) if len(sys.argv) > 1 else 2
NCHI = {'ladder_undep_chi0.40': 8, 'ladder_undep_chi0.80': 10}
WES = ['0.1', '0.03', '0.01']
MIN_FREE = 35


def free_pct():
    out = subprocess.run(['memory_pressure'], capture_output=True, text=True).stdout
    m = re.search(r'free percentage: (\d+)%', out)
    return int(m[1]) if m else 0


def jobs():
    J = []
    for lad, nchi in NCHI.items():
        for d in sorted((REPO/'data'/'backgrounds'/lad).iterdir(), key=lambda p: float(p.name.split('Mh=')[1].split(',')[0])):
            if not (d/'qts.dat').exists():
                continue
            for lead in (5, 1):
                log = LOGS/f'{lad}__{d.name}__{lead}.log'
                if log.exists() and log.read_text().count('w/w_Kloc') >= 4*len(WES):
                    continue
                J.append((log, [sys.executable, str(HERE/'diag_weight.py'), str(d), str(nchi), '40 48', str(lead), 'cap',
                                *WES]))
    return J


def run(job):
    log, cmd = job
    time.sleep(5)
    while free_pct() < MIN_FREE:
        time.sleep(60)
    with open(log, 'w') as fh:
        rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=HERE,
                            env={**os.environ, 'OMP_NUM_THREADS': '2', 'VECLIB_MAXIMUM_THREADS': '2'}).returncode
    print(f'{time.strftime("%m-%d %H:%M:%S")} {log.name} exit {rc}', flush=True)


if __name__ == '__main__':
    LOGS.mkdir(parents=True, exist_ok=True)
    J = jobs()
    print(len(J), 'jobs', flush=True)
    with ThreadPoolExecutor(MAXJ) as ex:
        list(ex.map(run, J))
    print(time.strftime('%m-%d %H:%M:%S'), 'weighted ladder METRICS done', flush=True)
