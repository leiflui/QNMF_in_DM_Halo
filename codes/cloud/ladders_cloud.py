"""Resumable fixed-spin ladders for the PRL spin figure, for Claude's cloud environment (30 Oct 2026).
Each item is chi[@a0/M_BH] (default a0 = 100 M_BH), with the v3 settings of the laptop queue (metrics/queue_ladders_v3.sh):
four steps M_halo/M_BH ~ (0.1, 1, 3, 10) x a0/100, inputs scaled by s = 1/sqrt(1 - chi^2), Nx = 200, Ny = 6,
DMQNM_CHITOL = 1e-2.  Solutions go to data/backgrounds/ladder_a<a0>_chi<chi>/ and logs to data/logs/<tag>.log (appended).
Resume: if a ladder already has saved solutions there, it restarts from the one with the largest input M_h through the
solver's restart interface (DMQNM_GUESS = that solution, DMQNM_WBC0 = its J/M_tot^2 = chi_BH/(1 + q)^2, DMQNM_MH0 = its
input M_h in solver units = qts[3] * 0.5/qts[0], DMQNM_Q0 = q = M_halo/M_BH) and runs only the steps above it.  A ladder
whose four steps are saved is skipped.  Runs up to --max ladders at once (one core each, ~3 GB each) and records each
start and exit in data/logs/cloud_ladders.out.  Sources ~/.julia_cloud_env (setup_julia_cloud.sh) for julia and Pkg.
usage (repository root):  python3 codes/cloud/ladders_cloud.py [--max 4] [--dry-run] chi[@a0] ...
e.g.  nohup python3 codes/cloud/ladders_cloud.py 0.1 0.2 0.4 0.6 0.8 0.9 0.8@300 > data/logs/cloud_ladders_driver.out 2>&1 &"""
import math
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SOLVER = REPO/'codes'/'solver'
OUT = REPO/'data'/'logs'/'cloud_ladders.out'


def plan(item):
    chi, a0m = (float(item.split('@')[0]), float(item.split('@')[1])) if '@' in item else (float(item), 100.0)
    s = 1/math.sqrt(1 - chi**2)
    mhs = [m*s*a0m/100 for m in (0.1, 1, 3, 10)]
    tag = f"ladder_a{a0m:g}_chi{item.split('@')[0]}"
    env = dict(DMQNM_CHI=f'{chi}', DMQNM_A0=f'{a0m*s:.6g}', DMQNM_RCUT='0', DMQNM_NX='200', DMQNM_NY='6',
               DMQNM_CHITOL='1e-2', DMQNM_RUNS=str(REPO/'data'/'backgrounds'/tag),
               DMQNM_WBC0=f'{chi/(1 + 0.1*a0m/100)**2:.6f}', OPENBLAS_NUM_THREADS='1', JULIA_NUM_THREADS='1')
    runs = REPO/'data'/'backgrounds'/tag
    saved = sorted((d for d in runs.glob('j=*') if (d/'qts.dat').exists()),
                   key=lambda d: float(open(d/'qts.dat').read().replace(',', ' ').split()[3]))
    remaining = mhs
    if saved:
        q = [float(v) for v in open(saved[-1]/'qts.dat').read().replace(',', ' ').split()]
        rh, Mhalo, Mhg, chibh = q[0], q[2], q[3], q[5]
        mh0 = Mhg*0.5/rh                                   # back to solver units (r_H = 1/2)
        env.update(DMQNM_GUESS=str(saved[-1]), DMQNM_WBC0=f'{chibh/(1 + Mhalo)**2:.8f}', DMQNM_MH0=f'{mh0:.8g}',
                   DMQNM_Q0=f'{Mhalo:.8g}')
        remaining = [m for m in mhs if m > mh0*(1 + 1e-3)]
    env['DMQNM_MHS'] = ','.join(f'{m:.6g}' for m in remaining)
    return tag, env, remaining, saved


def note(msg):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, 'a') as fh:
        fh.write(time.strftime('%m-%d %H:%M ') + msg + '\n')
    print(time.strftime('%m-%d %H:%M ') + msg, flush=True)


def launch(tag, env):
    envf = Path.home()/'.julia_cloud_env'
    pre = f'source "{envf}"; ' if envf.exists() else ''
    log = REPO/'data'/'logs'/f'{tag}.log'
    cmd = f'{pre}exec julia --project=. gen_continuation_spin.jl >> "{log}" 2>&1'
    return subprocess.Popen(['bash', '-c', cmd], cwd=SOLVER, env={**os.environ, **env})


if __name__ == '__main__':
    a = sys.argv[1:]
    mx = int(a[a.index('--max') + 1]) if '--max' in a else 4
    items = [x for i, x in enumerate(a) if not x.startswith('--') and (i == 0 or a[i - 1] != '--max')]
    queue = []
    for it in items:
        tag, env, rem, saved = plan(it)
        print(f'{tag}: {len(saved)} saved, remaining input M_h = {[round(m, 4) for m in rem]}'
              + (f"  restart from {saved[-1].name}, WBC0 = {env['DMQNM_WBC0']}, MH0 = {env['DMQNM_MH0']}" if saved else ''))
        if rem:
            queue.append((tag, env))
    if '--dry-run' in a:
        sys.exit(0)
    running = {}
    while queue or running:
        for tag, pr in list(running.items()):
            if pr.poll() is not None:
                note(f'{tag} exit {pr.returncode}')
                del running[tag]
        while queue and len(running) < mx:
            tag, env = queue.pop(0)
            note(f"{tag} start, input M_h {env['DMQNM_MHS']}" + (' (restart)' if 'DMQNM_GUESS' in env else ''))
            running[tag] = launch(tag, env)
        time.sleep(60)
    note('all ladders done')
