"""Memory budget for the halo runs (28 Oct 2026), macOS and Linux.
macOS: the 'free percentage' of memory_pressure counts compressed memory as available and let the jobs overcommit the
24 GB laptop (10 GB of swap with the disk 97% full, the state of the 27 Oct kernel panic), so the budget sums TRUE
footprints (footprint -p: compressed and swapped pages included).  Linux (a cloud VM): resident sizes from /proc and
MemAvailable from /proc/meminfo.  Heavy processes: the Julia solver (gen_continuation_spin.jl, gen_refine.jl) and METRICS
(diag_weight.py, fig1_mode_solve.py).  The budget defaults to 15 GB (the laptop); set DMQNM_BUDGET_GB on a bigger machine.
usage: python mem_budget.py <job_GB> [budget_GB]   -> exit 0 if the job fits, 1 if not (prints the current total)"""
import os
import platform
import re
import subprocess
import sys

PATTERN = 'gen_continuation_spin.jl|gen_refine.jl|diag_weight.py|fig1_mode_solve.py'
LINUX = platform.system() == 'Linux'
BUDGET = float(os.environ.get('DMQNM_BUDGET_GB', '15'))


def _pids():
    return subprocess.run(['pgrep', '-f', PATTERN], capture_output=True, text=True).stdout.split()


def heavy_gb():
    tot = 0.0
    for p in _pids():
        if LINUX:
            try:
                m = re.search(r'VmRSS:\s*(\d+)\s*kB', open(f'/proc/{p}/status').read())
            except OSError:
                continue
            tot += int(m[1])/1048576 if m else 0.0
        else:
            out = subprocess.run(['footprint', '-p', p], capture_output=True, text=True).stdout
            m = re.search(r'Footprint:\s*([0-9.]+)\s*(KB|MB|GB)', out)
            if m:
                tot += float(m[1])*{'KB': 1/1048576, 'MB': 1/1024, 'GB': 1.0}[m[2]]
    return tot


def free_pct():
    if LINUX:
        info = dict(re.findall(r'(\w+):\s*(\d+)', open('/proc/meminfo').read()))
        return int(100*int(info['MemAvailable'])/int(info['MemTotal']))
    out = subprocess.run(['memory_pressure'], capture_output=True, text=True).stdout
    m = re.search(r'free percentage: (\d+)%', out)
    return int(m[1]) if m else 0


def fits(job_gb, budget_gb=None):
    return heavy_gb() + job_gb <= (budget_gb or BUDGET) and free_pct() >= 25


if __name__ == '__main__':
    job = float(sys.argv[1])
    budget = float(sys.argv[2]) if len(sys.argv) > 2 else BUDGET
    h = heavy_gb()
    print(f'heavy footprint {h:.1f} GB + job {job:.1f} GB vs budget {budget:.1f} GB; {free_pct()}% of memory free')
    sys.exit(0 if h + job <= budget else 1)
