"""Axial-led (2,2,1) on the (2,2,0) fit's backgrounds: areal radial basis on the complex contour, two jobs at a time.
Settings of the 13 Nov sweep: ISO=0 (areal u = r_+/r), SHIFT=auto (map in r - (M - 1)), REMAP=1 (background series
re-expanded in the Moebius variable off the axis), ETA=1e-14 (no density mask), dense Kerr reference, rm = 25,
theta = 0.9, N_z 48 56 (and 64 for C > 0.05), N_chi 8 (10 above chi = 0.65), w_E = 0.003.
One output per background in data/logs/spin_metrics_221_axial; a finished file is skipped on a rerun."""
import csv, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).parent; CS = HERE
REPO = Path(__file__).resolve().parents[3]
OUT = REPO/'data'/'logs'/'spin_metrics_221_axial'; OUT.mkdir(parents=True, exist_ok=True)
rows = [r for r in csv.DictReader(open(REPO/'data'/'tables'/'halo_220_points.csv'))
        if r['sector'] == 'axial' and float(r['C']) >= 0.005 and float(r['a0']) <= 200 and float(r['chi']) <= 0.85]
rows.sort(key=lambda r: (float(r['chi']) > 0.65, -float(r['C']), float(r['chi'])))   # low spins first (cheaper), heaviest first
env = dict(os.environ, OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', VECLIB_MAXIMUM_THREADS='4')
def job(r):
    out = OUT/f"{r['ladder']}__{r['solution']}__ax.out"
    if out.exists() and 'finished' in out.read_text():
        return
    nchi = '10' if float(r['chi']) > 0.65 else '8'
    d = REPO/'data'/'backgrounds'/r['ladder']/r['solution']
    nzs = '48 56 64' if float(r['C']) > 0.05 else '48 56'
    cmd = [sys.executable, str(CS/'cs_julia.py'), str(d), '1', nchi, '6', '0.9', '25', '2', nzs, '5', '0.003',
           'ISO=0', 'ETA=1e-14', 'SHIFT=auto', 'REMAP=1', f'KERRTAB={REPO/"data"/"tables"/"kerr_221_dense.txt"}']
    t0 = time.time()
    with open(out, 'w') as fh:
        subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=str(CS))
    with open(OUT/'sweep.log', 'a') as fh:
        fh.write(f"{time.strftime('%H:%M:%S')} done {out.name} in {time.time() - t0:.0f}s\n")
with ThreadPoolExecutor(2) as ex:
    list(ex.map(job, rows))
print('queue done', len(rows))
