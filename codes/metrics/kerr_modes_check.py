"""METRICS with the numerical operator on Kerr for modes beyond (2,2,0) (29 Oct 2026): (3,3,0) and the overtone (2,2,1),
axial-led and polar-led, against Leaver (kerr_<lmn>_reference.txt), over N_z at the production N_chi.  The check that
must pass before these modes are run on the halo backgrounds.
usage: python kerr_modes_check.py l,m,n chi [Nz ...]      e.g.  python kerr_modes_check.py 2,2,1 0.8 32 40 48"""
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

MET = Path(__file__).resolve().parent
sys.path.insert(0, str(MET))
from metrics_solver import Grid, kerr, newton  # noqa: E402
import numeric_operator as no  # noqa: E402

l, m, n = (int(v) for v in sys.argv[1].split(','))
chi = float(sys.argv[2])
Nzs = [int(v) for v in sys.argv[3:]] or [32, 40, 48]
WTOL = float(os.environ.get('DMQNM_WTOL', '1e-13'))
tab = np.loadtxt(MET/f'kerr_{l}{m}{n}_reference.txt')
ref = complex(CubicSpline(tab[:, 0], tab[:, 1])(chi), CubicSpline(tab[:, 0], tab[:, 2])(chi))
exact = (tab[:, 0] == chi).any()
nchi = 8 if chi <= 0.5 else 10 if chi <= 0.8 else 12
bg = kerr(chi)
for lead, sector, name in ((5, 'odd', 'axial'), (1, 'even', 'polar')):
    v = None
    for Nz in Nzs:
        t0 = time.time()
        g = Grid(Nz, nchi, m, sector)
        w, v, h = newton(*no.operator(bg, g), g, ref*(1 + 1e-3), lead=lead, wtol=WTOL, maxit=40)
        print(f'({l},{m},{n}) chi={chi} {name} (Nz,Nchi)=({Nz},{nchi}): w = {w:.12f}  |w/w_Leaver - 1| = {abs(w/ref - 1):.2e}'
              f'{"" if exact else " (spline ref)"}  its={len(h)}  {time.time() - t0:.0f} s', flush=True)
