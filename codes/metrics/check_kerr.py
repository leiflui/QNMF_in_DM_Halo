"""Checkpoints 1-2: Schwarzschild and Kerr (l, m, n) = (2, 2, 0) against Leaver (qnm 0.4.4 reference table).

usage: python check_kerr.py [N] [spins...]      (N = Nz = Nchi; default 12; spins default 0 0.3 0.6 0.8)
"""
import sys
import time

import numpy as np

from metrics_solver import Equations, Grid, kerr, newton, quadratic_operator

N = int(sys.argv[1]) if len(sys.argv) > 1 else 12
spins = [float(a) for a in sys.argv[2:]] or [0.0, 0.3, 0.6, 0.8]
ref = {round(a, 3): complex(re, im) for a, re, im in np.loadtxt('kerr_220_reference.txt')}
eqs = Equations()
print(f'loaded {len(eqs.keys)} coefficient expressions;  N = {N}')
for a in spins:
    bg = kerr(a)
    for sector, lead in (('even', 1), ('odd', 5)):
        t0 = time.time()
        grid = Grid(Nz=N, Nchi=N, m=2, sector=sector)
        D0, D1, D2 = quadratic_operator(eqs, bg, grid)
        t1 = time.time()
        w0 = ref[round(a, 3)]*(1 + 0.01)                     # start 1% away from the answer
        w, v, hist = newton(D0, D1, D2, grid, w0, lead=lead)
        t2 = time.time()
        err = abs(w - ref[round(a, 3)])
        print(f'a = {a:.2f} {"polar-led" if lead == 1 else "axial-led"} ({D0.shape[0]}x{D0.shape[1]}): '
              f'w = {w.real:.10f} {w.imag:+.10f}i   |w - Leaver| = {err:.2e}   '
              f'its = {len(hist)}, |f| = {hist[-1][1]:.1e}   (assembly {t1 - t0:.0f} s, Newton {t2 - t1:.0f} s)', flush=True)
