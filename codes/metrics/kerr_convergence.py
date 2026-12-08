"""Checkpoint 2: Kerr (l, m, n) = (2, 2, 0) against Leaver (qnm 0.4.4, kerr_220_reference.txt), convergence in
(Nz, Nchi), coefficients in mpmath (see precision_test.py for why).  One coefficient evaluation per (a, Nz, Nchi)
serves both sectors.  Appends to kerr_convergence.txt.

usage: python kerr_convergence.py dps "Nz,Nchi Nz,Nchi ..." spins...
"""
import sys
import time

import numpy as np

from metrics_solver import Equations, Grid, coefficients, kerr, newton, quadratic_operator

dps = int(sys.argv[1])
resolutions = [tuple(int(t) for t in pair.split(',')) for pair in sys.argv[2].split()]
spins = [float(a) for a in sys.argv[3:]]
ref = {round(a, 3): complex(re, im) for a, re, im in np.loadtxt('kerr_220_reference.txt')}
eqs = Equations()
log = open('kerr_convergence.txt', 'a')
for a in spins:
    bg = kerr(a)
    w_ref = ref[round(a, 3)]
    for Nz, Nchi in resolutions:
        t0 = time.time()
        c = coefficients(eqs, bg, Grid(Nz, Nchi, 2, 'even'), dps=dps)
        t1 = time.time()
        for sector, lead in (('even', 1), ('odd', 5)):
            grid = Grid(Nz, Nchi, 2, sector)
            w, v, hist = newton(*quadratic_operator(eqs, bg, grid, coeffs=c), grid, w_ref*1.01, lead=lead)
            line = (f'a={a:.2f} Nz={Nz:2d} Nchi={Nchi:2d} dps={dps} {"polar" if lead == 1 else "axial"}  '
                    f'w = {w.real:.14f} {w.imag:+.14f}i  |w-Leaver| = {abs(w - w_ref):.2e}  its={len(hist)}  '
                    f'(coeffs {t1 - t0:.0f} s, solve {time.time() - t1:.0f} s)')
            print(line, flush=True); log.write(line + '\n'); log.flush()
