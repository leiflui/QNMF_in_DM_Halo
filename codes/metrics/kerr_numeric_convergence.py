"""Kerr (2,2,0) with the numerical operator (numeric_operator.py, double precision, the code used for every halo run)
against Leaver (kerr_220_reference.txt, qnm 0.4.4), polar-led and axial-led, over spin and resolution.
Writes ../../data/tables/kerr_numeric_convergence.csv.
usage: python kerr_numeric_convergence.py "a ..." "Nz,Nchi ..." """
import csv
import sys

import numpy as np

from metrics_solver import Grid, kerr, newton
import numeric_operator as no

spins = [float(t) for t in sys.argv[1].split()]
grids = [tuple(int(v) for v in t.split(',')) for t in sys.argv[2].split()]
tab = np.loadtxt('kerr_220_reference.txt')
ref = {round(r[0], 6): r[1] + 1j*r[2] for r in tab}
rows = []
for a in spins:
    bg, wL = kerr(a), ref[round(a, 6)]
    for Nz, Nchi in grids:
        errs = {}
        for sector, lead in (('even', 1), ('odd', 5)):
            g = Grid(Nz, Nchi, 2, sector)
            w = newton(*no.operator(bg, g), g, wL*(1 + 1e-4), lead=lead, wtol=1e-14, maxit=40)[0]
            errs[lead] = abs(w - wL)
        rows.append(dict(a=a, Nz=Nz, Nchi=Nchi, err_polar=errs[1], err_axial=errs[5]))
        print(f'a={a:.2f} ({Nz},{Nchi}): |w - Leaver| polar {errs[1]:.1e}  axial {errs[5]:.1e}', flush=True)
with open('../../data/tables/kerr_numeric_convergence.csv', 'w', newline='') as fh:
    w_ = csv.DictWriter(fh, fieldnames=list(rows[0])); w_.writeheader(); w_.writerows(rows)
