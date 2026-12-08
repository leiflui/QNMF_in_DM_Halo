"""Hartle-Thorne O(J) splitting of the polar-led (2,2) mode on the smooth-cut halo (Rc = 3.3, Mh = 10, a0 = 100), fluid
closure, with continuation in Nz and the eigenvector prolonged (a cold start at high Nz lands on wrong roots).
usage: python ht_polar_slope.py dJ Nchi "Nz ..." """
import sys

import numpy as np
import sympy as sp

from metrics_solver import Grid, newton, prolong
from static_background import hartle_thorne, R
import numerical_background as nb
import numeric_operator as no

dJ, Nchi = float(sys.argv[1]), int(sys.argv[2])
Nzs = [int(t) for t in sys.argv[3].split()]
w0 = 0.373671684418 - 0.088962315689j
kerr_slope = 0.12577096 + 0.00199631j                      # polar = axial for Kerr (ht_slope_test.py)
hern = (R - 2)**2/(100 + R)**2
G = sp.Piecewise((0, R <= 3.3*(1 + 1e-9)), (hern*sp.exp(-3.3/(R - 3.3)), True))
fl = nb.matter_from_metric('ratio')
res = {}
for sgn in (+1, -1):
    bg = hartle_thorne(G, 10.0, sgn*dJ, fluid=fl)
    ePsiH = 4*bg.b/(2*bg.rp)
    w, v, gp = ePsiH*w0, None, None
    for Nz in Nzs:
        g = Grid(Nz, Nchi, 2, 'even', nfun=9)
        w, v, h = newton(*no.operator(bg, g, fluid=True), g, w, lead=1, wtol=1e-12, maxit=40,
                         v0=None if v is None else prolong(v, gp, g))
        gp = g
        res[(sgn, Nz)] = w
        print(f'  J = {sgn*dJ:+.3f} Nz={Nz}: w = {w:.10f}  its={len(h)} |f|={h[-1][1]:.1e}', flush=True)
for Nz in Nzs:
    s = (res[(1, Nz)] - res[(-1, Nz)])/(2*dJ)
    print(f'polar fluid Nz={Nz}: dw/dJ = {s:.8f}   / (e^psiH * vacuum slope) - 1 = {s/(ePsiH*kerr_slope) - 1:+.4e}', flush=True)
