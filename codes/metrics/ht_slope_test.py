"""Hartle-Thorne sanity check for spinning holes: the O(J) splitting d w/dJ of the (l, m) = (2, 2) mode.
(1) vacuum: HT background (frame dragging only) vs our validated Kerr solver, symmetric differences in J = +-dJ;
(2) halo (smooth cut just outside the light ring, Mh = 10, a0 = 100, Rc = 3.3): slope with the fluid closure and with
    frozen matter, both sectors; compared with the pure-redshift expectation e^{psi_H} * (vacuum slope).
usage: python ht_slope_test.py dJ "Nz,Nchi (vacuum)" "Nz,Nchi (halo)" """
import sys

import numpy as np
import sympy as sp

from metrics_solver import Grid, kerr, newton
from static_background import hartle_thorne, R
import numerical_background as nb
import numeric_operator as no

dJ = float(sys.argv[1])
Nzv, Nchiv = (int(t) for t in sys.argv[2].split(','))
Nzh, Nchih = (int(t) for t in sys.argv[3].split(','))
w0 = 0.373671684418 - 0.088962315689j


def solve(bg, Nz, Nchi, lead, guess, fluid=False):
    g = Grid(Nz, Nchi, 2, 'even' if lead == 1 else 'odd', nfun=9 if fluid else 6)
    return newton(*no.operator(bg, g, fluid=fluid), g, guess, lead=lead, wtol=1e-12, maxit=40)[0]


print(f'(1) vacuum, dJ = {dJ}, grid ({Nzv},{Nchiv})', flush=True)
slope_vac = {}
for lead in (1, 5):
    wp = solve(hartle_thorne(sp.Integer(0), 0.0, +dJ), Nzv, Nchiv, lead, w0)
    wm = solve(hartle_thorne(sp.Integer(0), 0.0, -dJ), Nzv, Nchiv, lead, w0)
    kp = solve(kerr(+dJ), Nzv, Nchiv, lead, w0)
    km = solve(kerr(-dJ), Nzv, Nchiv, lead, w0)
    s_ht, s_k = (wp - wm)/(2*dJ), (kp - km)/(2*dJ)
    slope_vac[lead] = s_k
    print(f'  {"polar" if lead == 1 else "axial"}: dw/dJ  HT = {s_ht:.8f}   Kerr = {s_k:.8f}   |HT/Kerr - 1| = {abs(s_ht/s_k - 1):.1e}',
          flush=True)

print(f'(2) halo (smooth cut Rc = 3.3, Mh = 10, a0 = 100), grid ({Nzh},{Nchih})', flush=True)
hern = (R - 2)**2/(100 + R)**2
G = sp.Piecewise((0, R <= 3.3*(1 + 1e-9)), (hern*sp.exp(-3.3/(R - 3.3)), True))
fl = nb.matter_from_metric('ratio')
bp, bm = hartle_thorne(G, 10.0, +dJ, fluid=fl), hartle_thorne(G, 10.0, -dJ, fluid=fl)
ePsiH = 4*bp.b/(2*bp.rp)
for lead in (5, 1):
    for fluid in (True, False):
        wp = solve(bp, Nzh, Nchih, lead, ePsiH*w0, fluid)
        wm = solve(bm, Nzh, Nchih, lead, ePsiH*w0, fluid)
        s = (wp - wm)/(2*dJ)
        print(f'  {"axial" if lead == 5 else "polar"} {"fluid " if fluid else "frozen"}: dw/dJ = {s:.8f}   '
              f'/ (e^psiH * vacuum slope) - 1 = {s/(ePsiH*slope_vac[lead]) - 1:+.4e}   (w(0) ~ {(wp + wm)/2:.8f})', flush=True)
