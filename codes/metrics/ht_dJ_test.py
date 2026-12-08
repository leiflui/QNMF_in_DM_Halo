"""dJ dependence of the METRICS linear-response slope on the HT-extended Cardoso halo (the plain symmetric difference
has a dJ^2 truncation error that grows as nodes approach the horizon, and a round-off error ~ eps/dJ).
usage: python ht_dJ_test.py M a0 Nz Nchi "dJ ..." """
import sys

import numpy as np

from metrics_solver import Grid, newton
from static_background import hartle_thorne, R
import numerical_background as nb
import numeric_operator as no
from ht_cardoso_metrics import density_mask, at  # noqa (module guarded below)

M, a0, Nz, Nchi = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
dJs = [float(t) for t in sys.argv[5].split()]
G = (R - 2)**2/(a0 + R)**2
fl = nb.matter_from_metric('ratio', mask=density_mask(M, a0, 1e-6))
b0 = hartle_thorne(G, M, 0.0, fluid=fl)
b0.peel = b0.peel_exact
g = Grid(Nz, Nchi, 2, 'odd', nfun=9)
D0 = no.operator(b0, g, fluid=True)
eH = 4*b0.b/(2*b0.rp)
w, v, hh = newton(*D0, g, eH*(0.373671684418 - 0.088962315689j), lead=5, wtol=1e-12, maxit=40)
fix = g.index[(5, 0, 2)]
free = np.array([i for i in range(len(v)) if i != fix])
Jg = np.hstack([at(D0, w)[:, free], (sum(p*w**(p - 1)*Dp for p, Dp in enumerate(D0) if p) @ v)[:, None]])
print(f'M={M:g} a0={a0:g} (Nz,Nchi)=({Nz},{Nchi}): w0 = {w:.10f} |f|={hh[-1][1]:.1e}', flush=True)
Dd = {}
for dJ in dJs:
    ops = []
    for J in (dJ, -dJ):
        b = hartle_thorne(G, M, J, fluid=fl)
        b.peel = b.peel_exact
        ops.append(at(no.operator(b, g, fluid=True), w))
    Dd[dJ] = (ops[0] - ops[1])/(2*dJ)
    s = np.linalg.lstsq(Jg, -(Dd[dJ] @ v), rcond=None)[0][-1]
    print(f'  dJ={dJ:.1e}: dw/dJ = {s:.10f}', flush=True)
for d in dJs:
    if d/2 in Dd:
        s = np.linalg.lstsq(Jg, -(((4*Dd[d/2] - Dd[d])/3) @ v), rcond=None)[0][-1]
        print(f'  Richardson ({d:.1e}, {d/2:.1e}): dw/dJ = {s:.10f}', flush=True)
