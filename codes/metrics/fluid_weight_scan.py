"""Static cluster (Mh = 10, a0 = 100, undepleted): 2D fluid-closure QNMs with the displacement weighted by
W = En/(En + ec), ec = xi_weight * max En, against the 1D references; convergence in Nz and in xi_weight.
usage: python fluid_weight_scan.py "xi_weight ..." "Nz ..."    (xi_weight 0 = no weight)"""
import sys

import numpy as np

from metrics_solver import Grid, newton, prolong
from static_background import static_cluster, R
import numerical_background as nb
import numeric_operator as no

xws = [float(t) for t in sys.argv[1].split()]
Nzs = [int(t) for t in sys.argv[2].split()]
bg = static_cluster((R - 2)**2/(100 + R)**2, 10.0, fluid=nb.matter_from_metric('ratio'))
w_red = 4*bg.b/(2*bg.rp)*(0.373671684418 - 0.088962315689j)
refs = {5: 1.133e-3 + 6.719e-4j, 1: 1.231e-3 + 9.768e-4j}
for xw in xws:
    for sector, lead in (('odd', 5), ('even', 1)):
        w, v, gp = w_red, None, None
        for Nz in Nzs:
            g = Grid(Nz, 2, 2, sector, nfun=9)
            D = no.operator(bg, g, fluid=True, xi_weight=xw or None)
            w, v, h = newton(*D, g, w, lead=lead, wtol=1e-10, maxit=40, v0=None if v is None else prolong(v, gp, g))
            k = np.array([u[0] for u in g.unknowns]); n = np.array([u[1] for u in g.unknowns])
            tail = np.abs(v[(k >= 7) & (n > Nz - 10)]).max()
            print(f'xi_weight={xw:g} {"axial" if lead == 5 else "polar"} Nz={Nz}: w/w_red - 1 = {w/w_red - 1:+.4e} (1D {refs[lead]:+.4e})  '
                  f'its={len(h)} |f|={h[-1][1]:.1e} fluid tail {tail:.1e}', flush=True)
            gp = g
