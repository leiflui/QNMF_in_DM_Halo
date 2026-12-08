"""Do the explicit fluid equations of motion (numeric_operator euler=True) remove the spurious near-roots?
Static cluster, 2D fluid closure, continuation in Nz with the prolonged eigenvector, against the 1D references.
usage: python euler_rows_test.py Mh a0 cut "Nz ..."        (cut 0: undepleted Hernquist; else depletion radius)"""
import sys

import numpy as np
import sympy as sp

from metrics_solver import Grid, newton, prolong
from static_background import static_cluster, R
import numerical_background as nb
import numeric_operator as no

Mh, a0, cut = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
Nzs = [int(t) for t in sys.argv[4].split()]
hern = (R - 2)**2/(a0 + R)**2
G = hern if cut == 0 else sp.Piecewise((0, R <= cut), (hern*(1 - cut/R)**8, True))
bg = static_cluster(G, Mh, fluid=nb.matter_from_metric('ratio'))
w_red = 4*bg.b/(2*bg.rp)*(0.373671684418 - 0.088962315689j)
print(f'Mh={Mh} a0={a0} cut={cut}: w_red={w_red:.10f}', flush=True)
for sector, lead in (('odd', 5), ('even', 1)):
    w, v, gp = w_red, None, None
    for Nz in Nzs:
        g = Grid(Nz, 2, 2, sector, nfun=9)
        D = no.operator(bg, g, fluid=True, euler=True)
        w, v, h = newton(*D, g, w, lead=lead, wtol=1e-10, maxit=40, v0=None if v is None else prolong(v, gp, g))
        k = np.array([u[0] for u in g.unknowns]); n = np.array([u[1] for u in g.unknowns])
        tail = np.abs(v[(k >= 7) & (n > Nz - 10)]).max(); head = np.abs(v[(k >= 7) & (n < 10)]).max()
        print(f'  {"axial" if lead == 5 else "polar"} Nz={Nz}: w/w_red - 1 = {w/w_red - 1:+.4e}  its={len(h)} |f|={h[-1][1]:.1e}'
              f'  fluid coef head/tail {head:.1e}/{tail:.1e}', flush=True)
        gp = g
