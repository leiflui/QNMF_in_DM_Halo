"""2D fluid-closure METRICS (numeric_operator, double) on the static Einstein cluster vs the independent 1D results.
usage: python check_fluid_numeric.py Mh a0 cut "Nz ..."     (cut: 0 = none, else the depletion radius in m_H units)"""
import sys
import time

import numpy as np
import sympy as sp

from metrics_solver import Grid, newton
from static_background import static_cluster, R
import numerical_background as nb
import numeric_operator as no

Mh, a0, cut = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
Nzs = [int(n) for n in sys.argv[4].split()]
hern = (R - 2)**2/(a0 + R)**2
G = hern if cut == 0 else sp.Piecewise((0, R <= cut), (hern*(1 - cut/R)**8, True))
bg = static_cluster(G, Mh, fluid=nb.matter_from_metric('ratio'))
w_schw = 0.373671684418 - 0.088962315689j
w_red = 4*bg.b/(2*bg.rp)*w_schw
print(f'static cluster Mh={Mh} a0={a0} cut={cut}: M_tot={bg.M:.6f}, kappa={bg.b/(2*bg.rp):.8f}, w_red={w_red:.10f}', flush=True)
for Nz in Nzs:
    for sector, lead in (('odd', 5), ('even', 1)):
        for fluid in ((True,) if "--fluid-only" in sys.argv else (True, False)):
            g = Grid(Nz, 2, 2, sector, nfun=9 if fluid else 6)
            t0 = time.time(); D = no.operator(bg, g, fluid=fluid); t1 = time.time()
            w, v, h = newton(*D, g, w_red, lead=lead, wtol=1e-10, maxit=40)
            print(f'  Nz={Nz} {"axial" if lead == 5 else "polar"} {"fluid " if fluid else "frozen"}: w/w_red - 1 = {w/w_red - 1:+.4e}  '
                  f'its={len(h)} |f|={h[-1][1]:.1e}  (build {t1 - t0:.0f} s)', flush=True)
