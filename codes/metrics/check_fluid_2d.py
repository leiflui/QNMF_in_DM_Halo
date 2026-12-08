"""Validation of the 2D fluid-closure METRICS (run_generator_fluid.wls -> eqs_fluid_coeffs.json):
  (1) vacuum Kerr a = 0.6 must give Leaver (the fluid displacement drops out);
  (2) the static Einstein cluster (M_h = 10, a0 = 100; undepleted and cut at 4M) must reproduce the independent 1D
      results: axial-led vs scripts/axial_qnm_static.py (Cardoso master equation = consistent axial closure) and
      polar-led vs static_fluid/polar_solver.py (closure cs = p_t/e), both relative to w_red = e^{psi_H} w_Schw.
usage: python check_fluid_2d.py "Nz,Nchi ..."
"""
import sys

import numpy as np
import sympy as sp

sys.path.insert(0, '..')
from metrics_solver import Equations, Grid, coefficients, kerr, newton, quadratic_operator  # noqa: E402
from static_background import static_cluster, R  # noqa: E402
import numerical_background as nb  # noqa: E402

res = [tuple(int(t) for t in p.split(',')) for p in sys.argv[1].split()]
eqs = Equations('eqs_fluid_coeffs.json')
print(f'{len(eqs.keys)} coefficient pieces', flush=True)
w06 = 0.494044781781 - 0.083765202161j
for Nz, Nchi in res:
    bg = kerr(0.6)
    c = coefficients(eqs, bg, Grid(Nz, Nchi, 2, 'even', nfun=9), dps=40, cache='kerr0.6')
    for sector, lead in (('even', 1), ('odd', 5)):
        g = Grid(Nz, Nchi, 2, sector, nfun=9)
        w, v, h = newton(*quadratic_operator(eqs, bg, g, coeffs=c), g, w06*1.01, lead=lead, wtol=1e-11)
        print(f'Kerr a=0.6 ({Nz},{Nchi}) {"polar" if lead == 1 else "axial"}: |w - Leaver| = {abs(w - w06):.2e}  its={len(h)} |f|={h[-1][1]:.1e}', flush=True)

a0, Mh = 100, 10.0
hern = (R - 2)**2/(a0 + R)**2
ref1d = {'no cut': (1.133e-3 + 6.719e-4j, 1.231e-3 + 9.768e-4j), 'cut 4M': (-3.4e-6 - 8.2e-6j, 4.9e-8 + 2.69e-6j)}
w_schw = 0.373671684418 - 0.088962315689j
for name, G in (('no cut', hern), ('cut 4M', sp.Piecewise((0, R <= 4), (hern*(1 - 4/R)**8, True)))):
    bg = static_cluster(G, Mh, fluid=nb.matter_from_metric('ratio'))
    w_red = np.exp(np.log(bg.b/(2*bg.rp)*4))*w_schw                 # e^{psi_H} = 4 kappa
    for Nz, Nchi in res:
        c = coefficients(eqs, bg, Grid(Nz, 2, 2, 'even', nfun=9), dps=40, cache=f'static-{name}-{Mh}-{a0}')
        for sector, lead in (('even', 1), ('odd', 5)):
            g = Grid(Nz, 2, 2, sector, nfun=9)
            w, v, h = newton(*quadratic_operator(eqs, bg, g, coeffs=c), g, w_red, lead=lead, wtol=1e-11)
            r1 = ref1d[name][0 if lead == 5 else 1]
            print(f'static {name} (Nz={Nz}, Nchi=2) {"polar" if lead == 1 else "axial"}: w/w_red - 1 = {w/w_red - 1:+.4e}   '
                  f'1D reference {r1:+.4e}   its={len(h)} |f|={h[-1][1]:.1e}', flush=True)
