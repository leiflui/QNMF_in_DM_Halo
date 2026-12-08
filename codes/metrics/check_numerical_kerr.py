"""Checkpoint 3: Kerr supplied numerically, i.e. the vacuum solutions of Fernandes' library (Chebyshev series in
quasi-isotropic coordinates) mapped to the notebook's coordinates by numerical_background.py, against Leaver.
The same METRICS grid is run on analytic Kerr alongside, so any difference is the background pipeline's.

usage: python check_numerical_kerr.py dps "Nz,Nchi ..."
"""
import sys

import numpy as np

sys.path.insert(0, '..')
from dmqnm.background import library  # noqa: E402
from metrics_solver import Equations, Grid, coefficients, kerr, newton, quadratic_operator  # noqa: E402
import numerical_background as nb  # noqa: E402

dps = int(sys.argv[1])
resolutions = [tuple(int(t) for t in pair.split(',')) for pair in sys.argv[2].split()]
ref = {round(a, 3): complex(re, im) for a, re, im in np.loadtxt('kerr_220_reference.txt')}
eqs = Equations()
vacua = [s for s in library() if s.is_vacuum and s.qts['chi'] > 0]
log = open('numerical_kerr.txt', 'a')
for sol in vacua:
    a = sol.qts['chi']
    w_ref = ref[round(a, 3)]
    for Nz, Nchi in resolutions:
        res = {}
        for label, bg in (('numerical', nb.from_solution(sol)), ('analytic', kerr(a))):
            c = coefficients(eqs, bg, Grid(Nz, Nchi, 2, 'even'), dps=dps)
            for sector, lead in (('even', 1), ('odd', 5)):
                g = Grid(Nz, Nchi, 2, sector)
                res[(label, lead)] = newton(*quadratic_operator(eqs, bg, g, coeffs=c), g, w_ref*1.01, lead=lead)[0]
        for lead in (1, 5):
            wn, wa = res[('numerical', lead)], res[('analytic', lead)]
            line = (f'{sol.name:42s} Nz={Nz:2d} Nchi={Nchi:2d} {"polar" if lead == 1 else "axial"}  '
                    f'|w_num - Leaver| = {abs(wn - w_ref):.2e}   |w_analytic - Leaver| = {abs(wa - w_ref):.2e}   '
                    f'|w_num - w_analytic| = {abs(wn - wa):.2e}')
            print(line, flush=True); log.write(line + '\n'); log.flush()
