"""Does the ZAMO phase factor (numerical_background.zamo_phase) rescue the halo solve?  Same grid and coefficients,
with and without the factor, from the redshifted-local-Kerr guess.   usage: python halo_phase_test.py Nz Nchi name"""
import sys

import numpy as np

sys.path.insert(0, '..')
from dmqnm.background import library  # noqa: E402
from metrics_solver import Equations, Grid, coefficients, newton, quadratic_operator  # noqa: E402
import numerical_background as nb  # noqa: E402

Nz, Nchi, name = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
sol = [s for s in library() if s.name == name][0]
bg = nb.from_solution(sol)
w_ref = 0.45268905 - 0.06959689j
eqs = Equations()
c = coefficients(eqs, bg, Grid(Nz, Nchi, 2, 'even'), dps=40, cache=name)
for label, ph in (('no factor', None), ('ZAMO factor', nb.zamo_phase(bg))):
    for sector, lead in (('even', 1), ('odd', 5)):
        g = Grid(Nz, Nchi, 2, sector)
        w, v, hist = newton(*quadratic_operator(eqs, bg, g, coeffs=c, phase=ph), g, w_ref, lead=lead)
        free = [hh[1] for hh in hist]
        print(f'Nz={Nz} Nchi={Nchi} {label:11s} {"polar" if lead == 1 else "axial"}: w = {w:.10f}  w/w_ref-1 = {w/w_ref-1:+.3e}'
              f'  its={len(hist)}  |f| first/last = {free[0]:.1e}/{free[-1]:.1e}', flush=True)
