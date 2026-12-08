"""Least-squares residual |f| at the converged root vs resolution: exponential decay means the collocated system is
consistent (vacuum); a plateau means it has no exact solution (e.g. frozen matter violating the Bianchi identity).
usage: python residual_floor.py Nchi "Nz ..." name w_guess_re w_guess_im"""
import sys

sys.path.insert(0, '..')
from dmqnm.background import library  # noqa: E402
from metrics_solver import Equations, Grid, coefficients, newton, quadratic_operator  # noqa: E402
import numerical_background as nb  # noqa: E402

Nchi, Nzs, name = int(sys.argv[1]), [int(n) for n in sys.argv[2].split()], sys.argv[3]
w0 = complex(float(sys.argv[4]), float(sys.argv[5]))
sol = [s for s in library() if s.name == name][0]
bg = nb.from_solution(sol)
eqs = Equations()
for Nz in Nzs:
    c = coefficients(eqs, bg, Grid(Nz, Nchi, 2, 'even'), dps=40, cache=name)
    for sector, lead in (('even', 1), ('odd', 5)):
        g = Grid(Nz, Nchi, 2, sector)
        w, v, hist = newton(*quadratic_operator(eqs, bg, g, coeffs=c), g, w0, lead=lead)
        print(f'RESID {name:44s} Nz={Nz:2d} Nchi={Nchi} {"polar" if lead == 1 else "axial"}: w = {w:.12f}  its={len(hist)}'
              f'  |f| = {hist[-1][1]:.2e}', flush=True)
