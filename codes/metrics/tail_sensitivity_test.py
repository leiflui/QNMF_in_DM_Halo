"""Is the METRICS scatter on the rotating halo backgrounds (~1.5e-6 x M_halo/M_BH, irregular in Nz) caused by the
unconverged tail of the background's Chebyshev series?  The halo part of the v3 backgrounds decays only as ~n^-13
(the (1 - rc/r)^12 cutoff is C^11) and plateaus at ~1e-12 x (M_h/0.14) near n = 200.  Zero the coefficients with
n >= Ncut and redo the polar (fluid, masked) mode: if the result moves by ~the scatter, the tail is the noise source.
usage: python tail_sensitivity_test.py <solution dir> w_ref "Ncut ..." "Nz ..." """
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dmqnm.background import load  # noqa: E402
from metrics_solver import Grid, newton  # noqa: E402
import numerical_background as nb  # noqa: E402
import numeric_operator as no  # noqa: E402

wK = complex(sys.argv[2].replace(' ', ''))
cuts = [int(t) for t in sys.argv[3].split()]
Nzs = [int(t) for t in sys.argv[4].split()]
for Ncut in cuts:
    sol = load(Path(sys.argv[1]))
    for k in sol.coef:
        sol.coef[k] = sol.coef[k].copy()
        sol.coef[k][Ncut:] = 0.0
    sol._dcoef.clear()
    mask = nb.profile_mask(sol, 5.11, 12)
    bg = nb.from_solution(sol, fluid=nb.matter_from_metric('ratio', mask=mask))
    for Nz in Nzs:
        g = Grid(Nz, 10, 2, 'even', nfun=9)
        w, v, h = newton(*no.operator(bg, g, fluid=True), g, wK, lead=1, wtol=1e-10, maxit=40)
        print(f'  Ncut={Ncut} Nz={Nz}: polar fluid w/w_Kloc - 1 = {w/wK - 1:+.4e}  |f|={h[-1][1]:.1e}', flush=True)
