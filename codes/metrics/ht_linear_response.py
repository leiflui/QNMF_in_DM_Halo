"""Hartle-Thorne slope d w/dJ of the (2,2) mode by first-order perturbation theory about the STATIC solution.

Why: at J != 0 the polar fluid Newton iteration stops converging for Nz >= 50 (it wanders by ~5e-4 in 40 iterations),
so symmetric differences of two converged solves are unavailable.  The static solve converges well.  Differentiating
the Gauss-Newton normal equations  J^H D(w, J) v = 0  in J (J = [D_free, dD/dw v]) gives, up to a term proportional
to the residual (~1e-7, neglected),
    J (dv_free, dw) = - (dD/dJ) v,      dD/dJ = [D(w0, +dJ) - D(w0, -dJ)] / (2 dJ),
a single linear least-squares solve at the converged static (w0, v).  The row scaling of the operator changes with J;
that contributes (ds/dJ) (D v), also proportional to the residual, and is neglected with it.
USE dJ <= 1e-6, and Richardson on (2 dJ, dJ) (done below): the plain difference's error scales as dJ^2 with a
coefficient that grows as the innermost node nears the horizon (Cardoso halo, Nz = 64: -2.7e-6 in Im at dJ = 1e-6, 4x
smaller per halving; Richardson agrees with the independent 1D benchmark to 5e-8; metrics_solver.md section 14).  The lapse-form HT metric is exact only to O(J); its O(J^2) error (e.g. omega^2/A in g^phiphi) is
singular like J^2/(r - 2) at the horizon, so the operator is strongly non-linear in J once J^2 is comparable to the
distance of the innermost node from the horizon.  Vacuum (24,8) polar: dJ = 1e-3 gives a 1% error, 1e-4 gives 1.5e-4,
1e-5 and below converge to 0.12576616+0.00199587i, equal to the Kerr slope (a -> 0 limit) to ~1e-8; the axial slope
agrees with the polar one to 1e-8 (isospectrality at O(J)).  The same effect makes finite-J
Newton solves with J = 0.01 wander at Nz >= 50 (ht_polar_slope.py).
usage: python ht_linear_response.py dJ Nchi "Nz ..." lead(1 polar | 5 axial) [vacuum]"""
import sys

import numpy as np
import sympy as sp

from metrics_solver import Grid, newton, prolong
from static_background import hartle_thorne, R
import numerical_background as nb
import numeric_operator as no

dJ, Nchi = float(sys.argv[1]), int(sys.argv[2])
Nzs = [int(t) for t in sys.argv[3].split()]
lead = int(sys.argv[4])
vacuum = len(sys.argv) > 5 and sys.argv[5] == 'vacuum'
w_kerr = 0.373671684418 - 0.088962315689j
# Kerr (24,8), symmetric differences in a: 0.12577096 (a = 1e-2), 0.12576659 (3e-3), 0.12576621 (1e-3) -> a^2 limit:
kerr_slope = {1: 0.12576616 + 0.00199587j, 5: 0.12576616 + 0.00199587j}
if vacuum:
    G, Mh, fl, fluid = sp.Integer(0), 0.0, None, False
else:
    hern = (R - 2)**2/(100 + R)**2
    G = sp.Piecewise((0, R <= 3.3*(1 + 1e-9)), (hern*sp.exp(-3.3/(R - 3.3)), True))
    Mh, fl, fluid = 10.0, nb.matter_from_metric('ratio'), True
b0 = hartle_thorne(G, Mh, 0.0, fluid=fl)
bJ = {J: hartle_thorne(G, Mh, J, fluid=fl) for J in (dJ, -dJ, 2*dJ, -2*dJ)}
ePsiH = 4*b0.b/(2*b0.rp)
nfun = 9 if fluid else 6
sector = 'even' if lead == 1 else 'odd'
print(f'{"vacuum" if vacuum else "halo (Rc = 3.3, Mh = 10, a0 = 100), fluid"}, {"polar" if lead == 1 else "axial"}, '
      f'dJ = {dJ}, Nchi = {Nchi}, e^psiH = {ePsiH:.10f}', flush=True)


def at(Ds, w):
    return sum(w**p*Dp for p, Dp in enumerate(Ds))


w, v, gp = ePsiH*w_kerr, None, None
for Nz in Nzs:
    g = Grid(Nz, Nchi, 2, sector, nfun=nfun)
    D0 = no.operator(b0, g, fluid=fluid)
    w, v, h = newton(*D0, g, w, lead=lead, wtol=1e-12, maxit=40, v0=None if v is None else prolong(v, gp, g))
    gp = g
    fix = g.index[(lead, 0, 2)]
    free = np.array([i for i in range(D0[0].shape[1]) if i != fix])
    Dw = at(D0, w)
    dDw = sum(p*w**(p - 1)*Dp for p, Dp in enumerate(D0) if p)
    Jgn = np.hstack([Dw[:, free], (dDw @ v)[:, None]])
    Dd = {e: (at(no.operator(bJ[e], g, fluid=fluid), w) - at(no.operator(bJ[-e], g, fluid=fluid), w))/(2*e)
          for e in (dJ, 2*dJ)}
    dDJ = (4*Dd[dJ] - Dd[2*dJ])/3
    dx = np.linalg.lstsq(Jgn, -(dDJ @ v), rcond=None)[0]
    s = dx[-1]
    ref = ePsiH*kerr_slope[lead]
    print(f'  Nz={Nz}: w(0) = {w:.10f} (its={len(h)}, |f|={h[-1][1]:.1e})   dw/dJ = {s:.8f}   '
          f'/ (e^psiH * Kerr slope) - 1 = {s/ref - 1:+.4e}', flush=True)
