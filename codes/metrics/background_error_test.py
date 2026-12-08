"""How much does a smooth error in the background metric get amplified?  (Decides whether numerical, double-precision
backgrounds can be used; Fernandes' series carry truncation errors ~1e-12.)

Schwarzschild with G_i -> G_i (1 + eps w(r) p_i(r, chi)), p_i smooth and O(1), and the asymptotic factor left at its
Schwarzschild values (M, rp, b), as it would be for a numerical background whose M, kappa carry the same error:
    window 'flat':      w = 1                                    (error does not decay: G1 -> 1 + O(eps) at infinity,
                                                                  kappa off by O(eps) and chi-dependent at the horizon)
    window 'decaying':  w = ((1+z)/2)^2 (1-z)/2  ~ 1/r^2 at infinity, ~(r - rp) at the horizon
Coefficients in mpmath, so rounding plays no part.  Printed: dw(N) = w(eps, N) - w(0, N).  If the error is benign,
dw is O(eps) and settles as N grows; if it is amplified, it grows with N.

usage: python background_error_test.py eps "Nz ..." windows...
"""
import sys

import mpmath
import numpy as np
import sympy as sp

from metrics_solver import Background, Equations, Grid, coefficients, newton, quadratic_operator


def perturbed_schwarzschild(eps, window, M=1.0):
    r, x = sp.symbols('r chi')
    rp = 2*sp.Integer(1)*M
    z = 2*rp/r - 1
    w = 1 if window == 'flat' else ((1 + z)/2)**2*(1 - z)/2
    p = [sp.sin(i + 3*z)*sp.cos(sp.Rational(i, 2) + 2*x) for i in range(1, 6)]
    f = 1 - 2*M/r
    G0 = [f, 1/f, r**2/(1 - x**2), r**2*(1 - x**2), sp.Integer(0)]
    E = sp.Symbol('E')
    G = [g*(1 + E*w*pi) for g, pi in zip(G0, p)]
    exprs = {f'G{i}_{da}{db}': sp.diff(g, r, da, x, db)
             for i, g in enumerate(G, start=1) for da in range(3) for db in range(3 - da)}
    funcs = {k: sp.lambdify((r, x, E), e, 'mpmath') for k, e in exprs.items()}

    def jets_mp(rr, xx):
        e_ = mpmath.mpf(eps)
        return {k: np.array([fn(ri, xi, e_) for ri, xi in zip(rr, xx)], dtype=object) for k, fn in funcs.items()}

    def exact():
        return dict(M=mpmath.mpf(M), rp=mpmath.mpf(2*M), b=mpmath.mpf(1), OmH=mpmath.mpf(0))

    return Background(M=M, rp=2*M, b=1.0, OmH=0.0, jets=None, exact=exact, jets_mp=jets_mp)


eps = float(sys.argv[1])
Nzs = [int(n) for n in sys.argv[2].split()]
windows = sys.argv[3:]
ref = 0.373671684418 - 0.088962315689j
eqs = Equations()
for window in windows:
    for Nz in Nzs:
        out = {}
        for e in (0.0, eps):
            bg = perturbed_schwarzschild(e, window)
            c = coefficients(eqs, bg, Grid(Nz, 2, 2, 'even'), dps=40)
            for sector, lead in (('even', 1), ('odd', 5)):
                g = Grid(Nz, 2, 2, sector)
                out[(e, lead)] = newton(*quadratic_operator(eqs, bg, g, coeffs=c), g, ref*1.01, lead=lead)[0]
        print(f'{window:9s} eps={eps:.0e} Nz={Nz:2d}   polar dw = {abs(out[(eps, 1)] - out[(0.0, 1)]):.2e}'
              f'   axial dw = {abs(out[(eps, 5)] - out[(0.0, 5)]):.2e}   (truncation |w0 - Leaver|: '
              f'{abs(out[(0.0, 1)] - ref):.1e}, {abs(out[(0.0, 5)] - ref):.1e})', flush=True)
