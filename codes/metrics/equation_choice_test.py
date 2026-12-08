"""How much does a halo QNM depend on WHICH field equations are imposed?  (Diagnostic for the frozen-matter
inconsistency, Documentation/metrics_solver.md section 4; option 2 of section 5.)

In vacuum the ten collocated equations are consistent, so the root cannot depend on how they are weighted or which
consistent subset is kept.  With frozen matter they are not, and the spread of the root over those choices measures
the matter-response ambiguity.
  (1) least squares with random per-equation weights  W_a in [1/3, 3];
  (2) square systems keeping 6 of the 10 equations: a subset counts as valid if it reproduces the vacuum root
      (library j = 0.8 vacuum) to 1e-7; each valid subset is then solved on the halo.  Square systems are
      near-singular (cond ~1e17): omega is determined to ~1e-10 but jitters there, so they stop at |dw| < 1e-9|w|.
Uses cached coefficients (coefficients(..., cache=name)).

usage: python equation_choice_test.py Nz Nchi [--subsets-only]
"""
import itertools
import sys

import numpy as np

sys.path.insert(0, '..')
from dmqnm.background import library  # noqa: E402
from metrics_solver import Equations, Grid, coefficients, newton, quadratic_operator  # noqa: E402
import numerical_background as nb  # noqa: E402

Nz, Nchi = int(sys.argv[1]), int(sys.argv[2])
VAC, HALO = 'j=0.800, Mh=0.000, a0=60.000, Nx=100, Ny=6', 'j=0.804, Mh=10.077, a0=130.072, Nx=160, Ny=4'
w_vac, w_halo = 0.586016974909 - 0.075629552356j, 0.45268905 - 0.06959689j        # Leaver; redshifted local Kerr
L = {s.name: s for s in library()}
eqs = Equations()
rng = np.random.default_rng(1)
ops = {}
for name in (VAC, HALO):
    bg = nb.from_solution(L[name])
    c = coefficients(eqs, bg, Grid(Nz, Nchi, 2, 'even'), dps=40, cache=name)
    for sector in ('even', 'odd'):
        g = Grid(Nz, Nchi, 2, sector)
        ops[(name, sector)] = (quadratic_operator(eqs, bg, g, coeffs=c), g)
npts = (Nz + 1)*(Nchi + 1)
EQN = ['tt', 'tr', 'tchi', 'tphi', 'rr', 'rchi', 'rphi', 'chichi', 'chiphi', 'phiphi']


def rows_of(eq_list):
    return np.concatenate([np.arange(a*npts, (a + 1)*npts) for a in eq_list])


def solve(name, sector, w0, rows=None, weights=None, maxit=30, wtol=1e-13):
    D, g = ops[(name, sector)]
    D = list(D)
    if weights is not None:
        W = np.repeat(weights, npts)
        D = [Dp*W[:, None] for Dp in D]
    if rows is not None:
        D = [Dp[rows] for Dp in D]
    w, v, hist = newton(*D, g, w0, lead=1 if sector == 'even' else 5, maxit=maxit, wtol=wtol)
    return w, len(hist) < maxit, hist[-1][1]


print(f'(1) random equation weights, Nz={Nz} Nchi={Nchi}', flush=True)
for sector in (() if '--subsets-only' in sys.argv else ('odd', 'even')):
    lab = 'axial' if sector == 'odd' else 'polar'
    for trial in range(6):
        W = np.exp(rng.uniform(np.log(1/3), np.log(3), 10))
        wv, okv, _ = solve(VAC, sector, w_vac*1.001, weights=W)
        wh, okh, fh = solve(HALO, sector, w_halo, weights=W)
        print(f'   {lab} trial {trial}: vacuum |w - Leaver| = {abs(wv - w_vac):.1e}{"" if okv else " (no conv)"}   '
              f'halo w/w_ref - 1 = {wh/w_halo - 1:+.3e}{"" if okh else " (no conv)"}  |f| = {fh:.1e}', flush=True)

print(f'(2) square 6-of-10 subsets', flush=True)
for sector in ('odd', 'even'):
    lab = 'axial' if sector == 'odd' else 'polar'
    halo_roots = []
    for keep in itertools.combinations(range(10), 6):
        wv, okv, _ = solve(VAC, sector, w_vac*1.001, rows=rows_of(keep), maxit=15, wtol=1e-9)
        if not (okv and abs(wv - w_vac) < 1e-7):
            continue
        wh, okh, _ = solve(HALO, sector, w_halo, rows=rows_of(keep), maxit=15, wtol=1e-9)
        dropped = ','.join(EQN[a] for a in range(10) if a not in keep)
        print(f'   {lab} drop [{dropped:28s}] vacuum err {abs(wv - w_vac):.1e}   halo w/w_ref - 1 = {wh/w_halo - 1:+.4e}'
              f'{"" if okh else "  (no conv)"}', flush=True)
        if okh and abs(wh/w_halo - 1) < 0.05:
            halo_roots.append(wh/w_halo - 1)
    if halo_roots:
        hr = np.array(halo_roots)
        print(f'   {lab}: {len(hr)} valid subsets converged on the halo; w/w_ref - 1: Re in [{hr.real.min():+.3e}, {hr.real.max():+.3e}],'
              f' Im in [{hr.imag.min():+.3e}, {hr.imag.max():+.3e}]', flush=True)
