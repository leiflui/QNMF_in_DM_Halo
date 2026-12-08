"""Validation of the Julia metric -> METRICS pipeline on Fernandes & Cardoso's own halo (M_h = 10, a0 = 100 solver units,
no cutoff), against an independent construction of the same spacetime (fernandes_static.py).

  static        (2,2) QNM on the independent static metric vs the library static solutions (Nx = 100, 150).
  ht            O(chi) slope from Hartle-Thorne built on the independent static metric (first-order perturbation
                theory about the static mode, dJ = 2e-6 and 1e-6, Richardson).
  julia DIRS    symmetric slopes s(chi) = [w_22(chi) - w_{2,-2}(chi)]/(2 chi) on the library small-spin solutions
                (same solver inputs), and their Richardson extrapolation in chi^2.
All runs: fluid closure masked where the prescribed density < 1e-6 of its peak; asymptotic factor = rotation-axis
tortoise (numeric_operator.axis_peel; exact tortoise for static backgrounds), needed because M_tot = 11 M_BH leaves a
~30 rad phase in the smooth part with the total-mass factor.  Units M_BH = 1 of each solution.
Pure-redshift expectation for the slope, in M_BH units: omega M_BH = e^{2 psi_H} w_Kerr(chi_loc) with chi_loc = chi_BH e^{2 psi_H}
(M_BH = e^{psi_H} m_H), so d(omega M_BH)/d chi_BH = e^{4 psi_H} x 0.12577 = (w0/w_Schw)^2 x 0.12577.
usage: python fernandes_validation.py MODE [DIRS] --Nz "..." --Nchi N [--lead 1|5]"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dmqnm.background import load  # noqa: E402
from metrics_solver import Grid, newton, prolong  # noqa: E402
import numerical_background as nb  # noqa: E402
import numeric_operator as no  # noqa: E402
from fernandes_static import fernandes_static  # noqa: E402

from dmqnm.background import DEFAULT_DATA as LIB  # noqa: E402
STATIC = {100: LIB/'j=0.000, Mh=10.038, a0=100.358, Nx=100, Ny=1', 150: LIB/'j=0.000, Mh=10.038, a0=100.358, Nx=150, Ny=1'}
W0 = 0.373671684418 - 0.088962315689j
KERR_SLOPE = 0.12576616 + 0.00199587j


def opt(name, default, conv=str):
    return conv(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


Nzs = [int(t) for t in opt('--Nz', '32').split()]
Nchi = opt('--Nchi', 4, int)
leads = [opt('--lead', 0, int)] if '--lead' in sys.argv else [5, 1]
mode = sys.argv[1]
mask = nb.profile_mask(load(STATIC[150]), 0.0, 12)            # no cutoff: prescribed profile = Fernandes' eps
fluid = nb.matter_from_metric('ratio', mask=mask)


def prep(bg):
    bg.peel = no.axis_peel(bg)
    return bg


def at(Ds, w):
    return sum(w**p*Dp for p, Dp in enumerate(Ds))


def solve_chain(bg, m, lead, guess):
    """Newton with continuation in Nz (eigenvector prolonged); yields (Nz, w, v, grid, residual)."""
    w, v, gp = guess, None, None
    for Nz in Nzs:
        g = Grid(Nz, Nchi, m, 'even' if lead == 1 else 'odd', nfun=9)
        w, v, h = newton(*no.operator(bg, g, fluid=True), g, w, lead=lead, wtol=1e-12, maxit=40,
                         v0=None if v is None else prolong(v, gp, g))
        gp = g
        yield Nz, w, v, g, h[-1][1]


name = {1: 'polar', 5: 'axial'}
bi = prep(fernandes_static(10.0, 100.0, fluid=fluid))
ePsi = 4*bi.b/(2*bi.rp)*bi.rp/2 if False else None
guess0 = 4*(bi.b/(2*bi.rp))*W0            # redshift ~ 4 kappa in M_BH units (local hole ~ M_BH)

if mode == 'static':
    cases = [('independent', bi)] + [(f'library Nx={k}', prep(nb.from_solution(load(v), fluid=fluid))) for k, v in STATIC.items()]
    for lead in leads:
        res = {}
        for tag, bg in cases:
            for Nz, w, v, g, f in solve_chain(bg, 2, lead, guess0):
                res[(tag, Nz)] = w
                print(f'  {name[lead]} {tag:14s} Nz={Nz}: w = {w:.10f}  |f|={f:.1e}'
                      + (f'   vs independent: {w/res[("independent", Nz)] - 1:+.2e}' if tag != 'independent' else ''), flush=True)

elif mode == 'ht':
    dJ = 1e-6
    from numerical_background import hartle_thorne_from
    # Richardson on (2 dJ, dJ): the plain symmetric difference has a dJ^2 error that grows with Nz (metrics_solver.md 14)
    bJ = {J: prep(hartle_thorne_from(bi, J)) for J in (dJ, -dJ, 2*dJ, -2*dJ)}
    for lead in leads:
        for Nz, w, v, g, f in solve_chain(bi, 2, lead, guess0):
            fix = g.index[(lead, 0, 2)]
            free = np.array([i for i in range(len(v)) if i != fix])
            D0 = no.operator(bi, g, fluid=True)
            Dw = at(D0, w)
            dDw = sum(p*w**(p - 1)*Dp for p, Dp in enumerate(D0) if p)
            Jg = np.hstack([Dw[:, free], (dDw @ v)[:, None]])
            Dd = {e: (at(no.operator(bJ[e], g, fluid=True), w) - at(no.operator(bJ[-e], g, fluid=True), w))/(2*e)
                  for e in (dJ, 2*dJ)}
            dDJ = (4*Dd[dJ] - Dd[2*dJ])/3
            s = np.linalg.lstsq(Jg, -(dDJ @ v), rcond=None)[0][-1]
            print(f'  {name[lead]} HT(independent) Nz={Nz}: w(0) = {w:.10f} (|f|={f:.1e})  slope = {s:.10f}   '
                  f'/ ((w0/w_Schw)^2 Kerr slope) - 1 = {s/(KERR_SLOPE*(w/W0)**2) - 1:+.3e}', flush=True)

elif mode == 'julia':
    dirs = [Path(p) if Path(p).is_absolute() else LIB/p for p in sys.argv[2:]
            if not p.startswith('--') and (Path(p) if Path(p).is_absolute() else LIB/p).exists()]
    for lead in leads:
        slopes = {}
        for d in dirs:
            sol = load(d)
            chi = float(sol.qts['chi'])
            bg = prep(nb.from_solution(sol, fluid=fluid))
            g0 = 4*(bg.b/(2*bg.rp))*W0
            wp = dict((Nz, w) for Nz, w, *_ in solve_chain(bg, +2, lead, g0 + chi*KERR_SLOPE))
            wm = dict((Nz, w) for Nz, w, *_ in solve_chain(bg, -2, lead, g0 - chi*KERR_SLOPE))
            for Nz in Nzs:
                slopes[(chi, Nz)] = (wp[Nz] - wm[Nz])/(2*chi)
                print(f'  {name[lead]} {d.name} Nz={Nz}: w22 = {wp[Nz]:.10f}  w2,-2 = {wm[Nz]:.10f}  s(chi={chi:.6f}) = '
                      f'{slopes[(chi, Nz)]:.10f}', flush=True)
        chis = sorted({c for c, _ in slopes})
        for Nz in Nzs:
            if len(chis) >= 2:
                c1, c2 = chis[:2]
                sR = (c2**2*slopes[(c1, Nz)] - c1**2*slopes[(c2, Nz)])/(c2**2 - c1**2)
                print(f'  {name[lead]} Nz={Nz}: Richardson (chi = {c1:.3f}, {c2:.3f}) slope = {sR:.10f}', flush=True)
            if len(chis) >= 3:
                c = np.array(chis[:3]); sv = np.array([slopes[(ci, Nz)] for ci in chis[:3]])
                A = np.vstack([np.ones(3), c**2, c**4]).T                     # s = s0 + a chi^2 + b chi^4
                s0 = np.linalg.solve(A, sv)[0]
                print(f'  {name[lead]} Nz={Nz}: 3-point extrapolation slope = {s0:.10f}', flush=True)
