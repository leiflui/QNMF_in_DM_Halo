"""Hartle-Thorne check of the Julia rotating backgrounds on the same halo: the O(chi) slope d omega/d chi_BH of the
(2,2) mode, METRICS on both sides.

  ht    <static dir>          HT built from the Julia chi = 0 solution (numerical_background.hartle_thorne_from), slope
                              by first-order perturbation theory about the static mode, dJ = 2e-6 and 1e-6, Richardson (ht_linear_response.py).
  julia <dir chi1> [<dir chi2>]  Julia backgrounds at small chi: symmetric slope from the same background,
                              s(chi) = [w_22(chi) - w_{2,-2}(chi)] / (2 chi)    (w_{l,m}(-chi) = w_{l,-m}(chi): a -> -a with phi -> -phi;
                              NOT -conj(w_{2,-2}), which is the mirror mode at the same spin),
                              with chi the measured chi_BH; two spins -> Richardson in chi^2: (4 s(chi/2) - s(chi))/3.
  kerr  <a>                   the same symmetric slope on analytic Kerr (test of the m = -2 path).
Both halo runs use the fluid closure, masked where the prescribed density < 1e-6 of its peak (RCUT, CUTPOW below).
usage: python ht_julia_compare.py MODE ARGS --Nz "Nz ..." --Nchi N [--lead 1|5] [--cut RCUT CUTPOW]"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dmqnm.background import load  # noqa: E402
from metrics_solver import Grid, kerr, newton, prolong  # noqa: E402
import numerical_background as nb  # noqa: E402
import numeric_operator as no  # noqa: E402


def opt(name, default, conv=str, n=1):
    if name not in sys.argv:
        return default
    i = sys.argv.index(name)
    vals = [conv(v) for v in sys.argv[i + 1:i + 1 + n]]
    return vals[0] if n == 1 else vals


Nzs = [int(t) for t in opt('--Nz', '24').split()]
Nchi = opt('--Nchi', 8, int)
leads = [opt('--lead', None, int)] if '--lead' in sys.argv else [1, 5]
rcut, cutpow = opt('--cut', (5.11, 12), str, 2) if '--cut' in sys.argv else (5.11, 12)
rcut, cutpow = float(rcut), (cutpow if str(cutpow).startswith('exp') else int(cutpow))
W0 = 0.373671684418 - 0.088962315689j            # Schwarzschild (2,2,0)
KERR_SLOPE = 0.12576616 + 0.00199587j            # a -> 0 limit (metrics_solver.md section 13)
mode = sys.argv[1]


def at(Ds, w):
    return sum(w**p*Dp for p, Dp in enumerate(Ds))


def fluid_for(sol):
    if sol.qts.get('Mh_input', 0) == 0 or abs(sol.qts.get('Mh_input', 0)) < 1e-12:
        return None, False
    return nb.matter_from_metric('ratio', mask=nb.profile_mask(sol, rcut, cutpow)), True


def solve(bg, Nz, m, lead, guess, fluid, v=None, gp=None):
    g = Grid(Nz, Nchi, m, 'even' if lead == 1 else 'odd', nfun=9 if fluid else 6)
    w, v, h = newton(*no.operator(bg, g, fluid=fluid), g, guess, lead=lead, wtol=1e-12, maxit=40,
                     v0=None if v is None else prolong(v, gp, g))
    return w, v, g, h


if mode == 'ht':
    sol = load(Path(sys.argv[2]))
    fl, fluid = fluid_for(sol)
    b0 = nb.from_solution(sol, fluid=fl)
    ePsi = 4*b0.b/(2*b0.rp)*float(b0.rp)/2 if False else None
    dJ = 1e-6
    bJ = {J: nb.hartle_thorne_from(b0, J) for J in (dJ, -dJ, 2*dJ, -2*dJ)}    # Richardson (metrics_solver.md 14)
    print(f'HT from static {sol.name}: M={b0.M:.6f} rp={b0.rp:.6f} kappa={b0.b/(2*b0.rp):.8f} fluid={fluid}', flush=True)
    for lead in leads:
        w, v, gp = 4*(b0.b/(2*b0.rp))*W0, None, None     # guess: static redshift ~ 4 kappa (M_BH = 1 units)
        for Nz in Nzs:
            w, v, g, h = solve(b0, Nz, 2, lead, w, fluid, v, gp)
            gp = g
            fix = g.index[(lead, 0, 2)]
            free = np.array([i for i in range(len(v)) if i != fix])
            D0 = no.operator(b0, g, fluid=fluid)
            Dw = at(D0, w)
            dDw = sum(p*w**(p - 1)*Dp for p, Dp in enumerate(D0) if p)
            Jg = np.hstack([Dw[:, free], (dDw @ v)[:, None]])
            Dd = {e: (at(no.operator(bJ[e], g, fluid=fluid), w) - at(no.operator(bJ[-e], g, fluid=fluid), w))/(2*e)
                  for e in (dJ, 2*dJ)}
            dDJ = (4*Dd[dJ] - Dd[2*dJ])/3
            s = np.linalg.lstsq(Jg, -(dDJ @ v), rcond=None)[0][-1]
            print(f'  {"polar" if lead == 1 else "axial"} Nz={Nz}: w(0) = {w:.10f} (|f|={h[-1][1]:.1e})   '
                  f'HT slope dw/dchi = {s:.10f}   / (w0-scaled Kerr slope) - 1 = {s/(KERR_SLOPE*w/W0) - 1:+.3e}', flush=True)

elif mode in ('julia', 'kerr'):
    if mode == 'kerr':
        a = float(sys.argv[2])
        cases = [(kerr(a), a, False, f'Kerr a={a}')]
    else:
        cases = []
        for d in [p for p in sys.argv[2:] if not p.startswith('--') and Path(p).exists()]:
            sol = load(Path(d))
            fl, fluid = fluid_for(sol)
            cases.append((nb.from_solution(sol, fluid=fl), float(sol.qts['chi']), fluid, sol.name))
    for lead in leads:
        slopes = {}
        for bg, chi, fluid, name in cases:
            for Nz in Nzs:
                g0 = 4*(bg.b/(2*bg.rp))*W0 if mode == 'julia' else W0
                wp, *_ = solve(bg, Nz, +2, lead, g0 + chi*KERR_SLOPE, fluid)
                wm, *_ = solve(bg, Nz, -2, lead, g0 - chi*KERR_SLOPE, fluid)
                s = (wp - wm)/(2*chi)
                slopes[(chi, Nz)] = s
                print(f'  {"polar" if lead == 1 else "axial"} {name} chi={chi:.6f} Nz={Nz}: w22 = {wp:.10f}  w2,-2 = {wm:.10f}  '
                      f'symmetric slope = {s:.10f}', flush=True)
        chis = sorted({c for c, _ in slopes})
        if len(chis) == 2:
            c1, c2 = chis
            for Nz in Nzs:
                s1, s2 = slopes[(c1, Nz)], slopes[(c2, Nz)]
                sR = (c2**2*s1 - c1**2*s2)/(c2**2 - c1**2)          # Richardson in chi^2
                print(f'  {"polar" if lead == 1 else "axial"} Nz={Nz}: Richardson slope = {sR:.10f}', flush=True)
