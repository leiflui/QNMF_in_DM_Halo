"""Numerical (Fernandes) backgrounds in the form stage 2 needs: G1..G5 and derivatives up to 2nd order in (r, chi).

Fernandes' solutions are quasi-isotropic,
    ds^2 = -f N-^2/N+^2 dt^2 + (g/f) N+^4 [h (dR^2 + R^2 dth^2) + R^2 sin^2 th (dphi - w dt)^2],  N+- = 1 +- rH/R,
with fields F(x, th) = sum c T_n(x) cos(2 m th), x = 1 - 2 rH/R, w = W/R^2.  Chung's equations use a Boyer-Lindquist-
like radius r and chi = cos(th).  We use the map that is exact for Kerr (verified to 1e-14):
    r = R (1 + rH/R)^2 + M - 2 rH,       so  r - rp = (R - rH)^2 / R,  rp = M + 2 rH,
with M the total (ADM) mass, so r is asymptotically areal and the outgoing factor e^{i w r} r^{2 i M w} is right.
Metric in (t, r, chi, phi): the (t, phi) block is unchanged; g_rr = g_RR (dR/dr)^2; g_chichi = g_thth / (1 - chi^2).
Signature is flipped to the notebook's (+,-,-,-).  All derivatives are exact: sympy chain rule on field jets
(f, f_x, f_th, f_xx, f_xth, f_thth, ...), evaluated from the spectral coefficients.
Horizon exponent: rp/b = 1/(2 kappa) with kappa = 2 pi T_H from the solution itself.

Extended precision (for the mpmath coefficient path of metrics_solver): the spectral coefficients are taken as exact
numbers defining a smooth metric, and everything downstream (derivative series, Clenshaw sums, the map, the jets, and
M, kappa, Omega_H) is evaluated from them in mpmath, so that the metric and the asymptotic factor are consistent to
working precision.  M, kappa, Omega_H are always read off the series (not from the solver's quantities file), in the
double path too.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import mpmath
import numpy as np
import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dmqnm.background import Solution  # noqa: E402
from metrics_solver import Background  # noqa: E402

# ---- symbolic construction (done once), with an explicit chain rule on plain jet symbols
_r, _chi, _rH, _M = sp.symbols('r chi rH M', positive=True)
_FIELDS = 'fghW'
ORDER = 3                                   # metric jets up to this total order (3rd: for the fluid source, T = G/8pi)
_JET_SYMS = {(n, i, j): sp.Symbol(f'J_{n}_{i}{j}') for n in _FIELDS for i in range(ORDER + 1) for j in range(ORDER + 1 - i)}


def _build():
    R = ((_r - _M) + sp.sqrt((_r - _M)**2 - 4*_rH**2))/2                    # inverse of r = R + rH^2/R + M, outer branch
    dxdr = sp.diff(1 - 2*_rH/R, _r)                                             # x = 1 - 2 rH/R
    dthdchi = -1/sp.sqrt(1 - _chi**2)                                           # th = acos(chi)
    f, g, h, W = (_JET_SYMS[(n, 0, 0)] for n in _FIELDS)
    Np, Nm, s2, om = 1 + _rH/R, 1 - _rH/R, 1 - _chi**2, W/R**2
    gtt = -f*Nm**2/Np**2 + (g/f)*Np**4*R**2*s2*om**2                            # (-,+,+,+), coordinates (t, R, th, phi)
    gtp = -(g/f)*Np**4*R**2*s2*om
    gpp = (g/f)*Np**4*R**2*s2
    gRR = (g/f)*Np**4*h
    gthth = (g/f)*Np**4*h*R**2
    # notebook conventions, signature (+,-,-,-): g_tt = G1, g_rr = -G2, g_chichi = -G3, g_phiphi = -G4, g_tphi = G5
    G = [-gtt, gRR*sp.diff(R, _r)**2, gthth/s2, gpp, -gtp]

    def Dr(e):      # total d/dr: explicit r + chain rule through every field jet (x depends on r)
        return sp.diff(e, _r) + sum(sp.diff(e, J)*dxdr*_JET_SYMS[(n, i + 1, j)]
                                    for (n, i, j), J in _JET_SYMS.items() if i + j < ORDER and e.has(J))

    def Dchi(e):    # total d/dchi: explicit chi + chain rule (th depends on chi)
        return sp.diff(e, _chi) + sum(sp.diff(e, J)*dthdchi*_JET_SYMS[(n, i, j + 1)]
                                      for (n, i, j), J in _JET_SYMS.items() if i + j < ORDER and e.has(J))

    out, out_mp = {}, {}
    for k, Gi in enumerate(G, start=1):
        d = {(0, 0): Gi}
        for tot in range(1, ORDER + 1):
            for da in range(tot, -1, -1):
                db = tot - da
                d[(da, db)] = Dr(d[(da - 1, db)]) if da else Dchi(d[(da, db - 1)])
        for (da, db), e in d.items():
            out[f'G{k}_{da}{db}'] = sp.lambdify((_r, _chi, _rH, _M, *_JET_SYMS.values()), e, 'numpy')
            out_mp[f'G{k}_{da}{db}'] = sp.lambdify((_r, _chi, _rH, _M, *_JET_SYMS.values()), e, 'mpmath')
    return out, out_mp


_LAMBDAS = _LAMBDAS_MP = None


# ---- mpmath series evaluation
def _chebder_mp(c):
    """Chebyshev derivative along axis 0 of an object array of mpf (numpy's chebder recursion)."""
    c = c.copy()
    n = c.shape[0] - 1
    der = np.empty((max(n, 1),) + c.shape[1:], dtype=object)
    der[...] = mpmath.mpf(0)
    for j in range(n, 2, -1):
        der[j - 1] = (2*j)*c[j]
        c[j - 2] = c[j - 2] + (j*c[j])/(j - 2)
    if n > 1:
        der[1] = 4*c[2]
    if n > 0:
        der[0] = c[1]
    return der


def _clenshaw_mp(c, X):
    """sum_k c[k, :] T_k(X) for object arrays c (Nk, Ny) and X (npts,): returns (Ny, npts)."""
    b1 = np.full((c.shape[1], len(X)), mpmath.mpf(0), dtype=object)
    b2 = b1.copy()
    for k in range(c.shape[0] - 1, 0, -1):
        b1, b2 = c[k][:, None] + 2*X[None, :]*b1 - b2, b1
    return c[0][:, None] + X[None, :]*b1 - b2


class _SeriesMP:
    """Fields of a Solution and their (x, th) derivatives up to total order ORDER, in mpmath."""

    def __init__(self, sol: Solution):
        self.c = {}
        for n in _FIELDS:
            c0 = np.vectorize(mpmath.mpf, otypes=[object])(sol.coef[n])
            cs_ = [c0]
            for _ in range(ORDER):
                cs_.append(_chebder_mp(cs_[-1]))
            self.c[n] = cs_

    def jets(self, X, TH):
        """dict (field, dx, dth) -> object array over points."""
        Ny = self.c['f'][0].shape[1]
        cs = np.array([[mpmath.cos(2*j*t) for t in TH] for j in range(Ny)], dtype=object)
        sn = np.array([[mpmath.sin(2*j*t) for t in TH] for j in range(Ny)], dtype=object)
        m2 = np.array([2*j for j in range(Ny)], dtype=object)[:, None]
        ang = [cs, -m2*sn, -m2*m2*cs, m2*m2*m2*sn]                            # d^k cos(2 j th)/dth^k
        out = {}
        for n in _FIELDS:
            rad = [_clenshaw_mp(self.c[n][i], X) for i in range(ORDER + 1)]
            for i in range(ORDER + 1):
                for j in range(ORDER + 1 - i):
                    out[(n, i, j)] = (rad[i]*ang[j]).sum(axis=0)
        return out


def from_solution(sol: Solution, fluid=None) -> Background:
    """Background for stage 2 from a Fernandes solution (library directory or solver output), units M_BH = 1."""
    global _LAMBDAS, _LAMBDAS_MP
    if _LAMBDAS is None:
        _LAMBDAS, _LAMBDAS_MP = _build()
    series = _SeriesMP(sol)

    def exact():
        """M (Solver.jl's ADM mass, on the axis), kappa and Omega_H (equator), all read off the series."""
        rH = mpmath.mpf(sol.rh)
        J = series.jets(np.array([mpmath.mpf(1), mpmath.mpf(-1)], dtype=object),
                        np.array([mpmath.mpf(0), mpmath.pi/2], dtype=object))
        M_ = rH*(2 + J[('f', 1, 0)][0])
        f, g, h, W = (J[(n, 0, 0)][1] for n in 'fghW')
        kappa_ = f/(8*rH*mpmath.sqrt(g*h))
        rp_ = M_ + 2*rH
        return dict(M=M_, rp=rp_, b=2*kappa_*rp_, OmH=W/rH**2)

    with mpmath.workdps(30):
        ex = {k: float(v) for k, v in exact().items()}
    rH, M, rp = sol.rh, ex['M'], ex['rp']

    def jets(r, chi):
        r, chi = np.broadcast_arrays(np.asarray(r, float), np.asarray(chi, float))
        R = ((r - M) + np.sqrt((r - M)**2 - 4*rH**2))/2
        x, th = 1 - 2*rH/R, np.arccos(chi)
        vals = [sol.F(n, x, th, dx=i, dth=j) for (n, i, j) in _JET_SYMS]
        return {k: np.asarray(fn(r, chi, rH, M, *vals), float) for k, fn in _LAMBDAS.items()}

    def jets_mp(r, chi):
        ex_ = exact()
        rH_, M_ = mpmath.mpf(sol.rh), ex_['M']
        R = np.array([((ri - M_) + mpmath.sqrt((ri - M_)**2 - 4*rH_**2))/2 for ri in r], dtype=object)
        X = np.array([1 - 2*rH_/Ri for Ri in R], dtype=object)
        TH = np.array([mpmath.acos(ci) for ci in chi], dtype=object)
        J = series.jets(X, TH)
        vals = [J[key] for key in _JET_SYMS]
        return {k: np.array([fn(r[i], chi[i], rH_, M_, *(v[i] for v in vals)) for i in range(len(r))], dtype=object)
                for k, fn in _LAMBDAS_MP.items()}

    return Background(M=M, rp=rp, b=ex['b'], OmH=ex['OmH'], jets=jets, exact=exact, jets_mp=jets_mp, fluid=fluid)


def zamo_phase(bg: Background, L: float = 5.0):
    """Callable r -> (beta, dbeta/dr) for metrics_solver.quadratic_operator(phase=...):
        beta = i [k_Z(r) - k_A(r)] w(r),
    k_Z = sqrt(G2 G4 / (G1 G4 + G5^2)) the radial ZAMO null speed at the equator (dr*/dr of the actual background),
    k_A = 1 + 2M/r + (rp/b)(1/(r - rp) - 1/r) the one built into the asymptotic factor, and the window
    w = ((r - rp)/(r - rp + L))^2 switches the factor off at the horizon (where the solution is ingoing, not outgoing,
    so the phase to remove has the opposite sign; the mismatch there is O(1) rad and is left to the spectral basis).
    Both k's share the horizon pole (same kappa) and agree to O(1/r^2) at infinity (same M), so B is smooth."""
    def phase(r):
        r = np.asarray(r, float)
        J = bg.jets(r, np.zeros_like(r))
        G1, G2, G4, G5 = (J[f'G{i}_00'] for i in (1, 2, 4, 5))
        d1, d2, d4, d5 = (J[f'G{i}_10'] for i in (1, 2, 4, 5))
        den = G1*G4 + G5**2
        kZ = np.sqrt(G2*G4/den)
        dkZ = kZ/2*(d2/G2 + d4/G4 - (d1*G4 + G1*d4 + 2*G5*d5)/den)
        c = bg.rp/bg.b
        kA = 1 + 2*bg.M/r + c*(1/(r - bg.rp) - 1/r)
        dkA = -2*bg.M/r**2 + c*(-1/(r - bg.rp)**2 + 1/r**2)
        x = r - bg.rp
        w = (x/(x + L))**2
        dw = 2*x*L/(x + L)**3
        return 1j*(kZ - kA)*w, 1j*((dkZ - dkA)*w + (kZ - kA)*dw)
    return phase


# ---- background matter from the metric (T = G/8 pi), for the fluid-closure equations (run_generator_fluid.wls)
_FLUID = None


def _fluid_codes(mp=False):
    import json
    import re
    global _FLUID
    if _FLUID is None:
        raw = json.loads((Path(__file__).resolve().parent/'bg_fluid.json').read_text())
        lit = re.compile(r'(?<![\w.])(\d+\.?\d*)(?![\w.])')
        _FLUID = ({k: compile(v, k, 'eval') for k, v in raw.items()},
                  {k: compile(lit.sub(r'MPF("\1")', v), k, 'eval') for k, v in raw.items()})
    return _FLUID[1 if mp else 0]


def _sqrt_mp(a):
    if isinstance(a, np.ndarray):
        return np.array([mpmath.sqrt(v) for v in a.ravel()], dtype=object).reshape(a.shape)
    return mpmath.sqrt(a)


def cut_factor(riso, rcut, cutpow):
    """The solver's density cutoff at solver-unit isotropic radius riso (r_H = 1/2): (1 - rcut/r)^cutpow, or, when
    cutpow is a string 'exp<s>', the C-infinity exp(-s/(r/rcut - 1)) (Solver.jl DMQNM_CUTFORM=exp, DMQNM_CUTS=s)."""
    riso = np.asarray(riso, dtype=float)
    if rcut <= 0:
        return np.ones_like(riso)
    out = np.zeros_like(riso)
    ok = riso > rcut
    if isinstance(cutpow, str) and cutpow.startswith('exp'):
        s_ = float(cutpow[3:] or 8)
        out[ok] = np.exp(-s_/(riso[ok]/rcut - 1))
    else:
        out[ok] = (1 - rcut/riso[ok])**int(cutpow)
    return out


def profile_mask(sol: Solution, rcut: float, cutpow, eta: float = 1e-6):
    """mask(r, chi) for matter_from_metric: True where the PRESCRIBED density (Fernandes' e(x) times the solver's
    cutoff (1 - rcut/r_iso)^cutpow, rcut in solver units with r_H = 1/2) exceeds eta times its peak.

    Why: G/8pi carries a small absolute error that grows with M_h and is amplified near the horizon (the ZAMO density
    ~ G_tt/N^2); inside the cut it is pure noise (1e-10 at M_h = 0.01 on the Nx = 200, Ny = 8 backgrounds, ~30% of the
    peak), and the ratio closure P/En of two noises gave the polar fluid mode a ~1e-8 scatter on a near-vacuum
    background.  The true density there is zero, so zeroing it costs at most eta of the matter response."""
    from dmqnm.background import energy_density
    rH, M, Mh_in, a0 = float(sol.rh), float(sol.qts['M']), float(sol.qts['Mh_input']), float(sol.qts['a0'])

    def eprof(r):
        r = np.asarray(r, dtype=float)
        R = ((r - M) + np.sqrt(np.maximum((r - M)**2 - 4*rH**2, 0)))/2
        x = 1 - 2*rH/R
        riso = 1/(1 - x)                                    # solver-unit isotropic radius (r_H = 1/2)
        return energy_density(x, rH, Mh_in, a0)*cut_factor(riso, rcut, cutpow)
    rg = np.geomspace(1.0001, 1e4, 4000)*(M + 2*rH)
    peak = float(np.max(eprof(rg)))

    def mask(r, chi):
        return eprof(np.array([float(v) for v in np.ravel(r)])).reshape(np.shape(r)) > eta*peak
    mask.peak = peak
    return mask


def matter_from_metric(closure='ratio', mask=None):
    """Callable for Background.fluid: En0, P10, P20 and their r, chi derivatives from G/8pi (exactly conserved for the
    metric used), and the closure DP_i = cs_i DEn:  'ratio' -> cs_i = P_i/En (0 where En <= 0), or a number.
    mask(r, chi) -> bool array: the fluid is set to exactly zero where it is False (see profile_mask)."""
    def fluid(r, chi, env, mp=False):
        out = _fluid(r, chi, env, mp)
        if mask is not None:
            keep = np.asarray(mask(r, chi), dtype=bool)
            z = mpmath.mpf(0) if mp else 0.0
            for k, v in out.items():
                if np.ndim(v):
                    v = np.array(v, dtype=object if mp else float)
                    v[~keep] = z
                    out[k] = v
                elif not keep.all():
                    out[k] = np.where(keep, v, 0.0) if not mp else np.array([v if kk else z for kk in keep], dtype=object)
        return out

    def _fluid(r, chi, env, mp=False):
        ns = {'Power': (lambda a, b: a**int(b) if b == int(b) else a**b) if mp else (lambda a, b: a**b),
              'Sqrt': _sqrt_mp if mp else np.sqrt, 'Pi': mpmath.pi if mp else math.pi, 'MPF': mpmath.mpf,
              'r': r, 'CHI': chi}
        ns.update({k.replace('_', 'x'): v for k, v in env.items() if k.startswith('G')})
        vals = {k: eval(c, ns) for k, c in _fluid_codes(mp).items()}
        out = {}
        for name, sym in (('En', 'En0'), ('P1', 'P10'), ('P2', 'P20')):
            for d in ('00', '10', '01'):
                out[f'{sym}x{d}'] = vals[f'{name}_{d}']
        if closure == 'ratio':
            En = out['En0x00']
            for i, P in ((1, 'P10'), (2, 'P20')):          # d(P/En) for the fluid equations of motion
                for d in ('10', '01'):
                    num = out[f'{P}x{d}']*En - out[f'{P}x00']*out[f'En0x{d}']
                    if mp:
                        out[f'cs{i}x{d}'] = np.array([nn/(e*e) if e > 0 else mpmath.mpf(0) for nn, e in zip(num, En)], dtype=object)
                    else:
                        out[f'cs{i}x{d}'] = np.where(En > 0, num/np.where(En > 0, En, 1)**2, 0.0)
            if mp:
                out['cs1x00'] = np.array([p/e if e > 0 else mpmath.mpf(0) for p, e in zip(out['P10x00'], En)], dtype=object)
                out['cs2x00'] = np.array([p/e if e > 0 else mpmath.mpf(0) for p, e in zip(out['P20x00'], En)], dtype=object)
            else:
                out['cs1x00'] = np.where(En > 0, out['P10x00']/np.where(En > 0, En, 1), 0.0)
                out['cs2x00'] = np.where(En > 0, out['P20x00']/np.where(En > 0, En, 1), 0.0)
        else:
            c = mpmath.mpf(closure) if mp else float(closure)
            out['cs1x00'] = out['cs2x00'] = c
            for i in (1, 2):
                out[f'cs{i}x10'] = out[f'cs{i}x01'] = 0*c
        return out
    return fluid


def hartle_thorne_from(bg0: Background, J: float, rmax: float = 1e8, dlnr: float = 2e-3):
    """Slowly rotating (O(J)) version of a STATIC numerical background, e.g. the Julia chi = 0 solution of a halo.

    Why: to test the Julia rotating backgrounds at small spin against Hartle-Thorne on the *same* halo (the analytic
    static_background.hartle_thorne needs an analytic mass function, which Fernandes' isotropic-coordinate profile does
    not give).  Fernandes' halo co-rotates with the ZAMO (T^t_phi = 0), so at O(J) the only change is source-free
    frame dragging, (rho^4 omega' / sqrt(G1 G2))' = 0 in any radial coordinate:
        omega(r) = 6 J int_r^inf S dr',   S = sqrt(G1 G2) / rho^4,   rho^2 = G4(r, chi = 0)   (vacuum: 2J/r^3),
    J = the hole's angular momentum in the solution's units (M_BH = 1), so dw/dJ is dw/dchi_BH.  Written in lapse form,
    G5 = omega G4 and G1 -> G1 - omega^2 G4, which keeps the horizon exact (static_background.hartle_thorne).
    omega is tabulated once (Gauss-Legendre on a log grid, spline in ln r); its derivatives come from the jets exactly.
    Double precision; the metric is exact to O(J), so take slopes with dJ <= 1e-6 (ht_linear_response.py)."""
    from math import comb
    from scipy.interpolate import CubicSpline
    rp = float(bg0.rp)

    def S_jets(r):
        r = np.asarray(r, dtype=float)
        Jt = bg0.jets(r.ravel(), np.zeros(r.size))
        g = {k: np.asarray(v).reshape(r.shape) for k, v in Jt.items()}
        G1, G1r, G1rr = g['G1_00'], g['G1_10'], g['G1_20']
        G2, G2r, G2rr = g['G2_00'], g['G2_10'], g['G2_20']
        G4, G4r, G4rr = g['G4_00'], g['G4_10'], g['G4_20']
        P, Pr = G1*G2, G1r*G2 + G1*G2r
        Prr = G1rr*G2 + 2*G1r*G2r + G1*G2rr
        S = np.sqrt(P)/G4**2
        L = 0.5*Pr/P - 2*G4r/G4
        Lr = 0.5*(Prr/P - (Pr/P)**2) - 2*(G4rr/G4 - (G4r/G4)**2)
        return S, S*L, S*(L*L + Lr)

    cache = getattr(bg0, '_ht_I', None)
    if cache is None:
        lnr = np.arange(math.log(rp), math.log(rmax) + dlnr, dlnr)
        xg, wg = np.polynomial.legendre.leggauss(8)
        a, b = lnr[:-1], lnr[1:]
        t = 0.5*(a + b)[:, None] + 0.5*(b - a)[:, None]*xg[None, :]          # ln r at the Gauss nodes
        rr = np.exp(t)
        seg = (0.5*(b - a)[:, None]*wg[None, :]*S_jets(rr)[0]*rr).sum(axis=1)  # int S dr = int S r d ln r
        Smax = S_jets(np.array([math.exp(lnr[-1])]))[0][0]
        tail = Smax*math.exp(lnr[-1])/3                                         # S ~ c/r^4 beyond rmax
        I = np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]]) + tail
        cache = CubicSpline(lnr, np.log(I))
        bg0._ht_I = cache
    Ispl = cache

    def jets(r, chi):
        out = {k: np.array(v, dtype=float, copy=True) for k, v in bg0.jets(r, chi).items()}
        r_ = np.broadcast_to(np.asarray(r, dtype=float), np.shape(out['G1_00']))
        S0, S1, S2 = S_jets(r_)
        w = [6*J*np.exp(Ispl(np.log(r_))), -6*J*S0, -6*J*S1, -6*J*S2]
        Q = [w[0]**2, 2*w[0]*w[1], 2*(w[1]**2 + w[0]*w[2]), 2*(3*w[1]*w[2] + w[0]*w[3])]
        for a_ in range(ORDER + 1):
            for b_ in range(ORDER + 1 - a_):
                key = f'_{a_}{b_}'
                if 'G4' + key not in out:
                    continue
                g5 = sum(comb(a_, k)*w[k]*out[f'G4_{a_ - k}{b_}'] for k in range(a_ + 1))
                qg = sum(comb(a_, k)*Q[k]*out[f'G4_{a_ - k}{b_}'] for k in range(a_ + 1))
                out['G5' + key] = out.get('G5' + key, 0.0) + g5
                out['G1' + key] = out['G1' + key] - qg
        return out

    OmH = 6*J*float(np.exp(Ispl(math.log(rp))))
    bg = Background(M=bg0.M, rp=bg0.rp, b=bg0.b, OmH=OmH, jets=jets, exact=None, jets_mp=None, fluid=bg0.fluid)
    bg.omega = lambda r: 6*J*np.exp(Ispl(np.log(np.asarray(r, dtype=float))))
    return bg
