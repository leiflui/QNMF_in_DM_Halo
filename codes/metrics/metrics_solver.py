"""METRICS stage 2: spectral collocation + Newton-Raphson for QNMs of metric perturbations.

Stage 1 is Chung's Kerr_Eq_2033.nb (run locally, exported by export_eqs.wls to eqs_2033_coeffs.json): ten
linearised field equations  delta(R^mu_nu) = 0  for the ansatz (notebook conventions)

    h_mu_nu = A(r) * [ ((r-rp)/r)^(-rhoH - kk) r^(rhoI + nn) ] h_k(r) Y(chi) e^{i m phi - i w t},
    A(r)    = e^{i w r} r^{2 i M w} ((r-rp)/r)^{-i (w - m OmH) rp/b},

on a background with  g_tt = G1, g_rr = -G2, g_chichi = -G3, g_phiphi = -G4, g_tphi = G5  (functions of r, chi),
written per angular template Y of Legendre degree ell (Y'' eliminated by the Legendre equation):

    Eq_a = sum_{k,j,s} c[a,k,j,s](r, chi; w, ell, ...) h_k^(j)(r) Y^(s)(chi).

Stage 2 (this file).  The correction functions are expanded as
    h_k(r, chi) = sum_n sum_ell v[k, n, ell] T_n(z) Pbar_ell^|m|(chi),     z = 2 rp/r - 1 in [-1, 1],
restricted to one reflection sector (chi -> -chi):
    even sector: h1..h4 with ell + |m| even, h5, h6 with ell + |m| odd    (contains the polar-led l = |m| modes)
    odd  sector: the opposite                                              (contains the axial-led l = |m| modes)
The equations are collocated at Chebyshev-Gauss nodes in z times the positive Gauss-Legendre nodes in chi,
giving the rectangular system D(w) v = 0 with D(w) = D0 + w D1 + w^2 D2 (the coefficients are exactly quadratic
in w).  It is solved as in Chung et al. 2024 I, Sec. IV: fix one component of v to 1, and Newton-Raphson on
(v_free, w) with the Moore-Penrose (least-squares) step.
"""
from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import mpmath
import numpy as np
from numpy.polynomial import chebyshev as Ch
from scipy.special import lpmn, gammaln

HERE = Path(__file__).resolve().parent


# ------------------------------------------------------------------ equations from stage 1
class Equations:
    """Compiled coefficient pieces c[a,k,j,s,p,q] from export_eqs.wls, with
        c[a,k,j,s](w, ell) = sum_{p,q} w^p ell^q c[a,k,j,s,p,q]   (p, q <= 2; exact),
    so the pieces are independent of w and ell and are evaluated once per (background, grid)."""

    def __init__(self, path=HERE/'eqs_2033_coeffs.json'):
        self.tag = Path(path).stem
        raw = json.loads(Path(path).read_text())
        self.raw = {tuple(int(t) for t in key.split('_')): expr for key, expr in raw.items()}
        self.codes = {key: compile(expr, str(key), 'eval') for key, expr in self.raw.items()}
        self.keys = sorted(self.codes)
        self._codes_mp = None

    def evaluate(self, env, mp=False):
        """Dict (a,k,j,s,p,q) -> array over the collocation points.

        mp=True evaluates in mpmath (object arrays; env must hold mpf values, precision set by the caller).
        Needed because the coefficients are sums of terms like G1^3 G2^2 G3^3 G4^2 r^4 ~ r^14 at the outer nodes
        and ~(r - rp)^-k at the inner ones that cancel analytically to far lower order: in double precision the
        cancellation, not the truncation, sets the error (see precision_test.py)."""
        if mp:
            if self._codes_mp is None:          # integer literals -> mpf, so that '1/2' is not a float division
                self._codes_mp = {key: compile(_LIT.sub(r'MPF("\1")', expr), str(key), 'eval')
                                  for key, expr in self.raw.items()}
            codes, ns = self._codes_mp, dict(_MATH_MP)
        else:
            codes, ns = self.codes, dict(_MATH)
        ns.update({k.replace('_', 'x') if k.startswith('G') else k: v for k, v in env.items()})
        return {key: eval(code, ns) for key, code in codes.items()}


def _power(x, y):
    # integer exponents stay real; the one non-integer power left by the notebook's prefactor division,
    # r^(-rhoH + i m OmH rp/b), is evaluated exactly (r > 0)
    if np.isscalar(y) and np.imag(y) == 0 and float(np.real(y)).is_integer():
        return x**int(np.real(y))
    return np.power(np.asarray(x, dtype=complex), y)


_MATH = {'Power': _power, 'Sqrt': np.sqrt, 'Complex': complex, 'E': math.e, 'Pi': math.pi,
         'Sin': np.sin, 'Cos': np.cos, 'Log': np.log, 'Exp': np.exp}


def _power_mp(x, y):
    if y != int(y):
        raise ValueError(f'non-integer power {y} in the mp path')
    return x**int(y)


_LIT = re.compile(r'(?<![\w.])(\d+\.?\d*)(?![\w.])')
_MATH_MP = {'Power': _power_mp, 'Complex': lambda re_, im_: mpmath.mpc(re_, im_), 'MPF': mpmath.mpf}


# ------------------------------------------------------------------ backgrounds
@dataclass
class Background:
    """Background metric functions and parameters in the notebook's conventions (M = total mass for the
    asymptotic factor; rp = horizon; rp/b = 1/(2 kappa) for the horizon exponent; OmH = horizon angular velocity).
    `jets(r, chi)` returns a dict with keys 'Gi_ab' (i = 1..5; a, b = orders of r and chi derivatives, a + b <= 2).
    Optional extended-precision versions: `exact()` -> dict of mpf M, rp, b, OmH at the current mpmath precision,
    and `jets_mp(r, chi)` on object arrays of mpf.  Both must describe the same metric to that precision."""
    M: float
    rp: float
    b: float
    OmH: float
    jets: callable = field(repr=False)
    exact: callable = field(default=None, repr=False)
    jets_mp: callable = field(default=None, repr=False)
    fluid: callable = field(default=None, repr=False)    # (r, chi, env, mp=False) -> background matter fields


def kerr(a: float, M: float = 1.0) -> Background:
    """Kerr in Boyer-Lindquist coordinates, signature (+,-,-,-): G1 = 1 - 2Mr/Sigma, G2 = Sigma/Delta,
    G3 = Sigma/(1 - chi^2), G4 = (r^2 + a^2 + 2 M a^2 r (1 - chi^2)/Sigma)(1 - chi^2), G5 = 2 M a r (1 - chi^2)/Sigma."""
    import sympy as sp
    r, x, A, MM = sp.symbols('r chi a M')
    Sig = r**2 + A**2*x**2
    Del = r**2 - 2*MM*r + A**2
    G = [1 - 2*MM*r/Sig, Sig/Del, Sig/(1 - x**2),
         (r**2 + A**2 + 2*MM*A**2*r*(1 - x**2)/Sig)*(1 - x**2), 2*MM*A*r*(1 - x**2)/Sig]
    exprs = {f'G{i}_{da}{db}': sp.diff(g, r, da, x, db)
             for i, g in enumerate(G, start=1) for da in range(3) for db in range(3 - da)}
    funcs = {k: sp.lambdify((r, x, A, MM), e, 'numpy') for k, e in exprs.items()}
    funcs_mp = {k: sp.lambdify((r, x, A, MM), e, 'mpmath') for k, e in exprs.items()}

    def jets(rr, xx):
        return {k: np.broadcast_to(f(rr, xx, a, M), np.broadcast(rr, xx).shape).astype(float) for k, f in funcs.items()}

    def exact():                                        # the exact binary values of a and M, at mpmath precision
        a_, M_ = mpmath.mpf(a), mpmath.mpf(M)
        b_ = mpmath.sqrt(1 - a_**2)
        rp_ = M_*(1 + b_)
        return dict(M=M_, rp=rp_, b=b_, OmH=a_/(2*M_*rp_))

    def jets_mp(rr, xx):
        a_, M_ = mpmath.mpf(a), mpmath.mpf(M)
        return {k: np.array([f(ri, xi, a_, M_) for ri, xi in zip(rr, xx)], dtype=object) for k, f in funcs_mp.items()}

    b = math.sqrt(1 - a**2)
    rp = M*(1 + b)
    return Background(M=M, rp=rp, b=b, OmH=a/(2*M*rp), jets=jets, exact=exact, jets_mp=jets_mp, fluid=zero_fluid)


def zero_fluid(r, chi, env, mp=False):
    """Vacuum: no matter (the fluid-closure equations then reduce to Chung's; h7..h9 drop out)."""
    z = mpmath.mpf(0) if mp else 0.0
    return {f'{s}x{d}': z for s in ('En0', 'P10', 'P20') for d in ('00', '10', '01')} | {'cs1x00': z, 'cs2x00': z}


# ------------------------------------------------------------------ spectral basis
def legendre_bar(m, ells, x):
    """Normalised associated Legendre Pbar_ell^m(x) and d/dx, arrays (len(ells), len(x))."""
    lmax = max(ells)
    P = np.empty((len(ells), len(x))); dP = np.empty_like(P)
    for i, xi in enumerate(x):
        p, dp = lpmn(m, lmax, xi)
        for j, l in enumerate(ells):
            nrm = math.exp(0.5*(math.log((2*l + 1)/2) + gammaln(l - m + 1) - gammaln(l + m + 1)))
            P[j, i], dP[j, i] = nrm*p[m, l], nrm*dp[m, l]
    return P, dP


POLAR_TYPE = {1, 2, 3, 4, 7, 8}          # h1..h4 (metric) and h7, h8 (fluid radial / polar-tangential displacement)


@dataclass
class Grid:
    Nz: int
    Nchi: int
    m: int
    sector: str                                 # 'even' or 'odd'
    nfun: int = 6                               # 6: vacuum METRICS; 9: with the fluid displacement (h7, h8, h9)

    def __post_init__(self):
        mm = abs(self.m)
        k = np.arange(self.Nz + 1)
        self.z = np.cos(np.pi*(2*k + 1)/(2*(self.Nz + 1)))                 # Chebyshev-Gauss, interior
        xg, _ = np.polynomial.legendre.leggauss(2*self.Nchi + 2)
        self.chi = np.sort(xg[xg > 0])[: self.Nchi + 1]                     # positive Gauss-Legendre nodes
        par = 0 if self.sector == 'even' else 1
        ell_all = np.arange(mm, mm + 2*(self.Nchi + 1) + 1)
        # ell lists per function k: parity of (ell + |m|) is `par` for the polar-type functions (h1..h4, h7, h8)
        # and the opposite for the axial-type ones (h5, h6, h9)
        self.ells = {k: [l for l in ell_all if (l + mm) % 2 == (par if k in POLAR_TYPE else 1 - par)][: self.Nchi + 1]
                     for k in range(1, self.nfun + 1)}
        self.unknowns = [(k, n, l) for k in range(1, self.nfun + 1) for n in range(self.Nz + 1) for l in self.ells[k]]
        self.index = {u: i for i, u in enumerate(self.unknowns)}

    def points(self):
        """Collocation points (z, chi), flattened with z the slow index."""
        Z, X = np.meshgrid(self.z, self.chi, indexing='ij')
        return Z.ravel(), X.ravel()


# ------------------------------------------------------------------ operator assembly
def coefficients(eqs: Equations, bg: Background, grid: Grid, rhoH=0.0, rhoI=1.0, dps=None, cache=None):
    """Equation coefficients c[a,k,j,s,p,q] at the collocation points of `grid` (the points depend only on Nz, Nchi,
    so one evaluation serves both reflection sectors).  dps: evaluate in mpmath at that many digits (object arrays),
    which needs bg.exact and bg.jets_mp; otherwise double.
    cache: a label identifying the background (e.g. a library solution name); results are pickled under
    metrics/cache/ keyed by (label, Nz, Nchi, m, rhoH, rhoI, dps)."""
    if cache is not None:
        import hashlib
        import pickle
        key = f'{cache}|{grid.Nz}|{grid.Nchi}|{grid.m}|{rhoH}|{rhoI}|{dps}|{eqs.tag}'
        path = HERE/'cache'/(hashlib.sha1(key.encode()).hexdigest()[:16] + '.pkl')
        if path.exists():
            return pickle.loads(path.read_bytes())
        out = coefficients(eqs, bg, grid, rhoH, rhoI, dps)
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(pickle.dumps(out))
        return out
    z, x = grid.points()
    if dps is None:
        r = 2*bg.rp/(1 + z)
        env = dict(r=r, CHI=x, m=float(grid.m), M=bg.M, rp=bg.rp, b=bg.b, OmH=bg.OmH, rhoH=rhoH, rhoI=rhoI,
                   **bg.jets(r, x))
        if bg.fluid is not None:
            env.update(bg.fluid(r, x, env))
        return dict(values=eqs.evaluate(env), dps=None, npts=len(z))
    with mpmath.workdps(dps):
        ex = bg.exact()
        r_mp = np.array([2*ex['rp']/(1 + mpmath.mpf(zi)) for zi in z], dtype=object)
        x_mp = np.array([mpmath.mpf(xi) for xi in x], dtype=object)
        env = dict(r=r_mp, CHI=x_mp, m=mpmath.mpf(grid.m), rhoH=mpmath.mpf(rhoH), rhoI=mpmath.mpf(rhoI),
                   **ex, **bg.jets_mp(r_mp, x_mp))
        if bg.fluid is not None:
            env.update(bg.fluid(r_mp, x_mp, env, mp=True))
        return dict(values=eqs.evaluate(env, mp=True), dps=dps, npts=len(z))


def quadratic_operator(eqs: Equations, bg: Background, grid: Grid, rhoH=0.0, rhoI=1.0, row_scale=True, dps=None,
                       coeffs=None, phase=None):
    """D0, D1, D2 with D(w) = D0 + w D1 + w^2 D2.  Rows: 10 equations x collocation points; columns: grid.unknowns.

    phase: optional callable r -> (beta, dbeta/dr) for an extra radial factor h_k = B(r) h~_k with B'/B = w beta(r).
    The unknowns become h~_k, and D(w) becomes quartic: the tuple returned is then (D0, ..., D4).  Used to take out the
    phase that the correction functions otherwise carry when the local tortoise coordinate differs from the one built
    into the asymptotic factor (a halo: the factor carries the total mass, the hole sees much less).

    dps: if set, the equation coefficients (including their sum over powers of ell) are evaluated in mpmath at
    that many digits and rounded to double only afterwards; requires bg.exact and bg.jets_mp.
    coeffs: output of coefficients() for the same background and points, to skip re-evaluating them."""
    if coeffs is None:
        coeffs = coefficients(eqs, bg, grid, rhoH, rhoI, dps)
    z, x = grid.points()
    r = 2*bg.rp/(1 + z)
    npts = len(z)
    dz, d2z = -2*bg.rp/r**2, 4*bg.rp/r**3                                  # z = 2 rp/r - 1
    I = np.eye(grid.Nz + 1)
    T0 = np.stack([Ch.chebval(z, I[n]) for n in range(grid.Nz + 1)])
    Tz = np.stack([Ch.chebval(z, Ch.chebder(I[n])) for n in range(grid.Nz + 1)])
    Tzz = np.stack([Ch.chebval(z, Ch.chebder(I[n], 2)) for n in range(grid.Nz + 1)])
    Tr = [T0, Tz*dz, Tzz*dz**2 + Tz*d2z]                                   # d^j/dr^j T_n(z(r)), (Nz+1, npts)
    ell_values = sorted({l for k in grid.ells for l in grid.ells[k]})
    Pb, dPb = legendre_bar(abs(grid.m), ell_values, x)
    li = {l: i for i, l in enumerate(ell_values)}
    by_q = defaultdict(dict)                              # (a,k,j,s,p) -> {q: values}
    for (a, k, j, s, p, q), val in coeffs['values'].items():
        by_q[(a, k, j, s, p)][q] = val
    if phase is not None:
        beta, dbeta = phase(r)
        # d/dr (B T) / B = T' + w beta T,  d^2/dr^2 (B T) / B = T'' + 2 w beta T' + (w^2 beta^2 + w beta') T
        extra = {1: [(1, beta*T0)], 2: [(1, 2*beta*Tr[1] + dbeta*T0), (2, beta**2*T0)]}
    else:
        extra = {}
    D = [np.zeros((10*npts, len(grid.unknowns)), dtype=complex) for _ in range(5 if phase is not None else 3)]
    for (a, k, j, s, p), vals in by_q.items():
        rows = slice((a - 1)*npts, a*npts)
        for ell in grid.ells[k]:
            if coeffs['dps'] is None:
                val = sum(float(ell)**q*v for q, v in vals.items())
            else:
                with mpmath.workdps(coeffs['dps']):
                    val = sum(ell**q*v for q, v in vals.items())
                    val = np.array([complex(t) for t in np.broadcast_to(np.asarray(val, dtype=object), (npts,))])
            coeff = np.broadcast_to(val, (npts,))*(Pb[li[ell]] if s == 0 else dPb[li[ell]])
            cols = [grid.index[(k, n, ell)] for n in range(grid.Nz + 1)]
            D[p][rows, cols] += coeff[:, None]*Tr[j].T
            for dp, basis in extra.get(j, []):
                D[p + dp][rows, cols] += coeff[:, None]*basis.T
    if row_scale:
        scale = 1/np.maximum(np.abs(np.hstack(D)).max(axis=1), 1e-300)
        D = [Di*scale[:, None] for Di in D]
    return tuple(D)


# ------------------------------------------------------------------ Newton-Raphson (Chung et al. 2024 I, Sec. IV)
def newton(*args, lead=1, wtol=1e-13, maxit=30, verbose=False, v0=None):
    """newton(D0, D1, ..., Dn, grid, w0): solve D(w) v = 0, D(w) = sum_p w^p D_p, with v[(lead, 0, |m|)] = 1.
    lead = 1: polar-led; lead = 5: axial-led.

    The collocated system is overdetermined, so at finite resolution its least-squares residual |f| saturates at
    the truncation error rather than reaching zero; Gauss-Newton therefore stops on the size of the frequency
    update, |dw| < wtol |w|, not on |f|."""
    *Ds, grid, w0 = args
    fix = grid.index[(lead, 0, abs(grid.m))]
    free = np.array([i for i in range(Ds[0].shape[1]) if i != fix])
    if v0 is None:
        v = np.zeros(Ds[0].shape[1], dtype=complex); v[fix] = 1.0
    else:                                   # start from a given vector (e.g. prolonged from a lower resolution)
        v = np.asarray(v0, dtype=complex)/v0[fix]
    w = complex(w0)
    hist = []
    for it in range(maxit):
        Dw = sum(w**p*Dp for p, Dp in enumerate(Ds))
        dDw = sum(p*w**(p - 1)*Dp for p, Dp in enumerate(Ds) if p)
        f = Dw @ v
        J = np.hstack([Dw[:, free], (dDw @ v)[:, None]])
        dx = np.linalg.lstsq(J, -f, rcond=None)[0]
        v[free] += dx[:-1]
        w += dx[-1]
        hist.append((w, np.linalg.norm(f), abs(dx[-1])))
        if verbose:
            print(f'  it {it:2d}  w = {w.real:+.12f} {w.imag:+.12f}i   |f| = {hist[-1][1]:.3e}  |dw| = {hist[-1][2]:.1e}')
        if it >= 1 and abs(dx[-1]) < wtol*abs(w):      # at least two steps: the first can be tiny by accident
            break
    return w, v, hist


def prolong(v, grid_from, grid_to):
    """Map a coefficient vector to a finer grid (zero padding in n and l)."""
    out = np.zeros(len(grid_to.unknowns), dtype=complex)
    for i, u in enumerate(grid_from.unknowns):
        j = grid_to.index.get(u)
        if j is not None:
            out[j] = v[i]
    return out
