"""Polar gravitational QNMs of a static black hole in an Einstein cluster, with a consistent anisotropic-fluid closure.

Equations: polar_fluid.wls -> polar_L<l>.json (7 radial equations, linear in the 6 peeled unknowns f1..f6:
metric perturbation in Regge-Wheeler gauge with Chung's prefactors, and the fluid's Lagrangian displacement).
Background (areal R, local horizon mass m_H = 1, so R_H = 2; p_r = 0):
    m(R) = 1 + M_h G(R),  A = (1 - 2m/R) e^{2 psi},  B = 1/(1 - 2m/R),  psi' = m'/(R - 2m),  psi(inf) = 0,
    e = m'/(4 pi R^2),  p_t = m e / (2 (R - 2m))   (Einstein-cluster equilibrium).
Frequencies are in asymptotic time with m_H = 1 (as in scripts/axial_qnm_static.py).

Collocation: f_k = sum_n c_kn T_n(z), z = 2 R_H/R - 1, Chebyshev-Gauss nodes; D(w) = sum_p w^p D_p from exact polynomial
interpolation in w; Gauss-Newton with the Moore-Penrose step and one fixed coefficient, as in metrics_solver.newton.
The fluid displacement is undetermined where the halo is empty; the least-squares step takes its minimum-norm part.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import sympy as sp
from numpy.polynomial import chebyshev as Ch
from scipy.integrate import quad

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[0]))
from metrics_solver import newton  # noqa: E402

Rs = sp.symbols('R', positive=True)


class StaticCluster:
    """m(R) = 1 + Mh G(R); G symbolic (G, G' must vanish at R = 2)."""

    def __init__(self, G_expr, Mh):
        self.Mh = float(Mh)
        m = 1 + sp.Float(Mh)*G_expr
        self._m = [sp.lambdify(Rs, sp.diff(m, Rs, k), 'numpy') for k in range(3)]
        Gf = sp.lambdify(Rs, G_expr, 'numpy')
        self.Mtot = 1 + self.Mh*(2*float(Gf(2e12)) - float(Gf(1e12))) if Mh else 1.0
        self.psiH = self.psi(2.0)
        self.kappa = math.exp(self.psiH)/4
        self.MBH = math.exp(self.psiH)

    def m(self, R, k=0):
        # numpy floats: a Piecewise cut evaluates every branch, and the untaken one may divide by zero at R = Rc
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            v = self._m[k](np.asarray(R, dtype=float))
        return np.broadcast_to(np.asarray(v, float), np.shape(R)).copy()

    def dpsi(self, R):
        return float(self.m(R, 1)/(R - 2*self.m(R))) if self.Mh else 0.0

    def psi(self, R):
        if not self.Mh:
            return 0.0
        pts = [p for p in (3.0, 4.0, 6.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 1e4) if p > R]
        lo, s = R, 0.0
        for p in pts:
            s += quad(self.dpsi, lo, p, epsabs=0, epsrel=1e-13, limit=400)[0]
            lo = p
        s += quad(self.dpsi, lo, np.inf, epsabs=0, epsrel=1e-13, limit=400)[0]
        return -s

    def fields(self, R):
        """A0, A1, A2, B0, B1, e0, e1, pt0, pt1 at radii R."""
        m, m1, m2 = self.m(R), self.m(R, 1), self.m(R, 2)
        psi = np.array([self.psi(x) for x in R])
        e2p = np.exp(2*psi)
        dpsi = m1/(R - 2*m)
        A0 = (1 - 2*m/R)*e2p
        A1 = 2*m*e2p/R**2
        A2 = e2p*(2*m1/R**2 - 4*m/R**3 + (2*m/R**2)*2*dpsi)
        B0 = 1/(1 - 2*m/R)
        B1 = B0**2*(2*m1/R - 2*m/R**2)
        e0 = m1/(4*np.pi*R**2)
        e1 = m2/(4*np.pi*R**2) - m1/(2*np.pi*R**3)
        pt0 = m*e0/(2*(R - 2*m))
        pt1 = (m1*e0 + m*e1)/(2*(R - 2*m)) - m*e0*(1 - 2*m1)/(2*(R - 2*m)**2)
        return dict(A0=A0, A1=A1, A2=A2, B0=B0, B1=B1, e0=e0, e1=e1, pt0=pt0, pt1=pt1)

    def background_residual(self, R):
        """The three independent background Einstein equations (from polar_fluid.wls); must vanish."""
        f = self.fields(R)
        A0, A1, A2, B0, B1, e0, pt0 = (f[k] for k in ('A0', 'A1', 'A2', 'B0', 'B1', 'e0', 'pt0'))
        tt = A0*(-B0 + B0**2*(1 - 8*np.pi*R**2*e0) + R*B1)/(R**2*B0**2)
        rr = (A0 - A0*B0 + R*A1)/(R**2*A0)
        thth = -R*(R*B0*A1**2 + 2*A0**2*(16*np.pi*R*B0**2*pt0 + B1) + A0*(R*A1*B1 - 2*B0*(A1 + R*A2)))/(4*A0**2*B0**2)
        return tt, rr, thth


class PolarEquations:
    def __init__(self, l=2):
        raw = json.loads((HERE/f'polar_L{l}.json').read_text())
        self.codes = {tuple(int(t) for t in k.split('_')): compile(v, k, 'eval') for k, v in raw.items()}

    def coefficients(self, env, w):
        ns = {'Power': lambda x, y: x**y, 'Complex': complex, 'Pi': math.pi, 'Sqrt': np.sqrt, 'W': w, **env}
        return {k: np.asarray(eval(c, ns)) for k, c in self.codes.items()}


def operator(eqs, bg, N, cs2, row_scale=True):
    """D_p (p = 0..4) with D(w) = sum w^p D_p; rows 7 x (N+1) nodes, columns 6 x (N+1) coefficients."""
    k = np.arange(N + 1)
    z = np.cos(np.pi*(2*k + 1)/(2*(N + 1)))
    rp = 2.0
    R = 2*rp/(1 + z)
    dz, d2z = -2*rp/R**2, 4*rp/R**3
    I = np.eye(N + 1)
    T0 = Ch.chebvander(z, N)
    T1 = np.stack([Ch.chebval(z, Ch.chebder(I[n])) for n in range(N + 1)], axis=1)
    T2 = np.stack([Ch.chebval(z, Ch.chebder(I[n], 2)) for n in range(N + 1)], axis=1)
    Tr = [T0, T1*dz[:, None], T2*(dz**2)[:, None] + T1*d2z[:, None]]
    env = dict(r=R, M=bg.Mtot, rp=rp, kap=bg.kappa, cs2=cs2, **bg.fields(R))
    npts = N + 1
    wk = np.array([0, 1, -1, 2, -2, 3], dtype=complex)          # exact interpolation for degree <= 4, one check point
    Ds = []
    for wv in wk:
        c = eqs.coefficients(env, wv)
        D = np.zeros((7*npts, 6*npts), dtype=complex)
        for (a, kf, j), val in c.items():
            D[(a - 1)*npts:a*npts, (kf - 1)*npts:kf*npts] += np.broadcast_to(val, (npts,))[:, None]*Tr[j]
        Ds.append(D)
    V = np.vander(wk[:5], 5, increasing=True)
    Dp = np.linalg.solve(V, np.stack([D.ravel() for D in Ds[:5]])).reshape(5, *Ds[0].shape)
    check = sum(wk[5]**p*Dp[p] for p in range(5))
    assert np.max(np.abs(check - Ds[5])) <= 1e-9*np.max(np.abs(Ds[5])), 'D(w) is not a polynomial of degree <= 4'
    deg = max(p for p in range(5) if np.max(np.abs(Dp[p])) > 1e-12*np.max(np.abs(Dp)))
    Dp = [Dp[p] for p in range(deg + 1)]
    if row_scale:
        s = 1/np.maximum(np.abs(np.hstack(Dp)).max(axis=1), 1e-300)
        Dp = [D*s[:, None] for D in Dp]
    return Dp, R


class _Grid:
    """Minimal stand-in for metrics_solver.Grid so that metrics_solver.newton can be reused."""
    def __init__(self, N):
        self.m = 0
        self.index = {(kf, n, 0): (kf - 1)*(N + 1) + n for kf in range(1, 7) for n in range(N + 1)}


def solve(eqs, bg, N, cs2, w0, lead=1, **kw):
    Dp, R = operator(eqs, bg, N, cs2)
    w, v, hist = newton(*Dp, _Grid(N), w0, lead=lead, **kw)
    return w, v, hist


if __name__ == '__main__':
    eqs = PolarEquations(2)
    ref = 0.373671684418 - 0.088962315689j
    bg0 = StaticCluster(sp.Integer(0), 0)
    print('Schwarzschild, polar l = 2 (Zerilli; isospectral with Leaver):')
    for N in (16, 24, 32, 40, 48):
        w, v, hist = solve(eqs, bg0, N, 0.0, ref*1.01)
        print(f'  N={N:2d}: w = {w:.12f}   |w - Leaver| = {abs(w - ref):.2e}   its={len(hist)} |f|={hist[-1][1]:.1e}', flush=True)
