"""The static Einstein-cluster black hole (Cardoso et al. 2022 family) as a METRICS Background, in Chung's coordinates.

Areal radius r = Chung's r, local horizon mass m_H = 1 (r_p = 2), p_r = 0:
    G1 = A = (1 - 2m/r) e^{2 psi},  G2 = B = 1/(1 - 2m/r),  G3 = r^2/(1 - chi^2),  G4 = r^2 (1 - chi^2),  G5 = 0,
    m(r) = 1 + Mh G(r),  psi' = m'/(r - 2m),  psi(inf) = 0.
Peeling: M = M_tot, r_p = 2, rp/b = 1/(2 kappa) with kappa = e^{psi_H}/4, Omega_H = 0.
Jets to third order (for the fluid source), in double and in mpmath; psi by quadrature (scipy / mpmath.quad).
Used to check the 2D fluid-closure METRICS against the independent 1D results (static_fluid/, scripts/axial_qnm_static.py).
"""
from __future__ import annotations

import math

import mpmath
import numpy as np
import sympy as sp
from scipy.integrate import quad

from metrics_solver import Background

_r, _x, _psi, _Mh = sp.symbols('r chi psi Mh')


def static_cluster(G_expr, Mh, fluid=None):
    """G_expr: sympy expression in the symbol sympy.Symbol('r') (use static_background.R), G and G' zero at r = 2
    (Piecewise allowed).  fluid: a Background.fluid callable (e.g. numerical_background.matter_from_metric())."""
    m = 1 + _Mh*G_expr
    dpsi = sp.diff(m, _r)/(_r - 2*m)

    def dr(e):      # total d/dr with psi' substituted
        return sp.diff(e, _r) + sp.diff(e, _psi)*dpsi

    A = (1 - 2*m/_r)*sp.exp(2*_psi)
    B = 1/(1 - 2*m/_r)
    Gs = [A, B, _r**2/(1 - _x**2), _r**2*(1 - _x**2), sp.Integer(0)]
    exprs = {}
    for i, g in enumerate(Gs, start=1):
        d = {(0, 0): g}
        for tot in range(1, 4):
            for da in range(tot, -1, -1):
                db = tot - da
                d[(da, db)] = dr(d[(da - 1, db)]) if da else sp.diff(d[(da, db - 1)], _x)
        for (da, db), e in d.items():
            exprs[f'G{i}_{da}{db}'] = e
    args = (_r, _x, _psi, _Mh)
    f_np = {k: sp.lambdify(args, e, 'numpy') for k, e in exprs.items()}
    f_mp = {k: sp.lambdify(args, e, 'mpmath') for k, e in exprs.items()}
    m_np = sp.lambdify((_r, _Mh), m, 'numpy')
    m1_np = sp.lambdify((_r, _Mh), sp.diff(m, _r), 'numpy')
    m_mp = sp.lambdify((_r, _Mh), m, 'mpmath')
    m1_mp = sp.lambdify((_r, _Mh), sp.diff(m, _r), 'mpmath')
    Mh_f = float(Mh)

    def psi_np(R):
        if not Mh_f:
            return 0.0
        integrand = lambda s: float(m1_np(s, Mh_f)/(s - 2*m_np(s, Mh_f)))
        pts = [p for p in (3.0, 4.0, 6.0, 10.0, 30.0, 100.0, 300.0, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8) if p > R]   # to 1e8: a0 up to 1e6
        lo, tot = R, 0.0
        for p in pts:
            tot += quad(integrand, lo, p, epsabs=0, epsrel=1e-13, limit=400)[0]
            lo = p
        return -(tot + quad(integrand, lo, np.inf, epsabs=0, epsrel=1e-13, limit=400)[0])

    def psi_mp(R):
        if not Mh_f:
            return mpmath.mpf(0)
        Mh_m = mpmath.mpf(Mh)
        integrand = lambda s: m1_mp(s, Mh_m)/(s - 2*m_mp(s, Mh_m))
        pts = [R] + [mpmath.mpf(p) for p in (3, 4, 6, 10, 30, 100, 300, 1000, 10**4, 10**5, 10**6, 10**7, 10**8) if p > R] + [mpmath.inf]
        return -mpmath.quad(integrand, pts)

    Gf = sp.lambdify(_r, G_expr, 'numpy')
    Mtot = 1 + Mh_f*(2*float(Gf(2e12)) - float(Gf(1e12))) if Mh_f else 1.0
    psiH = psi_np(2.0)
    kappa = math.exp(psiH)/4

    def jets(r, chi):
        r, chi = np.broadcast_arrays(np.asarray(r, float), np.asarray(chi, float))
        ps = np.array([psi_np(v) for v in r.ravel()]).reshape(r.shape)
        return {k: np.broadcast_to(np.asarray(f(r, chi, ps, Mh_f), float), r.shape).copy() for k, f in f_np.items()}

    psi_cache = {}

    def jets_mp(r, chi):
        Mh_m = mpmath.mpf(Mh)
        ps = []
        for v in r:
            key = mpmath.nstr(v, 30)
            if key not in psi_cache:
                psi_cache[key] = psi_mp(v)
            ps.append(psi_cache[key])
        return {k: np.array([f(ri, ci, pi, Mh_m) for ri, ci, pi in zip(r, chi, ps)], dtype=object) for k, f in f_mp.items()}

    def exact():
        Mh_m = mpmath.mpf(Mh)
        # M_tot from the profile's 1/r tail; psi_H by quadrature
        M_ = 1 + Mh_m*(2*mpmath.mpf(Gf(2e12)) - mpmath.mpf(Gf(1e12))) if Mh_f else mpmath.mpf(1)
        kap = mpmath.exp(psi_mp(mpmath.mpf(2)))/4
        rp_ = mpmath.mpf(2)
        return dict(M=M_, rp=rp_, b=2*kap*rp_, OmH=mpmath.mpf(0))

    bg = Background(M=Mtot, rp=2.0, b=2*kappa*2.0, OmH=0.0, jets=jets, exact=exact, jets_mp=jets_mp, fluid=fluid)

    def peel(R_):
        """(r*', r*'') of the exact tortoise coordinate, r*' = 1/F, F = e^psi (1 - 2m/r), for numeric_operator."""
        R_ = float(R_)
        m0, m1 = float(m_np(R_, Mh_f)), float(m1_np(R_, Mh_f))
        e = math.exp(psi_np(R_))
        F = e*(1 - 2*m0/R_)
        dpsi = m1/(R_ - 2*m0)
        F1 = e*(dpsi*(1 - 2*m0/R_) - 2*(m1*R_ - m0)/R_**2)
        return 1/F, -F1/F**2
    bg.peel_exact = peel          # opt in with bg.peel = bg.peel_exact (numeric_operator; double precision)
    return bg


R = _r


def hartle_thorne(G_expr, Mh, J, fluid=None, ngrid=600):
    """Slowly rotating (O(J)) Einstein-cluster black hole: the static cluster plus Hartle's frame dragging.
    For a halo co-rotating with the ZAMO (T^t_phi = 0) the frame-dragging equation is source-free,
        (r^4 j omega')' = 0,  j = 1/sqrt(A B) = e^{-psi}   =>   omega(r) = 6 J int_r^inf e^{psi} r'^-4 dr'
    (vacuum: 2J/r^3), and at O(J) only g_t phi changes:  G5 = omega(r) r^2 (1 - chi^2)  (signature +,-,-,-).
    The metric is written in lapse form, g_tt = N^2 - omega^2 g_phiphi with N^2 = A (i.e. G1 = A - omega^2 r^2 (1-chi^2)):
    this differs from Hartle-Thorne only at O(J^2) but keeps the horizon EXACT (G1 G4 + G5^2 = N^2 G4 ∝ r - 2, and
    d_t + Omega_H d_phi null at r = 2).  Without it the O(J^2) mismatch leaves singular horizon terms that the peeling
    cannot cancel, and the METRICS eigenvalue is destroyed as nodes approach the horizon.
    J is in units of the local horizon mass (m_H = 1).  Omega_H = omega(2).  Double precision only (jets to 3rd order);
    the metric is exact to O(J), so frequencies are good to O(J^2) -- use symmetric differences in J for slopes."""
    from scipy.interpolate import CubicSpline
    base = static_cluster(G_expr, Mh, fluid=fluid)
    m = 1 + _Mh*G_expr
    m_f = [sp.lambdify(_r, sp.diff(m, _r, k).subs(_Mh, Mh), 'numpy') for k in range(3)]
    Mh_f = float(Mh)

    def mm(R, k=0):
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            return np.broadcast_to(np.asarray(m_f[k](np.asarray(R, dtype=float)), float), np.shape(R)).copy()
    # psi on a log grid (quadrature), then omega by integrating e^psi r^-4 inward from infinity
    Rg = np.geomspace(2.0, 1e9, ngrid)
    if Mh_f:
        integrand = lambda s: float(mm(s, 1)/(s - 2*mm(s)))
        seg = [quad(integrand, a, b, epsabs=0, epsrel=1e-12, limit=200)[0] for a, b in zip(Rg[:-1], Rg[1:])]
        tail = quad(integrand, Rg[-1], np.inf, epsabs=0, epsrel=1e-12, limit=200)[0]
        psig = -(np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]]) + tail)
    else:
        psig = np.zeros_like(Rg)
    lnR = np.log(Rg)
    psi_s = CubicSpline(lnR, psig)
    # I(r) = int_r^inf e^psi r'^-4 dr' = int e^{psi - 3 ln r'} d ln r'
    f_int = np.exp(psig - 3*lnR)
    seg = np.array([quad(lambda t: float(np.exp(psi_s(t) - 3*t)), a, b, epsabs=0, epsrel=1e-12)[0]
                    for a, b in zip(lnR[:-1], lnR[1:])])
    Ig = np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]]) + np.exp(psig[-1])/(3*Rg[-1]**3)
    I_s = CubicSpline(lnR, np.log(Ig))

    def omega_jets(r):
        r = np.asarray(r, float)
        psi = psi_s(np.log(r))
        m0, m1, m2 = mm(r), mm(r, 1), mm(r, 2)
        d1 = m1/(r - 2*m0)
        d2 = (m2*(r - 2*m0) - m1*(1 - 2*m1))/(r - 2*m0)**2
        e = np.exp(psi)
        w0 = 6*J*np.exp(I_s(np.log(r)))
        w1 = -6*J*e/r**4
        w2 = -6*J*e*(d1/r**4 - 4/r**5)
        w3 = -6*J*e*((d2 + d1**2)/r**4 - 8*d1/r**5 + 20/r**6)
        return w0, w1, w2, w3

    def jets(r, chi):
        out = base.jets(r, chi)
        r_, x_ = np.broadcast_arrays(np.asarray(r, float), np.asarray(chi, float))
        w = omega_jets(r_)
        # G5 = omega(r) * r^2 * s(x), s = 1 - x^2 :  d^a_r d^b_x
        q = [w[0]*r_**2, w[1]*r_**2 + 2*r_*w[0], w[2]*r_**2 + 4*r_*w[1] + 2*w[0],
             w[3]*r_**2 + 6*r_*w[2] + 6*w[1]]                                   # d^a/dr^a (omega r^2)
        s = [1 - x_**2, -2*x_, -2*np.ones_like(x_), np.zeros_like(x_)]
        # lapse form: G1 = A - P(r) s(x), P = omega^2 r^2
        w0, w1, w2, w3 = w
        P = [w0**2*r_**2, 2*w0*w1*r_**2 + 2*w0**2*r_,
             2*(w1**2 + w0*w2)*r_**2 + 8*w0*w1*r_ + 2*w0**2,
             2*(3*w1*w2 + w0*w3)*r_**2 + 12*(w1**2 + w0*w2)*r_ + 12*w0*w1]
        for a in range(4):
            for b in range(4 - a):
                out[f'G5_{a}{b}'] = q[a]*s[b]
                out[f'G1_{a}{b}'] = out[f'G1_{a}{b}'] - P[a]*s[b]
        return out

    OmH = float(omega_jets(np.array([2.0]))[0][0])
    bg = Background(M=base.M, rp=2.0, b=base.b, OmH=OmH, jets=jets, exact=None, jets_mp=None, fluid=fluid)
    bg.omega = lambda r: omega_jets(np.asarray(r, float))[0]
    bg.peel_exact = base.peel_exact      # static tortoise; frame dragging changes it only at O(J^2)
    return bg
