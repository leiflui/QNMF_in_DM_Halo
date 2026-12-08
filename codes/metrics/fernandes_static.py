"""Independent static solution of Fernandes & Cardoso's halo (Fernandes 2025, Supplemental Eqs. (i)-(iii)), as a
METRICS Background in the SAME coordinates and units as numerical_background.from_solution (r = R + r_H^2/R + M,
M_BH = 1 by the Smarr mass), so that METRICS runs on identical grids and the two can be compared node by node.

Why: to validate the Julia metric -> METRICS pipeline on Fernandes' own halo.  Their static limit is NOT Cardoso et al.
2022's metric (Supplemental: "we cannot directly use the energy density profile obtained in Ref. [18]"), so the
literature check covers METRICS but not the numerical metrics; this gives the same spacetime independently.

Their static metric (solver ansatz, h = 1, omega = 0): spatial part b^4 (dR^2 + R^2 dOmega^2), b(R) analytic (Julia
Solver.jl b(x, rh, c1, c2), x = 1 - 2 r_H/R, c1 = M_h (a0 + r_H), c2 = a0): the profile eps ~ b^-5 makes the
Hamiltonian constraint linear.  Then, with no further input from the solver:
    rho = b^2 R (areal),   1 - 2m/rho = (1 + 2 R b'/b)^2,   psi' = m'/(rho - 2m) (Einstein cluster, p_r = 0),
    g_tt = e^{2 psi} (1 + 2 R b'/b)^2,  psi(inf) = 0 (quadrature).
Vacuum check: b = 1 + r_H/R gives g_tt = (N_-/N_+)^2, isotropic Schwarzschild."""
from __future__ import annotations

import math

import mpmath
import numpy as np
import sympy as sp
from scipy.integrate import quad

from metrics_solver import Background

_R, _x, _psi = sp.symbols('R chi psi')


def _b_expr(rh, c1, c2):
    """Julia Solver.jl b(x, rh, c1, c2) with x = 1 - 2 rh/R (solver units)."""
    x = 1 - 2*rh/_R
    num = c2*(-1 + x)*(-24*rh**2 + c2**2*(-3 + x) + c2*rh*(-17 + 11*x))/(-2*rh + c2*(-1 + x))
    logs = 2*rh*(3*rh*(-1 + x)*sp.log(rh/(c2 + rh)) - 2*(2*c2 + 3*rh)*sp.log(2*rh/(c2 + 2*rh - c2*x))
                 + c2*(-1 + x)*sp.log(2*rh**2/((c2 + rh)*(c2 + 2*rh - c2*x))))
    return (3 - x)*(1 + c1*(num + logs)/(2*c2**4*(-3 + x)))/2


def fernandes_static(Mh, a0, rh=0.5, fluid=None):
    """Mh, a0 in solver units (the Julia DMQNM_MH, DMQNM_A0; r_H = rh = 1/2), no cutoff.  Returns a Background in
    M_BH = 1 units with the same radial coordinate as numerical_background.from_solution."""
    rh, c1, c2 = sp.Rational(1, 2) if rh == 0.5 else rh, sp.nsimplify(Mh)*(sp.nsimplify(a0) + sp.Rational(1, 2)), sp.nsimplify(a0)
    b = _b_expr(rh, c1, c2)
    bR = sp.diff(b, _R)
    q = 1 + 2*_R*bR/b                                     # sqrt(1 - 2m/rho)
    rho = b**2*_R
    m = rho*(1 - q**2)/2
    # psi_R = m_R/(rho - 2m) = m_R/(rho q^2) is 0/0 at the horizon (q -> 0), and quadrature samples next to the endpoint
    # turned the cancellation into a spurious psi_H = -0.00265 in vacuum.  Use m'(rho) = 4 pi rho^2 eps (tt equation,
    # exact), rho_R = b^2 q and Fernandes' eps = c1 (1 - rh/R)^2 / (2 pi R (R + a0)^3 b^5):
    dpsi = 2*c1*(1 - rh/_R)**2/((_R + c2)**3*b*q)           # regular at the horizon, exactly 0 in vacuum
    f_dpsi = sp.lambdify(_R, dpsi, 'mpmath')
    f_b = sp.lambdify(_R, b, 'mpmath')
    f_q = sp.lambdify(_R, q, 'mpmath')
    f_rho = sp.lambdify(_R, rho, 'mpmath')
    rhf = float(rh)
    mp_ = mpmath.mp
    mp_.dps = 30

    def psi_of(Rv):
        pts = [mpmath.mpf(Rv)] + [mpmath.mpf(p) for p in (1, 2, 5, 10, 30, 100, 300, 1e3, 1e4, 1e5, 1e6, 1e8) if p > Rv] + [mpmath.inf]
        return -mpmath.quad(f_dpsi, pts)

    # ADM mass from b ~ 1 + M/(2R); horizon quantities in solver units
    Rbig = mpmath.mpf(10)**12
    M1 = 2*Rbig*(f_b(Rbig) - 1)
    M2 = 2*(2*Rbig)*(f_b(2*Rbig) - 1)
    M_adm = float(2*M2 - M1)                                  # M(R) = M + c/R: remove the O(1/R) term (Richardson)
    psiH = float(psi_of(rhf))
    rhoH = float(f_rho(rhf))
    qR_H = float(mpmath.diff(f_q, mpmath.mpf(rhf)))
    kappa = math.exp(psiH)*qR_H/float(f_b(rhf))**2          # lim sqrt(g^RR) d_R sqrt(g_tt)
    MBH = kappa*rhoH**2                                       # Smarr (static): kappa A / 4 pi
    s = 1/MBH                                                 # solver -> M_BH units
    # Chung radial coordinate (solver units), r_C = R + rh^2/R + M_adm;  d/dr_C = (dR/dr_C) d/dR
    dRdr = 1/(1 - rh**2/_R**2)
    G1 = sp.exp(2*_psi)*q**2
    G2 = b**4*dRdr**2
    G3 = rho**2/(1 - _x**2)
    G4 = rho**2*(1 - _x**2)

    def Dr(e):
        return (sp.diff(e, _R) + sp.diff(e, _psi)*dpsi)*dRdr
    exprs = {}
    for i, g in enumerate((G1, G2, G3, G4), start=1):
        d = {(0, 0): g}
        for tot in range(1, 4):
            for da in range(tot, -1, -1):
                db = tot - da
                d[(da, db)] = Dr(d[(da - 1, db)]) if da else sp.diff(d[(da, db - 1)], _x)
        for (da, db), e in d.items():
            exprs[(i, da, db)] = e
    f_np = {k: sp.lambdify((_R, _x, _psi), e, 'numpy') for k, e in exprs.items()}
    # psi(R) tabulated once: cumulative Gauss-Legendre of the analytic psi_R in double on a log grid, spline in ln(R - rh).
    # (Per-point mpmath quadrature made hartle_thorne_from, which evaluates the jets at ~1e5 points, take hours.)
    from scipy.interpolate import CubicSpline
    f_dpsi_np = sp.lambdify(_R, dpsi, 'numpy')
    lu = np.linspace(math.log(1e-9), math.log(1e9), 24001)                 # u = R - rh
    xg, wg = np.polynomial.legendre.leggauss(10)
    a_, b_ = lu[:-1], lu[1:]
    uu = np.exp(0.5*(a_ + b_)[:, None] + 0.5*(b_ - a_)[:, None]*xg[None, :])
    with np.errstate(all='ignore'):
        seg = (0.5*(b_ - a_)[:, None]*wg[None, :]*np.nan_to_num(f_dpsi_np(rhf + uu))*uu).sum(axis=1)
    Rend = rhf + math.exp(lu[-1])
    tail = float(psi_of(Rend))                                              # psi(R_end), mpmath, once
    psig = tail - np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]])
    psi_spl = CubicSpline(lu, psig)
    psi_near = float(psi_of(rhf + math.exp(lu[0])))                         # check the inner end against mpmath
    assert abs(psi_near - psig[0]) < 1e-11, (psi_near, psig[0])

    def psi_np(Rv):
        return float(psi_spl(math.log(max(float(Rv) - rhf, math.exp(lu[0])))))

    def jets(r, chi):
        r, chi = np.broadcast_arrays(np.asarray(r, float), np.asarray(chi, float))
        rC = r/s                                               # solver units
        Rv = ((rC - M_adm) + np.sqrt((rC - M_adm)**2 - 4*rhf**2))/2
        ps = psi_spl(np.log(np.maximum(Rv - rhf, math.exp(lu[0]))))
        out = {}
        for (i, da, db), f in f_np.items():
            val = np.broadcast_to(np.asarray(f(Rv, chi, ps), float), r.shape).copy()
            scale = s**(-da) if i in (1, 2) else s**(2 - da)      # G1, G2 dimensionless; G3, G4 ~ length^2
            out[f'G{i}_{da}{db}'] = val*scale
        for da in range(4):
            for db in range(4 - da):
                out[f'G5_{da}{db}'] = np.zeros(r.shape)
        return out

    rp = (2*rhf + M_adm)*s
    kap_n = kappa/s
    bg = Background(M=M_adm*s, rp=rp, b=2*kap_n*rp, OmH=0.0, jets=jets, exact=None, jets_mp=None, fluid=fluid)
    bg.info = dict(M_adm=M_adm, MBH_solver=MBH, psiH=psiH, kappa_solver=kappa, rhoH_solver=rhoH, scale=s)
    return bg
