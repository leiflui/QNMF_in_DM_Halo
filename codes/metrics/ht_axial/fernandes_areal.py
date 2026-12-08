"""Fernandes' static halo (Fernandes 2025, closed-form conformal factor b(R)) recast in areal radius with m_H = 1
(horizon at r = 2), as the backgrounds of scripts/axial_qnm_static.py and static_fluid/polar_solver.py expect:
    rho = b^2 R,  q = 1 + 2 R b'/b = sqrt(1 - 2m/rho),  m = rho (1 - q^2)/2,
    dm/drho = 4 pi rho^2 eps = 2 c1 R (1 - r_H/R)^2 / ((R + a0)^3 b)    (regular at the horizon),
    dpsi/dR = 2 c1 (1 - r_H/R)^2 / ((R + a0)^3 b q)                    (regular),  psi(inf) = 0,
c1 = Mh (a0 + r_H) with Mh, a0 the solver inputs (DMQNM_MH, DMQNM_A0; r_H = 1/2).  Lengths are divided by m_H = rho_H/2.
Used by ht_axial_cs.py and codes/scripts/halo_220_static_anchors.py."""
import math
import sys
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.interpolate import CubicSpline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fernandes_static import _b_expr, _R  # noqa: E402


class FernandesAreal:
    def __init__(self, Mh, a0, rh=0.5):
        self.Mh = float(Mh)
        rhs = sp.Rational(1, 2)
        c1, c2 = sp.nsimplify(Mh)*(sp.nsimplify(a0) + rhs), sp.nsimplify(a0)
        b = _b_expr(rhs, c1, c2); bR = sp.diff(b, _R); q = 1 + 2*_R*bR/b; rho = b**2*_R
        f = lambda e: sp.lambdify(_R, e, 'numpy')
        self.fb, self.fq, self.frho = f(b), f(q), f(rho)
        self.frhoR = f(b**2*q)                                         # d rho / dR
        m1e = 2*c1*_R*(1 - rhs/_R)**2/((_R + c2)**3*b)
        self.fm1 = f(m1e)                                                # dm/drho
        self.fm1R = f(sp.diff(m1e, _R))                                  # d(dm/drho)/dR
        self.fdpsiR = f(2*c1*(1 - rhs/_R)**2/((_R + c2)**3*b*q))       # dpsi/dR
        self.rh = rh
        self.rhoH = float(self.frho(rh)); self.mH = self.rhoH/2
        # psi(R): cumulative Gauss-Legendre in ln(R - rh), spline
        lu = np.linspace(math.log(1e-12), math.log(1e12), 30001)
        xg, wg = np.polynomial.legendre.leggauss(10)
        a_, b_ = lu[:-1], lu[1:]
        uu = np.exp(0.5*(a_ + b_)[:, None] + 0.5*(b_ - a_)[:, None]*xg[None, :])
        with np.errstate(all='ignore'):
            seg = (0.5*(b_ - a_)[:, None]*wg[None, :]*np.nan_to_num(self.fdpsiR(rh + uu))*uu).sum(axis=1)
        Rend = rh + math.exp(lu[-1])
        tail = -2*float(c1)/(2*Rend**2) if Mh else 0.0               # dpsi/dR ~ 2 c1 / R^3 far out
        psig = tail - np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]])
        self.lu, self.psi_spl = lu, CubicSpline(lu, psig)
        self.psiH = float(psig[0])
        self.kappa = math.exp(self.psiH)/4
        self.MBH = math.exp(self.psiH)
        # areal r (m_H = 1) -> R by log-log spline + Newton
        lsub = lu[::50]; lsub = lsub[lsub > math.log(1e-6)]          # rho - rho_H ~ (R - rh)^2 is rounding below
        with np.errstate(all='ignore'):
            lr = np.log(self.frho(rh + np.exp(lsub)) - self.rhoH)
        ok = np.isfinite(lr) & np.concatenate([[True], np.diff(lr) > 0])
        self.inv = CubicSpline(lr[ok], lsub[ok])

    def R_of(self, r):
        r = np.atleast_1d(np.asarray(r, float)); target = r*self.mH
        R = self.rh + np.exp(self.inv(np.log(np.maximum(target - self.rhoH, 1e-300))))
        for _ in range(6):
            R = R - (self.frho(R) - target)/self.frhoR(R)
        return R

    def m(self, r):
        R = self.R_of(r); rho = self.frho(R); q = self.fq(R)
        return rho*(1 - q**2)/2/self.mH

    def m1(self, r):
        return self.fm1(self.R_of(r))

    def psi(self, r):
        R = float(self.R_of(r)[0])
        return float(self.psi_spl(math.log(max(R - self.rh, math.exp(self.lu[0])))))

    def dpsi(self, r):
        R = self.R_of(r)
        return float((self.fdpsiR(R)/self.frhoR(R))[0]*self.mH)
