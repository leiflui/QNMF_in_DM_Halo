"""Semi-analytic benchmark: the O(chi) (Hartle-Thorne) extension of Cardoso et al. 2022 / Pezzella et al. 2025's axial
QNM problem, independent of METRICS.  Axial (l, m) = (2, 2), units m_H = 1 (horizon at r = 2), as
scripts/axial_qnm_static.py and static_background.hartle_thorne.

Master equation for Psi = F h1/r (RW gauge, consistent fluid closure, ZAMO halo; ht_axial_derivation.wls +
ht_axial_reduce.wls):
    (F^2 + c2) Psi'' + (F F' + c1) Psi' + (w^2 - V + c0) Psi = 0,   ' = d/dr,  F = e^psi (1 - 2m/r),
    V = e^{2 psi}(1 - 2m/r)[6/r^2 - 6m/r^3 + m'/r^2]   (Cardoso's static potential; checked symbolically),
    c2 = 2 F^2 W / w,
    c1 = 2 e^{2 psi}(r - 2m)[2m (W - 2 r W') + r (2 r W' - m' W)] / (r^3 w),
    c0 = -2 W w - 2 e^{2 psi}(r - 2m)[3 (r (6 + m') - 6 m) W + 2 r (3 r - 8 m) W'] / (3 r^4 w),
    W = 6 J int_r^inf e^psi r'^-4 dr'   (source-free frame dragging; W' = -6 J e^psi / r^4).
Validated in vacuum: identical to Pani, Berti & Gualtieri 2013 (arXiv 1307.7315) App. A1 at Q = 0 once Psi'' in the
O(a) terms is eliminated with the O(a^0) equation (ht_axial_vacuum_routes.wls, ht_axial_vacuum_equiv.wls).

Numerics: Chebyshev-Gauss in u = 2/r; Psi = A phi with A'/A = w alpha + beta, alpha the exact-tortoise factor of
axial_qnm_static.qnm and beta = i m Omega_H/(2 kappa)(1/(r-2) - 1/r) (horizon: e^{-i(w - m Omega_H) r*}).
Static mode from the quadratic eigenproblem; slope by first-order perturbation theory of the DISCRETE problem,
    dw/dJ = - y^H (dL/dJ) x / y^H (dL/dw) x,   x, y = right/left null vectors of L(w0, 0)  (SVD),
exact for the discretisation (no finite-J error, no eigen-solver noise).
usage: python ht_axial_1d.py "M,a0 ..." ["N ..."]      (M = 0: vacuum -> Kerr slope 0.12576616 + 0.00199587i;
       halos are compared with METRICS on the same metric by ../ht_cardoso_metrics.py)"""
import sys
from pathlib import Path

import numpy as np
import numpy.polynomial.chebyshev as Ch
from scipy.integrate import quad
from scipy.interpolate import CubicSpline

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'scripts'))
import axial_qnm_static as ax  # noqa: E402

MM, LL = 2, 2
W0 = 0.373671684418 - 0.088962315689j
KERR_SLOPE = 0.12576616 + 0.00199587j


def frame_dragging(bg):
    """w_hat(R) with W = J w_hat: w_hat = 6 int_R^inf e^psi r^-4 dr (W' = -6 J e^psi/R^4 is used analytically).
    psi on the log grid by cumulative quadrature of psi' = m'/(r - 2m) inward from infinity (one quad per segment)."""
    lr = np.linspace(np.log(2.0), np.log(1e9), 4000)
    rr = np.exp(lr)
    if bg.Mh:
        dps = lambda t: np.exp(t)*bg.dpsi(np.exp(t))
        seg = np.array([quad(dps, a, b, epsabs=0, epsrel=1e-13)[0] for a, b in zip(lr[:-1], lr[1:])])
        psig = -(np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]]) + bg.psi(rr[-1]))
    else:
        psig = np.zeros_like(rr)
    pspl = CubicSpline(lr, psig)
    seg = np.array([quad(lambda t: np.exp(float(pspl(t)) - 3*t), a, b, epsabs=0, epsrel=1e-13)[0]
                    for a, b in zip(lr[:-1], lr[1:])])
    I = np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]]) + np.exp(psig[-1])/(3*rr[-1]**3)
    Ispl = CubicSpline(lr, np.log(I))
    return lambda R: 6*np.exp(Ispl(np.log(np.asarray(R, float))))


class Problem:
    def __init__(self, bg, N):
        self.bg, self.N = bg, N
        k = np.arange(N)
        y = np.cos(np.pi*(2*k + 1)/(2*N))
        u = (y + 1)/2
        R = 2/u
        I = np.eye(N)
        self.T0 = Ch.chebvander(y, N - 1)
        T1 = np.stack([Ch.chebval(y, Ch.chebder(I[j])) for j in range(N)], axis=1)*2
        T2 = np.stack([Ch.chebval(y, Ch.chebder(I[j], 2)) for j in range(N)], axis=1)*4
        self.DR = -(u**2/2)[:, None]*T1
        self.DRR = (u**4/4)[:, None]*T2 + (u**3/2)[:, None]*T1
        m, m1 = bg.m(R), bg.m1(R)
        psi = np.array([bg.psi(r) for r in R])
        ep = np.exp(psi)
        B = 1 - 2*m/R
        F = B*ep
        dpsi = np.where(R - 2*m != 0, m1/(R - 2*m), 0.0)
        F1 = ((2*m/R**2 - 2*m1/R) + B*dpsi)*ep
        self.R, self.m, self.m1, self.ep, self.F, self.F1 = R, m, m1, ep, F, F1
        self.V = ep**2*B*(LL*(LL + 1)/R**2 - 6*m/R**3 + m1/R**2)
        self.kap = bg.kappa
        self.alpha = 1j*(1/F - (1/self.kap)*(1/(R - 2) - 1/R))
        self.alpha1 = 1j*(-F1/F**2 + (1/self.kap)*(1/(R - 2)**2 - 1/R**2))
        wh = frame_dragging(bg)
        self.wh = wh(R)
        self.whp = -6*ep/R**4
        self.OmH1 = float(wh(np.array([2.0]))[0])            # Omega_H per unit J
        self.scale = None

    def L(self, w, J):
        R, m, m1, ep, F, F1 = self.R, self.m, self.m1, self.ep, self.F, self.F1
        W, Wp = J*self.wh, J*self.whp
        c2 = 2*F**2*W/w
        c1 = 2*ep**2*(R - 2*m)*(2*m*(W - 2*R*Wp) + R*(2*R*Wp - m1*W))/(R**3*w)
        c0 = -2*W*w - 2*ep**2*(R - 2*m)*(3*(R*(6 + m1) - 6*m)*W + 2*R*(3*R - 8*m)*Wp)/(3*R**4*w)
        a2, a1, a0 = F**2 + c2, F*F1 + c1, w**2 - self.V + c0
        beta = 1j*MM*J*self.OmH1/(2*self.kap)*(1/(R - 2) - 1/R)
        beta1 = 1j*MM*J*self.OmH1/(2*self.kap)*(-1/(R - 2)**2 + 1/R**2)
        s, s1 = w*self.alpha + beta, w*self.alpha1 + beta1
        d = lambda v: v[:, None]
        Lm = d(a2)*self.DRR + d(2*a2*s + a1)*self.DR + d(a2*(s*s + s1) + a1*s + a0)*self.T0
        if self.scale is None:
            self.scale = 1/np.max(np.abs(Lm), axis=1)
        return d(self.scale)*Lm

    def static_mode(self, guess):
        return ax.qnm(self.bg, LL, self.N, guess, peel='exact')

    def slope(self, w0, h=1e-3, dJ=1e-2):
        """Symmetric differences, Richardson-extrapolated (steps d, d/2).  In J, L is a cubic (c2 beta^2 ~ J^3), so the
        extrapolation is exact up to round-off; a plain symmetric difference leaves dJ^2 x (J^3 terms), which grow like
        (r - 2)^-2 as the nodes approach the horizon (vacuum: 1e-5 errors at N = 100 for dJ = 1e-3).  In w, L has 1/w
        terms; the extrapolated error is O(h^4).  Vacuum: Kerr slope to 1e-7 for N = 40-120."""
        U, S, Vh = np.linalg.svd(self.L(w0, 0.0))
        x, y = Vh[-1].conj(), U[:, -1]
        DJ = lambda e: (self.L(w0, e) - self.L(w0, -e))/(2*e)
        Dw = lambda e: (self.L(w0 + e, 0.0) - self.L(w0 - e, 0.0))/(2*e)
        dLdJ, dLdw = (4*DJ(dJ/2) - DJ(dJ))/3, (4*Dw(h/2) - Dw(h))/3
        return -(y.conj() @ dLdJ @ x)/(y.conj() @ dLdw @ x), S[-1]/S[-2]


if __name__ == '__main__':
    cases = [tuple(float(v) for v in c.split(',')) for c in sys.argv[1].split()]
    Ns = [int(v) for v in sys.argv[2].split()] if len(sys.argv) > 2 else [60, 80, 100]
    for M, a0 in cases:
        bg = ax.Background((ax.Rs - 2)**2/(a0 + ax.Rs)**2, M)
        for N in Ns:
            P = Problem(bg, N)
            w0 = P.static_mode(np.exp(bg.psiH)*W0)
            s, sv = P.slope(w0)
            ref = np.exp(bg.psiH)*KERR_SLOPE
            print(f'M={M:g} a0={a0:g} N={N}: w0 = {w0:.12f}  dw/dJ = {s:.10f}  (sigma_min ratio {sv:.1e})   '
                  f'/ (e^psiH Kerr slope) - 1 = {s/ref - 1:+.4e}', flush=True)
