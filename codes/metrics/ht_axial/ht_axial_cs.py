"""(2,2,n) axial modes of a static Einstein-cluster BH and their Hartle-Thorne O(J) slope, by Chebyshev collocation
on a COMPLEX areal-radius contour (the real-axis version, ht_axial_1d.py, leaks for overtones: its vacuum (2,2,1)
error grows from 5e-8 at N = 60 to 1e-4 at N = 100).
Master equation (ht_axial_1d.py docstring, validated against Pani et al. 2013 in vacuum):
    (F^2 + c2) Psi'' + (F F' + c1) Psi' + (w^2 - V + c0) Psi = 0,  W = J w_hat(r),  w_hat = 6 int_r^inf e^psi r^-4.
Units m_H = 1 (horizon at r = 2), asymptotic time.  Contour: r = (2/u0) exp(i theta S(u0)), u0 = (y + 1)/2 on
Chebyshev-Gauss nodes, S = 0 at the horizon and -> 1 at infinity (transition near r ~ rm).  Peel Psi = A phi,
A'/A = w alpha + beta (exact tortoise, ingoing at the horizon with m Omega_H).
Fernandes' halo is continued through its isotropic radius R: rho(R) = b^2 R is closed-form, R(r) by Newton, and psi,
w_hat by Gauss-Legendre along the straight segment from r_H to R(r) (the singularities of b sit at R = 0, -a0).
usage: python ht_axial_cs.py Mh_solver a0_solver n "N ..." [theta rm pw]"""
import math
import sys
from pathlib import Path

import numpy as np
import numpy.polynomial.chebyshev as Ch
import sympy as sp
from scipy.linalg import eig

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ht_axial_1d as H  # noqa: E402
from fernandes_areal import FernandesAreal  # noqa: E402

MM, LL = 2, 2
W_SCHW = {0: 0.37367168441804 - 0.08896231568894j, 1: 0.34671099687916 - 0.27391487529123j}
KERR_SLOPE = {0: 0.1257661530 + 0.0019958691j, 1: 0.1438799409 + 0.0127690638j}   # Leaver (qnm 0.4.4), a -> 0


class Vacuum:
    Mh, psiH, kappa = 0.0, 0.0, 0.25
    def fields(self, r):
        r = np.asarray(r, complex)
        one = np.ones_like(r)
        return dict(m=one, m1=0*one, psi=0*one, dpsi=0*one, B=1 - 2/r, wh=2/r**3)


class Fernandes:
    def __init__(self, Mh, a0):
        self.A = FernandesAreal(Mh, a0)
        self.Mh, self.psiH, self.kappa = self.A.Mh, self.A.psiH, self.A.kappa
        self.whH = float(H.frame_dragging(self.A)(np.array([2.0]))[0])   # real-axis w_hat at the horizon

    def R_of(self, r):
        A = self.A; out = []
        Rprev = None
        for rv in np.atleast_1d(r):
            target = rv*A.mH
            if Rprev is None or abs(rv.imag) < 1e-14*abs(rv):
                R = complex(A.R_of(np.array([rv.real]))[0])
            else:
                R = Rprev*(target/(Rprev_t))**1.0 if abs(target) > 0 else Rprev
            for _ in range(60):
                dR = (A.frho(R) - target)/A.frhoR(R)
                R -= dR
                if abs(dR) < 1e-15*abs(R):
                    break
            out.append(R); Rprev, Rprev_t = R, target
        return np.array(out)

    def fields(self, r):
        A = self.A; r = np.asarray(r, complex)
        order = np.argsort(np.abs(r))                     # continue R(r) outward from the horizon
        R = np.empty_like(r); R[order] = self.R_of(r[order])
        rho, q, rhoR = A.frho(R), A.fq(R), A.frhoR(R)
        m = rho*(1 - q**2)/2/A.mH; m1 = A.fm1(R)
        dpsi = A.fdpsiR(R)/rhoR*A.mH
        # psi and w_hat from infinity inward along the ray through each node, R' = R/t, t in (0, 1]: no cancellation
        # (w_hat ~ 2/r^3 is tiny far out, and w_hat(r_H) - int would lose it), integrands are O(t) and O(t^2) at t -> 0
        from scipy.integrate import solve_ivp
        psi = np.empty_like(r); wh = np.empty_like(r)
        for i, Rv in enumerate(R):
            def rhs(t, yv, Rv=Rv):
                Rt = Rv/t; dRdt = -Rv/t**2
                dps = A.fdpsiR(Rt)*dRdt
                rt = A.frho(Rt)/A.mH
                dw = -6*np.exp(yv[0])*rt**-4*A.frhoR(Rt)/A.mH*dRdt
                return np.array([dps, dw])
            sol = solve_ivp(rhs, (1e-9, 1.0), np.zeros(2, complex), method='DOP853', rtol=1e-13, atol=1e-18)
            psi[i], wh[i] = sol.y[0, -1], sol.y[1, -1]
        return dict(m=m, m1=m1, psi=psi, dpsi=dpsi, B=q**2, wh=wh)


class Problem:
    def __init__(self, bg, N, theta=0.9, rm=25.0, pw=2):
        self.bg, self.N = bg, N
        y_ = sp.symbols('y'); u0 = (y_ + 1)/2; um = sp.Float(2/rm)
        S = lambda u: 1/(1 + (u/um)**pw)
        St = (S(u0) - S(1))/(1 - S(1))
        rexpr = (2/u0)*sp.exp(sp.I*theta*St)
        fr = [sp.lambdify(y_, sp.diff(rexpr, y_, k), 'numpy') for k in range(3)]
        k = np.arange(N); y = np.cos(np.pi*(2*k + 1)/(2*N))
        r, ry, ryy = (np.asarray(f(y), complex) for f in fr)
        I = np.eye(N)
        T0 = Ch.chebvander(y, N - 1)
        T1 = np.stack([Ch.chebval(y, Ch.chebder(I[j])) for j in range(N)], axis=1)
        T2 = np.stack([Ch.chebval(y, Ch.chebder(I[j], 2)) for j in range(N)], axis=1)
        self.T0 = T0
        self.DR = T1/ry[:, None]
        self.DRR = T2/ry[:, None]**2 - (ryy/ry**3)[:, None]*T1
        fl = bg.fields(r)
        m, m1, psi, dpsi, B = fl['m'], fl['m1'], fl['psi'], fl['dpsi'], fl['B']
        ep = np.exp(psi)
        F = B*ep
        F1 = ((2*m/r**2 - 2*m1/r) + B*dpsi)*ep
        self.r, self.m, self.m1, self.ep, self.F, self.F1 = r, m, m1, ep, F, F1
        self.V = ep**2*B*(LL*(LL + 1)/r**2 - 6*m/r**3 + m1/r**2)
        kap = bg.kappa
        self.alpha = 1j*(1/F - (1/kap)*(1/(r - 2) - 1/r))
        self.alpha1 = 1j*(-F1/F**2 + (1/kap)*(1/(r - 2)**2 - 1/r**2))
        self.wh, self.whp = fl['wh'], -6*ep/r**4
        self.OmH1 = getattr(bg, 'whH', 0.25)                            # Omega_H per unit J = w_hat(2)
        self.scale = None

    def L(self, w, J):
        R, m, m1, ep, F, F1 = self.r, self.m, self.m1, self.ep, self.F, self.F1
        W, Wp = J*self.wh, J*self.whp
        c2 = 2*F**2*W/w
        c1 = 2*ep**2*(R - 2*m)*(2*m*(W - 2*R*Wp) + R*(2*R*Wp - m1*W))/(R**3*w)
        c0 = -2*W*w - 2*ep**2*(R - 2*m)*(3*(R*(6 + m1) - 6*m)*W + 2*R*(3*R - 8*m)*Wp)/(3*R**4*w)
        a2, a1, a0 = F**2 + c2, F*F1 + c1, w**2 - self.V + c0
        beta = 1j*MM*J*self.OmH1/(2*self.bg.kappa)*(1/(R - 2) - 1/R)
        beta1 = 1j*MM*J*self.OmH1/(2*self.bg.kappa)*(-1/(R - 2)**2 + 1/R**2)
        s, s1 = w*self.alpha + beta, w*self.alpha1 + beta1
        d = lambda v: v[:, None]
        Lm = d(a2)*self.DRR + d(2*a2*s + a1)*self.DR + d(a2*(s*s + s1) + a1*s + a0)*self.T0
        if self.scale is None:
            self.scale = 1/np.max(np.abs(Lm), axis=1)
        return d(self.scale)*Lm

    def static_mode(self, guess):
        F, F1, al, al1, V = self.F, self.F1, self.alpha, self.alpha1, self.V
        d = lambda v: v[:, None]
        L0 = d(F**2)*self.DRR + d(F*F1)*self.DR - d(V)*self.T0
        L1 = d(2*F**2*al)*self.DR + d(F**2*al1 + F*F1*al)*self.T0
        L2 = d(F**2*al**2 + 1)*self.T0
        sc = 1/np.max(np.abs(np.hstack([L0, L1, L2])), axis=1)
        L0, L1, L2 = (d(sc)*L for L in (L0, L1, L2))
        N = self.N; Z, Id = np.zeros((N, N)), np.eye(N)
        w = eig(np.block([[Z, Id], [-L0, -L1]]), np.block([[Id, Z], [Z, L2]]), right=False)
        w = w[np.isfinite(w)]
        w0 = w[np.argmin(np.abs(w - guess))]
        return w0

    def slope(self, w0, h=1e-4, dJ=1e-3):
        U, Sv, Vh = np.linalg.svd(self.L(w0, 0.0))
        x, y = Vh[-1].conj(), U[:, -1]
        DJ = lambda e: (self.L(w0, e) - self.L(w0, -e))/(2*e)
        Dw = lambda e: (self.L(w0 + e, 0.0) - self.L(w0 - e, 0.0))/(2*e)
        dLdJ, dLdw = (4*DJ(dJ/2) - DJ(dJ))/3, (4*Dw(h/2) - Dw(h))/3
        return -(y.conj() @ dLdJ @ x)/(y.conj() @ dLdw @ x), Sv[-1]/Sv[-2]


if __name__ == '__main__':
    Mh, a0, n = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
    Ns = [int(v) for v in sys.argv[4].split()]
    th, rm, pw = (float(sys.argv[5]), float(sys.argv[6]), int(sys.argv[7])) if len(sys.argv) > 7 else (0.9, 25.0, 2)
    bg = Fernandes(Mh, a0) if Mh else Vacuum()
    eps = math.exp(bg.psiH)
    print(f'Mh={Mh} a0={a0} n={n} theta={th} rm={rm} pw={pw}: psi_H = {bg.psiH:.12f}', flush=True)
    for N in Ns:
        P = Problem(bg, N, th, rm, pw)
        w0 = P.static_mode(eps*W_SCHW[n])
        s, sv = P.slope(w0)
        rem = w0/(eps*W_SCHW[n]) - 1
        srel = s/(eps*KERR_SLOPE[n]) - 1
        print(f'  N={N}: w0 = {w0:.12f}  rem = {rem.real:+.6e}{rem.imag:+.6e}i  dw/dJ = {s:.10f}  '
              f'slope/(e^psiH Kerr) - 1 = {srel.real:+.4e}{srel.imag:+.4e}i  sv {sv:.1e}', flush=True)
