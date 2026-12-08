"""Static (non-rotating) Fernandes solution, semi-analytically, and its eikonal observables.

Static, isotropic coordinates (Fernandes & Cardoso 2025, Supplemental Material):
    ds^2 = -A(r) dt^2 + b(r)^4 (dr^2 + r^2 dOmega^2),    b(r) in closed form (their Eq. iii),
    areal radius R = r b^2,  and p_r = 0 fixes  Phi' = (b^4 - R'^2) / (2 R R'),  A = exp(2 Phi).
No grid and no PDE solve: b, b', b'' are symbolic; only M_BH needs one quadrature.

Eikonal (equatorial light ring, where Phi' = R'/R):
    lambda / Omega = (R / b^2) sqrt(R''/R - (R'/R)^2 - Phi'')     -- A cancels, so this is exact
    Omega = sqrt(A)/R,   M_BH = kappa R_H^2 = e^{psi(rH)} rH b(rH)^2 / 2,
    psi(r) = -int_r^inf [Phi' - 2 rH/(r'^2 - rH^2)] dr'   (regular at the horizon; A = ((r-rH)/(r+rH))^2 e^{2 psi})
"""
import sys

import mpmath as mp
import sympy as sp

mp.mp.dps = 60

r, rh, M, a0 = sp.symbols('r rh M a0', positive=True)
x = 1 - 2*rh/r
c1, c2 = M*(a0 + rh), a0
_num = c2*(-1 + x)*(-24*rh**2 + c2**2*(-3 + x) + c2*rh*(-17 + 11*x))/(-2*rh + c2*(-1 + x))
_logs = 2*rh*(3*rh*(-1 + x)*sp.log(rh/(c2 + rh)) - 2*(2*c2 + 3*rh)*sp.log(2*rh/(c2 + 2*rh - c2*x))
              + c2*(-1 + x)*sp.log(2*rh**2/((c2 + rh)*(c2 + 2*rh - c2*x))))
b_expr = (3 - x)*(1 + c1*(_num + _logs)/(2*c2**4*(-3 + x)))/2          # Solver.jl `b`, in r

R_expr = r*b_expr**2
R1, R2 = sp.diff(R_expr, r), sp.diff(R_expr, r, 2)
Phi1 = (b_expr**4 - R1**2)/(2*R_expr*R1)
Phi2 = sp.diff(Phi1, r)
_args = (r, rh, M, a0)
B, Rf, R1f, R2f, P1, P2 = (sp.lambdify(_args, e, 'mpmath') for e in (b_expr, R_expr, R1, R2, Phi1, Phi2))


def solution(Mh, a0v, rhv=mp.mpf('0.5')):
    """Eikonal quantities of the static solution with halo parameter Mh, in units of M_BH."""
    Mh, a0v, rhv = mp.mpf(Mh), mp.mpf(a0v), mp.mpf(rhv)
    p = (rhv, Mh, a0v)
    # light ring: Phi' = R'/R, near the vacuum value r = (2 + sqrt 3) rH
    g = lambda q: P1(q, *p) - R1f(q, *p)/Rf(q, *p)
    rLR = mp.findroot(g, (2 + mp.sqrt(3))*rhv)
    Rv, R1v, R2v, bv = Rf(rLR, *p), R1f(rLR, *p), R2f(rLR, *p), B(rLR, *p)
    ratio = (Rv/bv**2)*mp.sqrt(R2v/Rv - (R1v/Rv)**2 - P2(rLR, *p))          # lambda/Omega
    # psi from the horizon and from the light ring (regular integrand; cut a sliver at the horizon)
    dpsi = lambda q: P1(q, *p) - 2*rhv/(q**2 - rhv**2)
    delta = rhv*mp.mpf('1e-20')
    pts = [rhv + delta, 2*rhv, 10*rhv, a0v/10, a0v, 10*a0v, mp.inf]
    pts = sorted(set(q for q in pts if q >= rhv + delta)) if a0v/10 > 10*rhv else [rhv + delta, 2*rhv, 10*rhv, a0v, 10*a0v, mp.inf]
    psi_h = -mp.quad(dpsi, pts) - dpsi(rhv + delta)*delta
    pts_lr = [rLR] + [q for q in pts[1:] if q > rLR]
    psi_lr = -mp.quad(dpsi, pts_lr)
    MBH = mp.e**psi_h*rhv*B(rhv, *p)**2/2
    # total mass from b ~ 1 + M/(2r): sample far outside the halo (mp.limit samples r ~ O(10),
    # deep inside a large halo, and silently underestimates M) and Richardson-extrapolate the 1/r tail
    Rb = mp.mpf(10)**12*max(a0v, 1)
    F = lambda q: 2*q*(B(q, *p) - 1)
    Mtot = 2*F(2*Rb) - F(Rb)
    Omega = ((rLR - rhv)/(rLR + rhv))*mp.e**psi_lr/Rv                       # sqrt(A)/R
    return dict(rLR=rLR, Omega=Omega*MBH, ratio=ratio, MBH=MBH, Mhalo=(Mtot - MBH)/MBH, a0=a0v/MBH)


def linear_response(a0v, epsC=mp.mpf('1e-25')):
    """d ln Omega/dC and d ln(lambda/Omega)/dC at C -> 0 (C = M_halo/a0, units of M_BH)."""
    s0, s1 = solution(0, a0v), solution(epsC*a0v, a0v)
    C = s1['Mhalo']/s1['a0']
    return dict(C=C, dlnOmega=mp.log(s1['Omega']/s0['Omega'])/C, dlnratio=mp.log(s1['ratio']/s0['ratio'])/C,
                Mhalo_over_Mh=s1['Mhalo']/(epsC*a0v/s1['MBH']))


if __name__ == '__main__':
    s = solution(0, 100)
    print(f"vacuum: Omega*M = {mp.nstr(s['Omega'], 20)}  (1/sqrt27 = {mp.nstr(1/mp.sqrt(27), 20)}),  "
          f"lambda/Omega = {mp.nstr(s['ratio'], 20)},  M_BH/(2 rH) = {mp.nstr(s['MBH'], 20)}")
    a0s = [float(a) for a in sys.argv[1:]] or [100, 200, 400, 1000, 2000, 5000, 1e4, 1e5, 1e6]
    print(f"\n{'a0/M_BH':>10} {'dlnOmega/dC':>16} {'dln(l/O)/dC':>20} {'x a0':>12} {'resid=2|.|x a0':>15} {'Mhalo/Mh':>10}")
    for a in a0s:
        lr = linear_response(a)
        a0n = float(a)/float(solution(0, a)['MBH'])
        print(f"{a0n:10.4g} {mp.nstr(lr['dlnOmega'], 12):>16} {mp.nstr(lr['dlnratio'], 14):>20} "
              f"{float(lr['dlnratio'])*a0n:12.6f} {2*abs(float(lr['dlnratio']))*a0n:15.6f} {mp.nstr(lr['Mhalo_over_Mh'], 8):>10}")
