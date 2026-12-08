"""Axial gravitational QNMs of a static black hole in an Einstein cluster, by Chebyshev collocation.

Background (areal R, local horizon mass m_H = 1, so R_H = 2), p_r = 0:
    ds^2 = -f dt^2 + dR^2/B + R^2 dOmega^2,   B = 1 - 2m/R,   f = B e^{2 psi},   psi' = m'/(R - 2m),  psi(inf) = 0.
Master equation (Cardoso et al. 2022, Eq. 18):
    d^2 Psi/dr*^2 + (w^2 - V) Psi = 0,   V = f [l(l+1)/R^2 - 6m/R^3 + m'/R^2],   dR/dr* = F = sqrt(f B).
QNM boundary conditions are imposed by peeling:  Psi = ((R-2)/R)^(-i w/(2 kappa)) e^{i w R} R^{2 i w M_tot} phi(u),
u = 2/R in (0, 1], kappa = e^{psi_H}/4.  phi is expanded in Chebyshev polynomials on interior Gauss nodes;
the quadratic eigenvalue problem (L0 + w L1 + w^2 L2) c = 0 is linearised and solved densely.
Frequencies are in asymptotic time with m_H = 1; multiply by M_BH = e^{psi_H} (Smarr) for M_BH units.
"""
import numpy as np
import sympy as sp
from numpy.polynomial import chebyshev as Ch
from scipy.integrate import quad
from scipy.linalg import eig

Rs = sp.symbols('R', positive=True)


class Background:
    """m(R) = 1 + Mh * G(R), G given symbolically (G and G' must vanish at R = 2)."""

    def __init__(self, G_expr, Mh, piecewise_zero_below=None):
        self.Mh = float(Mh)
        self.Rcut = piecewise_zero_below
        m = 1 + sp.Float(Mh)*G_expr
        self._m = sp.lambdify(Rs, m, 'numpy')
        self._m1 = sp.lambdify(Rs, sp.diff(m, Rs), 'numpy')
        # total mass: Richardson on the 1/R tail far outside the matter (sympy cannot take limits of Piecewise)
        Gf = sp.lambdify(Rs, G_expr, 'numpy')
        self.Mtot = 1 + self.Mh*(2*float(Gf(2e12)) - float(Gf(1e12))) if Mh else 1.0
        self.psiH = self.psi(2.0)
        self.kappa = np.exp(self.psiH)/4
        self.MBH = np.exp(self.psiH)           # Smarr mass (m_H = 1)

    def m(self, R):
        # numpy floats: a Piecewise profile evaluates every branch, and the untaken one may divide by zero at its cut
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            return np.where(self._below(R), 1.0, self._m(np.asarray(R, dtype=float)))

    def m1(self, R):
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            return np.where(self._below(R), 0.0, self._m1(np.asarray(R, dtype=float)))

    def _below(self, R):
        return (R <= self.Rcut) if self.Rcut else np.zeros_like(np.asarray(R, float), dtype=bool)

    def dpsi(self, R):
        return float(self.m1(R)/(R - 2*self.m(R))) if self.Mh else 0.0

    def psi(self, R):
        if not self.Mh:
            return 0.0
        pts = [p for p in (3.0, 4.0, 6.0, 10.0, 30.0, 100.0, 300.0, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8) if p > R]
        lo, s = R, 0.0
        for p in pts:
            s += quad(self.dpsi, lo, p, epsabs=0, epsrel=1e-13, limit=400)[0]
            lo = p
        s += quad(self.dpsi, lo, np.inf, epsabs=0, epsrel=1e-13, limit=400)[0]
        return -s


def qnm(bg, l, N=60, guess=None, peel='mtot'):
    """Axial QNMs (asymptotic-time frequency, m_H = 1). Returns the eigenvalue nearest `guess`."""
    k = np.arange(N)
    y = np.cos(np.pi*(2*k + 1)/(2*N))                 # Chebyshev-Gauss nodes on (-1, 1)
    u = (y + 1)/2
    R = 2/u
    I = np.eye(N)
    T0 = Ch.chebvander(y, N - 1)
    T1 = np.stack([Ch.chebval(y, Ch.chebder(I[j])) for j in range(N)], axis=1)*2       # d/du = 2 d/dy
    T2 = np.stack([Ch.chebval(y, Ch.chebder(I[j], 2)) for j in range(N)], axis=1)*4
    DR = -(u**2/2)[:, None]*T1                                                           # d/dR
    DRR = (u**4/4)[:, None]*T2 + (u**3/2)[:, None]*T1

    m, m1 = bg.m(R), bg.m1(R)
    psi = np.array([bg.psi(r) for r in R])
    B = 1 - 2*m/R
    F = B*np.exp(psi)
    dpsi = np.where(R - 2*m != 0, m1/(R - 2*m), 0.0)
    F1 = ((2*m/R**2 - 2*m1/R) + B*dpsi)*np.exp(psi)
    f = B*np.exp(2*psi)
    V = f*(l*(l + 1)/R**2 - 6*m/R**3 + m1/R**2)
    if peel == 'exact':
        # A'/A = w * alpha with the background's own tortoise coordinate, dr*/dR = 1/F: ingoing at the horizon (the
        # ((R-2)/R)^(-i w/kappa) factor flips e^{+i w r*}), outgoing at infinity, and tracking the local wavenumber in
        # between, so a halo at a0 >> M_BH leaves no large phase for the Chebyshev part to carry
        alpha = 1j*(1/F - (1/bg.kappa)*(1/(R - 2) - 1/R))
        alpha1 = 1j*(-F1/F**2 + (1/bg.kappa)*(1/(R - 2)**2 - 1/R**2))
    else:
        # A'/A = w * alpha,   alpha = i[-1/(kappa R (R - 2)) + 1 + 2 Mtot/R]
        alpha = 1j*(-1/(bg.kappa*R*(R - 2)) + 1 + 2*bg.Mtot/R)
        alpha1 = 1j*((2*R - 2)/(bg.kappa*R**2*(R - 2)**2) - 2*bg.Mtot/R**2)
    d = lambda v: v[:, None]
    L0 = d(F**2)*DRR + d(F*F1)*DR - d(V)*T0
    L1 = d(2*F**2*alpha)*DR + d(F**2*alpha1 + F*F1*alpha)*T0
    L2 = d(F**2*alpha**2 + 1)*T0
    scale = 1/np.max(np.abs(np.hstack([L0, L1, L2])), axis=1)
    L0, L1, L2 = (d(scale)*L for L in (L0, L1, L2))
    Z, Id = np.zeros((N, N)), np.eye(N)
    A = np.block([[Z, Id], [-L0, -L1]])
    Bm = np.block([[Id, Z], [Z, L2]])
    w = eig(A, Bm, right=False)
    w = w[np.isfinite(w)]
    if guess is None:
        return w
    return w[np.argmin(np.abs(w - guess))]


def converged(bg, l, guess, Ns=(50, 70, 90)):
    ws = [qnm(bg, l, N, guess) for N in Ns]
    return ws[-1], abs(ws[-1] - ws[-2])


if __name__ == '__main__':
    ref = {(2, 0): 0.37367168441804 - 0.08896231568894j, (3, 0): 0.59944328843749 - 0.09270304992639j,
           (2, 1): 0.34671099687916 - 0.27391487529123j}
    bg0 = Background(sp.Integer(0), 0)
    print('Schwarzschild axial QNMs (M = 1):')
    for (l, n), w_ref in ref.items():
        w, err = converged(bg0, l, w_ref)
        print(f'  l={l} n={n}:  {w.real:.14f} {w.imag:+.14f}i   |w - ref| = {abs(w - w_ref):.1e}   (N-convergence {err:.1e})')
