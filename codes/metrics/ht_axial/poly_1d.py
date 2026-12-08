"""General 1D radial QNM solver for  a2(w, r) Psi'' + a1(w, r) Psi' + a0(w, r) Psi = 0  (' = d/dr), each a_k a
polynomial in w (list of arrays over the nodes, lowest power first), with the factor Psi = A phi, A'/A = w alpha + beta.
Chebyshev-Gauss in u = 2/r (r in (2, inf), m_H = 1), polynomial eigenproblem linearised by companion form.
Used to test candidate O(J) axial master equations against Kerr before trusting them on the halo."""
import numpy as np
import numpy.polynomial.chebyshev as Ch
from scipy.linalg import eig


def grid(N):
    k = np.arange(N)
    y = np.cos(np.pi*(2*k + 1)/(2*N))
    u = (y + 1)/2
    R = 2/u
    I = np.eye(N)
    T0 = Ch.chebvander(y, N - 1)
    T1 = np.stack([Ch.chebval(y, Ch.chebder(I[j])) for j in range(N)], axis=1)*2
    T2 = np.stack([Ch.chebval(y, Ch.chebder(I[j], 2)) for j in range(N)], axis=1)*4
    DR = -(u**2/2)[:, None]*T1
    DRR = (u**4/4)[:, None]*T2 + (u**3/2)[:, None]*T1
    return R, T0, DR, DRR


def pmul(p, q):
    out = [0]*(len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            out[i + j] = out[i + j] + a*b
    return out


def padd(*ps):
    n = max(len(p) for p in ps)
    return [sum((p[k] if k < len(p) else 0) for p in ps) for k in range(n)]


def solve(R, T0, DR, DRR, a2, a1, a0, alpha, alpha1, beta, beta1, guess=None):
    """a_k: lists of node arrays (coefficients of w^0, w^1, ...).  s = w alpha + beta."""
    s, s1 = [beta, alpha], [beta1, alpha1]
    # Psi'' -> phi'' + 2 s phi' + (s^2 + s') phi ;  Psi' -> phi' + s phi
    c2 = a2
    c1 = padd(pmul(a2, [2*beta, 2*alpha]), a1)
    c0 = padd(pmul(a2, padd(pmul(s, s), s1)), pmul(a1, s), a0)
    deg = max(len(c2), len(c1), len(c0)) - 1
    get = lambda c, p: c[p] if p < len(c) else np.zeros_like(R, dtype=complex)
    d = lambda v: np.asarray(v, dtype=complex)[:, None]
    L = [d(get(c2, p))*DRR + d(get(c1, p))*DR + d(get(c0, p))*T0 for p in range(deg + 1)]
    scale = 1/np.max(np.abs(np.hstack(L)), axis=1)
    L = [d(scale)*Lp for Lp in L]
    N = len(R)
    Z, Id = np.zeros((N, N)), np.eye(N)
    # companion: [x, w x, ..., w^{deg-1} x]
    A = np.zeros((deg*N, deg*N), dtype=complex)
    Bm = np.eye(deg*N, dtype=complex)
    for k in range(deg - 1):
        A[k*N:(k + 1)*N, (k + 1)*N:(k + 2)*N] = Id
    for p in range(deg):
        A[(deg - 1)*N:, p*N:(p + 1)*N] = -L[p]
    Bm[(deg - 1)*N:, (deg - 1)*N:] = L[deg]
    w = eig(A, Bm, right=False)
    w = w[np.isfinite(w)]
    return w if guess is None else w[np.argmin(np.abs(w - guess))]
