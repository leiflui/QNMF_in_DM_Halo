"""Static spherical anisotropic background, axial perturbations with the fluid's axial velocity free.

Background ds^2 = -A dt^2 + B dr^2 + r^2 dOmega^2, 8 pi T^mu_nu = G^mu_nu = diag(-rho, p_r, p_t, p_t).
Fluid model  T_{mu nu} = (rho + p_t) u_mu u_nu + p_t g_{mu nu} + (p_r - p_t) k_mu k_nu,  k_mu ∝ d_mu r (unit, ⟂ u).
Axial perturbation (RW gauge): h_{t phi} = h0 e^{-iwt} sin(th) dY/dth, h_{r phi} = h1 (same angular factor),
fluid: delta u_phi = U (same angular factor); delta k_mu = 0 and delta rho = delta p = 0 in this sector.
Checks: (1) only the (t phi) equation contains U, so it merely determines U;
        (2) (r phi) and (th phi) give the Cardoso et al. (2022) master equation
            d^2 Psi/dr*^2 + (w^2 - V) Psi = 0,  V = A [l(l+1)/r^2 - 6m/r^3 + m'/r^2]   when p_r = 0,
            tested by substituting a Psi-based ansatz and checking the residual vanishes identically.
"""
import sys

import sympy as sp

L = int(sys.argv[1]) if len(sys.argv) > 1 else 2
t, r, th, ph, w = sp.symbols('t r theta phi omega')
A, B = sp.Function('A')(r), sp.Function('B')(r)
X = [t, r, th, ph]
g = sp.diag(-A, B, r**2, r**2*sp.sin(th)**2); gi = g.inv()
Gam = [[[sp.simplify(sum(gi[a, d]*(sp.diff(g[d, b], X[c]) + sp.diff(g[d, c], X[b]) - sp.diff(g[b, c], X[d]))
                         for d in range(4))/2) for c in range(4)] for b in range(4)] for a in range(4)]
Ric = sp.Matrix(4, 4, lambda b, c: sp.simplify(sum(sp.diff(Gam[a][b][c], X[a]) - sp.diff(Gam[a][b][a], X[c])
      + sum(Gam[a][a][d]*Gam[d][b][c] - Gam[a][c][d]*Gam[d][b][a] for d in range(4)) for a in range(4))))
Rs = sp.simplify(sum(gi[a, b]*Ric[a, b] for a in range(4) for b in range(4)))
Gmix = (gi*(Ric - Rs*g/2)).applyfunc(sp.simplify)
rho, pr, pt = -Gmix[0, 0], Gmix[1, 1], Gmix[2, 2]

Y = sp.legendre(L, sp.cos(th))
E = sp.exp(-sp.I*w*t)
h0, h1, U = (sp.Function(n)(r) for n in ('h0', 'h1', 'U'))
S = sp.sin(th)*sp.diff(Y, th)
h = sp.zeros(4, 4); h[0, 3] = h[3, 0] = h0*E*S; h[1, 3] = h[3, 1] = h1*E*S


def cov_h(b, d, c):   # nabla_b h_{dc}
    return sp.diff(h[d, c], X[b]) - sum(Gam[e][b][d]*h[e, c] + Gam[e][b][c]*h[d, e] for e in range(4))


dGam = [[[sum(gi[a, d]*(cov_h(b, d, c) + cov_h(c, d, b) - cov_h(d, b, c)) for d in range(4))/2 for c in range(4)]
         for b in range(4)] for a in range(4)]


def cov_dGam(e, a, m, n):   # nabla_e dGamma^a_{mn}
    return (sp.diff(dGam[a][m][n], X[e]) + sum(Gam[a][e][f]*dGam[f][m][n] for f in range(4))
            - sum(Gam[f][e][m]*dGam[a][f][n] + Gam[f][e][n]*dGam[a][m][f] for f in range(4)))


dRic = sp.Matrix(4, 4, lambda m, n: sum(cov_dGam(a, a, m, n) - cov_dGam(n, a, a, m) for a in range(4)))
hu = gi*h*gi
dRs = sum(gi[a, b]*dRic[a, b] - hu[a, b]*Ric[a, b] for a in range(4) for b in range(4))
dG = dRic - (h*Rs + g*dRs)/2
u = sp.Matrix([-sp.sqrt(A), 0, 0, 0])
du = sp.Matrix([0, 0, 0, U*E*S])
dT = sp.Matrix(4, 4, lambda m, n: (rho + pt)*(du[m]*u[n] + u[m]*du[n]) + pt*h[m, n])   # 8 pi delta T_{mu nu}
eqs = {}
for (m, n, name) in ((0, 3, 't phi'), (1, 3, 'r phi'), (2, 3, 'th phi')):
    e = sp.simplify(sp.expand(dG[m, n] - dT[m, n])/(E*S))
    eqs[name] = e
    print(f'l={L} {name}: contains U: {e.has(U)};  free of theta: {not e.has(th)}', flush=True)

# master-equation check with p_r = 0:  A = B^{-1} e^{2 psi}, B^{-1} = 1 - 2 m/r, psi' = m'/(r - 2m)
mfun = sp.Function('m')(r)
Binv = 1 - 2*mfun/r
psi = sp.Function('psi')(r)
sub = {B: 1/Binv, A: Binv*sp.exp(2*psi)}
F = sp.sqrt(A/B)                                   # dr/dr*
V = A*(L*(L + 1)/r**2 - 6*mfun/r**3 + sp.diff(mfun, r)/r**2)
# standard axial map: h1 = r Psi / F,  h0 from the (th phi) equation:  -i w h0 / A + (F^2 h1 ... ) -> solve it
h0sol = sp.solve(eqs['th phi'], h0)
print('(th phi) is algebraic in h0:', bool(h0sol), flush=True)
Psi = sp.Function('Psi')(r)
res = eqs['r phi'].subs(h0, h0sol[0]).doit() if h0sol else None
if res is not None:
    res = res.subs(h1, r*Psi/F).doit()
    master = F*sp.diff(F*sp.diff(Psi, r), r) + (w**2 - V)*Psi   # d^2/dr*^2 Psi + (w^2 - V) Psi
    # res must be proportional to master (as ODEs for Psi): eliminate Psi'' from both and compare
    d2 = sp.Derivative(Psi, (r, 2))
    res_s = sp.simplify(res.subs(sub).doit().subs(sp.Derivative(psi, r), sp.diff(mfun, r)/(r - 2*mfun)))
    mas_s = sp.simplify(master.subs(sub).doit().subs(sp.Derivative(psi, r), sp.diff(mfun, r)/(r - 2*mfun)))
    ratio = sp.simplify(sp.expand(res_s).coeff(d2)/sp.expand(mas_s).coeff(d2))
    diff = sp.simplify(res_s - ratio*mas_s)
    diff = sp.simplify(diff.subs(sp.Derivative(psi, (r, 2)), sp.diff(sp.diff(mfun, r)/(r - 2*mfun), r)))
    print('(r phi) - ratio * [Cardoso master equation] =', diff, flush=True)
