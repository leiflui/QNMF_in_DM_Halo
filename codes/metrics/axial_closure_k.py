# Which algebraic matter response dT_{mu nu}[h] makes the axial sector consistent on an anisotropic background?
# Background T^mu_nu = G^mu_nu / 8pi (so it is conserved identically); require  delta(nabla_mu T^mu_nu) == 0  for all h0, h1.
import sympy as sp
t, r, th, ph, w = sp.symbols('t r theta phi omega')
A, B = sp.Function('A')(r), sp.Function('B')(r)
X = [t, r, th, ph]
g = sp.diag(-A, B, r**2, r**2*sp.sin(th)**2); gi = g.inv()
Gam = [[[sp.simplify(sum(gi[a, d]*(sp.diff(g[d, b], X[c]) + sp.diff(g[d, c], X[b]) - sp.diff(g[b, c], X[d]))
                         for d in range(4))/2) for c in range(4)] for b in range(4)] for a in range(4)]
Ric = sp.Matrix(4, 4, lambda b, c: sp.simplify(sum(sp.diff(Gam[a][b][c], X[a]) - sp.diff(Gam[a][b][a], X[c])
      + sum(Gam[a][a][d]*Gam[d][b][c] - Gam[a][c][d]*Gam[d][b][a] for d in range(4)) for a in range(4))))
Rs = sp.simplify(sum(gi[a, b]*Ric[a, b] for a in range(4) for b in range(4)))
Tm = sp.simplify(gi*(Ric - Rs*g/2))              # 8 pi T^mu_nu, background
rho, pr, pt = -Tm[0, 0], Tm[1, 1], Tm[2, 2]
Tl = sp.simplify(g*Tm)                            # 8 pi T_{mu nu}
E = sp.exp(-sp.I*w*t); Y = (3*sp.cos(th)**2 - 1)/2; S = sp.sin(th)*sp.diff(Y, th)
h0, h1 = sp.Function('h0')(r), sp.Function('h1')(r)
h = sp.zeros(4, 4); h[0, 3] = h[3, 0] = h0*E*S; h[1, 3] = h[3, 1] = h1*E*S
hu = gi*h*gi                                      # h^{mu nu}
def cov(b, d, c):
    return sp.diff(h[d, c], X[b]) - sum(Gam[e][b][d]*h[e, c] + Gam[e][b][c]*h[d, e] for e in range(4))
dGam = [[[sum(gi[a, d]*(cov(b, d, c) + cov(c, d, b) - cov(d, b, c)) for d in range(4))/2 for c in range(4)]
         for b in range(4)] for a in range(4)]
u = sp.Matrix([1/sp.sqrt(A), 0, 0, 0]); k = sp.Matrix([0, 1/sp.sqrt(B), 0, 0])     # upper-index unit vectors
def dT_lower(kind):
    """8 pi dT_{mu nu} for a frozen-matter prescription."""
    if kind == 'k-response':
        # mixed-frozen plus an anisotropic-stress response c(r) (h_{mu a} k^a k_nu + k_mu h_{nu a} k^a)
        kl = g*k; hk = h*k
        c = sp.Function('c')(r)
        return sp.simplify(h*Tm + sp.Matrix(4, 4, lambda m, n: c*(hk[m]*kl[n] + kl[m]*hk[n])))
    if kind == 'mixed frozen (dT^mu_nu = 0)':
        return sp.simplify(h*Tm)                  # delta(T_{mu nu}) = delta(g_{mu a} T^a_nu) = h_{mu a} T^a_nu
    if kind == 'contravariant frozen (du^mu = dk^mu = 0)':
        ul, kl = g*u, g*k
        dul, dkl = h*u, h*k
        dT = sp.zeros(4, 4)
        for m in range(4):
            for n in range(4):
                dT[m, n] = (rho*(dul[m]*ul[n] + ul[m]*dul[n]) + pr*(dkl[m]*kl[n] + kl[m]*dkl[n])
                            + pt*(h[m, n] + dul[m]*ul[n] + ul[m]*dul[n] - dkl[m]*kl[n] - kl[m]*dkl[n]))
        return sp.simplify(dT)
for kind in ("k-response",):
    dTl = dT_lower(kind)
    dTm = sp.simplify(-hu*Tl + gi*dTl)            # delta(T^mu_nu) = delta(g^{mu a}) T_{a nu} + g^{mu a} dT_{a nu}
    def nabla_div(n):                             # nabla_mu dT^mu_nu
        return (sum(sp.diff(dTm[m, n], X[m]) for m in range(4)) + sum(Gam[m][m][l]*dTm[l, n] for m in range(4) for l in range(4))
                - sum(Gam[l][m][n]*dTm[m, l] for m in range(4) for l in range(4)))
    res = [sp.simplify((nabla_div(n) + sum(dGam[m][m][l]*Tm[l, n] for m in range(4) for l in range(4))
                        - sum(dGam[l][m][n]*Tm[m, l] for m in range(4) for l in range(4)))/E) for n in range(4)]
    print(f'{kind}:  delta(nabla_mu 8pi T^mu_nu) =', [sp.factor(x) for x in res])

c = sp.Function('c')(r)
sol = sp.solve(sp.numer(sp.together(res[3])), c)
print('c(r) that removes the axial defect:', [sp.simplify(x) for x in sol])
print('compare (p_t - p_r):', sp.simplify(pt - pr))
