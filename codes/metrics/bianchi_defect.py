# Linearised Bianchi identity on a non-vacuum background:  0 == nabla_mu dG^mu_nu + dGamma^mu_{mu l} G^l_nu - dGamma^l_{mu nu} G^mu_l.
# With frozen matter dG^mu_nu = 0 (Chung's dR^mu_nu = 0), the 10 equations are consistent only if the defect
#   B_nu = dGamma^mu_{mu l} G^l_nu - dGamma^l_{mu nu} G^mu_l
# vanishes on their solutions.  Static spherical anisotropic background, l = 2, m = 0, Regge-Wheeler gauge.
import sympy as sp
t, r, th, ph, w = sp.symbols('t r theta phi omega')
A, B = sp.Function('A')(r), sp.Function('B')(r)
X = [t, r, th, ph]
g = sp.diag(-A, B, r**2, r**2*sp.sin(th)**2)
gi = g.inv()
def christoffel(gm, gmi):
    return [[[sp.simplify(sum(gmi[a, d]*(sp.diff(gm[d, b], X[c]) + sp.diff(gm[d, c], X[b]) - sp.diff(gm[b, c], X[d]))
                                for d in range(4))/2) for c in range(4)] for b in range(4)] for a in range(4)]
Gam = christoffel(g, gi)
def ricci(Gm):
    return sp.Matrix(4, 4, lambda b, c: sp.simplify(sum(sp.diff(Gm[a][b][c], X[a]) - sp.diff(Gm[a][b][a], X[c])
        + sum(Gm[a][a][d]*Gm[d][b][c] - Gm[a][c][d]*Gm[d][b][a] for d in range(4)) for a in range(4))))
Ric = ricci(Gam)
Rs = sp.simplify(sum(gi[a, b]*Ric[a, b] for a in range(4) for b in range(4)))
Gmix = sp.simplify(gi*(Ric - Rs*g/2))                 # G^mu_nu
print('background G^mu_nu (diagonal):', [sp.simplify(Gmix[i, i]) for i in range(4)])
print('off-diagonal zero:', all(sp.simplify(Gmix[i, j]) == 0 for i in range(4) for j in range(4) if i != j))
Y = (3*sp.cos(th)**2 - 1)/2
E = sp.exp(-sp.I*w*t)
h0, h1, H0, H1, H2, K = [sp.Function(n)(r) for n in ('h0', 'h1', 'H0', 'H1', 'H2', 'K')]
axial = sp.zeros(4, 4)
axial[0, 3] = axial[3, 0] = h0*E*sp.sin(th)*sp.diff(Y, th)
axial[1, 3] = axial[3, 1] = h1*E*sp.sin(th)*sp.diff(Y, th)
polar = sp.diag(A*H0*Y*E, B*H2*Y*E, r**2*K*Y*E, r**2*sp.sin(th)**2*K*Y*E)
polar[0, 1] = polar[1, 0] = H1*Y*E
for label, h in (('axial', axial), ('polar', polar)):
    # dGamma^a_{bc} = 1/2 g^{ad} (nabla_b h_dc + nabla_c h_db - nabla_d h_bc)
    def cov(b, d, c):   # nabla_b h_{dc}
        return sp.diff(h[d, c], X[b]) - sum(Gam[e][b][d]*h[e, c] + Gam[e][b][c]*h[d, e] for e in range(4))
    dG = [[[sum(gi[a, d]*(cov(b, d, c) + cov(c, d, b) - cov(d, b, c)) for d in range(4))/2 for c in range(4)]
           for b in range(4)] for a in range(4)]
    defect = [sp.simplify(sum(dG[m][m][l]*Gmix[l, n] for m in range(4) for l in range(4))
                          - sum(dG[l][m][n]*Gmix[m, l] for m in range(4) for l in range(4))) for n in range(4)]
    print(f'{label}: Bianchi defect B_nu =')
    for n in range(4):
        print(f'   nu={X[n]}:', sp.simplify(defect[n]/E))
