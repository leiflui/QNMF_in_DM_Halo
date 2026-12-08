"""Defect delta(nabla_mu T^mu_nu) left by 'frozen' matter on a static, spherically symmetric anisotropic background.
Linearised Bianchi identity: nabla-bar_mu E^mu_nu = -8 pi delta(nabla_mu T^mu_nu) for ANY h, where
E^mu_nu = delta G^mu_nu - 8 pi delta T^mu_nu (background G = 8 pi T).  A frozen choice is therefore consistent only if
its delta(nabla T) vanishes for every h that solves the frozen equations."""
import sympy as sp
t, r, th, ph, w = sp.symbols('t r theta phi omega')
X = [t, r, th, ph]
A, B, eps, pr, pt = [sp.Function(n)(r) for n in ('A', 'B', 'eps', 'p_r', 'p_t')]   # g_tt = -A, g_rr = B
g = sp.diag(-A, B, r**2, r**2*sp.sin(th)**2)
gi = sp.diag(-1/A, 1/B, 1/r**2, 1/(r**2*sp.sin(th)**2))
Tm = sp.diag(-eps, pr, pt, pt)                       # T^mu_nu
Tlo, Tup = g*Tm, Tm*gi
D = lambda f, c: (-sp.I*w*f) if c == 0 else sp.diff(f, X[c])     # all perturbations ~ e^{-i w t}
Gam = [[[sum(gi[a, d]*(sp.diff(g[d, b], X[c]) + sp.diff(g[d, c], X[b]) - sp.diff(g[b, c], X[d])) for d in range(4))/2
         for c in range(4)] for b in range(4)] for a in range(4)]
cons = {sp.diff(pr, r): -(eps + pr)*sp.diff(A, r)/(2*A) - 2*(pr - pt)/r}   # background conservation

def dGam(h):
    return [[[sum(gi[a, d]*(D(h[d, c], b) + D(h[d, b], c) - D(h[b, c], d)) for d in range(4))/2
              - sum(gi[a, d]*h[d, e]*Gam[e][b][c] for d in range(4) for e in range(4))
              for c in range(4)] for b in range(4)] for a in range(4)]

def div_mixed(dT, dG):
    out = []
    for n in range(4):
        e = sum(D(dT[m, n], m) for m in range(4))
        e += sum(Gam[m][m][l]*dT[l, n] - Gam[l][m][n]*dT[m, l] for m in range(4) for l in range(4))
        e += sum(dG[m][m][l]*Tm[l, n] - dG[l][m][n]*Tm[m, l] for m in range(4) for l in range(4))
        out.append(sp.factor(sp.cancel(sp.expand(e).subs(cons))))
    return out

P = sp.legendre(2, sp.cos(th))
h0, h1, H0, H1, H2, K = [sp.Function(n)(r) for n in ('h0', 'h1', 'H0', 'H1', 'H2', 'K')]
Sx = sp.sin(th)*sp.diff(P, th)
hax = sp.zeros(4); hax[0, 3] = hax[3, 0] = h0*Sx; hax[1, 3] = hax[3, 1] = h1*Sx
hpo = sp.zeros(4)
hpo[0, 0] = A*H0*P; hpo[0, 1] = hpo[1, 0] = H1*P; hpo[1, 1] = B*H2*P
hpo[2, 2] = r**2*K*P; hpo[3, 3] = r**2*sp.sin(th)**2*K*P
for name, h in (('AXIAL (RW gauge, l=2)', hax), ('POLAR (RW gauge, l=2)', hpo)):
    dG = dGam(h)
    hup = gi*h*gi
    choices = {'mixed         dT^mu_nu   = 0': sp.zeros(4),
               'covariant     dT_{mu nu} = 0': -hup*Tlo,
               'contravariant dT^{mu nu} = 0': Tup*h}
    print('=' * 20, name, flush=True)
    for cname, dT in choices.items():
        d = div_mixed(dT, dG)
        print(f'--- {cname}', flush=True)
        for n, e in enumerate(d):
            if e != 0:
                print(f'   nu = {X[n]}:  {e}', flush=True)
