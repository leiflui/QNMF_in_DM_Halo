"""Anisotropic-fluid perturbations with derivatives: Lagrangian Delta T^mu_nu, its divergence (the fluid's equations of
motion) and the Eulerian delta T^mu_nu = Delta T - L_xi T for the Einstein source.  Used by numeric_operator.

Why: in the Einstein equations the fluid velocity is fixed algebraically with coefficient (e + p), so where the density
is small the displacement absorbs metric truncation error and spurious near-roots appear (Documentation, section 8).
The perturbed conservation law  delta(nabla_mu T^mu_nu) = Delta(nabla_mu T^mu_nu)
    = d_mu DT^mu_nu + Gamma^mu_{mu l} DT^l_nu - Gamma^l_{mu nu} DT^mu_l + DGamma^mu_{mu l} T^l_nu - DGamma^l_{mu nu} T^mu_l
(implied by the Einstein equations through Bianchi, so consistent) fixes the displacement through ratios like
p/(e + p) instead; appended as extra rows (row-scaled) it removes the ill-conditioning.  In Lagrangian form it needs
only first derivatives of e, p and up to third of the metric.

Model (as in numeric_operator._fluid_source / static_fluid/polar_fluid.wls): signature (+,-,-,-),
    T^mu_nu = (e + p1) u^mu u_nu - p1 delta^mu_nu + (0 - p1) k^mu k_nu + (p2 - p1) s^mu s_nu,
u the ZAMO, k_mu ∝ d_mu r - (u.dr) u_mu (Eulerian frame), s^mu ∝ phi - (u.phi) u + (k.phi) k, all unit;
Lagrangian: Dg = h + L_xi g,  Du^mu = -u^mu (u u Dg)/2,  De from the anisotropic first law, Dp_i = cs_i De, Dp_r = 0,
Dk = dk + L_xi k, Ds = ds + L_xi s (dk, ds: Eulerian frame perturbations).
"""
from __future__ import annotations

import math

import numpy as np

# ---------------------------------------------------------------- background jets (value, gradient, Hessian in r, chi)


class BJ:
    __slots__ = ('v', 'g', 'H')

    def __init__(self, v, g=(0.0, 0.0), H=((0.0, 0.0), (0.0, 0.0))):
        self.v, self.g, self.H = v, tuple(g), tuple(tuple(x) for x in H)

    @staticmethod
    def c(x):
        return x if isinstance(x, BJ) else BJ(x)

    def __add__(a, b):
        b = BJ.c(b)
        return BJ(a.v + b.v, (a.g[0] + b.g[0], a.g[1] + b.g[1]),
                  tuple(tuple(a.H[i][j] + b.H[i][j] for j in range(2)) for i in range(2)))
    __radd__ = __add__

    def __neg__(a):
        return BJ(-a.v, (-a.g[0], -a.g[1]), tuple(tuple(-x for x in r) for r in a.H))

    def __sub__(a, b):
        return a + (-BJ.c(b))

    def __rsub__(a, b):
        return BJ.c(b) - a

    def __mul__(a, b):
        if isinstance(b, FJ):
            return b.__rmul__(a)
        b = BJ.c(b)
        return BJ(a.v*b.v, (a.g[0]*b.v + a.v*b.g[0], a.g[1]*b.v + a.v*b.g[1]),
                  tuple(tuple(a.H[i][j]*b.v + a.g[i]*b.g[j] + a.g[j]*b.g[i] + a.v*b.H[i][j] for j in range(2))
                        for i in range(2)))
    __rmul__ = __mul__

    def inv(a):
        v = a.v
        return BJ(1/v, (-a.g[0]/v**2, -a.g[1]/v**2),
                  tuple(tuple(-a.H[i][j]/v**2 + 2*a.g[i]*a.g[j]/v**3 for j in range(2)) for i in range(2)))

    def __truediv__(a, b):
        return a*BJ.c(b).inv()

    def __rtruediv__(a, b):
        return BJ.c(b)*a.inv()

    def sqrt(a):
        s = np.sqrt(complex(a.v))
        return BJ(s, (a.g[0]/(2*s), a.g[1]/(2*s)),
                  tuple(tuple(a.H[i][j]/(2*s) - a.g[i]*a.g[j]/(4*s**3) for j in range(2)) for i in range(2)))

    def d(a, c):
        """Partial derivative along coordinate c (0 t, 1 r, 2 chi, 3 phi), as a BJ correct to first order."""
        if c not in (1, 2):
            return BJ(0.0)
        i = c - 1
        return BJ(a.g[i], (a.H[i][0], a.H[i][1]))


# ---------------------------------------------------------------- perturbation form jets (value, d/dr, d/dchi)
class FJ:
    __slots__ = ('v', 'r', 'x')
    W = None            # set per point: (I*m, callable poly_mul(form, [0, -I]) for d/dt)

    def __init__(self, v, r, x):
        self.v, self.r, self.x = v, r, x

    def __add__(a, b):
        if isinstance(b, (int, float)) and b == 0:
            return a
        return FJ(a.v + b.v, a.r + b.r, a.x + b.x)
    __radd__ = __add__

    def __sub__(a, b):
        return FJ(a.v - b.v, a.r - b.r, a.x - b.x)

    def __neg__(a):
        return FJ(-a.v, -a.r, -a.x)

    def __rmul__(a, b):
        if isinstance(b, BJ):
            return FJ(a.v*b.v, a.r*b.v + a.v*b.g[0], a.x*b.v + a.v*b.g[1])
        return FJ(a.v*b, a.r*b, a.x*b)
    __mul__ = __rmul__

    def __truediv__(a, b):
        return a*(1/b) if not isinstance(b, BJ) else a*b.inv()

    def part(a, c):
        """Value of the partial derivative along coordinate c, as a form."""
        if c == 1:
            return a.r
        if c == 2:
            return a.x
        Im, dt = FJ.W
        return dt(a.v) if c == 0 else a.v*Im


def _zero_fj(Z):
    return FJ(Z.copy(), Z.copy(), Z.copy())


def fluid_terms(jets, fl, Gam, gi_num, h_jets, xi_jets, Z, Im, dt_poly, debug=None):
    """Returns (dTmix, dtrace, euler): Eulerian delta T^j_a (4x4 forms), its trace, and the 4 conservation rows.

    jets: 'Gi_ab' numbers (a + b <= 2 used); fl: fluid numbers (En0x00, ..10, ..01, P10.., P20.., cs1x.., cs2x..);
    Gam: background Christoffels (numbers); gi_num: inverse metric (numbers);
    h_jets: (h[a][b], dh[c][a][b], ddh[c][d][a][b]) forms; xi_jets: (xi[c], dxi[a][c], ddxi[a][b][c]) forms."""
    FJ.W = (Im, dt_poly)
    G = {i: BJ(jets[f'G{i}_00'], (jets[f'G{i}_10'], jets[f'G{i}_01']),
               ((jets[f'G{i}_20'], jets[f'G{i}_11']), (jets[f'G{i}_11'], jets[f'G{i}_02']))) for i in range(1, 6)}
    zero = BJ(0.0)
    g = [[G[1], zero, zero, G[5]], [zero, -G[2], zero, zero], [zero, zero, -G[3], zero], [G[5], zero, zero, -G[4]]]
    det_tp = -(G[1]*G[4]) - G[5]*G[5]
    gi = [[zero]*4 for _ in range(4)]
    gi[0][0], gi[0][3], gi[3][0], gi[3][3] = -G[4]/det_tp, -G[5]/det_tp, -G[5]/det_tp, G[1]/det_tp
    gi[1][1], gi[2][2] = -G[2].inv(), -G[3].inv()

    def fjet(key):
        return BJ(fl[key + 'x00'], (fl[key + 'x10'], fl[key + 'x01']))
    En, P1, P2 = fjet('En0'), fjet('P10'), fjet('P20')
    cs1 = BJ(fl['cs1x00'], (fl.get('cs1x10', 0.0), fl.get('cs1x01', 0.0)))
    cs2 = BJ(fl['cs2x00'], (fl.get('cs2x10', 0.0), fl.get('cs2x01', 0.0)))
    ut = (G[1] + G[5]*G[5]/G[4]).sqrt().inv()
    u = [ut, zero, zero, ut*G[5]/G[4]]
    ul = [sum((g[i][j]*u[j] for j in range(4)), zero) for i in range(4)]
    kl = [zero, G[2].sqrt(), zero, zero]
    ku = [sum((gi[i][j]*kl[j] for j in range(4)), zero) for i in range(4)]
    su = [zero, zero, zero, G[4].sqrt().inv()]
    sl = [sum((g[i][j]*su[j] for j in range(4)), zero) for i in range(4)]

    h, dh, _ = h_jets
    xi, dxi, ddxi = xi_jets
    hF = [[FJ(h[a][b], dh[1][a][b], dh[2][a][b]) for b in range(4)] for a in range(4)]
    xiF = [FJ(xi[c], dxi[1][c], dxi[2][c]) for c in range(4)]
    dxiF = [[FJ(dxi[a][c], ddxi[a][1][c], ddxi[a][2][c]) for c in range(4)] for a in range(4)]     # d_a xi^c
    z = _zero_fj(Z)

    def ssum(terms):
        acc = z
        for t_ in terms:
            acc = acc + t_
        return acc

    # Lagrangian metric perturbation
    Dg = [[hF[a][b] + ssum(g[a][b].d(c)*xiF[c] for c in (1, 2)) + ssum(g[c][b]*dxiF[a][c] for c in range(4))
           + ssum(g[a][c]*dxiF[b][c] for c in range(4)) for b in range(4)] for a in range(4)]

    def cc(v1, v2, T):
        return ssum(v1[a]*(v2[b]*T[a][b]) for a in range(4) for b in range(4) if v1[a].v != 0 and v2[b].v != 0)
    uuDg = cc(u, u, Dg)
    Du = [(-0.5*u[m])*uuDg for m in range(4)]
    Dul = [ssum(Dg[n][a]*u[a] for a in range(4)) + ssum(g[n][a]*Du[a] for a in range(4)) for n in range(4)]
    # first law
    kkD, ssD = cc(ku, ku, Dg), cc(su, su, Dg)
    qD = uuDg - ssum(gi[a][b]*Dg[a][b] for a in range(4) for b in range(4) if gi[a][b].v != 0)
    De = 0.5*(En*kkD + (En + P1)*(qD - kkD - ssD) + (En + P2)*ssD)
    Dp1, Dp2 = cs1*De, cs2*De
    # Eulerian velocity perturbation du^mu = Du^mu - (L_xi u)^mu,  (L_xi u)^mu = xi^c d_c u^mu - u^c d_c xi^mu
    Lu = [ssum(u[m].d(c)*xiF[c] for c in (1, 2)) - ssum(u[c]*dxiF[c][m] for c in range(4) if u[c].v != 0) for m in range(4)]
    du = [Du[m] - Lu[m] for m in range(4)]
    dul = [ssum(hF[m][n]*u[n] for n in range(4) if u[n].v != 0) + ssum(g[m][n]*du[n] for n in range(4)) for m in range(4)]
    # raised h
    huF = [[ssum(gi[i][a]*(gi[j][b]*hF[a][b]) for a in range(4) for b in range(4) if gi[i][a].v != 0 and gi[j][b].v != 0)
            for j in range(4)] for i in range(4)]
    # Eulerian frame k: k~_mu = delta^r_mu - u^r u_mu ; N = sqrt(-g^{ab} k~ k~)
    N0 = (-gi[1][1]).sqrt()
    dkt = [(-1.0*ul[m])*du[1] for m in range(4)]
    dN = (N0.inv()*0.5)*(huF[1][1] - ssum((2.0*gi[1][b])*dkt[b] for b in range(4) if gi[1][b].v != 0))
    dkl = [dkt[m]/N0 - ((1.0 if m == 1 else 0.0)*(N0*N0).inv())*dN for m in range(4)]
    # Eulerian frame s: s~^mu = phi^mu - (u.phi) u^mu + (k.phi) k^mu
    du_phi, dk_phi = dul[3], dkl[3]
    dst = [(-1.0*u[m])*du_phi + ku[m]*dk_phi for m in range(4)]
    Ns0 = G[4].sqrt()
    dNs = (Ns0.inv()*0.5)*(-1.0*hF[3][3] - ssum((2.0*g[3][b])*dst[b] for b in range(4) if g[3][b].v != 0))
    dsu = [dst[m]/Ns0 - ((1.0 if m == 3 else 0.0)*(Ns0*Ns0).inv())*dNs for m in range(4)]
    # Lagrangian frame perturbations: Dk_mu = dk_mu + (L_xi k)_mu,  Ds^mu = ds^mu + (L_xi s)^mu
    Lk = [ssum(kl[m].d(c)*xiF[c] for c in (1, 2)) + ssum(kl[c]*dxiF[m][c] for c in range(4) if kl[c].v != 0) for m in range(4)]
    Dkl = [dkl[m] + Lk[m] for m in range(4)]
    Dku = [ssum((-1.0*(ssum(gi[m][a]*(gi[n][b]*Dg[a][b]) for a in range(4) for b in range(4)
                             if gi[m][a].v != 0 and gi[n][b].v != 0)))*kl[n] for n in range(4) if kl[n].v != 0)
           + ssum(gi[m][n]*Dkl[n] for n in range(4) if gi[m][n].v != 0) for m in range(4)]
    Ls = [ssum(su[m].d(c)*xiF[c] for c in (1, 2)) - ssum(su[c]*dxiF[c][m] for c in range(4) if su[c].v != 0) for m in range(4)]
    Dsu = [dsu[m] + Ls[m] for m in range(4)]
    Dsl = [ssum(Dg[n][a]*su[a] for a in range(4) if su[a].v != 0) + ssum(g[n][a]*Dsu[a] for a in range(4)) for n in range(4)]
    # background mixed T^mu_nu as BJ (first-order derivatives are what L_xi T needs)
    delta = lambda m, n: 1.0 if m == n else 0.0
    Tb = [[(En + P1)*(u[m]*ul[n]) - P1*delta(m, n) - P1*(ku[m]*kl[n]) + (P2 - P1)*(su[m]*sl[n]) for n in range(4)]
          for m in range(4)]
    # Lagrangian Delta T^mu_nu (FJ)
    DT = [[None]*4 for _ in range(4)]
    for m in range(4):
        for n in range(4):
            acc = (u[m]*ul[n])*(De + Dp1) + (En + P1)*(u[m]*Dul[n] + ul[n]*Du[m]) - delta(m, n)*Dp1
            acc = acc - (ku[m]*kl[n])*Dp1 - P1*(ku[m]*Dkl[n] + kl[n]*Dku[m])
            acc = acc + (su[m]*sl[n])*(Dp2 - Dp1) + (P2 - P1)*(su[m]*Dsl[n] + sl[n]*Dsu[m])
            DT[m][n] = acc
    # Eulerian delta T = Delta T - L_xi T,  (L_xi T)^m_n = xi^c d_c T^m_n - T^c_n d_c xi^m + T^m_c d_n xi^c  (values)
    dTmix = [[None]*4 for _ in range(4)]
    for m in range(4):
        for n in range(4):
            L = Z.copy()
            for c in (1, 2):
                dT_ = Tb[m][n].d(c).v
                if dT_ != 0:
                    L = L + xi[c]*dT_
            for c in range(4):
                if Tb[c][n].v != 0:
                    L = L - dxi[c][m]*Tb[c][n].v
                if Tb[m][c].v != 0:
                    L = L + dxi[n][c]*Tb[m][c].v
            dTmix[m][n] = DT[m][n].v - L
    dtrace = sum((dTmix[m][m] for m in range(4)), Z.copy())
    if debug is not None:
        debug.update(DT=DT, Dg=Dg, De=De, Dul=Dul, Dkl=Dkl, Dsu=Dsu, Du=Du)
    # Delta Gamma from Dg (values), using d_c Dg from the jets
    dDg = [[[Dg[a][b].part(c) for b in range(4)] for a in range(4)] for c in range(4)]
    Tv = [[Tb[m][n].v for n in range(4)] for m in range(4)]

    def DGam(a, b, c):
        acc = Z.copy()
        for d in range(4):
            if gi_num[a][d] != 0:
                acc = acc + (dDg[b][d][c] + dDg[c][d][b] - dDg[d][b][c])*(gi_num[a][d]/2)
                for e in range(4):
                    if Gam[e][b][c] != 0:
                        acc = acc - Dg[d][e].v*(gi_num[a][d]*Gam[e][b][c])
        return acc
    DGtrace = [sum((DGam(m, m, l) for m in range(4)), Z.copy()) for l in range(4)]     # DGamma^m_{m l}
    euler = []
    for n in range(4):
        acc = Z.copy()
        for m in range(4):
            acc = acc + DT[m][n].part(m)
            for l in range(4):
                gml = sum(Gam[mm][mm][l] for mm in range(4))
                if m == 0 and gml != 0:
                    acc = acc + DT[l][n].v*gml
                if Gam[l][m][n] != 0:
                    acc = acc - DT[m][l].v*Gam[l][m][n]
        for l in range(4):
            if Tv[l][n] != 0:
                acc = acc + DGtrace[l]*Tv[l][n]
        for l in range(4):
            for m in range(4):
                if Tv[m][l] != 0:
                    acc = acc - DGam(l, m, n)*Tv[m][l]
        euler.append(acc)
    return dTmix, dtrace, euler
