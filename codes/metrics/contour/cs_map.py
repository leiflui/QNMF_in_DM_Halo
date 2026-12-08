"""METRICS operator by numerical linearisation at each collocation point (no symbolic generator).

Same ansatz as Chung's Kerr_Eq_2033.nb (metric functions h1..h6, signature (+,-,-,-), coordinates (t, r, chi, phi)),
plus, optionally, the anisotropic-fluid closure of Documentation/metrics_solver.md section 6 (fluid displacement
h7..h9).  Every unknown enters as  h_k(r) * tau_k(r, chi) * Theta^(s_k)(chi) * P0(r) e^{i m phi - i w t},  with
    P0 = e^{i w r} r^{2 i M w} ((r - rp)/r)^(-i (w - m OmH) rp/b),
    Theta = normalised associated Legendre P_l^m (its derivatives numerically, from the Legendre equation),
    tau_k simple known functions (Chung's powers of r, (r - rp)/r, 1 - chi^2).
At a point, every perturbation quantity is therefore a linear form in the jets h_k^(dr)(r) Theta^(dchi)(chi), with
coefficients that are polynomials in w (from d/dt and from P0'/P0, P0''/P0).  The linearised equations
    E^j_a = delta(R^j_a) - 8 pi delta(T^j_a - delta^j_a T/2)          (Chung's ten pairs j <= a)
are evaluated as such forms, giving coefficients c[a, k, p, dr, dchi] (p = power of w), assembled into
D(w) = sum_p w^p D_p exactly like metrics_solver.quadratic_operator.  No denominators are cleared, so no huge
cancellations are introduced; the arithmetic type is float/complex or mpmath (object arrays).
"""
from __future__ import annotations

import os
import math
from dataclasses import dataclass

import mpmath
import numpy as np
import sympy as sp
from numpy.polynomial import chebyshev as Ch

from metrics_solver import Background, Grid, legendre_bar
import cs_fluid_jets as fluid_jets

NP, NDR, NDC = 4, 3, 5          # w powers 0..3, radial jets 0..2, angular jets 0..4 (templates use Y' -> up to Y''')
EQ_PAIRS = [(0, 0), (0, 1), (0, 2), (0, 3), (1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3)]

# ---- templates: (k, component or vector index, tau(r, chi) sympy, s = angular derivative order of Y, extra factor)
_r, _x, _rp, _rI, _rH, _m = sp.symbols('r chi rp rhoI rhoH m')
_q = (_r - _rp)/_r
_I = sp.I
# metric: h_{mu nu} += h_k * tau * Y^(s) * P0 e^{..};  (mu, nu) with mu <= nu, symmetric
METRIC_TEMPLATES = [
    (1, (0, 0), _r**(_rI + 1)*_q**(-_rH), 0),
    (2, (0, 1), _r**(_rI + 1)*_q**(-_rH - 1), 0),
    (3, (1, 1), _r**(_rI + 1)*_q**(-_rH - 2), 0),
    (4, (2, 2), _r**(_rI + 2)*_q**(-_rH)/(1 - _x**2), 0),
    (4, (3, 3), _r**(_rI + 2)*_q**(-_rH)*(1 - _x**2), 0),
    (5, (0, 3), -_r**(_rI + 1)*_q**(-_rH)*(1 - _x**2), 1),
    (5, (0, 2), _I*_m*_r**(_rI + 1)*_q**(-_rH)/(1 - _x**2), 0),
    (6, (1, 3), -_r**(_rI + 1)*_q**(-_rH - 1)*(1 - _x**2), 1),
    (6, (1, 2), _I*_m*_r**(_rI + 1)*_q**(-_rH - 1)/(1 - _x**2), 0),
]
# fluid displacement xi^mu += h_k * tau * Y^(s) * P0 e^{..}
XI_TEMPLATES = [
    (7, 1, _r**_rI*_q**(-_rH), 0),
    (8, 2, _r**(_rI - 1)*_q**(-_rH)*(1 - _x**2), 1),
    (9, 2, _I*_m*_r**(_rI - 1)*_q**(-_rH), 0),
    (8, 3, _I*_m*_r**(_rI - 1)*_q**(-_rH)/(1 - _x**2), 0),
    (9, 3, -_r**(_rI - 1)*_q**(-_rH), 1),
]


def _template_jets():
    """Lambdified tau, d tau/dr, d tau/dchi, and second derivatives for every template."""
    out = []
    for tmpl in METRIC_TEMPLATES + XI_TEMPLATES:
        tau = tmpl[2]
        d = {(0, 0): tau, (1, 0): sp.diff(tau, _r), (0, 1): sp.diff(tau, _x),
             (2, 0): sp.diff(tau, _r, 2), (1, 1): sp.diff(tau, _r, _x), (0, 2): sp.diff(tau, _x, 2)}
        out.append({k: (sp.lambdify((_r, _x, _rp, _rI, _rH, _m), e, 'numpy'),
                        sp.lambdify((_r, _x, _rp, _rI, _rH, _m), e, 'mpmath')) for k, e in d.items()})
    return out


_TJ = None


# ---- linear forms: array over (k in 1..9, p, dr, dchi), numbers of the chosen type
class Arith:
    def __init__(self, mp):
        self.mp = mp
        self.zero = mpmath.mpc(0) if mp else 0j
        self.I = mpmath.mpc(0, 1) if mp else 1j

    def form(self):
        a = np.empty((10, NP, NDR, NDC), dtype=object if self.mp else complex)
        a[...] = self.zero
        return a


def _shift_w(f, n=1):
    """Multiply a form by w^n."""
    g = np.empty_like(f)
    g[...] = 0
    g[:, n:] = f[:, :NP - n]
    return g


def _poly_mul(f, poly):
    """Multiply a form by a polynomial in w given as a list of coefficients [c0, c1, ...]."""
    out = f*poly[0]
    for n, c in enumerate(poly[1:], start=1):
        if c != 0:
            out = out + _shift_w(f, n)*c
    return out


def point_coefficients(bg: Background, r, chi, m, rhoH, rhoI, jets, fluid=None, mp=False, ex=None, euler=False,
                       legacy_source=False, debug=None):
    """Coefficients c[a, k, p, dr, dchi] (a = 0..9 over EQ_PAIRS) of the linearised equations at one point.

    jets: dict 'Gi_ab' -> number (background metric jets, a + b <= 2; <= 3 not needed here);
    fluid: dict with En0x00, En0x10, En0x01, P10x.., P20x.., cs1x00, cs2x00 (numbers) or None (vacuum)."""
    global _TJ
    if _TJ is None:
        _TJ = _template_jets()
    A = Arith(mp)
    I = A.I
    if ex is None:
        ex = dict(M=bg.M, rp=bg.rp, b=bg.b, OmH=bg.OmH)
    M, rp, b, OmH = ex['M'], ex['rp'], ex['b'], ex['OmH']
    sqrt = mpmath.sqrt if mp else (lambda q: np.sqrt(complex(q)))
    Gv = lambda i, a_, b_: jets[f'G{i}_{a_}{b_}']
    # background metric g_{mu nu} and derivatives, coordinates (t, r, chi, phi): only r, chi dependence
    def gmat(da, db):
        G1, G2, G3, G4, G5 = (Gv(i, da, db) for i in range(1, 6))
        z = 0
        return [[G1, z, z, G5], [z, -G2, z, z], [z, z, -G3, z], [G5, z, z, -G4]]
    g = gmat(0, 0)
    dg = {1: gmat(1, 0), 2: gmat(0, 1)}                                    # d/dr, d/dchi
    ddg = {(1, 1): gmat(2, 0), (1, 2): gmat(1, 1), (2, 1): gmat(1, 1), (2, 2): gmat(0, 2)}
    gM = mpmath.matrix(g) if mp else np.array(g, dtype=complex)
    gi = (gM**-1) if mp else np.linalg.inv(gM)
    gi = [[gi[i, j] for j in range(4)] for i in range(4)]
    zero = mpmath.mpf(0) if mp else 0.0

    def dG(c, i, j):          # d_c g_ij
        return dg[c][i][j] if c in (1, 2) else zero

    def ddG(c, d, i, j):
        return ddg[(c, d)][i][j] if (c in (1, 2) and d in (1, 2)) else zero
    # d_c g^{ij} = -g^{ia} d_c g_ab g^{bj}
    dgi = {c: [[-sum(gi[i][a_]*dG(c, a_, b_)*gi[b_][j] for a_ in range(4) for b_ in range(4)) for j in range(4)]
               for i in range(4)] for c in range(4)}
    Gam = [[[sum(gi[a_][d]*(dG(b_, d, c) + dG(c, d, b_) - dG(d, b_, c)) for d in range(4))/2 for c in range(4)]
            for b_ in range(4)] for a_ in range(4)]
    dGam = [[[[sum(dgi[e][a_][d]*(dG(b_, d, c) + dG(c, d, b_) - dG(d, b_, c))
                   + gi[a_][d]*(ddG(e, b_, d, c) + ddG(e, c, d, b_) - ddG(e, d, b_, c)) for d in range(4))/2
               for c in range(4)] for b_ in range(4)] for a_ in range(4)] for e in range(4)]      # d_e Gamma^a_bc
    Ric = [[sum(dGam[a_][a_][b_][c] - dGam[c][a_][b_][a_] + sum(Gam[a_][a_][d]*Gam[d][b_][c] - Gam[a_][c][d]*Gam[d][b_][a_]
                for d in range(4)) for a_ in range(4)) for c in range(4)] for b_ in range(4)]
    # peeling: P0'/P0 = w*A1 + A0 ;  (P0'/P0)' = w*A1p + A0p   (polynomials in w as lists)
    peel = getattr(bg, 'peel', None)
    if peel is None:
        L1 = I*(1 + 2*M/r) - I*(rp/b)*(1/(r - rp) - 1/r)
        L1p = I*(-2*M/r**2) - I*(rp/b)*(-1/(r - rp)**2 + 1/r**2)
    else:
        # exact-tortoise factor for static backgrounds: P0 = e^{i w r*} ((r - rp)/r)^{-2 i w rp/b}, with r*' = bg.peel(r)[0].
        # Same limits as the default (outgoing e^{i w r} r^{2 i M w} at infinity, ingoing (r - rp)^{-i w rp/b} at the
        # horizon), but the smooth part no longer carries the phase 2 (M - M_BH) w ln r across the halo, which the
        # total-mass factor leaves in it (scripts/axial_qnm_static.py, peel='exact'; Documentation section 12).
        if mp:
            raise NotImplementedError('bg.peel is double precision only')
        rs1, rs2 = peel(r)
        L1 = I*rs1 - I*(2*rp/b)*(1/(r - rp) - 1/r)
        L1p = I*rs2 - I*(2*rp/b)*(-1/(r - rp)**2 + 1/r**2)
    L0 = I*m*OmH*(rp/b)*(1/(r - rp) - 1/r)
    L0p = I*m*OmH*(rp/b)*(-1/(r - rp)**2 + 1/r**2)
    Pl = [L0, L1]                                   # P0'/P0
    Pll = [L0**2 + L0p, 2*L0*L1 + L1p, L1**2]      # P0''/P0
    dt, dph = [0, -I], [I*m]                        # d/dt -> -i w ; d/dphi -> i m

    # jets of a template field  F = tau * Theta^(s) * f_k(r) * P0 e^{..}: value, first, second derivatives as forms
    targs = (r, chi, rp, rhoI, rhoH, m)

    def field_jets(t_index, k, s):
        tj = _TJ[t_index]
        tv = {key: (tj[key][1] if mp else tj[key][0])(*targs) for key in tj}
        def base(dr_, dc_):          # form for f_k^(dr) Theta^(s + dc)
            f = A.form()
            f[k, 0, dr_, s + dc_] = 1
            return f
        F00, F10, F01 = base(0, 0), base(1, 0), base(0, 1)
        F20, F11, F02 = base(2, 0), base(1, 1), base(0, 2)
        val = F00*tv[(0, 0)]
        # d/dr of tau f Theta P0 = tau_r f + tau (f' + (P0'/P0) f)
        d_r = F00*tv[(1, 0)] + F10*tv[(0, 0)] + _poly_mul(F00, Pl)*tv[(0, 0)]
        d_c = F00*tv[(0, 1)] + F01*tv[(0, 0)]
        # second derivatives
        d_rr = (F00*tv[(2, 0)] + 2*F10*tv[(1, 0)] + 2*_poly_mul(F00, Pl)*tv[(1, 0)] + F20*tv[(0, 0)]
                + 2*_poly_mul(F10, Pl)*tv[(0, 0)] + _poly_mul(F00, Pll)*tv[(0, 0)])
        d_rc = (F00*tv[(1, 1)] + F01*tv[(1, 0)] + F10*tv[(0, 1)] + F11*tv[(0, 0)]
                + _poly_mul(F00, Pl)*tv[(0, 1)] + _poly_mul(F01, Pl)*tv[(0, 0)])
        d_cc = F00*tv[(0, 2)] + 2*F01*tv[(0, 1)] + F02*tv[(0, 0)]
        first = [_poly_mul(val, dt), d_r, d_c, val*dph[0]]
        second = [[None]*4 for _ in range(4)]
        second[1][1], second[1][2], second[2][1], second[2][2] = d_rr, d_rc, d_rc, d_cc
        for a_ in range(4):
            for b_ in range(4):
                if second[a_][b_] is not None:
                    continue
                # t and phi derivatives are multiplications: d_t d_x F = (-i w) d_x F, d_phi d_x F = (i m) d_x F
                if a_ in (0, 3):
                    base_ = first[b_]
                    second[a_][b_] = _poly_mul(base_, dt) if a_ == 0 else base_*dph[0]
                else:
                    base_ = first[a_]
                    second[a_][b_] = _poly_mul(base_, dt) if b_ == 0 else base_*dph[0]
        return val, first, second

    Z = A.form()
    h = [[Z.copy() for _ in range(4)] for _ in range(4)]
    dh = [[[Z.copy() for _ in range(4)] for _ in range(4)] for _ in range(4)]           # dh[c][i][j] = d_c h_ij
    ddh = [[[[Z.copy() for _ in range(4)] for _ in range(4)] for _ in range(4)] for _ in range(4)]
    for t_index, (k, (i, j), tau, s) in enumerate(METRIC_TEMPLATES):
        v, f1, f2 = field_jets(t_index, k, s)
        for (a_, b_) in {(i, j), (j, i)}:
            h[a_][b_] = h[a_][b_] + v
            for c in range(4):
                dh[c][a_][b_] = dh[c][a_][b_] + f1[c]
                for d in range(4):
                    ddh[c][d][a_][b_] = ddh[c][d][a_][b_] + f2[c][d]

    # ---- linearised Ricci:  dGamma^a_bc = 1/2 g^{ad}(d_b h_dc + d_c h_db - d_d h_bc) - g^{ad} h_de Gamma^e_bc
    def dGam_(a_, b_, c):
        acc = Z.copy()
        for d in range(4):
            if gi[a_][d] != 0:
                acc = acc + (dh[b_][d][c] + dh[c][d][b_] - dh[d][b_][c])*(gi[a_][d]/2)
                for e in range(4):
                    if Gam[e][b_][c] != 0:
                        acc = acc - h[d][e]*(gi[a_][d]*Gam[e][b_][c])
        return acc

    def d_dGam(f, a_, b_, c):      # d_f dGamma^a_bc
        acc = Z.copy()
        for d in range(4):
            # derivative of 1/2 g^{ad}(...)
            t1 = (dh[b_][d][c] + dh[c][d][b_] - dh[d][b_][c])
            t2 = (ddh[f][b_][d][c] + ddh[f][c][d][b_] - ddh[f][d][b_][c])
            if dgi[f][a_][d] != 0:
                acc = acc + t1*(dgi[f][a_][d]/2)
            if gi[a_][d] != 0:
                acc = acc + t2*(gi[a_][d]/2)
            for e in range(4):
                c1 = dgi[f][a_][d]*Gam[e][b_][c] + gi[a_][d]*dGam[f][e][b_][c]
                c2 = gi[a_][d]*Gam[e][b_][c]
                if c1 != 0:
                    acc = acc - h[d][e]*c1
                if c2 != 0:
                    acc = acc - dh[f][d][e]*c2
        return acc
    DG = [[[dGam_(a_, b_, c) for c in range(4)] for b_ in range(4)] for a_ in range(4)]
    dRic = [[None]*4 for _ in range(4)]
    for b_ in range(4):
        for c in range(4):
            acc = Z.copy()
            for a_ in range(4):
                acc = acc + d_dGam(a_, a_, b_, c) - d_dGam(c, a_, b_, a_)
                for d in range(4):
                    acc = (acc + DG[a_][a_][d]*Gam[d][b_][c] + DG[d][b_][c]*Gam[a_][a_][d]
                           - DG[a_][c][d]*Gam[d][b_][a_] - DG[d][b_][a_]*Gam[a_][c][d])
            dRic[b_][c] = acc
    hu = [[sum((h[a_][b_]*(gi[i][a_]*gi[j][b_]) for a_ in range(4) for b_ in range(4) if gi[i][a_]*gi[j][b_] != 0), Z.copy())
           for j in range(4)] for i in range(4)]                              # h^{ij}
    E = []
    for (j, a_) in EQ_PAIRS:
        acc = Z.copy()
        for i in range(4):
            if gi[j][i] != 0:
                acc = acc + dRic[i][a_]*gi[j][i]
            if Ric[i][a_] != 0:
                acc = acc - hu[j][i]*Ric[i][a_]
        E.append(acc)

    # ---- fluid source (optional)
    if fluid is not None:
        if legacy_source:
            E = _fluid_source(E, A, g, gi, dG, h, hu, fluid, mp, field_jets, Z, sqrt)
        else:
            nmet = len(METRIC_TEMPLATES)
            xi = [Z.copy() for _ in range(4)]
            dxi = [[Z.copy() for _ in range(4)] for _ in range(4)]
            ddxi = [[[Z.copy() for _ in range(4)] for _ in range(4)] for _ in range(4)]
            for t_off, (k, mu, tau, s_) in enumerate(XI_TEMPLATES):
                v, f1, f2 = field_jets(nmet + t_off, k, s_)
                xi[mu] = xi[mu] + v
                for a_ in range(4):
                    dxi[a_][mu] = dxi[a_][mu] + f1[a_]
                    for b_ in range(4):
                        ddxi[a_][b_][mu] = ddxi[a_][b_][mu] + f2[a_][b_]
            dTmix, dtr, eul = fluid_jets.fluid_terms(jets, fluid, Gam, gi, (h, dh, ddh), (xi, dxi, ddxi), Z,
                                                     I*m, lambda f: _poly_mul(f, dt), debug=debug)
            pi8 = 8*(mpmath.pi if mp else math.pi)
            E = [E[n_] - (dTmix[j][a_] - (dtr/2 if j == a_ else 0*Z))*pi8 for n_, (j, a_) in enumerate(EQ_PAIRS)]
            if euler:
                E = E + eul
    return np.stack([e[1:] for e in E])          # (10 or 14, 9, NP, NDR, NDC)


def _fluid_source(E, A, g, gi, dG, h, hu, fl, mp, field_jets, Z, sqrt):
    """E^j_a -= 8 pi delta(T^j_a - delta T / 2) for the Eulerian-frame anisotropic fluid (p_r = 0)."""
    En, P1, P2 = fl['En0x00'], fl['P10x00'], fl['P20x00']
    dEn = [0, fl['En0x10'], fl['En0x01'], 0]
    dP1 = [0, fl['P10x10'], fl['P10x01'], 0]
    dP2 = [0, fl['P20x10'], fl['P20x01'], 0]
    cs1, cs2 = fl['cs1x00'], fl['cs2x00']
    G1, G4, G5 = g[0][0], -g[3][3], g[0][3]
    ut = 1/sqrt(G1 + G5**2/G4)
    Om = G5/G4
    u = [ut, 0, 0, ut*Om]
    # d_c u^mu from d_c G (only r, chi)
    def du_bg(c):
        if c not in (1, 2):
            return [0, 0, 0, 0]
        dG1, dG4, dG5 = dG(c, 0, 0), -dG(c, 3, 3), dG(c, 0, 3)
        S = G1 + G5**2/G4
        dS = dG1 + 2*G5*dG5/G4 - G5**2*dG4/G4**2
        dut = -ut**3*dS/2
        dOm = dG5/G4 - G5*dG4/G4**2
        return [dut, 0, 0, dut*Om + ut*dOm]
    dU = [du_bg(c) for c in range(4)]
    ul = [sum(g[i][j]*u[j] for j in range(4)) for i in range(4)]
    k_up = [0, 1/sqrt(G2 := -g[1][1]), 0, 0]
    k_lo = [0, -sqrt(G2) if False else -G2*k_up[1], 0, 0]       # k_mu = g_mu nu k^nu = (0, -G2/sqrt(G2), 0, 0)
    s_up = [0, 0, 0, 1/sqrt(G4)]
    s_lo = [sum(g[i][j]*s_up[j] for j in range(4)) for i in range(4)]
    # displacement xi^mu and its first derivatives, as forms
    xi = [Z.copy() for _ in range(4)]
    dxi = [[Z.copy() for _ in range(4)] for _ in range(4)]        # dxi[c][mu] = d_c xi^mu
    nmet = len(METRIC_TEMPLATES)
    ec = fl.get('Wec', None)
    if ec:                                   # W = En/(En + ec): no fluid response where the halo is negligible
        Wv = En/(En + ec)
        dW = [0, ec*dEn[1]/(En + ec)**2, ec*dEn[2]/(En + ec)**2, 0]
    for t_off, (k, mu, tau, s) in enumerate(XI_TEMPLATES):
        v, f1, _ = field_jets(nmet + t_off, k, s)
        if ec:
            f1 = [f1[c]*Wv + (v*dW[c] if dW[c] != 0 else 0*v) for c in range(4)]
            v = v*Wv
        xi[mu] = xi[mu] + v
        for c in range(4):
            dxi[c][mu] = dxi[c][mu] + f1[c]
    # Lagrangian metric perturbation Dg_ab = h_ab + xi^c d_c g_ab + g_cb d_a xi^c + g_ac d_b xi^c
    Dg = [[None]*4 for _ in range(4)]
    for a_ in range(4):
        for b_ in range(4):
            acc = h[a_][b_].copy()
            for c in range(4):
                if dG(c, a_, b_) != 0:
                    acc = acc + xi[c]*dG(c, a_, b_)
                if g[c][b_] != 0:
                    acc = acc + dxi[a_][c]*g[c][b_]
                if g[a_][c] != 0:
                    acc = acc + dxi[b_][c]*g[a_][c]
            Dg[a_][b_] = acc

    def contract(v1, v2, T2):
        acc = Z.copy()
        for a_ in range(4):
            for b_ in range(4):
                if v1[a_] != 0 and v2[b_] != 0:
                    acc = acc + T2[a_][b_]*(v1[a_]*v2[b_])
        return acc
    uuDg = contract(u, u, Dg)
    Du = [uuDg*(-u[mu]/2) for mu in range(4)]
    # (L_xi u)^mu = xi^c d_c u^mu - u^c d_c xi^mu
    Lu = [sum((xi[c]*dU[c][mu] for c in range(4) if dU[c][mu] != 0), Z.copy())
          - sum((dxi[c][mu]*u[c] for c in range(4) if u[c] != 0), Z.copy()) for mu in range(4)]
    du = [Du[mu] - Lu[mu] for mu in range(4)]                      # Eulerian delta u^mu
    # first law: DEn = [En kk + (En + P1)(q - kk - ss) + (En + P2) ss] . Dg / 2, q^{ab} = u^a u^b - g^{ab}
    kk = contract(k_up, k_up, Dg); ss = contract(s_up, s_up, Dg)
    qD = uuDg - sum((Dg[a_][b_]*gi[a_][b_] for a_ in range(4) for b_ in range(4) if gi[a_][b_] != 0), Z.copy())
    DEn = (kk*En + (qD - kk - ss)*(En + P1) + ss*(En + P2))/2
    grad = lambda dX: sum((xi[c]*dX[c] for c in range(4) if dX[c] != 0), Z.copy())
    dEn_ = DEn - grad(dEn); dP1_ = DEn*cs1 - grad(dP1); dP2_ = DEn*cs2 - grad(dP2)
    # delta u_mu = h_mu nu u^nu + g_mu nu du^nu
    dul = [sum((h[mu][nu]*u[nu] for nu in range(4) if u[nu] != 0), Z.copy())
           + sum((du[nu]*g[mu][nu] for nu in range(4) if g[mu][nu] != 0), Z.copy()) for mu in range(4)]
    # frame: k~_mu = delta^r_mu - u^r u_mu -> delta k~_mu = -du^r u_mu ; N^2 = -g^{ab} k~_a k~_b
    N0 = sqrt(-gi[1][1])
    dkt = [du[1]*(-ul[mu]) for mu in range(4)]
    dN2 = hu[1][1] - sum((dkt[b_]*(2*gi[1][b_]) for b_ in range(4) if gi[1][b_] != 0), Z.copy())
    dN = dN2/(2*N0)
    kt0 = [0, 1, 0, 0]
    dk_lo = [dkt[mu]/N0 - dN*(kt0[mu]/N0**2) for mu in range(4)]
    k_lo = [kt0[mu]/N0 for mu in range(4)]
    k_up = [sum(gi[i][j]*k_lo[j] for j in range(4)) for i in range(4)]
    # delta k^mu = delta(g^{mu nu} k_nu) = -h^{mu nu} k_nu + g^{mu nu} delta k_nu
    dk_up = [sum((hu[mu][nu]*(-k_lo[nu]) for nu in range(4) if k_lo[nu] != 0), Z.copy())
             + sum((dk_lo[nu]*gi[mu][nu] for nu in range(4) if gi[mu][nu] != 0), Z.copy()) for mu in range(4)]
    # s~^mu = phi^mu - (u.phi) u^mu + (k.phi) k^mu ; u.phi = u_phi, k.phi = k_phi (both 0 in the background)
    du_phi = dul[3]; dk_phi = dk_lo[3]
    dst = [du_phi*(-u[mu]) + dk_phi*k_up[mu] for mu in range(4)]
    st0 = [0, 0, 0, 1]
    Ns0 = sqrt(G4)
    dNs2 = -h[3][3] - sum((dst[b_]*(2*g[3][b_]) for b_ in range(4) if g[3][b_] != 0), Z.copy())
    dNs = dNs2/(2*Ns0)
    ds_up = [dst[mu]/Ns0 - dNs*(st0[mu]/Ns0**2) for mu in range(4)]
    s_up = [st0[mu]/Ns0 for mu in range(4)]
    s_lo = [sum(g[i][j]*s_up[j] for j in range(4)) for i in range(4)]
    ds_lo = [sum((h[mu][nu]*s_up[nu] for nu in range(4) if s_up[nu] != 0), Z.copy())
             + sum((ds_up[nu]*g[mu][nu] for nu in range(4) if g[mu][nu] != 0), Z.copy()) for mu in range(4)]
    # background T_ab and its perturbation
    T0 = [[(En + P1)*ul[a_]*ul[b_] - P1*g[a_][b_] - P1*k_lo[a_]*k_lo[b_] + (P2 - P1)*s_lo[a_]*s_lo[b_] for b_ in range(4)]
          for a_ in range(4)]
    dT = [[None]*4 for _ in range(4)]
    for a_ in range(4):
        for b_ in range(4):
            acc = (dEn_ + dP1_)*(ul[a_]*ul[b_]) + (dul[a_]*ul[b_] + dul[b_]*ul[a_])*(En + P1) - dP1_*g[a_][b_] - h[a_][b_]*P1
            acc = acc - dP1_*(k_lo[a_]*k_lo[b_]) - (dk_lo[a_]*k_lo[b_] + dk_lo[b_]*k_lo[a_])*P1
            acc = acc + (dP2_ - dP1_)*(s_lo[a_]*s_lo[b_]) + (ds_lo[a_]*s_lo[b_] + ds_lo[b_]*s_lo[a_])*(P2 - P1)
            dT[a_][b_] = acc
    # delta T^j_a = g^{j mu} dT_mu a - h^{j mu} T_mu a ;  delta T = g^{ab} dT_ab - h^{ab} T_ab
    def dTmix(j, a_):
        acc = Z.copy()
        for mu in range(4):
            if gi[j][mu] != 0:
                acc = acc + dT[mu][a_]*gi[j][mu]
            if T0[mu][a_] != 0:
                acc = acc - hu[j][mu]*T0[mu][a_]
        return acc
    dtr = sum((dT[a_][b_]*gi[a_][b_] for a_ in range(4) for b_ in range(4) if gi[a_][b_] != 0), Z.copy()) \
        - sum((hu[a_][b_]*T0[a_][b_] for a_ in range(4) for b_ in range(4) if T0[a_][b_] != 0), Z.copy())
    pi8 = 8*(mpmath.pi if mp else math.pi)
    out = []
    for n_, (j, a_) in enumerate(EQ_PAIRS):
        src = dTmix(j, a_) - (dtr/2 if j == a_ else Z)
        out.append(E[n_] - src*pi8)
    return out


def rmap(xi, rp, beta, M=None, theta=0.0, rm=10.0, pw=2, retX=False, shift=0.0):
    """r(xi), d xi/dr, d2 xi/dr2 on a contour. u = sinh(beta (1 + xi)/2)/sinh(beta), or (1 + xi)/2 at beta = 0.
    M None: X = r - shift = (r_+ - shift)/u (shift = M - M_BH puts the hole's own scale, not the total mass, in the
    map: r_+ = 2 r_H + M grows with the halo mass).  M given: X = R = r_H/u with r = R + M + r_H^2/R, the isotropic radius of the Fernandes series.
    theta > 0: X -> X exp(i theta S(u)), S(u) = 1/(1 + (X_m/X)^pw) normalised to 0 at the horizon, so r is real at r_+ and
    leaves along the ray arg r = theta beyond r ~ rm.  Analytic in xi, so the eigenvalue does not depend on theta."""
    if beta == 0:
        u, u1, u2 = (1 + xi)/2, 0.5 + 0*xi, 0*xi
    else:
        sb = np.sinh(beta); a = beta*(1 + xi)/2
        u, u1 = np.sinh(a)/sb, (beta/2)*np.cosh(a)/sb
        u2 = (beta/2)**2*u
    X0 = rp - shift if M is None else (rp - M)/2
    X = X0/u; X1 = -X0*u1/u**2; X2 = -X0*(u2/u**2 - 2*u1**2/u**3)
    if theta:
        um = X0/(rm - shift if M is None else rm - M)
        q = (u/um)**pw; q1 = pw*(u/um)**(pw - 1)/um
        q2 = pw*(pw - 1)*(u/um)**(pw - 2)/um**2
        S = 1/(1 + q); Su = -q1/(1 + q)**2; Suu = -q2/(1 + q)**2 + 2*q1**2/(1 + q)**3
        S1h = 1/(1 + (1/um)**pw); nrm = 1 - S1h
        S, Su, Suu = (S - S1h)/nrm, Su/nrm, Suu/nrm
        E = np.exp(1j*theta*S)
        Sx, Sxx = Su*u1, Suu*u1**2 + Su*u2
        X2 = (X2 + 2*X1*1j*theta*Sx + X*(1j*theta*Sxx + (1j*theta*Sx)**2))*E
        X1 = (X1 + X*1j*theta*Sx)*E
        X = X*E
    if M is None:
        r, r1, r2 = X + shift, X1, X2
    else:
        rH = X0
        r = X + M + rH**2/X
        r1 = (1 - rH**2/X**2)*X1; r2 = (1 - rH**2/X**2)*X2 + 2*rH**2/X**3*X1**2
    return (r, 1/r1, -r2/r1**3, X) if retX else (r, 1/r1, -r2/r1**3)


def operator(bg: Background, grid: Grid, rhoH=0.0, rhoI=1.0, dps=None, fluid=False, row_scale=True, xi_weight=None,
             euler=True, euler_scale='global'):
    """D_p (p = 0..3) with D(w) = sum w^p D_p, numerically linearised; columns grid.unknowns (6 or 9 functions).

    xi_weight: if set, the fluid displacement is multiplied by W = En/(En + ec), ec = xi_weight * max(En) over the
    nodes.  Where En << ec the fluid then does not respond (frozen, inconsistent only at O(En) <= O(ec)); this removes
    the spurious near-roots from displacement modes living where the density vanishes (horizon, infinity)."""
    z, x = grid.points()
    npts = len(z)
    mp = dps is not None
    ctx = mpmath.workdps(dps) if mp else _Null()
    with ctx:
        if mp:
            ex = bg.exact()
            r_all = [2*ex['rp']/(1 + mpmath.mpf(zi)) for zi in z]
            x_all = [mpmath.mpf(xi) for xi in x]
            J = bg.jets_mp(np.array(r_all, dtype=object), np.array(x_all, dtype=object))
            rhoH_, rhoI_ = mpmath.mpf(rhoH), mpmath.mpf(rhoI)
            m_ = mpmath.mpf(grid.m)
        else:
            ex = dict(M=bg.M, rp=bg.rp, b=bg.b, OmH=bg.OmH)
            r_all = list(rmap(z, bg.rp, getattr(grid, 'beta', 0.0), bg.M if getattr(grid, 'iso', False) else None, getattr(grid, 'theta', 0.0), getattr(grid, 'rm', 10.0), getattr(grid, 'pw', 2), shift=getattr(grid, 'shift', 0.0))[0]); x_all = list(x)
            if getattr(grid, 'iso', False) and hasattr(bg, 'jets_R') and os.environ.get('RJETS', '0') == '1':
                # pass the isotropic radius R itself: recovering it from r loses digits as (R - r_H)^2 near the horizon
                X_all = rmap(z, bg.rp, getattr(grid, 'beta', 0.0), bg.M, getattr(grid, 'theta', 0.0), getattr(grid, 'rm', 10.0), getattr(grid, 'pw', 2), retX=True, shift=getattr(grid, 'shift', 0.0))[3]
                J = bg.jets_R(np.array(r_all), np.array(x_all), np.asarray(X_all))
            else:
                J = bg.jets(np.array(r_all), np.array(x_all))
            rhoH_, rhoI_, m_ = rhoH, rhoI, float(grid.m)
        FL = None
        if fluid:
            envJ = {k: np.asarray(v) for k, v in J.items()}
            FL = bg.fluid(np.array(r_all, dtype=object) if mp else np.array(r_all), np.array(x_all, dtype=object) if mp else np.array(x_all),
                          envJ, mp=mp)
        ec = None
        if FL is not None and xi_weight:
            ec = xi_weight*max(abs(e) for e in FL['En0x00'])
        C = []
        for n in range(npts):
            jn = {k: v[n] for k, v in J.items()}
            fl = None if FL is None else {k: (v[n] if np.ndim(v) else v) for k, v in FL.items()}
            if fl is not None and ec:
                fl['Wec'] = ec
            c = point_coefficients(bg, r_all[n], x_all[n], m_, rhoH_, rhoI_, jn, fl, mp=mp, ex=ex,
                                   euler=bool(fluid and euler))
            C.append(np.vectorize(complex, otypes=[complex])(c) if mp else c)
    C = np.stack(C)                                           # (npts, neq, 9, NP, NDR, NDC)
    neq = C.shape[1]
    # radial basis: d^j/dr^j T_n(z(r));  angular: d^s/dchi^s Pbar_l^m
    r, dz, d2z = rmap(z, bg.rp, getattr(grid, 'beta', 0.0), bg.M if getattr(grid, 'iso', False) else None, getattr(grid, 'theta', 0.0), getattr(grid, 'rm', 10.0), getattr(grid, 'pw', 2), shift=getattr(grid, 'shift', 0.0))
    I_ = np.eye(grid.Nz + 1)
    T0 = np.stack([Ch.chebval(z, I_[n]) for n in range(grid.Nz + 1)])
    T1 = np.stack([Ch.chebval(z, Ch.chebder(I_[n])) for n in range(grid.Nz + 1)])
    T2 = np.stack([Ch.chebval(z, Ch.chebder(I_[n], 2)) for n in range(grid.Nz + 1)])
    Tr = [T0, T1*dz, T2*dz**2 + T1*d2z]
    ells = sorted({l for k in grid.ells for l in grid.ells[k]})
    Pb, dPb = legendre_bar(abs(grid.m), ells, x)
    li = {l: i for i, l in enumerate(ells)}
    mm = abs(grid.m)
    s2 = 1 - x**2
    angd = {}
    for l in ells:
        P0, P1_ = Pb[li[l]], dPb[li[l]]
        lam = l*(l + 1) - mm**2/s2
        P2_ = (2*x*P1_ - lam*P0)/s2
        dlam = 2*x*mm**2/s2**2*(-1)                              # d/dchi of -m^2/(1-chi^2) is -2 chi m^2/(1-chi^2)^2
        P3_ = (2*P1_ + 2*x*P2_ - (-dlam)*0 - (2*x*mm**2/s2**2)*(-1)*0 - lam*P1_ + 2*x*P2_ - 0)/s2   # placeholder, fixed below
        # exact: (1-x^2) P'' = 2x P' - lam P  =>  differentiate: (1-x^2) P''' - 2x P'' = 2P' + 2x P'' - lam' P - lam P'
        lamp = -2*x*mm**2/s2**2
        P3_ = (2*P1_ + 4*x*P2_ - lamp*P0 - lam*P1_)/s2
        # once more: (1-x^2) P'''' - 2x P''' = 2P'' + 4P'' + 4x P''' - lam'' P - 2 lam' P' - lam P''
        lampp = -2*mm**2/s2**2 - 8*x**2*mm**2/s2**3
        P4_ = (6*P2_ + 6*x*P3_ - lampp*P0 - 2*lamp*P1_ - lam*P2_)/s2
        angd[l] = [P0, P1_, P2_, P3_, P4_]
    nfun = grid.nfun
    # density-weighted fluid unknowns: f_k = fhat_k / W(r) for k = 7..9, so the spectral variable is W xi.
    # W = ((r - r_+)/r)^qh (a/(r + a))^qf, analytic in complex r (FW_QH, FW_QF, FW_A; off when both are 0)
    qh, qf, aW = float(os.environ.get('FW_QH', 0)), float(os.environ.get('FW_QF', 0)), float(os.environ.get('FW_A', 90))
    TrW = None
    if (qh or qf) and nfun > 6:
        rr_ = np.asarray(r, complex); rp_ = complex(bg.rp)
        lnW1 = qh*(1/(rr_ - rp_) - 1/rr_) - qf/(rr_ + aW)                       # W'/W
        lnW2 = qh*(-1/(rr_ - rp_)**2 + 1/rr_**2) + qf/(rr_ + aW)**2             # (W'/W)'
        Wv = ((rr_ - rp_)/rr_)**qh*(aW/(rr_ + aW))**qf
        Wv = Wv/np.abs(Wv).max()
        iW = 1/Wv
        # f = fh/W: f' = (fh' - fh W'/W)/W, f'' = (fh'' - 2 fh' W'/W + fh [2 (W'/W)^2 - W''/W])/W, W''/W = (W'/W)' + (W'/W)^2
        TrW = [Tr[0]*iW, (Tr[1] - Tr[0]*lnW1)*iW, (Tr[2] - 2*Tr[1]*lnW1 + Tr[0]*(lnW1**2 - lnW2))*iW]
    D = [np.zeros((neq*npts, len(grid.unknowns)), dtype=complex) for _ in range(NP)]
    for a_ in range(neq):
        rows = slice(a_*npts, (a_ + 1)*npts)
        for k in range(1, nfun + 1):
            ck = C[:, a_, k - 1]                                  # (npts, NP, NDR, NDC)
            if not np.any(ck):
                continue
            for l in grid.ells[k]:
                cols = [grid.index[(k, n, l)] for n in range(grid.Nz + 1)]
                for p in range(NP):
                    acc = np.zeros((npts, grid.Nz + 1), dtype=complex)
                    for dr_ in range(NDR):
                        for dc in range(NDC):
                            cv = ck[:, p, dr_, dc]
                            if np.any(cv):
                                acc += (cv*angd[l][dc])[:, None]*(TrW if (TrW is not None and k >= 7) else Tr)[dr_].T
                    D[p][rows, cols] += acc
    deg = max(p for p in range(NP) if np.any(D[p]))
    D = D[:deg + 1]
    if row_scale:
        if TrW is not None:      # scale rows by the metric columns only, so a large 1/W does not swamp them
            mcols = np.array([i for i, u in enumerate(grid.unknowns) if u[0] <= 6])
            rowmax = np.maximum(np.abs(np.hstack([Dp[:, mcols] for Dp in D])).max(axis=1),
                                1e-300)
        else:
            rowmax = np.abs(np.hstack(D)).max(axis=1)
        s = 1/np.maximum(rowmax, 1e-300)
        euler_scale = os.environ.get('EULER_SCALE', euler_scale)
        if neq > 10 and euler_scale == 'global':
            # conservation rows: one common scale, so they act where there is matter and fade where the density
            # (and hence the rows) vanish, instead of being amplified at the halo's edge, where the test-fluid
            # equations have singular coefficients (d ln e diverges)
            eu = slice(10*npts, neq*npts)
            s[eu] = 1/max(rowmax[eu].max(), 1e-300)
        D = [Dp*s[:, None] for Dp in D]
    return tuple(D)


class _Null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def axis_peel(bg, chi_axis=1 - 1e-10):
    """Tortoise factor for stationary, axisymmetric backgrounds (use as bg.peel = axis_peel(bg)): r*' measured along the
    rotation axis, r*' = sqrt(g_rr / N^2) with the lapse N^2 = G1 + G5^2/G4, at chi -> 1.
    For Kerr in these coordinates this is exactly the Boyer-Lindquist (r^2 + a^2)/Delta.  For any stationary hole it has
    the right horizon limit, 1/(2 kappa (r - r_+)), by the zeroth law, and 1 + 2M/r at infinity; and it carries the
    halo's redshift, which the default total-mass factor leaves in the smooth part (Documentation section 11)."""
    def peel(r):
        J = bg.jets(np.array([float(r)]), np.array([chi_axis]))
        G1, G2, G4, G5 = (float(J[f'G{i}_00'][0]) for i in (1, 2, 4, 5))
        G1r, G2r, G4r, G5r = (float(J[f'G{i}_10'][0]) for i in (1, 2, 4, 5))
        N2 = G1 + G5*G5/G4
        N2r = G1r + (2*G5*G5r*G4 - G5*G5*G4r)/G4**2
        rs1 = math.sqrt(G2/N2)
        return rs1, 0.5*rs1*(G2r/G2 - N2r/N2)
    return peel
