"""(a) The l = 2 leftover: mass-independent axial QNM response of static BHs to halos that are, or are not,
depleted at the light ring.  Observable: d ln(w_I/w_R)/dMh at Mh -> 0 (Richardson, two step sizes); the
uniform part d ln(w_R M_BH)/dMh is shown for scale.  Eikonal counterpart: ln(lambda/Omega) = (1/2) ln(1 - 3 m'(R_LR))."""
import sys
import numpy as np
import sympy as sp
from scipy.optimize import brentq
sys.path.insert(0, 'scripts')
from axial_qnm_static import Background, qnm, Rs

a0 = 100
hern = (Rs - 2)**2/(a0 + Rs)**2                          # Cardoso et al. 2022 profile, G(R)
def smoothstep(R1, R2, k=8):
    t = (Rs - R1)/(R2 - R1)
    return sp.Piecewise((0, Rs <= R1), (1, Rs >= R2), (t**k/(t**k + (1 - t)**k), True))
profiles = {
    'Hernquist (C22)':        (hern, None),
    'Hernquist, cut at 4M':   (hern*(1 - 4/Rs)**8, 4.0),
    'Hernquist, cut at 6M':   (hern*(1 - 6/Rs)**8, 6.0),
}
guess = {2: 0.3736716844 - 0.0889623157j, 3: 0.5994432884 - 0.0927030479j}
N = int(sys.argv[1]) if len(sys.argv) > 1 else 80
H = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05     # Richardson steps H, 2H

def ratio_obs(bg, l):
    w = qnm(bg, l, N, guess[l]*bg.MBH**-1)
    return np.log(-w.imag/w.real), np.log(w.real*bg.MBH)

def eik(bg):
    RLR = brentq(lambda R: R - 3*float(bg.m(R)), 2.5, 4.0)
    return 0.5*np.log(1 - 3*float(bg.m1(RLR)))

print(f"a0 = {a0} M_BH, N = {N} Chebyshev modes; derivatives per unit halo mass Mh (Richardson, h = {H}, {2*H})\n")
print(f"{'profile':>22} | {'eikonal dln(l/O)/dMh':>21} | {'l=2 dln(wI/wR)/dMh':>20} {'l=3':>13} | {'l=2 dln(wR M)/dMh':>18}")
base = {l: ratio_obs(Background(sp.Integer(0), 0), l) for l in (2, 3)}
for name, (G, rc) in profiles.items():
    out = {}
    for h in (H, 2*H):
        bg = Background(G, h, piecewise_zero_below=rc)
        out[h] = {l: ratio_obs(bg, l) for l in (2, 3)} | {'eik': eik(bg)}
    rich = lambda f: 2*f(H)/H - f(2*H)/(2*H)             # removes O(h)
    e_eik = rich(lambda h: out[h]['eik'])
    r2 = rich(lambda h: out[h][2][0] - base[2][0]); r3 = rich(lambda h: out[h][3][0] - base[3][0])
    u2 = rich(lambda h: out[h][2][1] - base[2][1])
    print(f"{name:>22} | {e_eik:+21.4e} | {r2:+20.4e} {r3:+13.4e} | {u2:+18.5f}", flush=True)
