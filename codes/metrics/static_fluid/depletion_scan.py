"""How the halo's imprint on the l = 2 ringdown depends on how close to the light ring the matter reaches.
Static Einstein cluster, Hernquist depleted smoothly inside Rc (G = hern exp(-Rc/(R - Rc))), consistent fluid closure
(1D: axial master equation; polar with Delta p_t = cs2 Delta e, cs2 = 0, p/e, 1/3).  Output relative to the redshifted
Schwarzschild frequency, and the isospectrality breaking polar - axial.  Converged between N = 100 and 120.
usage: python depletion_scan.py Mh a0 "Rc ..." """
import sys
from pathlib import Path

import numpy as np
import sympy as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/'scripts'))
from polar_solver import PolarEquations, StaticCluster, Rs as R1, solve  # noqa: E402
import axial_qnm_static as ax  # noqa: E402

Mh, a0 = float(sys.argv[1]), float(sys.argv[2])
Rcs = [float(t) for t in sys.argv[3].split()]
eqs = PolarEquations(2)
w_schw = 0.373671684418 - 0.088962315689j
print(f'Mh = {Mh}, a0 = {a0}; relative to w_red = e^psiH w_Schw; values at N = 120 [N=100 -> 120 change]', flush=True)
hern = (R1 - 2)**2/(a0 + R1)**2
for Rc in Rcs:
    G = sp.Piecewise((0, R1 <= Rc*(1 + 1e-9)), (hern*sp.exp(-Rc/(R1 - Rc)), True))   # guard: never evaluate at R = Rc
    bg = StaticCluster(G, Mh); bga = ax.Background(G, Mh)
    w_red = np.exp(bg.psiH)*w_schw
    res = {}
    for N in (100, 120):
        Rn = 4/(1 + np.cos(np.pi*(2*np.arange(N + 1) + 1)/(2*(N + 1)))); f = bg.fields(Rn)
        ratio = np.where(f['e0'] > 0, f['pt0']/np.where(f['e0'] > 0, f['e0'], 1), 0.0)
        res[N] = {'axial': ax.qnm(bga, 2, N, w_red)/w_red - 1}
        for lab, cs in (('p0', 0.0), ('pr', ratio), ('p3', 1/3)):
            res[N][lab] = solve(eqs, bg, N, cs, w_red, maxit=40, wtol=1e-11)[0]/w_red - 1
    a, a_ = res[120]['axial'], res[100]['axial']
    print(f'Rc={Rc:4.2f} (p_t/e at edge {bg.fields(np.array([Rc + 1e-3]))["pt0"][0]/bg.fields(np.array([Rc + 1e-3]))["e0"][0]:.2f}): '
          f'uniform ln(e^psiH) = {bg.psiH:+.5f}', flush=True)
    print(f'    axial          {a:+.3e}  [{abs(a - a_):.0e}]', flush=True)
    for lab, name in (('p0', 'polar cs2=0  '), ('pr', 'polar cs2=p/e'), ('p3', 'polar cs2=1/3')):
        p, p_ = res[120][lab], res[100][lab]
        print(f'    {name}  {p:+.3e}  [{abs(p - p_):.0e}]   polar - axial = {p - a:+.3e}', flush=True)
