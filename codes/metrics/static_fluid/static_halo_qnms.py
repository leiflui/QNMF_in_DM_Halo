"""Static Einstein-cluster black holes: l = 2 polar QNM with the consistent anisotropic-fluid closure, against the
axial QNM (Cardoso et al. master equation = the consistent axial closure, scripts/axial_qnm_static.py) and against
the redshifted Schwarzschild value e^{psi_H} w_Schw (exact for halos depleted near the hole).
Closures for the tangential pressure: Delta p_t = cs2 Delta e with cs2 = 0, the local p_t/e, or 1/3.

usage: python static_halo_qnms.py Mh a0 "N ..."
"""
import sys
from pathlib import Path

import numpy as np
import sympy as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/'scripts'))
from polar_solver import PolarEquations, StaticCluster, Rs, solve  # noqa: E402
import axial_qnm_static as ax  # noqa: E402

Mh, a0 = float(sys.argv[1]), float(sys.argv[2])
Ns = [int(n) for n in sys.argv[3].split()]
w_schw = 0.373671684418 - 0.088962315689j
hern = (Rs - 2)**2/(a0 + Rs)**2
profiles = {'Hernquist, no cut': (hern, None),
            'Hernquist, cut at 4M': (sp.Piecewise((0, Rs <= 4), (hern*(1 - 4/Rs)**8, True)), 4.0),
            'Hernquist, cut at 6M': (sp.Piecewise((0, Rs <= 6), (hern*(1 - 6/Rs)**8, True)), 6.0)}
eqs = PolarEquations(2)
print(f'M_h = {Mh}, a0 = {a0} (m_H = 1 units; frequencies in asymptotic time)', flush=True)
for name, (G, rc) in profiles.items():
    bg = StaticCluster(G, Mh)
    R = np.geomspace(2.05, 5e3, 400)
    res = max(np.max(np.abs(x)) for x in bg.background_residual(R))
    w_red = np.exp(bg.psiH)*w_schw
    print(f'\n{name}: M_tot = {bg.Mtot:.6f}, e^psi_H = {np.exp(bg.psiH):.8f}, background residual {res:.1e}; '
          f'redshifted Schwarzschild w_red = {w_red:.10f}', flush=True)
    bga = ax.Background(hern if rc is None else hern*(1 - rc/Rs)**8, Mh, piecewise_zero_below=rc)
    for N in Ns:
        wa = ax.qnm(bga, 2, N, w_red)
        line = [f'  N={N:3d}  axial: w/w_red - 1 = {wa/w_red - 1:+.3e}']
        for label, cs2 in (('cs2=0', 0.0), ('cs2=pt/e', 'local'), ('cs2=1/3', 1/3)):
            if cs2 == 'local':
                Rn = 4/(1 + np.cos(np.pi*(2*np.arange(N + 1) + 1)/(2*(N + 1))))
                f = bg.fields(Rn)
                cs2v = np.where(f['e0'] > 0, f['pt0']/np.where(f['e0'] > 0, f['e0'], 1), 0.0)
            else:
                cs2v = cs2
            wp, v, hist = solve(eqs, bg, N, cs2v, w_red, maxit=40)
            line.append(f'{label}: polar w/w_red - 1 = {wp/w_red - 1:+.3e} (|f| {hist[-1][1]:.0e}{", NC" if len(hist) >= 40 else ""})')
        print('   '.join(line), flush=True)
