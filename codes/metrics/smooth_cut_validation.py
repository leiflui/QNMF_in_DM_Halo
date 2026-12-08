"""Clean validation of the 2D fluid closure: a static Einstein cluster depleted smoothly just outside the light ring,
    G(R) = hern(R) * exp(-Rc/(R - Rc)) for R > Rc (0 inside),  Rc = 3.3 m_H   (C-infinity; fluid subluminal everywhere),
so the fluid is regular but there is matter close to the light ring.  1D references (axial master equation; polar
fluid, closure cs = p/e) converged in N, then 2D numeric_operator: Einstein-only and Einstein + conservation rows.
usage: python smooth_cut_validation.py Mh a0 Rc "N1d ..." "Nz2d ..."
"""
import sys
from pathlib import Path

import numpy as np
import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parent/'static_fluid'))
from polar_solver import PolarEquations, StaticCluster, Rs as R1, solve as solve1d  # noqa: E402
import axial_qnm_static as ax  # noqa: E402
from metrics_solver import Grid, newton, prolong  # noqa: E402
from static_background import static_cluster, R  # noqa: E402
import numerical_background as nb  # noqa: E402
import numeric_operator as no  # noqa: E402

Mh, a0, Rc = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
N1 = [int(t) for t in sys.argv[4].split()]; N2 = [int(t) for t in sys.argv[5].split()]
hern = (R - 2)**2/(a0 + R)**2
G = sp.Piecewise((0, R <= Rc), (hern*sp.exp(-Rc/(R - Rc)), True))
w_schw = 0.373671684418 - 0.088962315689j
G1 = G.subs(R, R1)                       # the 1D modules use their own (positive) symbol
bg1 = StaticCluster(G1, Mh)
w_red = np.exp(bg1.psiH)*w_schw
print(f'Mh={Mh} a0={a0} Rc={Rc}: M_tot={bg1.Mtot:.6f} e^psiH={np.exp(bg1.psiH):.10f} w_red={w_red:.10f}', flush=True)
Rn = np.geomspace(Rc + 0.05, 200, 6); f = bg1.fields(Rn)
print('  p_t/e at R =', ' '.join(f'{r_:.2f}:{p/e:.3f}' for r_, p, e in zip(Rn, f['pt0'], f['e0'])), flush=True)
eqs1 = PolarEquations(2)
bga = ax.Background(G1, Mh)
for N in N1:
    wa = ax.qnm(bga, 2, N, w_red)
    Rnodes = 4/(1 + np.cos(np.pi*(2*np.arange(N + 1) + 1)/(2*(N + 1))))
    ff = bg1.fields(Rnodes)
    cs = np.where(ff['e0'] > 0, ff['pt0']/np.where(ff['e0'] > 0, ff['e0'], 1), 0.0)
    wp, _, hh = solve1d(eqs1, bg1, N, cs, w_red, maxit=40, wtol=1e-11)
    print(f'  1D N={N}: axial {wa/w_red - 1:+.6e}   polar {wp/w_red - 1:+.6e} (|f| {hh[-1][1]:.0e})', flush=True)
bg2 = static_cluster(G, Mh, fluid=nb.matter_from_metric('ratio'))
for euler in ((True,) if "--euler-only" in sys.argv else (False, True)):
    for sector, lead in (('odd', 5), ('even', 1)):
        w, v, gp = w_red, None, None
        for Nz in N2:
            g = Grid(Nz, 2, 2, sector, nfun=9)
            D = no.operator(bg2, g, fluid=True, euler=euler)
            w, v, h = newton(*D, g, w, lead=lead, wtol=1e-11, maxit=40, v0=None if v is None else prolong(v, gp, g))
            k = np.array([u[0] for u in g.unknowns]); n = np.array([u[1] for u in g.unknowns])
            tail = np.abs(v[(k >= 7) & (n > Nz - 6)]).max()
            print(f'  2D {"Einstein+Euler" if euler else "Einstein only "} {"axial" if lead == 5 else "polar"} Nz={Nz}: '
                  f'{w/w_red - 1:+.6e}  its={len(h)} |f|={h[-1][1]:.1e} fluid tail {tail:.1e}', flush=True)
            gp = g
