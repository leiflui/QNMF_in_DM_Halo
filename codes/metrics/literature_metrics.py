"""METRICS (the 2D solver used for arbitrary spin) on the literature halo: Cardoso et al. 2022 Eq. (6)-(10) =
Pezzella et al. 2025 (alpha, beta, gamma) = (1, 4, 1), m(r) = M_BH + M (r - 2 M_BH)^2 / (a0 + r)^2, static.
Axial-led (2,2) fundamental with the fluid closure (the consistent closure; in the axial sector of a static background
it does not depend on the sound speed), against
  - the 1D solution of the same master equation (scripts/axial_qnm_static.py, exact-tortoise peeling, N = 120);
  - Cardoso 2022 Eq. (20): w/w0 = 1 - 1.1 M/a0;  Pezzella 2025 Fig. 4 fits: |dRe| = 0.98 M/a0, |dIm| = 1.04 M/a0.
The halo reaches the horizon (density ~ (r - 2M_BH)), where the fluid displacement equation is singular; the fluid is
therefore switched off where the density is below eta x its peak (Bianchi-consistent up to O(eta)); eta is varied.
The asymptotic factor strips the background's exact tortoise coordinate (bg.peel = bg.peel_exact): with the
total-mass factor the smooth part carries a phase 2 (M - M_BH) w ln r across the halo, and a0 >= 1e3 failed
(M = 10 M_BH, a0 = 1e3: 1.3e-3 off; M = M_BH, a0 = 1e4: Im coefficient -1.51 against -0.98).  Pass 'total' to compare.
Units M_BH = 1.
usage: python literature_metrics.py "M/M_BH,a0 ..." "Nz ..." Nchi "eta ..." [exact|total] [out.csv]"""
import sys
from pathlib import Path

import numpy as np
import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import axial_qnm_static as ax  # noqa: E402
from metrics_solver import Grid, newton, prolong  # noqa: E402
from static_background import static_cluster, R  # noqa: E402
import numerical_background as nb  # noqa: E402
import numeric_operator as no  # noqa: E402

cases = [tuple(float(v) for v in c.split(',')) for c in sys.argv[1].split()]
Nzs = [int(t) for t in sys.argv[2].split()]
Nchi = int(sys.argv[3])
etas = [float(t) for t in sys.argv[4].split()]
peel = sys.argv[5] if len(sys.argv) > 5 else 'exact'
w0 = 0.373671684418 - 0.088962315689j                 # Schwarzschild (2,2,0), M = M_BH
out_rows = []


def density_mask(Mh, a0, eta):
    """True where rho = Mh G'(r)/(4 pi r^2) > eta * max(rho)."""
    Gp = sp.lambdify(R, sp.diff((R - 2)**2/(a0 + R)**2, R), 'numpy')
    rho = lambda r: Mh*Gp(np.asarray(r, dtype=float))/(4*np.pi*np.asarray(r, dtype=float)**2)
    rg = np.geomspace(2.0001, 1e7, 20000)
    peak = rho(rg).max()

    def mask(r, chi):
        return rho(np.array([float(v) for v in np.ravel(r)])).reshape(np.shape(r)) > eta*peak
    return mask


for Mh, a0 in cases:
    G = (R - 2)**2/(a0 + R)**2
    c = Mh/a0
    b1 = ax.Background((ax.Rs - 2)**2/(a0 + ax.Rs)**2, Mh)
    w1d = ax.qnm(b1, 2, 120, np.exp(b1.psiH)*w0, peel='exact')
    rel = lambda w: (w.real/w0.real - 1, w.imag/w0.imag - 1)
    print(f'M/M_BH = {Mh:g}, a0 = {a0:g} M_BH, M/a0 = {c:.1e}:  1D  w = {w1d:.10f}   (dRe, dIm)/(M/a0) = '
          f'({rel(w1d)[0]/c:+.5f}, {rel(w1d)[1]/c:+.5f});  Cardoso Eq. 20: (-1.1, -1.1);  Pezzella fits: (-0.98, -1.04)',
          flush=True)
    for eta in etas:
        bg = static_cluster(G, Mh, fluid=nb.matter_from_metric('ratio', mask=density_mask(Mh, a0, eta)))
        if peel == 'exact':
            bg.peel = bg.peel_exact
        w, v, gp = np.exp(b1.psiH)*w0, None, None
        for Nz in Nzs:
            g = Grid(Nz, Nchi, 2, 'odd', nfun=9)
            w, v, h = newton(*no.operator(bg, g, fluid=True), g, w, lead=5, wtol=1e-12, maxit=40,
                             v0=None if v is None else prolong(v, gp, g))
            gp = g
            out_rows.append(dict(M_over_MBH=Mh, a0=a0, Nz=Nz, Nchi=Nchi, eta=eta, peel=peel, w_re=w.real, w_im=w.imag,
                                 w1d_re=w1d.real, w1d_im=w1d.imag, dRe_per_C=rel(w)[0]/c, dIm_per_C=rel(w)[1]/c,
                                 dRe1d_per_C=rel(w1d)[0]/c, dIm1d_per_C=rel(w1d)[1]/c, resid=h[-1][1]))
            print(f'  METRICS peel={peel} eta={eta:.0e} (Nz,Nchi)=({Nz},{Nchi}): w = {w:.10f}  w/w_1D - 1 = {w/w1d - 1:+.2e}  '
                  f'(dRe, dIm)/(M/a0) = ({rel(w)[0]/c:+.5f}, {rel(w)[1]/c:+.5f})  its={len(h)} |f|={h[-1][1]:.1e}', flush=True)

if len(sys.argv) > 6:
    import csv
    with open(sys.argv[6], 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(out_rows[0])); wr.writeheader(); wr.writerows(out_rows)
    print('wrote', sys.argv[6])
