"""Hartle-Thorne extension of Cardoso et al. 2022 / Pezzella et al. 2025: METRICS against the semi-analytic benchmark.

Same halo on both sides: m(r) = 1 + M (r - 2)^2/(a0 + r)^2 (m_H = 1), frame dragging W = 6 J int e^psi r^-4 (ZAMO
halo), axial-led (2,2).
  benchmark: ht_axial/ht_axial_1d.py, the O(J) master equation (Cardoso's equation at J = 0; Pani et al. 2013 in vacuum).
  METRICS:   static_background.hartle_thorne (lapse form) + numeric_operator, fluid closure masked where the density
             < 1e-6 of its peak, exact-tortoise factor; slope by first-order perturbation theory about the static mode
             from symmetric differences at dJ = 2e-6 and 1e-6, Richardson-extrapolated (the lapse-form metric is exact
             only to O(J), and its O(J^2) error is singular like J^2/(r - 2): a plain difference at dJ = 1e-6 is off by
             ~3e-6 at Nz = 64, scaling as dJ^2; metrics_solver.md sections 13-14).
usage: python ht_cardoso_metrics.py "M,a0 ..." "Nz ..." Nchi [out.csv]   (appends rows if out.csv exists)"""
import csv
import sys
from pathlib import Path

import numpy as np
import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parent/'ht_axial'))
from metrics_solver import Grid, newton, prolong  # noqa: E402
from static_background import hartle_thorne, R  # noqa: E402
import numerical_background as nb  # noqa: E402
import numeric_operator as no  # noqa: E402
import ht_axial_1d as h1d  # noqa: E402


def density_mask(Mh, a0, eta):
    """True where rho = Mh G'(r)/(4 pi r^2) > eta * max(rho) (as literature_metrics.py)."""
    Gp = sp.lambdify(R, sp.diff((R - 2)**2/(a0 + R)**2, R), 'numpy')
    rho = lambda r: Mh*Gp(np.asarray(r, dtype=float))/(4*np.pi*np.asarray(r, dtype=float)**2)
    peak = rho(np.geomspace(2.0001, 1e7, 20000)).max()
    return lambda r, chi: rho(np.array([float(v) for v in np.ravel(r)])).reshape(np.shape(r)) > eta*peak


def at(Ds, w):
    return sum(w**p*Dp for p, Dp in enumerate(Ds))


if __name__ == '__main__':
    cases = [tuple(float(v) for v in c.split(',')) for c in sys.argv[1].split()]
    Nzs = [int(t) for t in sys.argv[2].split()]
    Nchi = int(sys.argv[3])
    W0 = 0.373671684418 - 0.088962315689j
    out = Path(sys.argv[4]) if len(sys.argv) > 4 else None


    for M, a0 in cases:
        # benchmark
        bg1 = h1d.ax.Background((h1d.ax.Rs - 2)**2/(a0 + h1d.ax.Rs)**2, M)
        bench = {}
        for N in (100, 120):
            P = h1d.Problem(bg1, N)
            w1 = P.static_mode(np.exp(bg1.psiH)*W0)
            bench[N] = (w1, P.slope(w1)[0])
        wb, sb = bench[120]
        print(f'M={M:g} a0={a0:g}:  benchmark (1D, N=100/120): w0 = {wb:.10f}  dw/dJ = '
              + '  '.join(f'{bench[N][1]:.9f}' for N in (100, 120)), flush=True)
        # METRICS
        G = (R - 2)**2/(a0 + R)**2
        fl = nb.matter_from_metric('ratio', mask=density_mask(M, a0, 1e-6))
        dJ = 1e-6
        b0 = hartle_thorne(G, M, 0.0, fluid=fl)
        bJ = {J: hartle_thorne(G, M, J, fluid=fl) for J in (dJ, -dJ, 2*dJ, -2*dJ)}
        for b in (b0, *bJ.values()):
            b.peel = b.peel_exact
        w, v, gp = np.exp(bg1.psiH)*W0, None, None
        for Nz in Nzs:
            g = Grid(Nz, Nchi, 2, 'odd', nfun=9)
            D0 = no.operator(b0, g, fluid=True)
            w, v, hh = newton(*D0, g, w, lead=5, wtol=1e-12, maxit=40, v0=None if v is None else prolong(v, gp, g))
            gp = g
            fix = g.index[(5, 0, 2)]
            free = np.array([i for i in range(len(v)) if i != fix])
            Dw = at(D0, w)
            dDw = sum(p*w**(p - 1)*Dp for p, Dp in enumerate(D0) if p)
            Jg = np.hstack([Dw[:, free], (dDw @ v)[:, None]])
            Dd = {e: (at(no.operator(bJ[e], g, fluid=True), w) - at(no.operator(bJ[-e], g, fluid=True), w))/(2*e)
                  for e in (dJ, 2*dJ)}
            s1 = np.linalg.lstsq(Jg, -(Dd[dJ] @ v), rcond=None)[0][-1]
            s = np.linalg.lstsq(Jg, -(((4*Dd[dJ] - Dd[2*dJ])/3) @ v), rcond=None)[0][-1]
            if out:
                row = dict(M=M, a0=a0, Nz=Nz, Nchi=Nchi, ePsiH=np.exp(bg1.psiH), w_re=w.real, w_im=w.imag, s_re=s.real,
                           s_im=s.imag, s_plain_re=s1.real, s_plain_im=s1.imag, w1d_re=wb.real, w1d_im=wb.imag, s1d_re=sb.real, s1d_im=sb.imag, resid=hh[-1][1])
                new = not out.exists()
                with open(out, 'a', newline='') as fh:
                    wr = csv.DictWriter(fh, fieldnames=list(row))
                    if new:
                        wr.writeheader()
                    wr.writerow(row)
            print(f'   METRICS (Nz,Nchi)=({Nz},{Nchi}): w0 = {w:.10f} (|f|={hh[-1][1]:.1e})  dw/dJ = {s:.10f}   '
                  f'vs benchmark: w0 {w/wb - 1:+.2e}, slope {s/sb - 1:+.2e} (plain dJ=1e-6: {s1/sb - 1:+.2e})', flush=True)
