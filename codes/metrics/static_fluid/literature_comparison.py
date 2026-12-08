"""Sanity check against the literature: axial l = 2 (and 3) fundamental QNM of the static Hernquist-type Einstein-cluster
black hole (Cardoso et al. 2022, Eq. 6-10 = Pezzella et al. 2025, (alpha, beta, gamma) = (1, 4, 1)), with the consistent
axial closure (= their master equation, V = f[l(l+1)/r^2 - 6m/r^3 + m'/r^2]).
Compared: Cardoso 2022 Eq. (20)  w/w(0,0) ~ 1 - 1.1 M/a0 (Re and Im separately, <~3%, for M << M_BH, a0 >> M_BH);
          Pezzella 2025 Fig. 4  |w/w(0,0) - 1| ~ 0.98 M/a0 (Re), 1.04 M/a0 (Im), M/a0 = 1e-6 .. 1e-2.
Units M_BH = 1 (local horizon mass; w(0,0) = Schwarzschild M = M_BH).  Output per case: (Re w/Re w0 - 1)/(M/a0) and
(Im w/Im w0 - 1)/(M/a0), and the same after removing the redshift e^{psi_H} (the non-redshift part)."""
import sys
from pathlib import Path

import numpy as np
import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'scripts'))
import axial_qnm_static as ax  # noqa: E402

w0 = {2: 0.373671684418 - 0.088962315689j, 3: 0.599443288437 - 0.092703049926j}
cases = [(1.0, 1e2), (1.0, 1e3), (1.0, 1e4), (1.0, 1e5), (1.0, 1e6), (0.1, 1e2), (0.1, 1e3), (0.01, 1e2), (10.0, 1e3), (10.0, 1e4)]
print(f'{"M/M_BH":>7} {"a0/M_BH":>8} {"M/a0":>8} {"l":>2} | {"dRe/(M/a0)":>11} {"dIm/(M/a0)":>11} | '
      f'{"after redshift: dRe/(M/a0)":>27} {"dIm/(M/a0)":>11} | N-change', flush=True)
for Mh, a0 in cases:
    G = (ax.Rs - 2)**2/(a0 + ax.Rs)**2
    bg = ax.Background(G, Mh)
    c = Mh/a0
    for l in (2, 3):
        guess = np.exp(bg.psiH)*w0[l]
        wa, wb = ax.qnm(bg, l, 80, guess, peel='exact'), ax.qnm(bg, l, 120, guess, peel='exact')
        dR, dI = wb.real/w0[l].real - 1, wb.imag/w0[l].imag - 1
        wr = wb/np.exp(bg.psiH)
        eR, eI = wr.real/w0[l].real - 1, wr.imag/w0[l].imag - 1
        print(f'{Mh:7.2f} {a0:8.0e} {c:8.1e} {l:2d} | {dR/c:+11.5f} {dI/c:+11.5f} | {eR/c:+27.5f} {eI/c:+11.5f} | {abs(wa - wb):.1e}',
              flush=True)
