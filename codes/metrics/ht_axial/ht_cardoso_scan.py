"""Semi-analytic O(chi) benchmark across the Cardoso/Pezzella halo family: m(r) = 1 + M (r - 2)^2/(a0 + r)^2 (m_H = 1).
For each (M, a0) prints the static mode w0 and the slope dw/dJ (m_H units, ht_axial_1d.Problem at N = 120; N = 100 as the error estimate), e^psiH,
and the halo effect beyond the redshift, delta = slope/(e^psiH K) - 1 (K = Kerr slope, M = 1), unit-independent.
In M_BH units (M_BH = e^psiH, chi = J/M_BH^2):  M_BH w = e^psiH w0,  d(M_BH w)/dchi = e^{3 psiH} dw/dJ.
usage: python ht_cardoso_scan.py a0 "M ..." [out.csv]"""
import csv
import sys

import numpy as np

import ht_axial_1d as h

a0 = float(sys.argv[1])
Ms = [float(t) for t in sys.argv[2].split()]
rows = []
for M in Ms:
    bg = h.ax.Background((h.ax.Rs - 2)**2/(a0 + h.ax.Rs)**2, M)
    res = {}
    for N in (100, 120):
        P = h.Problem(bg, N)
        w0 = P.static_mode(np.exp(bg.psiH)*h.W0)
        res[N] = (w0, P.slope(w0)[0])
    (w0, s), (_, s80) = res[120], res[100]
    eH = np.exp(bg.psiH)
    d = s/(eH*h.KERR_SLOPE) - 1
    rows.append(dict(M=M, a0=a0, C=M/a0, ePsiH=eH, w0_re=w0.real, w0_im=w0.imag, s_re=s.real, s_im=s.imag,
                     s100_re=s80.real, s100_im=s80.imag, delta_re=d.real, delta_im=d.imag))
    print(f'M={M:g} a0={a0:g} M/a0={M/a0:.2e}: e^psiH={eH:.10f}  w0={w0:.10f}  dw/dJ={s:.9f} (N=100: {s80:.9f})  '
          f'delta={d:+.4e}  delta/(M/a0)={d/(M/a0) if M else 0:+.4f}', flush=True)
if len(sys.argv) > 3:
    with open(sys.argv[3], 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print('wrote', sys.argv[3])
