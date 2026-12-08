"""Halo QNM scan in compactness (and, to O(chi), in spin): Tier A of the halo spectrum (30 Sep 2026).

Static (chi = 0), exact 1D codes (DM_QNMs/scripts/axial_qnm_static.py, metrics/ht_axial/ht_axial_1d.py), for the
Cardoso/Pezzella profile m(r) = 1 + M_h (r - 2)^2/(a0 + r)^2 ("cardoso", matter down to the horizon) and a depleted one
with the same outer profile times (1 - 4/r)^8 and zero inside r = 4 ("depleted", empty at the light ring, like Fernandes').
For each (profile, C = M_h/a0):
  - omega_lm in M_BH units (asymptotic time), for l = 2 and 3 (axial; static axial = polar for the gravity-led branch
    only up to the fluid closure: the axial sector is closure independent);
  - the part beyond the horizon redshift, omega/(e^psiH omega_Schw) - 1;
  - (cardoso only) the O(chi) slope of the (2,2) mode, d(M_BH omega)/dchi = e^{3 psiH} dw/dJ (ht_axial_1d; validated
    against METRICS to 4e-7, metrics_solver.md Sec. 14), so M_BH omega(chi) = e^psiH w0 + chi e^{3 psiH} dw/dJ + O(chi^2).
usage: python halo_scan.py a0 "C ..." out.csv"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts'))
sys.path.insert(0, str(ROOT/'metrics'/'ht_axial'))
import axial_qnm_static as ax  # noqa: E402
import ht_axial_1d as h  # noqa: E402

a0 = float(sys.argv[1])
Cs = [float(t) for t in sys.argv[2].split()]
out = Path(sys.argv[3])
W = {2: 0.3736716844 - 0.0889623157j, 3: 0.5994432884 - 0.0927030479j}
w0s = {l: ax.qnm(ax.Background(0*ax.Rs, 0.0), l, 100, W[l], peel='exact') for l in (2, 3)}
Gc = (ax.Rs - 2)**2/(a0 + ax.Rs)**2
PROF = {'cardoso': (Gc, None), 'depleted': (Gc*(1 - 4/ax.Rs)**8, 4.0)}
rows = []
for name, (G, rc) in PROF.items():
    for C in Cs:
        Mh = C*a0
        bg = ax.Background(G, Mh, piecewise_zero_below=rc) if Mh else ax.Background(0*ax.Rs, 0.0)
        eH = np.exp(bg.psiH)
        row = dict(profile=name, a0=a0, C=C, Mh=Mh, ePsiH=eH, Mtot=bg.Mtot)
        for l in (2, 3):
            res = []
            for N in (100, 130):
                w = ax.qnm(bg, l, N, eH*w0s[l], peel='exact')
                res.append(w)
            w = res[-1]
            row[f'w{l}_re'], row[f'w{l}_im'] = (w*bg.MBH).real, (w*bg.MBH).imag          # M_BH units
            beyond = w/eH/w0s[l] - 1
            row[f'beyond{l}_re'], row[f'beyond{l}_im'] = beyond.real, beyond.imag
            row[f'dN{l}'] = abs(res[1] - res[0])
        if name == 'cardoso':
            hb = h.ax.Background(G, Mh) if Mh else h.ax.Background(0*h.ax.Rs, 0.0)
            P = h.Problem(hb, 120)
            wst = P.static_mode(eH*h.W0)
            s = P.slope(wst)[0]
            row['slope_re'], row['slope_im'] = (eH**3*s).real, (eH**3*s).imag              # d(M_BH w)/dchi
        rows.append(row)
        print(f"{name:9s} C={C:.3g}: M_BH w22 = {row['w2_re']:.8f}{row['w2_im']:+.8f}i  beyond-redshift "
              f"{row['beyond2_re']:+.3e}{row['beyond2_im']:+.3e}i  (dN {row['dN2']:.0e})"
              + (f"  dw/dchi = {row['slope_re']:.6f}{row['slope_im']:+.6f}i" if 'slope_re' in row else ''), flush=True)
keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[-1]).index(k) if k in rows[-1] else 99)
with open(out, 'w', newline='') as fh:
    wr = csv.DictWriter(fh, fieldnames=keys)
    wr.writeheader()
    wr.writerows(rows)
print('wrote', out)
