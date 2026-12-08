"""Cardoso/Pezzella's halo extended to slow rotation (Hartle-Thorne, O(chi)): METRICS against the semi-analytic benchmark
(Documentation/metrics_solver.md section 14).  Axial-led (2,2) mode, m(r) = M_BH + M (r - 2 M_BH)^2/(a0 + r)^2.
(a) d(M_BH omega)/d chi against compactness M/a0: benchmark (lines), METRICS (markers), pure redshift e^{4 psi_H} K (dashed);
(b) the halo's O(chi) effect beyond the redshift, delta = slope/(e^{psi_H} K) - 1 (unit independent);
(c) |slope_METRICS / slope_benchmark - 1| against the radial resolution.
Reads data/tables/ht_cardoso_scan_a{20,100}.csv (metrics/ht_axial/ht_cardoso_scan.py) and
data/tables/ht_cardoso_metrics*.csv (metrics/ht_cardoso_metrics.py); writes figures/fig10_ht_cardoso.png."""
import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, AQUA, VIOLET, GOLD, ROSE = '#2a78d6', '#eb6834', '#1baf7a', '#7b5cd6', '#c99a06', '#d6457a'
INK, INK2, MUTED, GRID, SURF = '#0b0b0b', '#52514e', '#8a8984', '#e4e3df', '#fcfcfb'
mpl.rcParams.update({
    'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF,
    'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
    'font.size': 10.5, 'axes.titlesize': 11.5, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
    'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'lines.linewidth': 2,
})
K = 0.12576616 + 0.00199587j                     # Kerr d(M omega)/d chi, (2,2,0)
D = Path('data/tables')
num = lambda r: {k: float(v) for k, v in r.items()}
scan = {a0: sorted((num(r) for r in csv.DictReader(open(D/f'ht_cardoso_scan_a{a0}.csv'))), key=lambda r: r['C'])
        for a0 in (20, 100)}
# benchmark = the N = 100 slope: at N = 120 the 1D solve is round-off limited (it scatters by ~3e-8 between runs with
# different BLAS threading; N = 100 is reproducible to 1e-9 and matches METRICS to 5e-9 on the a0 = 20 halos)
for rs in scan.values():
    for r in rs:
        r['s_re'], r['s_im'] = r['s100_re'], r['s100_im']
        d = complex(r['s_re'], r['s_im'])/(r['ePsiH']*K) - 1
        r['delta_re'], r['delta_im'] = d.real, d.imag
Mt = [num(r) for f in sorted(D.glob('ht_cardoso_metrics*.csv')) for r in csv.DictReader(open(f))]
col = {20: ORANGE, 100: BLUE}


def bench(M, a0):
    r = next(r for r in scan[a0] if r['M'] == M)
    return complex(r['s_re'], r['s_im']), r['ePsiH']


fig, (a, b, c) = plt.subplots(1, 3, figsize=(15.5, 4.6))

# (a) slope in M_BH units: d(M_BH w)/d chi = e^{3 psi_H} dw/dJ (m_H units)
for a0, rs in scan.items():
    rs = [r for r in rs if r['M'] > 0]
    C = np.array([r['C'] for r in rs])
    e = np.array([r['ePsiH'] for r in rs])
    s = np.array([complex(r['s_re'], r['s_im']) for r in rs])
    a.semilogx(C, (e**3*s).real, '-', color=col[a0], lw=2, label=f'HT–Cardoso, 1D  (a₀ = {a0} M_BH)')
    a.semilogx(C, (e**4*K).real, '--', color=INK, lw=1.0, zorder=5, dashes=(3, 3))
fin = {}
for r in Mt:
    key = (r['M'], r['a0'])
    if key not in fin or r['Nz'] > fin[key]['Nz']:
        fin[key] = r
for (M, a0), r in sorted(fin.items()):
    a.semilogx(M/a0, r['ePsiH']**3*r['s_re'], 'o', color=col[int(a0)], ms=8, mec=SURF, mew=1.5)
a.axhline(K.real, color=MUTED, lw=1, ls=':')
a.text(1.2e-3, K.real + 3e-4, 'Kerr', color=MUTED, fontsize=9, va='bottom')
a.plot([], [], 'o', color=INK2, ms=7, label='METRICS (finest grid)')
a.plot([], [], '--', color=INK, lw=1.0, dashes=(3, 3), label=r'pure redshift  $e^{4\psi_H}K$  (difference: panel b)')
a.set_xlabel('compactness  M / a₀'); a.set_ylabel(r'Re $\,d(M_{\rm BH}\omega)/d\chi$')
a.set_title('O(χ) splitting of the (2,2) mode')
a.legend(fontsize=8.5, loc='lower left')

# (b) delta beyond redshift
for a0, rs in scan.items():
    rs = [r for r in rs if r['M'] > 0]
    C = np.array([r['C'] for r in rs])
    a_ = b.semilogx(C, [r['delta_re'] for r in rs], '-', color=col[a0], lw=2)
    b.semilogx(C, [r['delta_im'] for r in rs], '--', color=col[a0], lw=2)
for (M, a0), r in sorted(fin.items()):
    d = complex(r['s_re'], r['s_im'])/(r['ePsiH']*K) - 1
    b.semilogx(M/a0, d.real, 'o', color=col[int(a0)], ms=8, mec=SURF, mew=1.5)
    b.semilogx(M/a0, d.imag, 'o', color=col[int(a0)], ms=8, mfc=SURF, mew=1.8)
b.axhline(0, color=MUTED, lw=1)
for a0 in (20, 100):
    b.plot([], [], 's', color=col[a0], ms=7, label=f'a₀ = {a0} M_BH')
b.plot([], [], '-', color=INK2, label='Re  (1D: solid, METRICS: ●)')
b.plot([], [], '--', color=INK2, label='Im  (1D: dashed, METRICS: ○)')
b.set_xlabel('compactness  M / a₀')
b.set_ylabel(r'$\delta = \frac{d\omega/dJ}{e^{\psi_H} K} - 1$')
b.set_title('The halo beyond the redshift')
b.legend(fontsize=8.5, loc='lower left')

# (c) convergence
marks = ['o', 's', 'D', '^', 'v', 'P']
for i, (M, a0) in enumerate(sorted({(r['M'], r['a0']) for r in Mt}, key=lambda k: (k[1], k[0]))):
    rs = sorted((r for r in Mt if (r['M'], r['a0']) == (M, a0) and r['Nchi'] == 6), key=lambda r: r['Nz'])
    sb, _ = bench(M, int(a0))
    err = [abs(complex(r['s_re'], r['s_im'])/sb - 1) for r in rs]
    c.semilogy([r['Nz'] for r in rs], err, marks[i % len(marks)] + '-', color=col[int(a0)], ms=6, lw=1.5,
               mfc=col[int(a0)] if a0 == 100 else SURF, label=f'M = {M:g} M_BH, a₀ = {a0:g} M_BH')
c.set_xlabel('radial resolution Nz  (Nχ = 6)')
c.set_ylabel(r'$|s_{\rm METRICS}/s_{\rm 1D} - 1|$')
c.set_title('METRICS converges onto the benchmark')
c.legend(fontsize=8.5, loc='upper right')

fig.tight_layout()
fig.savefig('figures/fig10_ht_cardoso.png', dpi=170)
print('wrote figures/fig10_ht_cardoso.png')
