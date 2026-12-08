"""Validation of METRICS, the 2D solver used for arbitrary spin (Documentation/metrics_solver.md sections 3, 8, 12).
(a) Kerr (2,2,0) against Leaver, numerical operator (the code used for every halo run), over spin and resolution;
(b) the literature halo (Cardoso+ 2022 = Pezzella+ 2025), static: shift of the axial (2,2) mode per unit compactness,
    METRICS against our 1D solution of the same master equation and the published fits;
(c) |omega_METRICS / omega_1D - 1| for the same cases.
Reads data/tables/kerr_numeric_convergence.csv (or the scan log), literature_axial_metrics.csv; writes fig8."""
import csv
import re
import sys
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

# ---- Kerr data: CSV if the scan finished, else parse its log (path as argv[1])
kcsv = Path('data/tables/kerr_numeric_convergence.csv')
if kcsv.exists():
    K = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(open(kcsv))]
else:
    pat = re.compile(r'a=([\d.]+) \((\d+),(\d+)\): \|w - Leaver\| polar ([\d.e+-]+)\s+axial ([\d.e+-]+)')
    K = [dict(a=float(m[0]), Nz=int(m[1]), Nchi=int(m[2]), err_polar=float(m[3]), err_axial=float(m[4]))
         for m in pat.findall(Path(sys.argv[1]).read_text())]
L = [r for r in csv.DictReader(open('data/tables/literature_axial_metrics.csv'))]

fig, (a, b, c) = plt.subplots(1, 3, figsize=(15.5, 4.5))

# (a) Kerr
cols = {0.0: INK2, 0.3: BLUE, 0.5: AQUA, 0.7: GOLD, 0.8: ORANGE, 0.9: ROSE}
for s in sorted({r['a'] for r in K}):
    rs = sorted((r for r in K if r['a'] == s), key=lambda r: r['Nz'])
    Nz = [r['Nz'] for r in rs]
    a.semilogy(Nz, [r['err_polar'] for r in rs], 'o-', color=cols.get(s, MUTED), ms=5, lw=1.6, label=f'χ = {s:.1f}')
    a.semilogy(Nz, [r['err_axial'] for r in rs], 's', color=cols.get(s, MUTED), ms=4, mfc=SURF)
a.set_xlabel('radial resolution Nz  (Nchi = Nz/2 − 2)'); a.set_ylabel(r'$|\omega - \omega_{\rm Leaver}|\,M$')
a.set_title('Kerr, any spin: exponential convergence')
a.legend(fontsize=8.5, title='● polar-led  ○ axial-led', title_fontsize=8.5, loc='upper right')
a.set_ylim(1e-13, 1e-5)

# (b) literature halo, finest grid per case
fin = {}
for r in L:
    key = (float(r['M_over_MBH']), float(r['a0']))
    if key not in fin or int(r['Nz']) > int(fin[key]['Nz']):
        fin[key] = r
keys = sorted(fin, key=lambda k: (k[1], k[0]))
mcol = {0.01: AQUA, 0.1: BLUE, 1.0: INK2, 10.0: ORANGE}
for (Mh, a0) in keys:
    r = fin[(Mh, a0)]
    b.plot(a0, -float(r['dRe_per_C']), 'o', color=mcol[Mh], ms=8)
    b.plot(a0, -float(r['dIm_per_C']), 's', color=mcol[Mh], ms=8, mfc=SURF, mew=1.8)
    b.plot(a0, -float(r['dRe1d_per_C']), 'x', color=MUTED, ms=6)
    b.plot(a0, -float(r['dIm1d_per_C']), '+', color=MUTED, ms=7)
b.axhline(0.98, color=BLUE, ls=(0, (4, 3)), lw=1.2); b.axhline(1.04, color=ORANGE, ls=(0, (4, 3)), lw=1.2)
b.axhline(1.10, color=MUTED, ls=':', lw=1.4)
b.text(1.2e2, 0.983, 'Pezzella+ 2025 fit, Re', color=BLUE, fontsize=8.5, va='bottom')
b.text(1.2e2, 1.043, 'Pezzella+ 2025 fit, Im', color=ORANGE, fontsize=8.5, va='bottom')
b.text(1.2e2, 1.103, 'Cardoso+ 2022 Eq. (20)', color=MUTED, fontsize=8.5, va='bottom')
for Mh, col in mcol.items():
    b.plot([], [], 'o', color=col, ms=7, label=f'METRICS, M = {Mh:g} M$_{{\\rm BH}}$')
b.plot([], [], 'o', color=INK2, ms=7, label='● Re   ○ Im'); b.plot([], [], 'x', color=MUTED, label='1D (× Re, + Im)')
b.set_xscale('log'); b.set_ylim(0.93, 1.13)
b.set_xlabel(r'halo scale $a_0/M_{\rm BH}$'); b.set_ylabel(r'$|\omega/\omega_{\rm Schw}-1|\;/\;(M/a_0)$')
b.set_title('Static literature halo: shift → redshift')
b.legend(fontsize=7.8, loc='lower right', ncol=2)

# (c) METRICS vs 1D
for (Mh, a0) in keys:
    r = fin[(Mh, a0)]
    d = abs(complex(float(r['w_re']), float(r['w_im']))/complex(float(r['w1d_re']), float(r['w1d_im'])) - 1)
    c.loglog(a0, d, 'o', color=mcol[Mh], ms=8)
c.axvspan(5e3, 2e6, color=GRID, alpha=0.5, lw=0)
c.text(6e3, 3e-5, '1D code at its\naccuracy floor here\n(METRICS converged\nto < 1e-9)', color=INK2, fontsize=8.5, va='top')
c.set_xlim(60, 2e6); c.set_ylim(1e-10, 1e-4)
c.set_xlabel(r'$a_0/M_{\rm BH}$'); c.set_ylabel(r'$|\omega_{\rm METRICS}/\omega_{\rm 1D}-1|$')
c.set_title('METRICS vs independent 1D code')
fig.tight_layout()
fig.savefig('figures/fig8_metrics_validation.png', dpi=160)
print('wrote figures/fig8_metrics_validation.png', '(Kerr from log)' if not kcsv.exists() else '')
