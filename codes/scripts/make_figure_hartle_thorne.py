"""Hartle-Thorne check of the 2D solver for slowly spinning holes (Documentation/metrics_solver.md section 13).
Reads data/tables/hartle_thorne_slopes.csv and codes/metrics/kerr_220_reference.txt; writes figures/fig7_hartle_thorne.png.
Halo: static Einstein cluster, Hernquist-type, M = 10 M_BH, a0 = 100 M_BH, smooth cut at r = 3.3 M_BH, fluid closure;
chi is the local hole spin J/m_H^2.  e^{psi_H} = 0.91345 is the horizon redshift of the static halo."""
import csv

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
INK, INK2, MUTED, GRID, SURF = '#0b0b0b', '#52514e', '#8a8984', '#e4e3df', '#fcfcfb'
mpl.rcParams.update({
    'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF,
    'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
    'font.size': 10.5, 'axes.titlesize': 11.5, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
    'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'lines.linewidth': 2,
})
EPSI = 0.9134524358

with open('data/tables/hartle_thorne_slopes.csv') as fh:
    D = list(csv.DictReader(fh))
row = lambda case, sec, Nz: next(r for r in D if r['case'] == case and r['sector'] == sec and int(r['Nz']) == Nz)
cplx = lambda r, k: complex(float(r[k + '_re']), float(r[k + '_im']))
tab = np.loadtxt('codes/metrics/kerr_220_reference.txt')
tab = tab[tab[:, 0] <= 0.5]
kerr_slope = cplx(row('kerr_a0limit', 'both', 24), 'slope')
vac = row('vacuum', 'polar', 24)
hp, ha = row('halo', 'polar', 70), row('halo', 'axial', 70)
chi = np.linspace(0, 0.5, 50)

fig, (a, b, c) = plt.subplots(1, 3, figsize=(15, 4.4))
for ax, part, lab in ((a, np.real, r'Re $\omega\,M_{\rm BH}$'), (b, lambda z: -np.imag(z), r'$-$Im $\omega\,M_{\rm BH}$')):
    w_k = tab[:, 1] + 1j*tab[:, 2]
    ax.plot(tab[:, 0], part(w_k), 'o', color=BLUE, ms=7, label='Kerr, exact (Leaver)')
    ax.plot(chi, part(cplx(vac, 'w0') + chi*cplx(vac, 'slope')), color=BLUE, ls=(0, (4, 3)), lw=1.6,
            label='vacuum HT, 2D solver: $\\omega_0+\\chi\\,d\\omega/d\\chi$')
    ax.plot(tab[:, 0], part(EPSI*w_k), 's', color=ORANGE, ms=7, label='redshifted Kerr, $e^{\\psi_H}\\omega_{\\rm Kerr}$')
    ax.plot(chi, part(cplx(hp, 'w0') + chi*cplx(hp, 'slope')), color=ORANGE, ls=(0, (4, 3)), lw=1.6,
            label='halo HT, 2D solver (polar, fluid)')
    ax.set_xlabel(r'hole spin $\chi = J/m_H^2$'); ax.set_ylabel(lab); ax.set_xlim(-0.01, 0.52)
a.set_title('Real part: tangents at χ = 0')
b.set_title('Damping rate: tangents at χ = 0')
a.legend(loc='upper left', fontsize=8.5)

# (c) the slope on the halo relative to the redshifted Kerr slope, vs radial resolution
ref = EPSI*kerr_slope
for sec, col, mk in (('polar', ORANGE, 'o'), ('axial', BLUE, 's')):
    rs = sorted((r for r in D if r['case'] == 'halo' and r['sector'] == sec), key=lambda r: int(r['Nz']))
    Nz = np.array([int(r['Nz']) for r in rs]); dev = np.array([cplx(r, 'slope')/ref - 1 for r in rs])
    c.plot(Nz, 1e3*dev.real, marker=mk, color=col, ms=7, label=f'{sec}, real part')
    c.plot(Nz, 1e3*dev.imag, marker=mk, color=col, ms=7, ls=(0, (4, 3)), mfc=SURF, label=f'{sec}, imaginary part')
old = row('halo_finiteJ_superseded', 'axial', 60)
d_old = cplx(old, 'slope')/ref - 1
c.plot([60], [1e3*d_old.imag], marker='x', color=INK2, ms=9, ls='none', label='axial Im, finite J = ±0.01 (superseded)')
c.axhline(0, color=MUTED, lw=1)
c.text(41, 0.25, 'vacuum: HT = Kerr to 1e-8 (on this line)', color=MUTED, fontsize=8.5)
c.set_xlabel('radial resolution Nz  (Nchi = 6)'); c.set_ylabel(r'$(d\omega/d\chi)\,/\,(e^{\psi_H}\,d\omega_{\rm Kerr}/d\chi)-1$  ($\times10^{-3}$)')
c.set_ylim(-3, 6); c.set_title('Halo slope beyond the redshift')
c.legend(fontsize=8, loc='upper right')
fig.tight_layout()
fig.savefig('figures/fig7_hartle_thorne.png', dpi=160)
print('wrote figures/fig7_hartle_thorne.png')
