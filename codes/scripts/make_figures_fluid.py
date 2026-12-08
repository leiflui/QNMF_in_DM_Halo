"""Figures for the consistent-closure results (Documentation/metrics_solver.md sections 10 and 12).
Reads data/tables/literature_axial.csv and depletion_scan.csv; writes figures/fig4_literature.png, fig5_isospectrality.png."""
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


def read(path):
    with open(path) as fh:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(fh)]


# ---- Figure 4: static axial shift per unit compactness vs a0, against Pezzella 2025 and Cardoso 2022
rows = [r for r in read('data/tables/literature_axial.csv') if r['M_over_MBH'] == 1.0]
a0 = np.array([r['a0'] for r in rows])
fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.3))
a.plot(a0, [-r['dRe_per_C'] for r in rows], 'o-', color=BLUE, ms=7, label='this work, real part')
a.plot(a0, [-r['dIm_per_C'] for r in rows], 's-', color=ORANGE, ms=7, label='this work, imaginary part')
a.axhline(0.98, color=BLUE, ls=(0, (4, 3)), lw=1.2); a.axhline(1.04, color=ORANGE, ls=(0, (4, 3)), lw=1.2)
a.axhline(1.10, color=MUTED, ls=':', lw=1.4)
a.text(1.3e2, 0.983, 'Pezzella+ 2025 fit, Re (0.98)', color=BLUE, fontsize=9, va='bottom')
a.text(1.3e2, 1.043, 'Pezzella+ 2025 fit, Im (1.04)', color=ORANGE, fontsize=9, va='bottom')
a.text(1.3e2, 1.103, 'Cardoso+ 2022, Eq. (20) (1.1)', color=MUTED, fontsize=9, va='bottom')
a.set_xscale('log'); a.set_ylim(0.93, 1.13)
a.set_xlabel(r'halo scale $a_0/M_{\rm BH}$  ($M = M_{\rm BH}$)')
a.set_ylabel(r'$|\omega/\omega_{\rm Schw}-1|\;/\;(M/a_0)$')
a.set_title('Axial l = 2 shift is the redshift, coefficient → 1')
a.legend(loc='lower right', fontsize=9)
b.plot(a0[:2], [abs(r['nonred_Re_per_C'])*r['a0']/1e2 for r in rows[:2]], 'o-', color=BLUE, ms=7, label='Re, × a₀/100')
b.plot(a0[:2], [abs(r['nonred_Im_per_C'])*r['a0']/1e2 for r in rows[:2]], 's-', color=ORANGE, ms=7, label='Im, × a₀/100')
b.set_xscale('log'); b.set_ylim(0, 0.025)
b.set_xlabel(r'$a_0/M_{\rm BH}$'); b.set_ylabel('non-redshift part / (M/a₀), rescaled by a₀/100')
b.set_title('What is left scales as M M_BH / a₀²')
b.legend(fontsize=9)
fig.tight_layout(); fig.savefig('figures/fig4_literature.png', dpi=160); plt.close(fig)

# ---- Figure 5: depletion scan, non-redshift shift and isospectrality breaking vs Rc
d = read('data/tables/depletion_scan.csv')
Rc = np.array([r['Rc'] for r in d])
fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.3))
for key, col, mk, lab in (('axial', BLUE, 'o', 'axial'), ('polar_pe', ORANGE, 's', 'polar (fluid, cs² = p/ε)')):
    a.plot(Rc, [1e5*abs(complex(r[key + '_re'], r[key + '_im'])) for r in d], marker=mk, color=col, ms=7, label=lab)
a.axvline(3.0, color=MUTED, lw=1, ls=':'); a.text(3.02, 0.3, 'light ring', color=MUTED, fontsize=9, rotation=90, va='bottom')
a.set_xlabel(r'depletion radius $R_c/M_{\rm BH}$'); a.set_ylabel(r'$|\omega/\omega_{\rm red}-1|$  ($\times10^{-5}$)')
a.set_ylim(0, 16); a.set_title('Imprint beyond the redshift, C = 0.1')
a.legend(fontsize=9)
for key, col, lab in (('polar_c0', AQUA, 'cs² = 0'), ('polar_pe', ORANGE, 'cs² = p/ε'), ('polar_c3', BLUE, 'cs² = 1/3')):
    b.plot(Rc, [1e5*abs(complex(r[key + '_re'] - r['axial_re'], r[key + '_im'] - r['axial_im'])) for r in d],
           marker='o', color=col, ms=6, label=lab)
b.set_xlabel(r'$R_c/M_{\rm BH}$'); b.set_ylabel(r'$|\omega_{\rm polar}-\omega_{\rm axial}|/\omega_{\rm red}$  ($\times10^{-5}$)')
b.set_ylim(0, 20); b.set_title('Isospectrality breaking, and its closure spread')
b.legend(title='polar closure', fontsize=9)
fig.tight_layout(); fig.savefig('figures/fig5_isospectrality.png', dpi=160); plt.close(fig)
print('wrote figures/fig4_literature.png, figures/fig5_isospectrality.png')
