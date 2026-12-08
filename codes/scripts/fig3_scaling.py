"""Fig. 3 of the halo PRL: the light-halo limit at true size (28 Oct 2026).
Left/top: |omega/omega^Kerr - 1|, both dimensional, omega^Kerr the mode of a Kerr hole with the same M_BH and J
(labels changed 19 Nov 2026 so both panels are ratios of dimensional frequencies), against C = M_halo/a0.  Right/bottom: |omega/omega_ref - 1| (beyond the
redshifted local Kerr mode) against delta_LR, the halo's density at the light ring over the hole's mean density there.
chi_BH = 0.4 and 0.8 (the two ends of cmo.balance), axial-led solid, polar-led dotted; slopes fitted over
M_halo/M_BH <= 1 in the legend; grey dashed: linear guides.
Data: data/tables/ladder_metrics.csv (small_mhalo_figure.py; weighted METRICS, w_E = 0.01, N_z = 48).
Writes figures/fig3_scaling_wide.{pdf,png} (two panels side by side, two-column width) and
figures/fig3_scaling_column.{pdf,png} (stacked, one column).   usage: python codes/scripts/fig3_scaling.py"""
import csv
from pathlib import Path

import cmocean
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
INK2, MUTED = '#52514e', '#8a8984'
plt.rcParams.update({'mathtext.fontset': 'cm', 'mathtext.rm': 'serif', 'font.family': 'serif', 'font.size': 8,
                     'axes.edgecolor': INK2, 'axes.linewidth': 0.7, 'xtick.color': INK2, 'ytick.color': INK2,
                     'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.major.size': 3, 'ytick.major.size': 3,
                     'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5, 'legend.frameon': False, 'savefig.dpi': 300})
COL = {'ladder_undep_chi0.40': cmocean.cm.balance(0.86), 'ladder_undep_chi0.80': cmocean.cm.balance(0.14)}
CHI = {'ladder_undep_chi0.40': 0.4, 'ladder_undep_chi0.80': 0.8}
LS = {'axial': '-', 'polar': (0, (1.2, 1.2))}
FIT_MAX = 1.0


def load():
    with open(REPO/'data'/'tables'/'ladder_metrics.csv') as fh:
        return list(csv.DictReader(fh))


def panel(ax, R, key, xkey, xlabel, ylabel, guide):
    lo, hi, ytop = np.inf, -np.inf, -np.inf
    for lad in COL:
        for sector in ('axial', 'polar'):
            rr = sorted((r for r in R if r['ladder'] == lad and r['sector'] == sector), key=lambda r: float(r[xkey]))
            x = np.array([float(r[xkey]) for r in rr])
            y = np.abs([complex(float(r[f'{key}_re']), float(r[f'{key}_im'])) for r in rr])
            fit = np.array([float(r['M_halo']) for r in rr]) <= FIT_MAX
            slope = np.polyfit(np.log10(x[fit]), np.log10(y[fit]), 1)[0]
            ax.loglog(x, y, ls=LS[sector], color=COL[lad], lw=1.2, marker='o', ms=2.6,
                      label=fr'$\chi_{{\rm BH}} = {CHI[lad]}$, {sector} ({slope:.2f})')
            lo, hi = min(lo, x.min()), max(hi, x.max())
            ytop = max(ytop, y[0]/x[0])
    xs = np.array([lo, hi])
    ax.loglog(xs, 4*ytop*xs, color=MUTED, lw=0.9, ls=(0, (5, 3)))
    xm = np.sqrt(lo*hi)/30
    ax.text(xm, 4*ytop*xm*1.6, guide, color=MUTED, fontsize=8, rotation=35, rotation_mode='anchor', ha='center')
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=6.6, loc='lower right', handlelength=2.2, title='spin, sector (slope)', title_fontsize=6.6)


def draw(axs):
    R = load()
    panel(axs[0], R, 'tot', 'C', r'$\mathcal{C} = M_{\rm halo}/a_0$',
          r'$|\omega_{220}/\omega^{\rm Kerr}_{220} - 1|$', r'$\propto\mathcal{C}$')
    panel(axs[1], R, 'rem', 'delta_LR', r'$\delta_{\rm LR}$', r'$|\omega_{220}/\omega_{\rm ref} - 1|$',
          r'$\propto\delta_{\rm LR}$')
    for ax, l in zip(axs, 'ab'):
        ax.text(0.03, 0.96, f'({l})', transform=ax.transAxes, fontsize=9, fontweight='bold', va='top')


if __name__ == '__main__':
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7))
    draw(axs)
    fig.tight_layout(w_pad=2.5)
    for ext in ('pdf', 'png'):
        fig.savefig(REPO/'figures'/f'fig3_scaling_wide.{ext}')
    fig, axs = plt.subplots(2, 1, figsize=(3.4, 5.2))
    draw(axs)
    fig.tight_layout(h_pad=1.2)
    for ext in ('pdf', 'png'):
        fig.savefig(REPO/'figures'/f'fig3_scaling_column.{ext}')
    print('wrote figures/fig3_scaling_{wide,column}.{pdf,png}')
