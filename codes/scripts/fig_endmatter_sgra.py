"""End Matter figure of the halo PRL: a plunge into Sgr A* (30 Oct 2026).
Injection-recovery (codes/pe/ringdown_pe.py, cases SGRA_{BH10,IMBH}_{kerr,halo}) of the ringdown of Sgr A* (4.30e6 M_sun,
spin 0.6, nothing at the light ring) excited by the plunge of a 10 M_sun black hole (rho = 2.4e4, orange) and of a
1e3 M_sun one (rho = 2.4e6, blue), seen by LISA.
(a, b) Mass and spin from the Kerr fits, peak-normalised; the 1e3 M_sun posterior is 100 times narrower and drawn 100
       times wider.
(c)    Light-ring matter eps = M_halo M_BH / a0^2 from the fits with the halo, with the 95% limits (dashed) and, shaded, the
       range a spike consistent with the mass inside the orbit of S2 would reach if the light ring were filled.
(d)    1 - Lambda ~ 2 C from the ringdown mass and a dynamical mass known to 0.3% (codes/pe/combine_em.py), the same for
       both plunges; Lambda > 1 is unphysical.
Writes figures/fig_endmatter_sgra.{pdf,png}.   usage: python codes/scripts/fig_endmatter_sgra.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DATA = REPO/'data'/'pe'
BLUE, ORANGE, GOLD, INK, INK2, MUTED = '#2a78d6', '#eb6834', '#c99a06', '#0b0b0b', '#52514e', '#8a8984'
plt.rcParams.update({'mathtext.fontset': 'cm', 'mathtext.rm': 'serif', 'font.family': 'serif', 'font.size': 8,
                     'axes.edgecolor': INK2, 'axes.linewidth': 0.7, 'xtick.color': INK2, 'ytick.color': INK2,
                     'xtick.direction': 'in', 'ytick.direction': 'in', 'legend.frameon': False, 'savefig.dpi': 300})
COL = {'BH10': ORANGE, 'IMBH': BLUE}
LAB = {'BH10': r'$10\,M_\odot$, $\rho = 2.4\times10^4$', 'IMBH': r'$10^3\,M_\odot$, $\rho = 2.4\times10^6$ ($\times100$)'}
rng = np.random.default_rng(1)

fig, axs = plt.subplots(1, 4, figsize=(7.0, 2.15))
comb = json.loads((DATA/'combine_em.json').read_text())['B_sgra_plunge']
for src in ('BH10', 'IMBH'):
    k = np.load(DATA/f'SGRA_{src}_kerr_posterior.npz')
    h = np.load(DATA/f'SGRA_{src}_halo_posterior.npz')
    sh = json.loads((DATA/f'SGRA_{src}_halo_summary.json').read_text())
    scale = 1.0 if src == 'BH10' else 100.0
    for ax, x in ((axs[0], k['M_over_MBH'] - 1), (axs[1], k['chi'] - 0.6)):
        hh, ee = np.histogram(x*scale/1e-4, bins=50)
        cc = 0.5*(ee[1:] + ee[:-1])
        ax.fill_between(cc, hh/hh.max(), step='mid', color=COL[src], alpha=0.3, lw=0)
        ax.step(cc, hh/hh.max(), where='mid', color=COL[src], lw=1.0, label=LAB[src])
    le = np.log10(np.clip(h['eps'], 1e-12, None))
    b = np.linspace(-9, -2.2, 60)
    axs[2].hist(le, bins=b, density=True, histtype='stepfilled', color=COL[src], alpha=0.3)
    axs[2].hist(le, bins=b, density=True, histtype='step', color=COL[src], lw=1.0)
    axs[2].axvline(np.log10(sh['eps_upper_95']), color=COL[src], lw=0.9, ls=(0, (3, 2)))
    if src == 'BH10':
        mrd = rng.choice(k['M_over_MBH'], 400_000)
        lam = (1 + comb['SGRA_BH10']['M_dyn_rel_error']*rng.standard_normal(400_000))/mrd
        axs[3].hist((1 - lam)*1e3, bins=np.linspace(-12, 12, 100), density=True, histtype='step', color=INK, lw=1.1)
for ax, lab in ((axs[0], r'$M/M_{\rm Sgr\,A^*} - 1$ $[10^{-4}]$'), (axs[1], r'$\chi - 0.6$ $[10^{-4}]$')):
    ax.set_xlabel(lab); ax.set_yticks([]); ax.set_xlim(-3.5, 3.5); ax.set_ylim(0, 1.45)
axs[0].legend(loc='upper left', fontsize=5.8, handlelength=1.3)
axs[2].axvspan(-9, -6, color=GOLD, alpha=0.15, lw=0)
axs[2].text(-7.5, 0.95, 'spike at the\nS2 mass limit', fontsize=6, ha='center', va='top',
            transform=axs[2].get_xaxis_transform(), color=INK2)
axs[2].set_xlabel(r'$\log_{10}\epsilon$'); axs[2].set_yticks([])
axs[3].axvspan(-12, 0, color=MUTED, alpha=0.18, lw=0)
axs[3].text(-6, 0.93, r'$\Lambda > 1$', fontsize=6.5, ha='center', va='top', transform=axs[3].get_xaxis_transform(),
            color=INK2)
ul = comb['SGRA_BH10']['one_minus_Lambda_95']*1e3
axs[3].axvline(ul, color=INK, lw=0.9, ls=(0, (3, 2)))
axs[3].text(ul + 0.4, 0.93, '95%', fontsize=6.5, va='top', transform=axs[3].get_xaxis_transform())
axs[3].set_xlabel(r'$1 - \Lambda \approx 2\,\mathcal{C}$ $[10^{-3}]$'); axs[3].set_yticks([])
for ax, l in zip(axs, 'abcd'):
    ax.text(0.0, 1.03, f'({l})', transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom')
fig.tight_layout(w_pad=0.8)
for ext in ('pdf', 'png'):
    fig.savefig(REPO/'figures'/f'fig_endmatter_sgra.{ext}')
print('wrote figures/fig_endmatter_sgra.{pdf,png}')
