"""SM figure: the light-ring density and the coefficient k against spin (24 Nov 2026, for Adrian's request to plot the
k values instead of listing them).
(a) delta_LR/eps, a property of the background, and the remainder per unit eps, |omega/omega_ref - 1|/eps, in both
    sectors, along the a0 ~ 100 M_BH spin sweep at C = 0.01 (delta_LR/eps at C = 0.1 is up to 7% higher at chi = 0.6).
(b, c) k = (omega/omega_ref - 1)/delta_LR along the spin sweep for C = 0.01, 0.03, 0.1 (colours), axial-led (circles)
    and polar-led (squares), with the light-halo ladders (open) and the exact static axial value (star).
Data: fit_halo_220.metrics_points (w_E = 0.01, finest N_z), the same values as Fig. 2 of the Letter.  Omitted: chi = 0.9
(remainder unresolved), the a0 ~ 300 M_BH ladders (not resolved, see the fitting-formula section), errors > 10%.
Writes figures/fig_klr_sm.{pdf,png}.   usage: ~/anaconda3/envs/pulsar_plunge/bin/python codes/scripts/fig_klr_sm.py"""
import contextlib
import io
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO/'codes'/'scripts'))
import fit_halo_220 as F  # noqa: E402

plt.rcParams.update({'mathtext.fontset': 'cm', 'font.family': 'serif', 'font.size': 8, 'legend.frameon': False,
                     'xtick.direction': 'in', 'ytick.direction': 'in', 'axes.linewidth': 0.7})
CCOL = ((0.01, '#1b9e77'), (0.03, '#d95f02'), (0.1, '#7570b3'))
INK, MUTED = '#3a3936', '#8a8984'
MK = {'axial': 'o', 'polar': 's'}


def col(C):
    return min(CCOL, key=lambda x: abs(np.log(C/x[0])))[1]


def main():
    with contextlib.redirect_stdout(io.StringIO()):
        pts = F.metrics_points(F.backgrounds())
    use = [p for p in pts if ('a100' in p['ladder'] or 'undep' in p['ladder']) and p['chi'] <= 0.85
           and p['C'] >= 0.005 and p['err'] <= 0.1*abs(p['rem'])]
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.45))
    # (a) delta_LR/eps and |remainder|/eps at C = 0.01 on the spin sweep
    ax = axs[0]
    sw = sorted([p for p in use if 'a100' in p['ladder'] and abs(p['C'] - 0.01) < 0.004], key=lambda p: p['chi'])
    ch = sorted({round(p['chi'], 3) for p in sw})
    dl = [np.mean([p['dLR']/p['eps'] for p in sw if round(p['chi'], 3) == c]) for c in ch]
    ax.plot([0] + ch, [F.STATIC_C] + dl, '-', color=INK, lw=0.8)
    ax.plot(ch, dl, 'D', color=INK, ms=3.6, mec='white', mew=0.4)
    ax.plot([0], [F.STATIC_C], '*', color=INK, ms=7, mec='white', mew=0.4)
    ax.text(0.20, 1.25, r'$\delta_{\rm LR}/\epsilon$', color=INK, fontsize=7.5, va='bottom')
    for sec, dy in (('axial', -0.07), ('polar', 0.05)):
        ss = sorted([p for p in sw if p['sector'] == sec], key=lambda p: p['chi'])
        x = [p['chi'] for p in ss]; y = [abs(p['rem'])/p['eps'] for p in ss]
        if sec == 'axial':
            x, y = [0] + x, [abs(F.STATIC_K)*F.STATIC_C] + y
            ax.plot([0], [y[0]], '*', color=CCOL[0][1], ms=7, mec='white', mew=0.4, zorder=4)
        ax.plot(x, y, '-', color=CCOL[0][1], lw=0.8)
        ax.plot([p['chi'] for p in ss], [abs(p['rem'])/p['eps'] for p in ss], MK[sec], color=CCOL[0][1], ms=3.6, mec='white', mew=0.4)
        ax.text(x[-1] + 0.02, y[-1] + dy, sec, color=CCOL[0][1], fontsize=7, va='center')
    ax.text(0.40, 1.12, r'$|\omega/\omega_{\rm ref}-1|/\epsilon$', color=CCOL[0][1], fontsize=7.5)
    ax.set(xlim=(-0.03, 0.95), ylim=(0.45, 1.65), xlabel=r'$\chi_{\rm BH}$', ylabel=r'per unit $\epsilon=M_{\rm halo}M_{\rm BH}/a_0^2$')
    # (b, c) k on the sweep, all compactnesses; light-halo ladders open; static axial star
    for ax, part, lab in ((axs[1], np.real, r'${\rm Re}\,k$'), (axs[2], np.imag, r'${\rm Im}\,k$')):
        for p in use:
            k = p['rem']/p['dLR']; e = p['err']/p['dLR']
            c = col(p['C']); fill = 'none' if 'undep' in p['ladder'] else c
            ax.errorbar(p['chi'], part(k), yerr=e, fmt=MK[p['sector']], ms=3.6, mfc=fill, mec=c, ecolor=c, elinewidth=0.6, capsize=0)
        ax.plot([0], [part(F.STATIC_K)], '*', color=INK, ms=7, mec='white', mew=0.4, zorder=4)
        ax.set(xlim=(-0.03, 0.88), xlabel=r'$\chi_{\rm BH}$', ylabel=lab)
    axs[1].set_ylim(0.45, 1.15); axs[2].set_ylim(0.28, 0.72)
    for ax, l in zip(axs, '(a) (b) (c)'.split()):
        ax.text(0.04, 0.95, l, transform=ax.transAxes, fontweight='bold', va='top')
    h = [plt.Line2D([], [], color=c, lw=2) for _, c in CCOL]
    h += [plt.Line2D([], [], color=INK, marker='o', ls='none', ms=4), plt.Line2D([], [], color=INK, marker='s', ls='none', ms=4),
          plt.Line2D([], [], color=INK, marker='o', mfc='none', ls='none', ms=4), plt.Line2D([], [], color=INK, marker='*', ls='none', ms=6)]
    labels = [fr'$\mathcal{{C}}={C:g}$' for C, _ in CCOL] + ['axial-led', 'polar-led', 'light-halo ladders', 'static, exact']
    fig.tight_layout(rect=(0, 0, 1, 0.88), w_pad=1.2)
    fig.legend(h, labels, ncol=7, loc='upper center', fontsize=7, columnspacing=0.9, handletextpad=0.3)
    for ext in ('pdf', 'png'):
        fig.savefig(REPO/'figures'/f'fig_klr_sm.{ext}', dpi=220)
    print('wrote figures/fig_klr_sm.{pdf,png}')


if __name__ == '__main__':
    main()
