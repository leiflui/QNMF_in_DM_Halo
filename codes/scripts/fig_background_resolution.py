"""SM figure: background resolution of the halo ladders (24 Nov 2026, for Adrian's request to plot a0/r_H).
(a) a0/r_H of every ladder against chi_BH.  Along the spin sweep a0/r_H = 200/sqrt(1 - chi_BH^2) exactly, since a0 is
    fixed in solver units while the coordinate radius of the horizon shrinks with the spin.
(b) Truncation tail of the background: the largest |c_nj| among the last 20 radial Chebyshev coefficients of f, g, h, W,
    divided by M_halo/M_BH (the tail is proportional to the halo mass), against a0/r_H, for N_x = 200, 260 and 300.
    Dashed: the N_x = 200 trend scaled by rho^-(N_x - 200), rho = x_p + sqrt(x_p^2 - 1), x_p = 1 + 2 r_H/a0, the geometric
    rate set by the pole of the profile at r = -a0.  Backgrounds with M_halo < 0.05 M_BH (at the rounding floor) omitted.
Data: data/backgrounds/ladder_*/ and checks_nx300/.  Writes figures/fig_background_resolution.{pdf,png}.
usage: ~/anaconda3/envs/pulsar_plunge/bin/python codes/scripts/fig_background_resolution.py"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO/'codes'))
from dmqnm.background import load  # noqa: E402

plt.rcParams.update({'mathtext.fontset': 'cm', 'font.family': 'serif', 'font.size': 8, 'legend.frameon': False,
                     'xtick.direction': 'in', 'ytick.direction': 'in', 'axes.linewidth': 0.7})
NXCOL = {200: '#1b9e77', 260: '#d95f02', 300: '#7570b3'}
INK, MUTED = '#3a3936', '#8a8984'


def rho(a):
    xp = 1 + 2/np.asarray(a, float)
    return xp + np.sqrt(xp**2 - 1)


def collect():
    rows = []
    for d in sorted((REPO/'data'/'backgrounds').iterdir()):
        if not (d.name.startswith('ladder_') or d.name == 'checks_nx300'):
            continue
        for p in sorted(d.iterdir()):
            if not (p/'qts.dat').exists():
                continue
            s = load(p); q = s.qts
            if abs(q['Mhalo']) < 1e-9:
                continue
            nx = s.coef['f'].shape[0]
            tail = max(np.abs(s.coef[k][nx - 20:, :]).max() for k in ('f', 'g', 'h', 'W') if k in s.coef)
            fam = 'sweep' if 'a100' in d.name or d.name == 'checks_nx300' else ('light' if 'undep' in d.name else 'a300')
            rows.append(dict(fam=fam, chi=q['chi'], ratio=q['a0']/q['rh'], Mhalo=q['Mhalo'], Nx=nx, tail=tail))
    return rows


def main():
    rows = collect()
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.0, 2.75))
    mk = {'sweep': 'o', 'light': 's', 'a300': '^'}
    # (a) one point per ladder; colour = highest N_x used on that ladder
    lad = {}
    for r in rows:
        key = (r['fam'], round(r['chi'], 1))
        e = lad.setdefault(key, dict(chi=[], ratio=r['ratio'], nx=200))
        e['chi'].append(r['chi']); e['nx'] = max(e['nx'], r['Nx'] if r['Nx'] <= 260 else 260)
    chi = np.linspace(0, 0.93, 300)
    axa.plot(chi, 200/np.sqrt(1 - chi**2), color=MUTED, lw=0.9, ls=(0, (4, 2)), zorder=1)
    axa.text(0.66, 440, r'$200/\sqrt{1-\chi_{\rm BH}^2}$', color=MUTED, fontsize=7.5, ha='right', va='center')
    axa.axhline(250, color=MUTED, lw=0.6, ls=':', zorder=1)
    axa.text(0.02, 256, r'resolved at $N_x=200$ below', color=MUTED, fontsize=7, va='bottom')
    for (fam, _), e in sorted(lad.items()):
        axa.plot(np.mean(e['chi']), e['ratio'], mk[fam], color=NXCOL[e['nx']], ms=5.2, mec='white', mew=0.5, zorder=3)
    axa.set(yscale='log', xlim=(0, 0.95), ylim=(170, 1250), xlabel=r'$\chi_{\rm BH}$', ylabel=r'$a_0/r_H$')
    axa.set_yticks([200, 300, 500, 1000]); axa.set_yticklabels(['200', '300', '500', '1000'])
    axa.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    # (b) tail per unit halo mass
    sel = [r for r in rows if r['Mhalo'] >= 0.05]
    for r in sel:
        axb.plot(r['ratio'], r['tail']/r['Mhalo'], mk[r['fam']], color=NXCOL[r['Nx']], ms=4.2, mec='white', mew=0.4, zorder=3)
    base = sorted({round(r['ratio'], 1) for r in sel if r['Nx'] == 200})
    med = [np.median([r['tail']/r['Mhalo'] for r in sel if r['Nx'] == 200 and round(r['ratio'], 1) == a]) for a in base]
    axb.plot(base, med, color=NXCOL[200], lw=0.8, zorder=2)
    a = np.geomspace(min(base), 470, 200)
    y200 = np.exp(np.interp(np.log(a), np.log(base), np.log(med)))
    for nx in (260, 300):
        axb.plot(a, y200*rho(a)**(-(nx - 200)), color=NXCOL[nx], lw=0.8, ls=(0, (3, 2)), zorder=2)
    axb.set(xscale='log', yscale='log', xlim=(185, 1150), ylim=(5e-17, 1e-7), xlabel=r'$a_0/r_H$',
            ylabel=r'$|c_{\rm tail}|\,/\,(M_{\rm halo}/M_{\rm BH})$')
    axb.set_xticks([200, 300, 500, 1000]); axb.set_xticklabels(['200', '300', '500', '1000'])
    axb.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    for ax, lab in ((axa, '(a)'), (axb, '(b)')):
        ax.text(0.03, 0.95, lab, transform=ax.transAxes, fontweight='bold', va='top')
    h = [plt.Line2D([], [], color=NXCOL[n], marker='o', ls='none', ms=4.5) for n in (200, 260, 300)]
    h += [plt.Line2D([], [], color=INK, marker=mk[f], ls='none', ms=4.5, mfc='none') for f in ('sweep', 'light', 'a300')]
    h += [plt.Line2D([], [], color=INK, lw=0.8, ls=(0, (3, 2)))]
    labels = [fr'$N_x={n}$' for n in (200, 260, 300)] + ['spin sweep', 'light-halo ladders', r'$a_0\approx300\,M_{\rm BH}$',
                                                          r'$\rho^{-(N_x-200)}$ from $N_x=200$']
    fig.tight_layout(rect=(0, 0, 1, 0.88), w_pad=2.0)
    fig.legend(h, labels, ncol=7, loc='upper center', fontsize=7, columnspacing=0.9, handletextpad=0.3)
    for ext in ('pdf', 'png'):
        fig.savefig(REPO/'figures'/f'fig_background_resolution.{ext}', dpi=220)
    print('wrote figures/fig_background_resolution.{pdf,png}')


if __name__ == '__main__':
    main()
