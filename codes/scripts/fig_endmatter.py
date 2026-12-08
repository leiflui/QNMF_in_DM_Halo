"""End Matter figure of the halo PRL: the validation chain (28 Oct 2026).
(a) Kerr: |omega / omega_Leaver - 1| of the (2,2,0) mode with the numerical operator, against resolution, for
    chi = 0 ... 0.9 (axial-led solid, polar-led dashed).                         data/tables/kerr_numeric_convergence.csv
(b) Static halo of Cardoso et al. (2022) = Pezzella et al. (2025): shift of the axial l = 2 mode per unit compactness,
    (omega/omega_Schw - 1)/C, against a0.  METRICS (filled, N_z = 56, every M_halo/M_BH run) and our 1D solution of the
    master equation (open, a0 <= 1e3 M_BH, where its absolute error is small next to C); the published coefficients as
    lines, and the exact large-a0 limit, -1 (the redshift).  data/tables/literature_axial{,_metrics}.csv
(c) The same halo spun up to O(chi) (Hartle-Thorne frame dragging): the spin slope beyond the redshifted Kerr slope,
    delta = (d omega/dJ) / (e^{psi_H} K) - 1, against C, for a0 = 20 and 100 M_BH.  1D benchmark (lines; Re solid, Im
    dashed) and METRICS (markers, N_z = 64).                        data/tables/ht_cardoso_scan_a*.csv, ht_cardoso_metrics*.csv
(d) Fernandes' halo (M_halo = 10, a0 = 100 in solver units) at small spin: the fully numerical rotating metrics
    (symmetric slopes at chi = 0.058, 0.116 (, 0.175), extrapolated to chi -> 0) against Hartle-Thorne on the independent
    static metric, relative difference against N_z, for the published N_x = 100 and our N_x = 200 solutions.  Horizontal
    line: the halo's own effect on the slope (its distance from the pure redshift).
                                                     data/tables/lib_slopes_nx{100,200}.csv, ht_slopes_fhalo.csv
Writes figures/fig_endmatter_validation.{pdf,png}.   usage: python codes/scripts/fig_endmatter.py"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
T = REPO/'data'/'tables'
BLUE, ORANGE, AQUA, VIOLET, GOLD, ROSE = '#2a78d6', '#eb6834', '#1baf7a', '#7b5cd6', '#c99a06', '#d6457a'
INK, INK2, MUTED = '#0b0b0b', '#52514e', '#8a8984'
plt.rcParams.update({'mathtext.fontset': 'cm', 'mathtext.rm': 'serif', 'font.family': 'serif', 'font.size': 8,
                     'axes.edgecolor': INK2, 'axes.linewidth': 0.7, 'xtick.color': INK2, 'ytick.color': INK2,
                     'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.major.size': 3, 'ytick.major.size': 3,
                     'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5, 'legend.frameon': False, 'savefig.dpi': 300})
A0_1D_MAX = 1e3        # the 1D code's accuracy floor (~1e-6 in omega) is a 1-2% error in the coefficient beyond this
KERR_SLOPE = 0.12576616 + 0.00199587j          # d omega/d a of Kerr (2,2,0) at a -> 0, unit mass
PURE_REDSHIFT = 0.086393 + 0.001371j           # e^{4 psi_H} K for Fernandes' M_h = 10, a0 = 100 halo (solver units)


def rows(name):
    with open(T/name) as fh:
        return [{k: float(v) if v not in ('', 'exact', 'default') else v for k, v in r.items()} for r in csv.DictReader(fh)]


def panel_kerr(ax):
    K = rows('kerr_numeric_convergence.csv')
    spins = sorted({r['a'] for r in K})
    cols = plt.get_cmap('viridis')(np.linspace(0.05, 0.85, len(spins)))
    for a, c in zip(spins, cols):
        rr = sorted((r for r in K if r['a'] == a), key=lambda r: r['Nz'])
        nz = [r['Nz'] for r in rr]
        ax.semilogy(nz, [r['err_axial'] for r in rr], '-o', color=c, ms=2.5, lw=1.0, label=fr'$\chi = {a:g}$')
        ax.semilogy(nz, [r['err_polar'] for r in rr], '--', color=c, lw=0.9)
    ax.set_xlabel(r'$N_z$  ($N_\chi = N_z/2 - 2$)')
    ax.set_ylabel(r'$|\omega/\omega_{\rm Leaver} - 1|$')
    ax.legend(fontsize=6.5, ncol=2, loc='upper right', handlelength=1.6, columnspacing=0.8)
    ax.set_title('Kerr', fontsize=8.5, loc='left')


def panel_static(ax):
    L1 = rows('literature_axial.csv')
    LM = rows('literature_axial_metrics.csv')
    best = {}
    for r in LM:
        k = (r['M_over_MBH'], r['a0'])
        if k not in best or r['Nz'] > best[k]['Nz']:
            best[k] = r
    for part, col, lab in (('Re', BLUE, r'$\mathrm{Re}$'), ('Im', ORANGE, r'$\mathrm{Im}$')):
        a = np.array([r['a0'] for r in best.values()])
        y = np.array([r[f'd{part}_per_C'] for r in best.values()])
        o = np.argsort(a)
        ax.semilogx(a[o], y[o], 'o', color=col, ms=3.2, label=f'{lab}, METRICS')
        L1a = [r for r in L1 if r['a0'] <= A0_1D_MAX]
        a1 = np.array([r['a0'] for r in L1a]); y1 = np.array([r[f'd{part}_per_C'] for r in L1a])
        ax.semilogx(a1, y1, 's', mfc='none', mec=col, ms=4.6, mew=0.7, label=f'{lab}, 1D master eq.')
    ax.axhline(-1.0, color=INK2, lw=0.6, ls=(0, (1, 1.5)))
    ax.text(3e4, -1.006, 'redshift (exact limit)', color=INK2, fontsize=6.5, ha='center', va='top')
    ax.axhline(-0.98, color=BLUE, lw=0.7, ls=(0, (4, 2)), alpha=0.8, label='Pezzella+ 2025, Re')
    ax.axhline(-1.04, color=ORANGE, lw=0.7, ls=(0, (4, 2)), alpha=0.8, label='Pezzella+ 2025, Im')
    ax.axhline(-1.1, color=MUTED, lw=0.7, ls=(0, (2, 1)), label='Cardoso+ 2022')
    ax.set_ylim(-1.13, -0.94)
    ax.set_xlabel(r'$a_0/M_{\rm BH}$')
    ax.set_ylabel(r'$(\omega/\omega_{\rm Schw} - 1)/\mathcal{C}$')
    ax.legend(fontsize=6.3, loc='center', bbox_to_anchor=(0.5, 0.315), ncol=2, handlelength=1.6, columnspacing=1.0,
              labelspacing=0.3)
    ax.set_title('static halo', fontsize=8.5, loc='left')


def panel_ht(ax):
    for a0, col in ((20.0, VIOLET), (100.0, AQUA)):
        S = sorted(rows(f'ht_cardoso_scan_a{int(a0)}.csv'), key=lambda r: r['C'])
        S = [r for r in S if r['C'] > 0]
        C = np.array([r['C'] for r in S])
        ax.loglog(C, [abs(r['delta_re']) for r in S], '-', color=col, lw=1.0, label=fr'$a_0 = {a0:g}\,M_{{\rm BH}}$')
        ax.loglog(C, [abs(r['delta_im']) for r in S], '--', color=col, lw=1.0)
        M = rows('ht_cardoso_metrics.csv') + rows('ht_cardoso_metrics_a100.csv')
        M = [r for r in M if r['a0'] == a0 and r['Nz'] == 64]
        for r in M:
            d = complex(r['s_re'], r['s_im'])/(r['ePsiH']*KERR_SLOPE) - 1
            c = r['M']/r['a0']
            ax.loglog([c], [abs(d.real)], 'o', color=col, ms=3.2)
            ax.loglog([c], [abs(d.imag)], 'o', mfc='white', mec=col, ms=3.2, mew=0.8)
    ax.plot([], [], 'k-', lw=1.0, label=r'1D, $|\mathrm{Re}\,\delta|$')
    ax.plot([], [], 'k--', lw=1.0, label=r'1D, $|\mathrm{Im}\,\delta|$')
    ax.plot([], [], 'ko', ms=3.2, label='METRICS (open: Im)')
    ax.set_xlabel(r'$\mathcal{C} = M_{\rm halo}/a_0$')
    ax.set_ylabel(r'$|\delta|$, slope beyond redshift')
    ax.legend(fontsize=6.5, loc='upper left', handlelength=1.6)
    ax.text(0.97, 0.05, r'METRICS/1D $- 1$: $3\times10^{-8}$–$2\times10^{-6}$', transform=ax.transAxes, fontsize=6.5,
            ha='right', color=INK2)
    ax.set_title(r'slow rotation, $O(\chi)$', fontsize=8.5, loc='left')


def extrapolated(name):
    lib = {}
    for r in rows(name):
        lib.setdefault(r['chi'], {})[int(r['Nz'])] = complex(r['s_re'], r['s_im'])
    chis = sorted(lib)
    nzs = sorted(set.intersection(*[set(lib[c]) for c in chis]))
    out = {}
    for n in nzs:
        A = np.vstack([np.ones(len(chis)), np.array(chis)**2] + ([np.array(chis)**4] if len(chis) >= 3 else [])).T
        out[n] = np.linalg.lstsq(A, np.array([lib[c][n] for c in chis]), rcond=None)[0][0]
    return out


def panel_fernandes(ax):
    ht = {int(r['Nz']): complex(r['s_re'], r['s_im']) for r in rows('ht_slopes_fhalo.csv')}
    ref = np.mean(list(ht.values()))
    for name, col, lab in (('lib_slopes_nx100.csv', MUTED, r'published library, $N_x = 100$'),
                           ('lib_slopes_nx200.csv', BLUE, r'refined, $N_x = 200$')):
        ex = extrapolated(name)
        nz = sorted(ex)
        ax.semilogy(nz, [abs(ex[n]/ref - 1) for n in nz], '-o', color=col, ms=3.2, lw=1.0, label=lab)
    eff = abs(ref/PURE_REDSHIFT - 1)
    ax.axhline(eff, color=ORANGE, lw=0.8, ls=(0, (4, 2)))
    ax.text(25, eff*1.25, "halo's own effect on the slope", color=ORANGE, fontsize=6.5)
    ax.set_xlabel(r'$N_z$')
    ax.set_ylabel(r'$|s_{\rm numerical}/s_{\rm HT} - 1|$')
    ax.legend(fontsize=6.5, loc='center right', bbox_to_anchor=(1.0, 0.42))
    ax.set_title("Fernandes' halo, numerical metrics", fontsize=8.5, loc='left')


if __name__ == '__main__':
    import cmocean  # noqa: F401  (registers the cmo.* maps)
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.7))
    panel_kerr(axs[0, 0]); panel_static(axs[0, 1]); panel_ht(axs[1, 0]); panel_fernandes(axs[1, 1])
    for ax, l in zip(axs.ravel(), 'abcd'):
        ax.text(-0.15, 1.06, f'({l})', transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom')
    fig.tight_layout(h_pad=1.6, w_pad=2.0)
    for ext in ('pdf', 'png'):
        fig.savefig(REPO/'figures'/f'fig_endmatter_validation.{ext}')
    print('wrote figures/fig_endmatter_validation.{pdf,png}')
