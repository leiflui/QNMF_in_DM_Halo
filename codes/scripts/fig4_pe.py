"""Fig. 4 of the halo PRL, parameter-estimation version (29 Oct 2026): what a ringdown measures.
(a) The (M/M_BH, chi) plane.  90% credible regions from the injection-recovery runs (codes/pe/ringdown_pe.py) of the
    Fig. 1(a) halo, for a GW250114-like remnant in Cosmic Explorer (rho = 100, orange) and a LISA merger (rho = 1000,
    blue), recovered with plain Kerr (lines) and with the halo model (filled).  Star: the true hole (Smarr mass, J/M_BH^2).
    Circle: the local Kerr hole, redshifted, that the ringdown sees.  Grey: the local hole along the chi_BH = 0.8 ladder
    as the halo grows, coloured by C.  Inset: the LISA regions.
(b) Cumulative posterior of eps = M_halo M_BH / a0^2 in the halo-model runs, with the flat prior, the injection and the
    95% upper limits; the Bayes factors of Kerr against the halo model in the legend.  Histograms in log eps by default
    (the paper's choice; the caption notes that the flat prior in eps rises on the log axis); --cdf draws cumulative
    distributions instead.
(c) (30 Oct 2026) Lambda = e^{2 Phi} from the LISA ringdown of the Fig. 1(b) halo combined with a spin measurement: X-ray
    reflection at three inclinations, and an unbiased probe of +-0.01 and +-0.03 (combine_em.py).
Three panels side by side (figure*).   usage: python codes/scripts/fig4_pe.py [--data DIR] [--track CSV] [--out STEM] [--cdf]"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from scipy.stats import gaussian_kde  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
a = sys.argv[1:]
DATA = Path(a[a.index('--data') + 1]) if '--data' in a else REPO/'data'/'pe'
TRACK = Path(a[a.index('--track') + 1]) if '--track' in a else REPO/'data'/'tables'/'local_hole_track_chi08.csv'
OUT = Path(a[a.index('--out') + 1]) if '--out' in a else REPO/'figures'/'fig4_pe'
BLUE, ORANGE, INK, INK2, MUTED, GOLD = '#2a78d6', '#eb6834', '#0b0b0b', '#52514e', '#8a8984', '#c99a06'
COL = {'CE': ORANGE, 'LISA': BLUE}
LAB = {'CE': r'CE, $\rho = 100$', 'LISA': r'LISA, $\rho = 1000$'}
plt.rcParams.update({'mathtext.fontset': 'cm', 'mathtext.rm': 'serif', 'font.family': 'serif', 'font.size': 8,
                     'axes.edgecolor': INK2, 'axes.linewidth': 0.7, 'xtick.color': INK2, 'ytick.color': INK2,
                     'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.major.size': 3, 'ytick.major.size': 3,
                     'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5, 'legend.frameon': False, 'savefig.dpi': 300})


def load(case):
    p = np.load(DATA/f'{case}_posterior.npz')
    return p, json.loads((DATA/f'{case}_summary.json').read_text())


def region(ax, x, y, level=0.9, filled=False, **kw):
    """Credible region of the samples (x, y) from a Gaussian KDE: the density level that encloses `level` of them."""
    k = gaussian_kde(np.vstack([x, y]))
    dens = k(np.vstack([x, y]))
    thr = np.quantile(dens, 1 - level)
    px, py = np.ptp(x), np.ptp(y)
    X, Y = np.meshgrid(np.linspace(x.min() - 0.3*px, x.max() + 0.3*px, 160),
                       np.linspace(y.min() - 0.3*py, y.max() + 0.3*py, 160))
    Z = k(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape)
    if filled:
        ax.contourf(X, Y, Z, levels=[thr, Z.max()*1.01], **kw)
    else:
        ax.contour(X, Y, Z, levels=[thr], **kw)


def panel_a(ax, inset=True, compact=False):
    tr = np.genfromtxt(TRACK, delimiter=',', names=True)
    ax.plot(np.r_[1.0, tr['M_rd_over_MBH']], np.r_[tr['chi_BH'][0], tr['chi_loc']], color=MUTED, lw=0.9, zorder=1)
    sc = ax.scatter(tr['M_rd_over_MBH'], tr['chi_loc'], c=tr['C'], cmap='Greys', norm=LogNorm(1e-5, 0.15), s=11,
                    edgecolor=INK2, lw=0.3, zorder=2)
    for src in ('CE', 'LISA'):
        ph, sh = load(f'{src}_halo')
        pk, _ = load(f'{src}_kerr')
        region(ax, ph['M_over_MBH'], ph['chi'], filled=True, colors=[COL[src]], alpha=0.25, zorder=3)
        region(ax, pk['M_over_MBH'], pk['chi'], colors=[COL[src]], linewidths=1.0, zorder=4)
    inj = sh['injection']
    ax.plot([1.0], [sh['true_hole']['chi']], '*', ms=10, color=GOLD, mec=INK, mew=0.6, zorder=6)
    ax.text(1.008, sh['true_hole']['chi'] + 0.012, 'true hole', fontsize=7, va='bottom')
    ax.plot([inj['M_over_MBH']], [inj['chi']], 'o', ms=5, mfc='white', mec=INK, mew=1.0, zorder=6)
    ax.text(inj['M_over_MBH'] - 0.006, inj['chi'] + 0.055, 'local hole\n(injected)', fontsize=7, ha='right', va='bottom')
    if compact:                                  # colours are given by panel (b): CE orange, LISA blue
        ax.plot([], [], color=INK2, lw=1.0, label='Kerr fit')
        ax.fill_between([], [], color=MUTED, alpha=0.35, lw=0, label='halo fit')
        ax.legend(loc='lower left', fontsize=6.6, handlelength=1.6)
    else:
        for src in ('CE', 'LISA'):
            ax.plot([], [], color=COL[src], lw=1.0, label=LAB[src] + ', Kerr fit')
            ax.fill_between([], [], color=COL[src], alpha=0.25, lw=0, label=LAB[src] + ', halo fit')
        ax.legend(loc='lower left', fontsize=6.6, handlelength=1.6)
    ax.set_xlim(0.97, 1.32); ax.set_ylim(0.10, 0.88)
    ax.set_xlabel(r'$M/M_{\rm BH}$'); ax.set_ylabel(r'$\chi$')
    cax = ax.inset_axes([0.0, 1.025, 1.0, 0.03])
    cb = plt.colorbar(sc, cax=cax, orientation='horizontal')
    cb.ax.xaxis.set_ticks_position('top'); cb.ax.xaxis.set_label_position('top')
    cb.ax.tick_params(labelsize=6.5, length=2, pad=1, colors=INK2); cb.outline.set_linewidth(0.5)
    cb.set_label(r'$\mathcal{C} = M_{\rm halo}/a_0$', fontsize=8, labelpad=2.5)
    if inset:
        ia = ax.inset_axes([0.67, 0.08, 0.30, 0.36])
        for src in ('LISA',):
            ph, _ = load(f'{src}_halo'); pk, _ = load(f'{src}_kerr')
            region(ia, ph['M_over_MBH'], ph['chi'], filled=True, colors=[COL[src]], alpha=0.25)
            region(ia, pk['M_over_MBH'], pk['chi'], colors=[COL[src]], linewidths=1.0)
        ia.plot([inj['M_over_MBH']], [inj['chi']], 'o', ms=4, mfc='white', mec=INK, mew=0.9)
        ia.set_xlim(1.19, 1.23); ia.set_ylim(0.60, 0.67)
        ia.tick_params(labelsize=5.5, length=2, pad=1)
        ia.set_title('LISA', fontsize=6.5, pad=2)
        ax.indicate_inset_zoom(ia, edgecolor=MUTED, lw=0.6)


def panel_b_hist(ax):
    bins = np.linspace(-4, np.log10(0.2), 36)
    for src in ('CE', 'LISA'):
        ph, sh = load(f'{src}_halo')
        _, sk = load(f'{src}_kerr')
        lnB = sk['log_evidence'] - sh['log_evidence']
        le = np.log10(np.clip(ph['eps'], 1e-12, None))
        ax.hist(le, bins=bins, density=True, histtype='stepfilled', color=COL[src], alpha=0.25)
        ax.hist(le, bins=bins, density=True, histtype='step', color=COL[src], lw=1.0,
                label=fr'{src}, $\ln B = {lnB:.1f}$')
        ul = np.log10(sh['eps_upper_95'])
        ax.axvline(ul, color=COL[src], lw=0.9, ls=(0, (3, 2)))
    ax.axvline(np.log10(sh['injection']['eps']), color=INK, lw=1.0)
    ax.text(np.log10(sh['injection']['eps']) - 0.05, 0.03, 'injected', fontsize=7, ha='right', va='bottom', rotation=90,
            transform=ax.get_xaxis_transform())
    ax.text(np.log10(sh['eps_upper_95']) + 0.03, 0.97, '95%', fontsize=6.5, color=INK2, ha='left', va='top',
            transform=ax.get_xaxis_transform())
    ax.set_xlabel(r'$\log_{10}\epsilon$, $\ \epsilon = M_{\rm halo}M_{\rm BH}/a_0^2$')
    ax.set_ylabel('posterior density')
    lg = ax.legend(loc='upper left', fontsize=6.6, handlelength=1.6, bbox_to_anchor=(0.0, 0.86), frameon=True,
                   framealpha=0.9, edgecolor='none', facecolor='white')
    lg.set_zorder(5)
    ax.set_xlim(-4, np.log10(0.2))


def panel_b(ax):
    """Cumulative posterior of eps in the halo-model runs (log axis), the flat prior, the injection and the 95% points.
    Preferred over histograms in log eps, where a prior flat in eps rises toward large eps and mimics a peak."""
    for src in ('CE', 'LISA'):
        ph, sh = load(f'{src}_halo'); _, sk = load(f'{src}_kerr')
        lnB = sk['log_evidence'] - sh['log_evidence']
        e = np.sort(ph['eps']); c = np.arange(1, len(e) + 1)/len(e)
        ax.semilogx(e, c, color=COL[src], lw=1.3, label=fr'{src}, $\ln B = {lnB:.1f}$')
        ax.plot([sh['eps_upper_95']], [0.95], 'o', ms=4, color=COL[src])
    ee = np.geomspace(1e-5, sh['eps_prior_max'], 200)
    ax.semilogx(ee, ee/sh['eps_prior_max'], color=MUTED, lw=0.9, ls=(0, (3, 2)), label='prior')
    ax.axhline(0.95, color=INK2, lw=0.6, ls=(0, (1, 1.5)))
    ax.axvline(sh['injection']['eps'], color=INK, lw=1.0)
    ax.text(sh['injection']['eps']*0.85, 0.5, 'injected', fontsize=7, ha='right', va='center', rotation=90)
    ax.text(1.2e-5, 0.965, '95%', fontsize=6.5, color=INK2, va='bottom')
    ax.set_xlim(1e-5, sh['eps_prior_max']); ax.set_ylim(0, 1.02)
    ax.set_xlabel(r'$\epsilon = M_{\rm halo}M_{\rm BH}/a_0^2$')
    ax.set_ylabel(r'posterior probability below $\epsilon$')
    ax.legend(loc='upper left', fontsize=6.6, handlelength=1.6, bbox_to_anchor=(0.0, 0.92))


def panel_c(ax):
    """Lambda = e^{2 Phi} = chi_loc/chi_spin from the LISA ringdown of the Fig. 1(b) halo combined with a spin measurement:
    the X-ray reflection posteriors at three inclinations (masquerade paper, taken as the true spin) and an unbiased probe
    (codes/pe/combine_em.py, same sampling).  Lambda > 1 cannot be produced by any halo.  Top axis: C for Fernandes' profile."""
    import csv
    sys.path.insert(0, str(REPO/'codes'/'pe'))
    import combine_em as E
    rows = {r['case']: r for r in csv.DictReader(open(REPO/'data'/'tables'/'joint_rd_xray.csv'))}
    chi_true, chil_true = float(rows['j0872']['J_over_MBH2']), float(rows['j0872']['chi_ringdown'])
    chil = E.rng.choice(np.load(DATA/'XR_LISA_kerr_posterior.npz')['chi'], E.N)
    lb = np.linspace(0.6, 1.5, 181)
    for inc, case, col in ((10, 'j0872_i10', '#7b5cd6'), (50, 'j0872', ORANGE), (80, 'j0872_i80', '#1baf7a')):
        r = rows[case]
        cx = E.physical_spin(lambda m: E.split_normal(float(r['xray_p16']), float(r['xray_median']), float(r['xray_p84']), m), E.N)
        ax.hist(chil/cx, bins=lb, density=True, histtype='step', color=col, lw=1.1, label=fr'X-ray, ${inc}^\circ$')
    for sg, ls in ((0.01, '-'), (0.03, (0, (3, 2)))):
        cx = E.physical_spin(lambda m: chi_true + sg*E.rng.standard_normal(m), E.N)
        ax.hist(chil/cx, bins=lb, density=True, histtype='step', color=BLUE, lw=1.0, ls=ls, label=fr'unbiased, $\pm{sg:g}$')
    ax.axvspan(1.0, 1.5, color=MUTED, alpha=0.18, lw=0)
    ax.text(1.25, 0.06, 'no halo can\nproduce this', color=INK2, fontsize=6.5, ha='center', transform=ax.get_xaxis_transform())
    ax.axvline(chil_true/chi_true, color=GOLD, lw=1.3)
    ax.set_xlim(0.6, 1.5)
    ax.set_xlabel(r'$\Lambda = e^{2\Phi}$')
    ax.set_ylabel('posterior density')
    ax.legend(loc='upper right', fontsize=6.0, handlelength=1.6, title='LISA ringdown +', title_fontsize=6.0)
    t = np.genfromtxt(TRACK, delimiter=',', names=True)
    lam_t, C_t = t['chi_loc']/t['chi_BH'], t['C']
    o = np.argsort(C_t)
    slope = (lam_t[o][-1] - lam_t[o][-2])/(C_t[o][-1] - C_t[o][-2])
    lam_of = lambda c: np.interp(c, C_t[o], lam_t[o]) if c <= C_t[o][-1] else lam_t[o][-1] + slope*(c - C_t[o][-1])
    top = ax.twiny()
    top.set_xlim(ax.get_xlim())
    cs = [0.0, 0.1, 0.2]
    top.set_xticks([lam_of(c) for c in cs]); top.set_xticklabels([f'{c:g}' for c in cs])
    top.tick_params(labelsize=6.5, length=2, pad=1, colors=INK2)
    top.set_xlabel(r'$\mathcal{C}$', fontsize=8, labelpad=2)


if __name__ == '__main__':
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.75), gridspec_kw={'width_ratios': [1.12, 1, 1]})
    panel_a(axs[0], inset=True, compact=True)
    (panel_b if '--cdf' in sys.argv else panel_b_hist)(axs[1])
    panel_c(axs[2])
    for ax, l in zip(axs, 'abc'):
        ax.text(-0.2, 1.14, f'({l})', transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom')
    fig.tight_layout(w_pad=1.0)
    for ext in ('pdf', 'png'):
        fig.savefig(f'{OUT}.{ext}')
    print(f'wrote {OUT}.{{pdf,png}}')
