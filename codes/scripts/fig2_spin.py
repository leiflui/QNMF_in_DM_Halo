"""Fig. 2 of the halo PRL: spin dependence of the (2,2,0) shift at a0 ~ 100 M_BH (3 Nov 2026).
Top: the total shift against a Kerr hole of the same Smarr mass and spin, M_BH omega/omega_Kerr(chi_BH) - 1, per unit
compactness C = M_halo/a0.  Bottom: the remainder beyond the redshifted local Kerr mode, omega/omega_ref - 1, per unit
delta_LR (the halo's density at the prograde light ring over the hole's mean density inside it).  Left real, right
imaginary parts; one colour per compactness (C = 0.01, 0.03, 0.1: the 2nd-4th steps of the fixed-spin ladders), circles
axial-led, squares polar-led.  The lines are the fit of fit_halo_220.py, evaluated along each sequence (C and a0 follow
the sequence, delta_LR/eps is interpolated in spin through its values and the static one); in the bottom row they stop
at CHI_MAX_G, above which the remainder is not fitted.  Error bars: the changes with w_E and N_z, added in quadrature.
Points whose error exceeds REL_BAD of the remainder are drawn open, without bars; outside the frame they are pinned to
its edge with a triangle.  The stars are the static axial-led k of static_fernandes_k.py.
Data: fit_halo_220.metrics_points on the ladder_a100_chi* backgrounds, plus data/tables/halo_220_fit.json.
Writes data/tables/fig2_spin.csv and figures/fig2_spin.{pdf,png} (one column).   Run with the qnm environment.
usage: python codes/scripts/fig2_spin.py"""
import csv
import json
import sys
from pathlib import Path

import cmocean
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.interpolate import PchipInterpolator  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO/'codes'), str(Path(__file__).resolve().parent)]
import fit_halo_220 as F  # noqa: E402

C_LINES = (0.01, 0.03, 0.1)
REL_BAD = 0.10
INK2, MUTED = '#52514e', '#8a8984'
plt.rcParams.update({'mathtext.fontset': 'cm', 'mathtext.rm': 'serif', 'font.family': 'serif', 'font.size': 8,
                     'axes.edgecolor': INK2, 'axes.linewidth': 0.7, 'xtick.color': INK2, 'ytick.color': INK2,
                     'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.major.size': 3, 'ytick.major.size': 3,
                     'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5, 'legend.frameon': False, 'savefig.dpi': 300})
COL = dict(zip(C_LINES, (cmocean.cm.thermal(0.25), cmocean.cm.thermal(0.55), cmocean.cm.thermal(0.8))))
LS = {'axial': '-', 'polar': (0, (1.2, 1.2))}
FIT = json.loads((REPO/'data'/'tables'/'halo_220_fit.json').read_text())
MK = {'axial': 'o', 'polar': 's'}


def collect():
    rows = []
    for p in F.metrics_points(F.backgrounds()):
        if not p['ladder'].startswith('ladder_a100_chi'):
            continue
        line = min(C_LINES, key=lambda c: abs(np.log(p['C']/c)))
        if abs(np.log(p['C']/line)) > 0.2:             # the first ladder step (C ~ 1e-3) is not plotted
            continue
        tot, rem, dLR = p['tot'], p['rem'], p['dLR']
        rows.append(dict(ladder=p['ladder'], solution=p['solution'], sector=p['sector'], chi_BH=p['chi'], C_line=line,
                         C=p['C'], eps=p['eps'], dLR=dLR, M_halo=p['Mh'], a0=p['a0'], Nz=p['Nz'], tot_re=(tot/p['C']).real,
                         tot_im=(tot/p['C']).imag, k_re=(rem/dLR).real, k_im=(rem/dLR).imag, k_err=p['err']/dLR,
                         rel_err=p['err']/abs(rem), L_M=p['L_M'], L_chi=p['L_chi']))
    rows.sort(key=lambda r: (r['sector'], r['C_line'], r['chi_BH']))
    with open(REPO/'data'/'tables'/'fig2_spin.csv', 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    return rows


def fit_line(rows, sector, c, chi_max):
    """The fit along one sequence: C and a0 follow the sequence, delta_LR/eps runs through its values and the static one."""
    rr = sorted((r for r in rows if r['sector'] == sector and r['C_line'] == c), key=lambda r: r['chi_BH'])
    x = np.array([r['chi_BH'] for r in rr])
    xs = np.linspace(x.min(), min(x.max(), chi_max), 120)
    C = np.interp(xs, x, [r['C'] for r in rr])
    a0 = np.interp(xs, x, [r['a0'] for r in rr])
    eps = C/a0
    tot = F.omega_fit(FIT, xs, C, eps, sector)/np.array([F.KERR(a=float(a))[0] for a in xs]) - 1
    ratio = PchipInterpolator(np.r_[0.0, x], np.r_[F.STATIC_C, [r['dLR']/r['eps'] for r in rr]])
    xk = np.linspace(0.0, min(x.max(), chi_max), 120)
    k = F.eval_g(FIT[sector], F.tvar(xk), np.interp(xk, x, [r['C'] for r in rr]),
                 np.interp(xk, x, [r['a0'] for r in rr]))/ratio(xk)
    return xs, tot/C, xk, k


def panel(ax, rows, key, err=False):
    part = np.imag if key.endswith('im') else np.real
    for sector in ('axial', 'polar'):
        for c in C_LINES:
            rr = [r for r in rows if r['sector'] == sector and r['C_line'] == c]
            x = np.array([r['chi_BH'] for r in rr])
            y = np.array([r[key] for r in rr])
            ok = np.array([r['rel_err'] <= REL_BAD for r in rr]) if err else np.ones(len(rr), bool)
            xs, tot, xk, k = fit_line(rows, sector, c, F.CHI_MAX_G if err else 1.0)
            if err:
                keep = xk <= x[x <= F.CHI_MAX_G].max()
                ax.plot(xk[keep], part(k[keep]), ls=LS[sector], color=COL[c], lw=1.0)
            else:
                ax.plot(xs, part(tot), ls=LS[sector], color=COL[c], lw=1.0)
            ax.plot(x[ok], y[ok], ls='none', color=COL[c], marker=MK[sector], ms=2.6)
            if err:
                e = np.array([r['k_err'] for r in rr])
                ax.errorbar(x[ok], y[ok], yerr=e[ok], fmt='none', ecolor=COL[c], elinewidth=0.6, capsize=1.2)
                ax.plot(x[~ok], y[~ok], ls='none', marker=MK[sector], ms=2.6, mfc='white', mec=COL[c], mew=0.7)


def pin_offscale(ax, rows, key):
    """Points outside the frame (after the limits are set) are drawn as arrows on the edge."""
    lo, hi = ax.get_ylim()
    for r in rows:
        y = r[key]
        if lo <= y <= hi:
            continue
        edge, mk = (hi, '^') if y > hi else (lo, 'v')
        ax.plot(r['chi_BH'], edge, marker=mk, ms=3.5, mfc='white', mec=COL[r['C_line']], mew=0.7, clip_on=False,
                ls='none')
    ax.set_ylim(lo, hi)


def draw(rows):
    fig, axs = plt.subplots(2, 2, figsize=(3.4, 3.35), sharex=True)
    panel(axs[0, 0], rows, 'tot_re')
    panel(axs[0, 1], rows, 'tot_im')
    panel(axs[1, 0], rows, 'k_re', err=True)
    panel(axs[1, 1], rows, 'k_im', err=True)
    good = [r for r in rows if r['rel_err'] <= REL_BAD]
    for ax, key, part in ((axs[1, 0], 'k_re', np.real), (axs[1, 1], 'k_im', np.imag)):
        v = np.array([r[key] for r in good])
        e = np.array([r['k_err'] for r in good])
        pad = 0.08*(v.max() - v.min())
        ax.set_ylim(min((v - e).min(), part(F.STATIC_K)) - pad, (v + e).max() + pad)
        pin_offscale(ax, rows, key)
        ax.plot(0.0, part(F.STATIC_K), marker='*', ms=5.5, color=INK2, ls='none', clip_on=False, zorder=5)
    axs[0, 0].set_ylabel(r'$(M_{\rm BH}\,\omega_{220}/\omega^{\rm Kerr}_{220} - 1)/\mathcal{C}$')
    axs[1, 0].set_ylabel(r'$(\omega_{220}/\omega^{\rm ref}_{220} - 1)/\delta_{\rm LR}$')
    for ax, t in zip(axs[0], ('real part', 'imaginary part')):
        ax.set_title(t, fontsize=8, color=INK2)
    for ax in axs[1]:
        ax.set_xlabel(r'$\chi_{\rm BH}$')
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    for ax, lab in zip(axs.flat, 'abcd'):
        top = lab in 'ab'                              # the top-row curves fall from the upper left
        ax.text(0.96 if top else 0.04, 0.95, f'({lab})', transform=ax.transAxes, va='top',
                ha='right' if top else 'left', fontsize=8, color=INK2)
        ax.set_xlim(-0.02, 0.95)
    hc = [plt.Line2D([], [], color=COL[c], lw=1.2) for c in C_LINES]
    axs[0, 0].legend(hc, [fr'$\mathcal{{C}} = {c:g}$' for c in C_LINES], fontsize=6.6, loc='lower left',
                     handlelength=1.6, borderaxespad=0.3)
    hs = [plt.Line2D([], [], color=INK2, lw=1.0, ls=LS[x], marker=MK[x], ms=2.6) for x in ('axial', 'polar')]
    axs[0, 1].legend(hs, ['axial-led', 'polar-led'], fontsize=6.6, loc='lower left', handlelength=2.2,
                     borderaxespad=0.3)
    fig.tight_layout(pad=0.3, h_pad=0.4, w_pad=0.6)
    for ext in ('pdf', 'png'):
        fig.savefig(REPO/'figures'/f'fig2_spin.{ext}')
    print('wrote figures/fig2_spin.{pdf,png} and data/tables/fig2_spin.csv')


def main():
    rows = collect()
    for r in rows:
        print(f"{r['sector']:5s} C={r['C']:.4f} chi={r['chi_BH']:.3f}  tot/C={r['tot_re']:+.3f}{r['tot_im']:+.3f}i  "
              f"rem/dLR={r['k_re']:+.3f}{r['k_im']:+.3f}i +- {r['k_err']:.3f} ({100*r['rel_err']:.1f}%)")
    draw(rows)


if __name__ == '__main__':
    main()
