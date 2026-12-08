"""Fit of the axial-led (2,2,1) remainder, G_221 = (omega/omega_ref - 1)/eps, on Fernandes' rotating halos (18 Nov 2026).

Data: the contour sweep of codes/metrics/contour (areal radial basis on a complex contour, w_E = 0.003), outputs in
data/logs/spin_metrics_221_axial/*__ax.out, error of a point = change between its two finest N_z.  The overtone is
reliable only for C <= 0.03 and chi_BH <= 0.6, where it converges to 0.3-1.4% and agrees between compactnesses and
scales to 1-2%.  Heavy halos (C = 0.1) at spin and chi_BH >= 0.7 are not (Newton fails, or the two compactnesses
disagree by ~20% while N_z changes stay small), so they are excluded and only shown.
Anchors: the exact axial-led static value and spin slope (Hartle-Thorne master equation on a complex contour) for
C = 0.005-0.1 and a0 = 60-200 M_BH, data/tables/halo_221_static_anchors.csv, with the sigmas of the (2,2,0) fit.
Form and selection: as for the (2,2,0) fit (codes/scripts/fit_halo_220.py), the form with reduced chi^2 < 1 and the
smallest worst held-out error; codes/metrics/contour/fit221.py scans the forms and chose (3, 2, 1),
    G = g0 + g1 t + g2 t^2 + g3 t^3 + C (g4 + g5 t + g6 t^2) + A (g7 + g8 t),   t = 1 - sqrt(1 - chi_BH),  A = 100 M_BH/a0 - 1.
Writes data/tables/halo_221_fit.csv and figures/fig_fit_halo_221.{pdf,png}.
usage (qnm environment): python codes/scripts/fit_halo_221.py"""
import contextlib
import csv
import io
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO/'codes'), str(REPO/'codes'/'scripts'), str(REPO/'codes'/'metrics'/'contour')]
import fit_halo_220 as F  # noqa: E402
from tabulate_221 import parse  # noqa: E402

SWEEP = REPO/'data'/'logs'/'spin_metrics_221_axial'
CHI_MAX, C_MAX, REL_MAX, FORM = 0.65, 0.035, 0.02, (3, 2, 1)
NAMES = ['1', 't', 't^2', 't^3', 'C', 'C t', 'C t^2', 'A', 'A t']


def load():
    with contextlib.redirect_stdout(io.StringIO()):
        bg = {(b['ladder'], b['solution']): b for b in F.backgrounds()}
    pts = []
    for f in sorted(SWEEP.glob('*__ax.out')):
        r = parse(str(f)); lad, sol = f.name[:-len('__ax.out')].split('__')
        if r is None or (lad, sol) not in bg or len(r['res']) < 2:
            continue
        b = bg[(lad, sol)]; nz = sorted(r['res']); rem = r['res'][nz[-1]][0]; lo = r['res'][nz[-2]][0]
        pts.append(dict(ladder=lad, sector='axial', chi=float(b['chi']), C=float(b['C']), eps=float(b['eps']), a0=float(b['a0']),
                        rem=rem, err=abs(rem - lo), its=r['res'][nz[-1]][1]))
    anc = [dict(C=float(r['C']), a0=float(r['a0']), G0=complex(float(r['G0ax_re']), float(r['G0ax_im'])),
                G1=complex(float(r['G1ax_re']), float(r['G1ax_im'])))
           for r in csv.DictReader(open(REPO/'data'/'tables'/'halo_221_static_anchors.csv'))]
    return pts, anc


def evaluate(c, chi, C, a0=100.0):
    chi, C, a0 = np.atleast_1d(chi), np.broadcast_to(C, np.shape(np.atleast_1d(chi))), np.broadcast_to(a0, np.shape(np.atleast_1d(chi)))
    return F.g_design(F.tvar(chi), np.asarray(C, float), F.a_var(np.asarray(a0, float)), FORM) @ c


def main():
    pts, anc = load()
    F.CHI_MAX_G = CHI_MAX
    S = [p for p in pts if p['chi'] <= CHI_MAX and F.C_MIN_G <= p['C'] <= C_MAX and p['err'] <= REL_MAX*abs(p['rem'])]
    c = F.fit_g(S, FORM, anc)
    e = F.g_err(S, FORM, c); lo = F.loso_g(S, FORM, anc); lad = F.ladder_out_g(S, FORM, anc); bl = F.blind_g(S, FORM, anc)
    av, asl = F.anchor_err(anc, FORM, c)
    print(f'{len(S)} points, {len(anc)} anchors, {len(c)} terms; reduced chi2 {F.chi2_g(S, FORM, c, anc):.2f}')
    print(f'fit rms {100*np.sqrt(np.mean(e**2)):.2f}% largest {100*e.max():.2f}%; one spin out rms {100*np.sqrt(np.mean(lo**2)):.2f}% '
          f'largest {100*lo.max():.2f}%; ladder out {100*max(lad.values()):.2f}%; spins 0.3, 0.5 held out {100*bl.max():.2f}%; '
          f'anchors value {100*av.max():.2f}% slope {100*asl.max():.1f}%')
    with open(REPO/'data'/'tables'/'halo_221_fit.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['term', 'g_re', 'g_im'])
        for n, v in zip(NAMES, c):
            w.writerow([n, f'{v.real:.6f}', f'{v.imag:.6f}'])
    for n, v in zip(NAMES, c):
        print(f'  {n:6s} {v.real:+.3f}{v.imag:+.3f}i')
    figure(c, pts, anc, S)


def figure(c, pts, anc, S):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'mathtext.fontset': 'cm', 'font.family': 'serif', 'font.size': 8, 'legend.frameon': False,
                         'xtick.direction': 'in', 'ytick.direction': 'in'})
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7))
    lines = ((0.01, '#1b9e77'), (0.03, '#d95f02'), (0.1, '#7570b3'))
    for C, col in lines:
        x_in = np.linspace(0, CHI_MAX if C <= C_MAX else 0.0, 200); x_out = np.linspace(x_in[-1], 0.85, 200)
        for ax, part in zip(axs, (np.real, np.imag)):
            if C <= C_MAX:
                ax.plot(x_in, part(evaluate(c, x_in, C)), color=col, lw=1.1)
            ax.plot(x_out if C <= C_MAX else np.linspace(0, 0.3, 100), part(evaluate(c, x_out if C <= C_MAX else np.linspace(0, 0.3, 100), C)),
                    color=col, lw=1.0, ls=(0, (3, 2)))
            a = [x for x in anc if abs(x['C'] - C) < 1e-6 and abs(x['a0'] - 100) < 1]
            if a:
                ax.plot([0], [part(a[0]['G0'])], '*', color=col, ms=7, mec='k', mew=0.4, zorder=5)
    for p in pts:
        G = p['rem']/p['eps']
        if abs(G) > 3:
            continue
        col = min(lines, key=lambda x: abs(np.log(p['C']/x[0])))[1]
        fill = col if p in S else 'none'
        for ax, part in zip(axs, (np.real, np.imag)):
            ax.errorbar(p['chi'], part(G), yerr=p['err']/p['eps'], fmt='o', ms=3.2, mfc=fill, mec=col, ecolor=col, elinewidth=0.6, capsize=0)
    axs[0].set(xlabel=r'$\chi_{\rm BH}$', ylabel=r'${\rm Re}\,G_{221}$', xlim=(-0.02, 0.85), ylim=(-0.3, 0.6))
    axs[1].set(xlabel=r'$\chi_{\rm BH}$', ylabel=r'${\rm Im}\,G_{221}$', xlim=(-0.02, 0.85), ylim=(0.1, 1.0))
    h = [plt.Line2D([], [], color=col, lw=2) for _, col in lines]
    h += [plt.Line2D([], [], color='0.3', marker='o', ls='none', ms=3.5), plt.Line2D([], [], color='0.3', marker='o', mfc='none', ls='none', ms=3.5),
          plt.Line2D([], [], color='0.3', marker='*', ls='none', ms=6), plt.Line2D([], [], color='0.3', ls=(0, (3, 2)))]
    labels = [fr'$\mathcal{{C}} = {C:g}$' for C, _ in lines] + ['fitted', 'not fitted', r'exact, $\chi_{\rm BH} = 0$', 'extrapolated']
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.legend(h, labels, ncol=7, loc='upper center', fontsize=7.2, columnspacing=1.0, handletextpad=0.4)
    for ext in ('pdf', 'png'):
        fig.savefig(REPO/'figures'/f'fig_fit_halo_221.{ext}', dpi=200)
    print('wrote figures/fig_fit_halo_221.{pdf,png}')


if __name__ == '__main__':
    main()
