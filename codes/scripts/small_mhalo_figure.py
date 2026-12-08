"""The small-M_halo limit of the (2,2,0) mode of a black hole in Fernandes' halo (21 Oct 2026), in the format of the
massive-scalar PRL's fig_small_mu_main (notebook cell 89).
Data: metrics/logs/ladder_weighted/*.log (run_ladder_weighted.py: METRICS on the fixed-spin mass ladders, axial and
polar, fluid closure p/En capped at 1/3, Nz = 40 and 48, conservation rows weighted by w_E = 0.1, 0.03, 0.01; the
figure uses w_E = 0.01, and w_err = |w(0.03) - w(0.01)| / |w| is the weight error).  The unweighted
metrics/logs/ladder_metrics runs (27 Oct) carry a ~5e-5 least-squares artefact and are superseded.  For each background:
  remainder  w / w_ref - 1, w_ref = (kappa / kappa_Kerr(1, chi_loc)) w_Kerr(chi_loc): the redshifted local Kerr mode on the
             same grid (needs only kappa and Omega_H; the local mass cancels);
  total      w / w_Kerr(M_BH, chi_BH) - 1: against Kerr with the same Smarr mass and spin (Fernandes & Cardoso's Table I
             convention), by the qnm package.
Expansion parameters (27 Oct, the user's suggestion to replace M_halo): the total shift is plotted against the
compactness C = M_halo / a0 (the halo's potential, which sets the redshift), the remainder against delta_LR = 4 pi R_c^2
eps at the prograde light ring (scripts/lightring_density.py: the halo density there over the hole's mean density inside
the light ring, which alone sets lambda / Omega in the static eikonal limit).
Writes notebook_data/ladder_metrics.csv and figures/fig_small_mhalo_main.{png,pdf} (remainder) and
figures/fig_small_mhalo_total.{png,pdf} (both quantities, two panels).  Style: plot_style.py.   Run with ~/anaconda3/envs/pulsar_plunge/bin/python (qnm).
usage: python scripts/small_mhalo_figure.py"""
import csv
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import numpy as np  # noqa: E402
import qnm  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
LOGS = REPO/'data'/'logs'/'ladder_weighted'
W_USE, W_CHECK = '0.01', '0.03'
sys.path.insert(0, str(REPO/'codes'))
from dmqnm.background import load  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lightring_density import delta_lr  # noqa: E402

from plot_style import BLUE, MUTED, mpl, plt, save  # noqa: E402

LINE = re.compile(r'\((\d+),(\d+)\) (axial|polar) fluid \[\S+ w_E=([0-9.e+-]+)\]: w = ([-+0-9.e]+[-+][0-9.e]+j)'
                  r'\s+w/w_Kloc - 1 = ([-+0-9.e]+[-+][0-9.e]+j)\s+its=\d+ \|f\|=([0-9.e+-]+)')
KERR = qnm.modes_cache(s=-2, l=2, m=2, n=0)
FIT_MAX = 1.0                                      # slopes are fitted over M_halo/M_BH <= FIT_MAX (the linear regime)
CURVES = (('ladder_undep_chi0.40', 'axial', 'red', '-'), ('ladder_undep_chi0.40', 'polar', 'red', ':'),
          ('ladder_undep_chi0.80', 'axial', BLUE, '-'), ('ladder_undep_chi0.80', 'polar', BLUE, ':'))


def collect():
    rows = []
    for log in sorted(LOGS.glob('*.log')):
        lad, sol_name, lead = log.stem.split('__')
        d = REPO/'data'/'backgrounds'/lad/sol_name
        sol = load(d)
        M, J = sol.smarr_bh_mass(), sol.angular_momentum()
        chi = J/M**2
        wbare = KERR(a=chi)[0]/M
        res, chk = {}, {}
        for m in LINE.finditer(log.read_text()):
            if m[4] == W_USE:
                res[int(m[1])] = (complex(m[5]), complex(m[6]), float(m[7]), m[3])
            elif m[4] == W_CHECK:
                chk[int(m[1])] = complex(m[6])
        if not res:
            continue
        nz = max(res)
        w, rem, f, sector = res[nz]
        rem_lo = res[min(res)][1] if len(res) > 1 else np.nan
        w_err = abs(chk[nz] - rem) if nz in chk else np.nan
        rows.append(dict(ladder=lad, sector=sector, M_halo=sol.qts['Mhalo']/M, a0=sol.qts['a0']/M, chi_BH=chi,
                         C=sol.compactness, delta_LR=delta_lr(sol)[0],
                         Nz=nz, w_re=w.real, w_im=w.imag, rem_re=rem.real, rem_im=rem.imag,
                         rem_conv=abs(rem - rem_lo) if len(res) > 1 else np.nan, w_err=w_err, resid=f,
                         tot_re=(w/wbare - 1).real, tot_im=(w/wbare - 1).imag))
    rows.sort(key=lambda r: (r['ladder'], r['sector'], r['M_halo']))
    out = REPO/'data'/'tables'/'ladder_metrics.csv'
    with open(out, 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f'{len(rows)} results -> {out}')
    return rows


XLAB = {'M_halo': r'$\log_{10}(M_{\rm halo}/M_{\rm BH})$', 'C': r'$\log_{10}\,\mathcal{C}$',
        'delta_LR': r'$\log_{10}\,\delta_{\rm LR}$'}
GUIDE = {'M_halo': r'$\propto M_{\rm halo}$', 'C': r'$\propto \mathcal{C}$', 'delta_LR': r'$\propto \delta_{\rm LR}$'}


def series(rows, lad, sector, key, xkey='M_halo'):
    rr = [r for r in rows if r['ladder'] == lad and r['sector'] == sector]
    m = np.array([r[xkey] for r in rr])
    v = np.array([abs(complex(r[f'{key}_re'], r[f'{key}_im'])) for r in rr])
    return m, v, rr


def panel(ax, rows, key, ylabel, label_fs=30, xkey='M_halo'):
    ends = None
    for lad, sector, col, ls in CURVES:
        m, v, rr = series(rows, lad, sector, key, xkey)
        if len(m) < 2:
            continue
        x, y = np.log10(m), np.log10(v)
        fit = np.array([r['M_halo'] for r in rr]) <= FIT_MAX
        slope = np.polyfit(x[fit], y[fit], 1)[0]
        chi = np.mean([r['chi_BH'] for r in rr])
        ax.plot(x, y, marker='o', ls=ls, color=col, ms=5, lw=1.8,
                label=fr'$\chi_{{\rm BH}} = {chi:.1f}$, {sector} (slope {slope:.2f})')
        ends = (min(ends[0], x[0]), max(ends[1], x[-1]), max(ends[2], y[0])) if ends else (x[0], x[-1], y[0])
    x0, x1, y0 = ends                              # the linear guide, 0.4 dex above the highest curve at the left end
    ys = y0 + 0.4
    ax.plot([x0, x1], [ys, ys + (x1 - x0)], color=MUTED, lw=1.6, ls=(0, (6, 3)))
    xl = x0 + 0.3*(x1 - x0)
    shift = mpl.transforms.ScaledTranslation(0, 5/72, ax.figure.dpi_scale_trans)
    ax.text(xl, ys + (xl - x0), GUIDE[xkey], color=MUTED, fontsize=24, rotation=45, rotation_mode='anchor',
            transform=ax.transData + shift, transform_rotates_text=True, ha='center', va='bottom')
    ax.set_xlabel(XLAB[xkey], fontsize=label_fs)
    ax.set_ylabel(ylabel, fontsize=label_fs)
    ax.tick_params(labelsize=20)
    ax.legend(fontsize=18, loc='lower right', frameon=False, handlelength=2.8)


def main():
    rows = collect()
    for r in rows:
        print(f"{r['ladder'][-4:]} {r['sector']} Mh/MBH={r['M_halo']:9.4f} a0/MBH={r['a0']:6.1f}  rem={r['rem_re']:+.3e}{r['rem_im']:+.3e}i "
              f"(Nz conv {r['rem_conv']:.1e}, w_E err {r['w_err']:.1e}, |f| {r['resid']:.1e})  total={r['tot_re']:+.3e}{r['tot_im']:+.3e}i")
    fig, ax = plt.subplots(figsize=(10, 7), layout='constrained')
    panel(ax, rows, 'rem', r'$\log_{10}|\omega_{220}/\omega_{220}^{\rm ref} - 1|$', xkey='delta_LR')
    save(fig, 'fig_small_mhalo_main.png'); save(fig, 'fig_small_mhalo_main.pdf')
    fig, axs = plt.subplots(1, 2, figsize=(18, 7), layout='constrained')
    panel(axs[0], rows, 'tot', r'$\log_{10}|\omega_{220}/\omega_{220}^{\rm Kerr}(M_{\rm BH}, \chi_{\rm BH}) - 1|$', 26, 'C')
    panel(axs[1], rows, 'rem', r'$\log_{10}|\omega_{220}/\omega_{220}^{\rm ref} - 1|$', 26, 'delta_LR')
    save(fig, 'fig_small_mhalo_total.png'); save(fig, 'fig_small_mhalo_total.pdf')


if __name__ == '__main__':
    main()
