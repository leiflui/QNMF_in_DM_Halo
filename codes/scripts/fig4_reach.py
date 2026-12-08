"""Fig. 4 of the halo PRL: what a ringdown can see (29 Oct 2026).
A single mode is absorbed by the Kerr mass and spin, so the halo is visible only through the mismatch between modes.  With
epsilon = M_halo M_BH / a0^2, METRICS gives each mode a shift beyond the redshifted local Kerr mode,
    omega_lmn / omega_ref,lmn - 1 = g_lmn epsilon,   g_lmn = k_lmn c(chi_BH),
measured here on the undepleted ladders at chi_BH = 0.4 (M_halo = 0.92 M_BH) and 0.8 (0.63 M_BH), axial- and polar-led.
The redshift and the spin renormalisation are exactly degenerate with the Kerr (M, chi), so the Fisher model is
    M omega_lmn = omega^Kerr_lmn(chi) [1 + g_lmn epsilon]
with lnM, chi, epsilon and an amplitude and phase per mode free (codes/forecast/ringdown_fisher.py, FH convention).  At a
fixed ringdown SNR rho, sigma_epsilon = K / rho; a 3 sigma detection needs epsilon > 3 K / rho, i.e. a compactness
C = M_halo / a0 > 3 K a0 / (rho M_BH).  Modes (2,2,0) + (3,3,0), A_330 / A_220 = 0.2.  K does not depend on the detector or the
remnant mass up to about +-15% once rho is fixed (the noise curve moves SNR between the two modes); the bands span
CE and ET at Mz = 60-600 M_sun and LISA at 1e6 M_sun.  (2,2,1): pending (its halo runs failed; Fernandes-halo overtone
under investigation).
Writes data/tables/fig4_reach.csv and figures/fig4_reach.{pdf,png}.
Run with ~/anaconda3/envs/pulsar_plunge/bin/python (qnm, lalsimulation).   usage: python codes/scripts/fig4_reach.py [--check]"""
import csv
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO/'codes'/'forecast'))
from ringdown_fisher import RingdownModel, covariance, fisher, kerr_omega  # noqa: E402

CASES = {0.4: ('ladder_undep_chi0.40', 'j=0.400, Mh=0.922, a0=92.001, Nx=200, Ny=6'),
         0.8: ('ladder_undep_chi0.80', 'j=0.800, Mh=0.633, a0=62.186, Nx=200, Ny=6')}
MODES = [(2, 2, 0), (3, 3, 0)]
A330 = 0.2
NSIG = 3.0


def coefficients():
    """g_lmn = (omega/omega_ref - 1)/epsilon per spin and sector, at N_z = 48, w_E = 0.01."""
    out = {}
    for chi, (lad, sol) in CASES.items():
        mh = float(re.search(r'Mh=([0-9.]+)', sol).group(1))
        for sec, lead in (('axial', 5), ('polar', 1)):
            cand = [v for v in csv.DictReader(open(REPO/'data'/'tables'/'ladder_metrics.csv'))
                    if v['ladder'] == lad and v['sector'] == sec]
            r = min(cand, key=lambda v: abs(float(v['M_halo']) - mh))
            eps = float(r['M_halo'])/float(r['a0'])**2
            g = {(2, 2, 0): complex(float(r['rem_re']), float(r['rem_im']))/eps}
            log = REPO/'data'/'logs'/'modes_metrics'/f'{lad}__{sol}__330__{lead}.log'
            line = [x for x in log.read_text().splitlines() if x.startswith('  (48') and 'w_E=0.01' in x][0]
            g[(3, 3, 0)] = complex(line.split('w/w_Kloc - 1 = ')[1].split()[0].replace('j', '') + 'j')/eps
            out[(chi, sec)] = dict(g=g, eps=eps, dLR=float(r['delta_LR']), chi_bh=float(r['chi_BH']))
    return out


def K_eps(chi, g, detector='CE', Mz=200.0, rho=100.0):
    shifts = {'eps': {m: (lambda c, m=m: g[m]*kerr_omega(*m, c)) for m in MODES}}
    model = RingdownModel(MODES, shifts)
    th = [np.log(Mz), chi, 0.0, np.log(1e-21), 0.3, np.log(A330*1e-21), 1.1]
    F, _ = fisher(model, th, detector, rho)
    C = covariance(F, model.names)
    return rho*float(np.sqrt(C[2, 2]))


SETTINGS = (('CE', 60.0), ('CE', 200.0), ('CE', 600.0), ('ET', 200.0), ('LISA', 1e6))
RHOS = (1e2, 1e3, 1e4, 1e5)
C_MAX = 4/3                       # no static Einstein cluster above this
BENCH = [  # order-of-magnitude astrophysical benchmarks (as in the earlier detectability figure)
    ('boson clouds', (25, 1600), ('M', 1e-3, 0.1), (200, 3e-8)),
    ('DM spikes', (1e5, 5e6), ('M', 1e-3, 1.0), (7e5, 5e-11)),
    ('galactic halos', (1e8, 1e12), ('C', 1e-6, 1e-4), (1e10, 1e-3)),
]


def draw(ax, K_lo, K_hi):
    import cmocean
    INK, INK2, MUTED, GOLD = '#0b0b0b', '#52514e', '#8a8984', '#c99a06'
    x = np.geomspace(10, 1e12, 300)
    ax.axhspan(C_MAX, 1e4, color=MUTED, alpha=0.22, lw=0)
    ax.text(1e8, 5, r'$\mathcal{C} > 4/3$, no static cluster', color=INK2, fontsize=7, ha='center')
    for lab, (x0, x1), (kind, lo, hi), (xt, yt) in BENCH:
        xx = np.geomspace(x0, x1, 60)
        ylo, yhi = (lo/xx, hi/xx) if kind == 'M' else (lo + 0*xx, hi + 0*xx)
        ax.fill_between(xx, ylo, yhi, color=GOLD, alpha=0.28, lw=0)
        ax.text(xt, yt, lab, color=INK, fontsize=6.8, ha='center', va='center')
    cols = cmocean.cm.ice_r(np.linspace(0.35, 0.95, len(RHOS)))
    for rho, c in zip(RHOS, cols):
        lo, hi = NSIG*K_lo*x/rho, NSIG*K_hi*x/rho
        ax.fill_between(x, lo, hi, color=c, alpha=0.9, lw=0, label=fr'$\rho = 10^{{{int(np.log10(rho))}}}$')
    ax.legend(loc='lower right', fontsize=6.8, frameon=False, handlelength=1.6, title='detectable above',
              title_fontsize=6.8)
    ax.plot([101.5], [10.258/101.5], '*', ms=8, color=GOLD, mec=INK, mew=0.6, zorder=5)
    ax.text(140, 10.258/101.5*0.35, 'Fig. 1(b)', fontsize=6.8, color=INK, va='top')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlim(10, 1e12); ax.set_ylim(1e-11, 1e2)
    ax.set_xlabel(r'$a_0/M_{\rm BH}$')
    ax.set_ylabel(r'$\mathcal{C} = M_{\rm halo}/a_0$')


if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'mathtext.fontset': 'cm', 'mathtext.rm': 'serif', 'font.family': 'serif', 'font.size': 8,
                         'axes.edgecolor': '#52514e', 'axes.linewidth': 0.7, 'xtick.color': '#52514e',
                         'ytick.color': '#52514e', 'xtick.direction': 'in', 'ytick.direction': 'in',
                         'xtick.major.size': 3, 'ytick.major.size': 3, 'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5,
                         'savefig.dpi': 300})
    G = coefficients()
    rows = []
    for (chi, sec), d in G.items():
        Ks = [K_eps(chi, d['g'], det, Mz) for det, Mz in SETTINGS]
        g2, g3 = d['g'][(2, 2, 0)], d['g'][(3, 3, 0)]
        rows.append(dict(chi_BH=chi, sector=sec, g220_re=g2.real, g220_im=g2.imag, g330_re=g3.real, g330_im=g3.imag,
                         k330_over_k220=f'{g3/g2:.4f}', K_min=min(Ks), K_max=max(Ks), K_CE200=Ks[1]))
        print(f"chi={chi} {sec}: g220={g2:.4f} g330={g3:.4f} k330/k220={g3/g2:.3f}  K = {min(Ks):.3g}-{max(Ks):.3g}")
    with open(REPO/'data'/'tables'/'fig4_reach.csv', 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader(); wr.writerows(rows)
    pol = [r for r in rows if r['sector'] == 'polar']
    K_lo, K_hi = min(r['K_min'] for r in pol), max(r['K_max'] for r in pol)
    print(f'polar-led K band: {K_lo:.3g} - {K_hi:.3g}')
    fig, ax = plt.subplots(figsize=(3.4, 2.9))
    draw(ax, K_lo, K_hi)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(REPO/'figures'/f'fig4_reach.{ext}')
    print('wrote figures/fig4_reach.{pdf,png} and data/tables/fig4_reach.csv')
