"""Hartle-Thorne vs Fernandes' numerical metrics at small spin, same halo (M_h = 10, a0 = 100 solver units, no cutoff),
axial-led (2,2) mode, METRICS throughout (Documentation/metrics_solver.md section 13).
  library:  symmetric slope s(chi) = [w_22(chi) - w_{2,-2}(chi)]/(2 chi) on the library solutions chi = 0.058, 0.116,
            0.175 (Nx = 100); bars span the Nz values run.  Extrapolated to chi = 0 in chi^2.
  HT:       slope at chi = 0 from Hartle-Thorne on the independent static metric (fernandes_static.py); bar = Nz spread.
  guide:    pure redshift, e^{4 psi_H} s_Kerr(chi e^{2 psi_H}) with e^{2 psi_H} = w0/w_Schw (M_BH = e^{psi_H} m_H units).
usage: python scripts/make_figure_ht_library.py <fval_julia.log> <fval_ht.log> [out.png] [library label]"""
import re
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
INK, INK2, MUTED, GRID, SURF = '#0b0b0b', '#52514e', '#8a8984', '#e4e3df', '#fcfcfb'
mpl.rcParams.update({
    'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF,
    'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
    'font.size': 10.5, 'axes.titlesize': 11.5, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
    'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'lines.linewidth': 2,
})
W0 = 0.373671684418 - 0.088962315689j
# Kerr symmetric slope s_K(a) (numeric operator, (24,8)): a -> 0 limit and a = 0.1 (metrics_solver.md section 13)
SK0, SK1 = 0.12576616 + 0.00199587j, 0.1262491608 + 0.0020403413j
W0_HALO = 0.3097390716 - 0.0735684877j        # static axial mode of this halo, independent metric, Nz = 48

jl, hl = open(sys.argv[1]).read(), open(sys.argv[2]).read()
lib = {}
for m in re.finditer(r'Nz=(\d+): w22 = \S+\s+w2,-2 = \S+\s+s\(chi=([\d.]+)\) = (\S+)', jl):
    lib.setdefault(float(m.group(2)), {})[int(m.group(1))] = complex(m.group(3))
ht = {int(m.group(1)): complex(m.group(2)) for m in re.finditer(r'Nz=(\d+): w\(0\) = \S+ \(\|f\|=\S+\)\s+slope = (\S+)', hl)}
chis = sorted(lib)
Nzs = sorted(set.intersection(*[set(lib[c]) for c in chis])) if chis else []
e2 = (W0_HALO/W0).real                         # e^{2 psi_H}
aK = (SK1 - SK0)/0.01                          # s_K = s0 + aK a^2
xmax = (max(chis) if chis else 0.1)**2*1.08
x = np.linspace(0, xmax, 100)
guide = e2**2*(SK0 + aK*e2**2*x)

fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
ext = []
for ax, part, lab in ((axs[0], np.real, 'Re'), (axs[1], np.imag, 'Im')):
    ax.plot(x, part(guide), color=MUTED, ls=(0, (4, 3)), lw=1.3, label='pure redshift of Kerr (guide)')
    for c in chis:
        vals = np.array([part(lib[c][n]) for n in sorted(lib[c])])
        ax.plot([c**2]*2, [vals.min(), vals.max()], color=BLUE, lw=2.2, solid_capstyle='round')
        ax.plot([c**2]*len(vals), vals, 'o', color=BLUE, ms=5, mfc=SURF, mew=1.3)
    ext = []
    if len(chis) >= 2:
        for n in Nzs:
            A = np.vstack([np.ones(len(chis)), np.array(chis)**2] + ([np.array(chis)**4] if len(chis) >= 3 else [])).T
            cf = np.linalg.lstsq(A, np.array([lib[c][n] for c in chis]), rcond=None)[0]
            ext.append(cf[0])
            xx = np.linspace(0, max(chis)**2, 60)
            ax.plot(xx, part(sum(cf[k]*xx**k for k in range(len(cf)))), color=BLUE, lw=0.8, alpha=0.5)
        ev = np.array([part(e) for e in ext])
        ax.plot([0, 0], [ev.min(), ev.max()], color=BLUE, lw=6, alpha=0.35, solid_capstyle='butt')
        ax.plot([], [], color=BLUE, lw=6, alpha=0.35, label='library, extrapolated to χ = 0')
    if ht:
        hv = np.array([part(v) for v in ht.values()])
        ax.plot([-xmax*0.02]*2, [hv.min(), hv.max()], color=ORANGE, lw=2.2)
        ax.plot([-xmax*0.02], [part(ht[max(ht)])], '*', color=ORANGE, ms=13,
                label=f'Hartle–Thorne on the independent metric (Nz ≤ {max(ht)})')
    ax.plot([], [], 'o-', color=BLUE, mfc=SURF, ms=5, label=(sys.argv[4] if len(sys.argv) > 4 else 'library metrics, Nx = 100') + ' (bar: Nz spread)')
    ax.set_xlabel(r'$\chi_{\rm BH}^2$'); ax.set_ylabel(fr'{lab} $d\omega/d\chi$  (units $M_{{\rm BH}}$)')
    ax.set_xlim(-xmax*0.05, xmax)
axs[0].set_title('Axial (2,2) slope with spin: real part')
axs[1].set_title('Imaginary part')
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=4, fontsize=8.6)
fig.tight_layout(rect=(0, 0.07, 1, 1))
out = sys.argv[3] if len(sys.argv) > 3 else 'figures/fig9_ht_vs_library.png'
fig.savefig(out, dpi=160)
print('wrote', out)
print('library chis:', chis, ' extrapolations:', ext, '\nHT:', ht)
