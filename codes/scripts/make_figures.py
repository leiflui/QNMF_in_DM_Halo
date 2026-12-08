"""Explanatory figures for the DM-halo ringdown results (reads data/tables/*.csv; writes figures/*.png)."""
import csv
from collections import defaultdict

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# palette validated with the dataviz validator (light, all-pairs): blue, orange, aqua
BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
INK, INK2, MUTED, GRID, SURF = '#0b0b0b', '#52514e', '#8a8984', '#e4e3df', '#fcfcfb'
mpl.rcParams.update({
    'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF,
    'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
    'font.size': 10.5, 'axes.titlesize': 11.5, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
    'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'lines.linewidth': 2,
})
LBL = dict(color=INK, fontsize=9.5)


def read(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


# ---------------------------------------------------------------- Figure 1: QNMs of a BH in a DM halo
rows = read('data/tables/qnm_trajectory.csv')
traj = defaultdict(list)
for r in rows:
    traj[r['profile']].append((float(r['C']), float(r['wR_MBH']), -float(r['wI_MBH'])))
for k in traj:
    traj[k].sort()
C0, wR0, wI0 = traj['no cutoff'][0]

fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={'width_ratios': [1.05, 1]})
# (a) complex plane
s = np.linspace(0, 1.08, 50)
a.plot(wR0*s, wI0*s, ls=(0, (4, 3)), lw=1.2, color=MUTED, zorder=1)
for name, col, mk in (('no cutoff', BLUE, 'o'), ('cut at 4M', ORANGE, 's')):
    C, x, y = map(np.array, zip(*traj[name]))
    a.plot(x, y, color=col, lw=1.2, zorder=2)
    a.scatter(x, y, s=34, marker=mk, color=col, edgecolor=SURF, linewidth=1.2, zorder=3,
              label='halo, no cutoff' if name == 'no cutoff' else 'physical halo (empty at the light ring)')
a.annotate('Schwarzschild\n(no halo)', (wR0, wI0), xytext=(wR0 - 0.021, wI0 + 0.0035), **LBL,
           arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.8))
Cn, xn, yn = traj['no cutoff'][-1]
a.annotate(f'C = {Cn:.2f}', (xn, yn), xytext=(12, -3), textcoords='offset points', va='center', **LBL)
# short arrow parallel to the trajectory, offset to its upper-left
_, x1, y1 = traj['no cutoff'][3]; _, x2, y2 = traj['no cutoff'][8]
dx, dy = x2 - x1, y2 - y1; nrm = np.hypot(dx/0.1, dy/0.03)
ox, oy = dy/0.03/nrm*0.1*0.045, -dx/0.1/nrm*0.03*0.045      # upper-left side of the path
a.annotate('', xy=(x2 + ox, y2 + oy), xytext=(x1 + ox, y1 + oy), arrowprops=dict(arrowstyle='->', color=INK2, lw=1.1))
a.text((x1 + x2)/2 + ox, (y1 + y2)/2 + oy + 0.0009, 'halo grows', color=INK2, fontsize=9, ha='right')
a.set_xlabel('Re(ω) · M_BH   (oscillation frequency)')
a.set_ylabel('−Im(ω) · M_BH   (damping rate)')
a.set_title('a   The l = 2 QNM of a black hole inside a halo')
a.legend(loc='upper left', fontsize=9)
a.set_xlim(0.29, 0.385); a.set_ylim(0.068, 0.095)

# (b) deviation from the mass line
for name, col, mk, lab in (('no cutoff', BLUE, 'o', 'halo, no cutoff'),
                           ('cut at 4M', ORANGE, 's', 'physical halo (empty at the light ring)')):
    C, x, y = map(np.array, zip(*traj[name]))
    dev = np.log(y/x) - np.log(wI0/wR0)
    b.plot(C, dev, color=col, lw=1.4)
    b.scatter(C, dev, s=30, marker=mk, color=col, edgecolor=SURF, linewidth=1.2, zorder=3)
    if name == 'no cutoff':
        b.annotate(lab, (C[-1], dev[-1]), xytext=(6, 0), textcoords='offset points', va='center', **LBL)
    else:
        b.text(0.025, 0.00016, lab + ': stays at zero', va='bottom', **LBL)
Cn2, xn2, yn2 = traj['no cutoff'][-1]
b.axhline(0, color=MUTED, lw=0.8)
b.set_xlabel('halo compactness  C = M_halo / a₀     (a₀ = 100 M_BH)')
b.set_ylabel('change in  ln(damping / frequency)')
b.set_title('b   Off the mass line: the only observable part')
b.set_xlim(0, 0.14); b.set_ylim(top=0.00045)
b.text(0.004, (np.log(yn2/xn2) - np.log(wI0/wR0))*0.93,
       f'For comparison, the frequency itself\nshifts by {100*(xn2/wR0 - 1):+.0f}% at C = {Cn2:.2f},\n'
       f'but only along the dashed line in (a)', color=INK2, fontsize=9, va='top')
fig.tight_layout()
fig.canvas.draw()
p1, p2 = a.transData.transform([(0.33, 0.33*wI0/wR0), (0.37, 0.37*wI0/wR0)])
a.text(0.352, 0.352*wI0/wR0 - 0.0019, 'dashed line: same black hole, different mass (ω ∝ 1/M)',
       color=INK2, fontsize=9, rotation=np.degrees(np.arctan2(p2[1] - p1[1], p2[0] - p1[0])),
       ha='center', va='top', rotation_mode='anchor')
fig.savefig('figures/fig1_qnm_in_halo.png', dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- Figure 2: the observable falls like M_BH/a0
sc = read('data/tables/static_scaling.csv')
A0 = np.array([float(r['a0_over_MBH']) for r in sc])
U = -np.array([float(r['dlnOmega_dC']) for r in sc])
O = -np.array([float(r['dlnratio_dC']) for r in sc])
solver = [(100, 0.0224923341), (200, 0.0115333328), (400, 0.0058402635)]     # 2D solver, finest Nx
fig, ax = plt.subplots(figsize=(7.4, 4.9))
ax.loglog(A0, U, color=INK2, lw=2)
ax.loglog(A0, O, color=BLUE, lw=2)
xx = np.logspace(2, 6, 20)
ax.loglog(xx, (3 + np.sqrt(3))/2/xx, color=INK, lw=1, ls=(0, (4, 3)))
ax.scatter(*zip(*solver), s=46, facecolor=SURF, edgecolor=BLUE, linewidth=1.6, zorder=4)
ax.text(1.3e4, 2.35, 'shift of every frequency (redshift):\nabsorbed by the black-hole mass', color=INK2, fontsize=9.5)
ax.text(2.2e2, 3.2e-4, 'mass-independent part\n(the only observable piece)', color=BLUE, fontsize=9.5)
ax.text(1.5e4, 1.2e-3, 'dashed: (3 + √3)/2 · M_BH / a₀\n(exact, derived)', color=INK, fontsize=9.5)
ax.text(3.3e2, 2.2e-2, 'open circles: full 2D Fernandes solver', color=INK2, fontsize=8.5)
ax.set_xlabel('halo size  a₀ / M_BH')
ax.set_ylabel('frequency shift per unit compactness C')
ax.set_title('The observable part of the shift falls like M_BH / a₀')
ax.set_xlim(80, 1.3e6); ax.set_ylim(1e-6, 8)
fig.tight_layout()
fig.savefig('figures/fig2_scaling.png', dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- Figure 3: why a physical halo is invisible
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={'width_ratios': [1, 1.25]})
R = np.linspace(2.0, 16, 800)
a0 = 100.0
G = (R - 2)**2/(a0 + R)**2


def dmdR(Gfun):
    return np.gradient(Gfun, R)


prof = [('no cutoff', G, BLUE), ('cut at 4M', np.where(R > 4, G*(1 - 4/R)**8, 0), ORANGE),
        ('cut at 6M (ISCO)', np.where(R > 6, G*(1 - 6/R)**8, 0), AQUA)]
for name, g, col in prof:
    y = dmdR(g)*1e4
    a.plot(R, y, color=col, lw=2)
    a.annotate(name, (R[-1], y[-1]), xytext=(-4, 6), textcoords='offset points', ha='right', color=INK, fontsize=9.5)
a.axvspan(2, 3, color=GRID, alpha=0.7, lw=0)
a.axvline(3, color=INK, lw=1, ls=(0, (4, 3)))
yLR = dmdR(G)[np.searchsorted(R, 3.0)]*1e4
a.scatter([3], [yLR], s=46, color=BLUE, edgecolor=SURF, linewidth=1.4, zorder=4)
a.scatter([3], [0], s=46, color=ORANGE, edgecolor=SURF, linewidth=1.4, zorder=4, clip_on=False)
a.annotate('non-zero at the light ring', (3, yLR), xytext=(14, 10), textcoords='offset points', color=BLUE, fontsize=9.5,
           arrowprops=dict(arrowstyle='-', color=BLUE, lw=0.8))
a.annotate('zero at the light ring', (3, 0), xytext=(14, 22), textcoords='offset points', color=INK, fontsize=9.5,
           arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.8))
a.text(3.08, 18.2, 'light ring (3M)', color=INK, fontsize=9.5, va='top')
a.text(2.5, 11, 'orbits\nhere\nneed\nv ≥ c', color=INK2, fontsize=8.5, va='center', ha='center')
a.set_xlabel('areal radius  R / M_BH')
a.set_ylabel('halo mass per unit radius  dm/dR   (× 10⁴, per unit M_halo)')
a.set_title('a   Where the halo matter sits')
a.set_xlim(2, 16); a.set_ylim(0, 19)

probes = ['static\nlight ring', 'static\nl = 2 QNM', 'static\nl = 3 QNM', 'spinning\nχ = 0.3\nlight rings', 'spinning\nχ = 0.8\nlight rings']
uncut = [2.800, 2.965, 2.914, 2.61, 4.27]
cut = [np.nan, 6.6e-3, 7.3e-4, 4.7e-3, 1.41e-2]
x = np.arange(len(probes)); w = 0.36
b.bar(x - w/2 - 0.01, uncut, w, color=BLUE, label='halo, no cutoff')
b.bar(x + w/2 + 0.01, np.nan_to_num(cut, nan=0), w, color=ORANGE, label='physical halo (empty at the light ring)')
b.set_yscale('log'); b.set_ylim(1e-4, 600)
for i, (u_, c_) in enumerate(zip(uncut, cut)):
    b.text(i - w/2 - 0.01, u_*1.25, f'{u_:.1f}', ha='center', fontsize=8.5, color=INK)
    if np.isnan(c_):
        b.text(i + w/2 + 0.01, 1.4e-4, '0\nexactly', ha='center', fontsize=8.5, color=INK)
    else:
        b.text(i + w/2 + 0.01, c_*1.25, f'{c_:.2g}', ha='center', fontsize=8.5, color=INK)
        b.text(i, 28, f'{u_/c_:,.0f}×', ha='center', fontsize=9, color=INK2, fontweight='bold')
b.text(-0.45, 28, 'suppressed by:', fontsize=8.5, color=INK2)
b.set_xticks(x); b.set_xticklabels(probes, fontsize=9)
b.grid(axis='x', visible=False)
b.set_ylabel('observable shift ÷ (C · M_BH / a₀)')
b.set_title('b   Emptying the light ring removes the observable shift')
b.legend(loc='upper left', ncol=2, fontsize=9, bbox_to_anchor=(0.0, 1.0))
fig.tight_layout()
fig.savefig('figures/fig3_physical_halo.png', dpi=200)
plt.close(fig)
print('wrote figures/fig1_qnm_in_halo.png, fig2_scaling.png, fig3_physical_halo.png')
