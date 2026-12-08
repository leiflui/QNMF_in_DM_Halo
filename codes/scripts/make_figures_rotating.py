"""Figure for the rotating, depleted halo backgrounds (Documentation/metrics_solver.md section 11).
Reads data/tables/background_gate_step1.csv, rotating_v3_qnm.csv and rotating_v5_qnm.csv; writes
figures/fig6_rotating_backgrounds.png.
(a) Density implied by the metric, G/8pi, against the prescribed profile, for the lightest halo at Ny = 4 and Ny = 8.
(b) |omega / omega_Kloc - 1| of the (2,2) mode against halo mass.  Nx = 200 backgrounds (light bars, every grid tried):
    the spread is noise from the radial series (~1.5e-6 M_halo/M_BH; section 11), an upper bound only.  Nx = 260
    (filled markers, Nz = 56; bar = Nz 48-56): the series tail moves omega by ~3e-10, and the shift is resolved."""
import csv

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


def read(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.6))

# ---- (a) fake matter near the hole
g = [r for r in read('data/tables/background_gate_step1.csv') if float(r['chi']) == 0.0]
for tag, col, lab in (('Ny4', ORANGE, 'Ny = 4 (v2)'), ('Ny8', BLUE, 'Ny = 8 (v3)')):
    rows = [r for r in g if r['background'] == tag]
    x = np.array([float(r['r_over_rp']) for r in rows]); y = np.abs([float(r['eG']) for r in rows])
    a.plot(x, y, color=col, lw=1.8, label=f'|G/8π| from the metric, {lab}')
rows = [r for r in g if r['background'] == 'Ny8']
x = np.array([float(r['r_over_rp']) for r in rows]); ep = np.array([float(r['eprof']) for r in rows])
a.plot(x[ep > 0], ep[ep > 0], color=INK2, ls=(0, (4, 3)), lw=1.4, label='prescribed density')
xcut = x[ep > 0].min()
a.axvspan(1, xcut, color=GRID, alpha=0.5, lw=0)
a.text(1.08, 3e-17, 'inside the cut:\ntrue density = 0', color=INK2, fontsize=9)
a.set_xscale('log'); a.set_yscale('log'); a.set_ylim(1e-17, 1e-6); a.set_xlim(1, 200)
a.set_xlabel(r'$r/r_+$  (equator)'); a.set_ylabel('energy density (units of $M_{\\rm BH}^{-2}$)')
a.set_title('More angular modes remove the fake matter near the hole')
a.legend(loc='upper right', fontsize=8.5)

# ---- (b) beyond-redshift shift: every grid and factor tried (Nz 32-56, Nchi 8-12), fluid closure (masked)
q_rows = read('data/tables/rotating_v3_qnm.csv')
for sec, col, mk, lab, dx in (('polar', ORANGE, 'o', 'polar-led', 1.06), ('axial', BLUE, 's', 'axial-led', 0.94)):
    for step in sorted({int(r['step']) for r in q_rows}):
        rs = [r for r in q_rows if int(r['step']) == step and r['sector'] == sec and r['closure'] == 'fluid']
        mods = np.array([abs(complex(float(r['re']), float(r['im']))) for r in rs])
        qv = float(rs[0]['q'])*dx
        b.plot([qv, qv], [mods.min(), mods.max()], color=col, lw=2.2, solid_capstyle='round', alpha=0.3)
        b.plot([qv]*len(mods), mods, mk, color=col, ms=4.5, mfc=SURF, mew=1.2, alpha=0.3)
    b.plot([], [], mk + '-', color=col, mfc=SURF, ms=5, alpha=0.3, label=f'{lab}, Nx = 200: every grid (noise)')
# Nx = 260: finest grid, bar over Nz = 48-56
v5 = [r for r in read('data/tables/rotating_v5_qnm.csv') if r['closure'] == 'fluid']
for sec, col, mk, lab, dx in (('polar', ORANGE, 'o', 'polar-led', 1.06), ('axial', BLUE, 's', 'axial-led', 0.94)):
    for step in sorted({int(r['step']) for r in v5}):
        rs = {int(r['Nz']): abs(complex(float(r['re']), float(r['im'])))
              for r in v5 if int(r['step']) == step and r['sector'] == sec}
        qv = float(next(r['q'] for r in v5 if int(r['step']) == step))*dx
        b.plot([qv, qv], [min(rs[48], rs[56]), max(rs[48], rs[56])], color=col, lw=2.2, solid_capstyle='round')
        b.plot(qv, rs[56], mk, color=col, ms=8, mec=SURF, mew=1.5)
    b.plot([], [], mk, color=col, ms=7, label=f'{lab}, Nx = 260 (Nz = 56; bar: Nz 48–56)')
b.plot(qq := np.geomspace(0.05, 3, 10), 4.6e-8*qq, color=INK2, ls=':', lw=1.2)
b.text(0.25, 4.6e-8*0.25*0.2, '≈ 4.6e-8 · M_halo/M_BH', color=INK2, fontsize=8.5)
qq = np.geomspace(3e-4, 3, 10)
b.plot(qq, 1.5e-6*qq, color=MUTED, ls=(0, (4, 3)), lw=1.2)
b.text(0.0075, 1.5e-6*0.0075*0.28, 'Nx = 200 background noise\n≈ 1.5e-6 · M_halo/M_BH', color=MUTED, fontsize=8.5)
b.axhline(1e-9, color=MUTED, ls=':', lw=1.2)
b.text(0.012, 1.15e-9, 'pipeline noise floor', color=MUTED, fontsize=9)
b.set_xscale('log'); b.set_yscale('log'); b.set_xlim(3e-4, 3); b.set_ylim(3e-10, 3e-6)
b.set_xlabel(r'$M_{\rm halo}/M_{\rm BH}$  ($\chi_{\rm BH}=0.80$, $a_0=100\,M_{\rm BH}$, depleted inside $\approx 4M_{\rm BH}$)')
b.set_ylabel(r'$|\omega/\omega_{\rm local\,Kerr}-1|$,  (2,2) mode')
b.set_title('Beyond-redshift shift, resolved at Nx = 260')
b.legend(loc='upper left', fontsize=8)

fig.tight_layout()
fig.savefig('figures/fig6_rotating_backgrounds.png', dpi=160)
print('wrote figures/fig6_rotating_backgrounds.png')
