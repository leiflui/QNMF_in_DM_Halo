"""Local-accuracy gate for a Fernandes background before any METRICS run: does the metric satisfy its own Einstein
equations locally?  Compares e_G = u.T.u with T = G/8pi (numerical_background.matter_from_metric) against the prescribed
density e_prof(x) = Fernandes' e(x) * cutoff, cutoff = (1 - RCUT (1 - x))^CUTPOW where positive (RCUT in solver units,
where r_iso = 1/(1 - x)).  Reports: fake matter inside the cut (e_prof = 0), the relative error outside it, and the most
negative e_G.  The CUTPOW = 6, Nx = 160 backgrounds had ~1e-7 absolute noise (metrics_solver.md section 11).
The absolute noise inside the cut is also printed: at small M_h the peak is tiny and the ratio says little.
usage: python background_gate.py <solution dir> RCUT CUTPOW [--profile]"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dmqnm.background import load, energy_density  # noqa: E402
import numerical_background as nb  # noqa: E402

sol = load(Path(sys.argv[1]))
RCUT, CUTPOW = float(sys.argv[2]), (sys.argv[3] if sys.argv[3].startswith('exp') else int(sys.argv[3]))   # 'exp8': C^inf cut
bg = nb.from_solution(sol, fluid=nb.matter_from_metric('ratio'))
M, rH = bg.M, sol.rh
r = bg.rp*np.geomspace(1.0005, 5e3, 400)
worst = dict(fake=0.0, rel=0.0, neg=0.0)
peak = 0.0
rows = []
for chi in (0.0, 0.5, 0.9):
    rr, cc = r, np.full_like(r, chi)
    eG = bg.fluid(rr, cc, bg.jets(rr, cc))['En0x00']
    R = ((rr - M) + np.sqrt((rr - M)**2 - 4*rH**2))/2
    x = 1 - 2*rH/R
    cut = nb.cut_factor(1/(1 - x), RCUT, CUTPOW)
    ep = energy_density(x, rH, sol.qts['Mh_input'], sol.qts['a0'])*cut
    peak = max(peak, ep.max())
    inside = ep == 0
    rows.append((chi, rr, eG, ep, inside))
for chi, rr, eG, ep, inside in rows:
    if inside.any():
        worst['fake'] = max(worst['fake'], np.abs(eG[inside]).max()/peak)
    out = ~inside & (ep > 1e-3*peak)
    if out.any():
        worst['rel'] = max(worst['rel'], np.max(np.abs(eG[out]/ep[out] - 1)))
    worst['neg'] = min(worst['neg'], eG.min()/peak)
fake_abs = max((np.abs(eG[inside]).max() for _, _, eG, _, inside in rows if inside.any()), default=0.0)
print(f'  solver error.dat (dM, dk) = {sol.error[0]:.1e}, {sol.error[1]:.1e};  absolute fake |e_G| inside the cut = {fake_abs:.1e}')
if '--profile' in sys.argv:
    print('  r/rp      ' + '  '.join(f'chi={c:<4} e_G        e_prof   ' for c, *_ in rows))
    for i in range(0, len(r), 25):
        print(f'  {r[i]/bg.rp:9.4f} ' + '  '.join(f'{eG[i]:+.3e} {ep[i]:.3e}' for _, _, eG, ep, _ in rows))
print(f'{sol.name}: peak e = {peak:.3e};  fake matter inside the cut (max |e_G|/peak) = {worst["fake"]:.1e};  '
      f'relative error where e > 1e-3 peak = {worst["rel"]:.1e};  most negative e_G/peak = {worst["neg"]:.1e}')
