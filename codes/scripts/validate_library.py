"""Re-derive every quantity in qts.dat / error.dat from the stored coefficients.

If the loader's conventions are right, each recomputed quantity must match the value Fernandes'
solver wrote, and the vacuum solutions must match closed-form Kerr.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dmqnm.background import kerr_fields, library  # noqa: E402

sols = library()
print(f'{len(sols)} solutions\n')
hdr = ('j', 'C', 'Nx', 'Ny', 'dM_adm', 'dJ', 'dT_H', 'dA_H', 'dOm_H', 'Smarr-1', 'dM', 'dM[file]', 'dk', 'dk[file]')
print(('{:>7}'*2 + '{:>5}'*2 + '{:>10}'*10).format(*hdr))
worst = {k: 0.0 for k in hdr[4:10]}
bad = []
for s in sols:
    q = s.qts
    rel = lambda a, b: abs(a/b - 1) if b else abs(a)
    row = {
        'dM_adm': rel(s.adm_mass(), q['M']),
        'dJ': abs(s.angular_momentum() - q['chi']),
        'dT_H': rel(s.horizon_temperature(0.0), q['T_H']),
        'dA_H': rel(s.horizon_area(), q['A_H']),
        'dOm_H': abs(s.horizon_omega() - q['Omega_H']),
        'Smarr-1': abs(s.smarr_bh_mass() - 1.0),
    }
    for k, v in row.items():
        worst[k] = max(worst[k], v)
    if max(row.values()) > 1e-8:
        bad.append((s.name, row))
    dM, dk = s.delta_M(), s.delta_kappa()
    fe = s.error or (np.nan, np.nan)
    print(('{:7.3f}{:7.4f}{:5d}{:5d}' + '{:10.1e}'*6 + '{:10.1e}'*4).format(
        q['chi'], s.compactness, s.Nx, s.Ny, *row.values(), dM, fe[0], dk, fe[1]))

print('\nworst mismatch vs qts.dat over the library:')
for k, v in worst.items():
    print(f'  {k:8s} {v:.2e}')
print(f'\nsolutions with any mismatch > 1e-8: {len(bad)}')
for name, row in bad[:10]:
    print('  ', name, {k: f'{v:.1e}' for k, v in row.items() if v > 1e-8})

print('\nvacuum solutions vs closed-form Kerr (max |F - F_Kerr| on a 60 x 30 grid):')
xg, tg = np.meshgrid(np.linspace(-1, 1, 60), np.linspace(0, np.pi/2, 30), indexing='ij')
for s in (s for s in sols if s.is_vacuum):
    kf = kerr_fields(xg, tg, s.rh, s.qts['chi'])
    errs = {n: np.max(np.abs(s.F(n, xg, tg) - kf[n])) for n in 'fghW'}
    print(f"  j={s.qts['chi']:.3f} Nx={s.Nx:3d}  " + '  '.join(f'{n}: {e:.1e}' for n, e in errs.items()))
