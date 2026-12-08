"""Rotating halo, (l, m) = (2, 2) fundamental mode with the anisotropic-fluid closure (numeric_operator, double),
against frozen matter, relative to the redshifted-local-Kerr reference w_ref = (e^Phi/mu) w_Kerr(chi_loc).
Also: the frozen-matter equation-weight spread on the same background (does depletion make frozen adequate?).
usage: python check_halo_fluid.py <solution dir> Nchi "Nz ..." [--mask RCUT CUTPOW [eta]] [--peel axis]
       --mask: zero the fluid where the prescribed (cut) density is below eta (default 1e-6) of its peak (numerical_background.
       profile_mask).  Needed because G/8pi noise inside the cut otherwise drives the ratio closure."""
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dmqnm.background import load  # noqa: E402
from metrics_solver import Grid, kerr, newton  # noqa: E402
import numerical_background as nb  # noqa: E402
import numeric_operator as no  # noqa: E402

sol = load(Path(sys.argv[1]))
Nchi = int(sys.argv[2]); Nzs = [int(n) for n in sys.argv[3].split()]
mask = None
if '--mask' in sys.argv:
    i = sys.argv.index('--mask')
    eta = float(sys.argv[i + 3]) if len(sys.argv) > i + 3 and not sys.argv[i + 3].startswith('--') else 1e-6
    cp = sys.argv[i + 2]
    mask = nb.profile_mask(sol, float(sys.argv[i + 1]), cp if cp.startswith('exp') else int(cp), eta)
    print(f'fluid masked where the prescribed density < {eta:.0e} x peak ({mask.peak:.3e})', flush=True)
bg = nb.from_solution(sol, fluid=nb.matter_from_metric('ratio', mask=mask))
if '--peel' in sys.argv and sys.argv[sys.argv.index('--peel') + 1] == 'axis':
    bg.peel = no.axis_peel(bg)          # tortoise along the rotation axis instead of the total-mass factor
    print('asymptotic factor: axis tortoise (numeric_operator.axis_peel)', flush=True)
tab = np.loadtxt(Path(__file__).resolve().parent/'kerr_220_reference.txt')
kerr_w = CubicSpline(tab[:, 0], tab[:, 1] + 1j*tab[:, 2])
kappa, J = bg.b/(2*bg.rp), sol.angular_momentum()
q = bg.OmH/kappa; chi_loc = q/np.sqrt(1 + q**2); s_ = np.sqrt(1 - chi_loc**2)
mu = np.sqrt(J/chi_loc); ePhi = kappa*2*mu*(1 + s_)/s_
w_ref = ePhi/mu*complex(kerr_w(chi_loc))
print(f'{sol.name}: chi={sol.qts["chi"]:.5f} M={bg.M:.6f} rp={bg.rp:.5f} kappa={kappa:.6f} OmH={bg.OmH:.6f} dM,dk={sol.error}; '
      f'local Kerr chi_loc={chi_loc:.6f} mu={mu:.6f} e^Phi={ePhi:.6f} (mu e^Phi={mu*ePhi:.6f}); w_ref={w_ref:.8f}', flush=True)
# local accuracy: En from G/8pi vs max(0, ...) sample points
rr = np.array([bg.rp*1.02, bg.rp*1.1, bg.rp*1.5, 2*bg.rp, 5*bg.rp, 20*bg.rp]); cc = np.full_like(rr, 0.3)
fl = bg.fluid(rr, cc, bg.jets(rr, cc))
print('  En (G/8pi) at r/rp = 1.02 1.1 1.5 2 5 20:', ' '.join(f'{v:.3e}' for v in fl['En0x00']),
      '| P1/En:', ' '.join(f'{p/e:.3f}' if e > 0 else 'nan' for p, e in zip(fl['P10x00'], fl['En0x00'])), flush=True)
kerr_cache = {}


def kerr_ref(Nz, lead):
    """Redshifted local Kerr, computed with the same operator and grid (no table interpolation; grid errors cancel)."""
    key = (Nz, lead)
    if key not in kerr_cache:
        g = Grid(Nz, Nchi, 2, 'odd' if lead == 5 else 'even')
        wk, _, _ = newton(*no.operator(kerr(chi_loc), g), g, w_ref*mu/ePhi, lead=lead, wtol=1e-12)
        kerr_cache[key] = ePhi/mu*wk
    return kerr_cache[key]


for Nz in Nzs:
    for sector, lead in (('odd', 5), ('even', 1)):
        wK = kerr_ref(Nz, lead)
        print(f'  ({Nz},{Nchi}) {"axial" if lead == 5 else "polar"} redshifted local Kerr (same grid): {wK:.10f}  (table spline differs by {abs(wK/w_ref - 1):.1e})', flush=True)
        for fluid in (True, False):
            g = Grid(Nz, Nchi, 2, sector, nfun=9 if fluid else 6)
            D = no.operator(bg, g, fluid=fluid)
            w, v, h = newton(*D, g, w_ref, lead=lead, wtol=1e-10, maxit=40)
            print(f'  ({Nz},{Nchi}) {"axial" if lead == 5 else "polar"} {"fluid " if fluid else "frozen"}: w = {w:.10f}  w/w_Kloc - 1 = {w/wK - 1:+.4e}'
                  f'  its={len(h)} |f|={h[-1][1]:.1e}', flush=True)
            if not fluid and Nz == Nzs[-1]:
                rng = np.random.default_rng(1); npts = (Nz + 1)*(Nchi + 1); spread = []
                for trial in range(4):
                    W = np.repeat(np.exp(rng.uniform(np.log(1/3), np.log(3), 10)), npts)
                    ww, _, hh = newton(*[Dp*W[:, None] for Dp in D], g, w_ref, lead=lead, wtol=1e-10, maxit=40)
                    spread.append(ww/wK - 1)
                sp_ = np.array(spread)
                print(f'      frozen weight spread (4 trials): Re {np.ptp(sp_.real):.1e}, Im {np.ptp(sp_.imag):.1e}', flush=True)
